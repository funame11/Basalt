//! 共有ライブラリの計算エンジンを使う実装。

use crate::ffi::{self, Api};
use crate::{
    Backend, Commit, Draft, DraftLimits, Interrupt, Lattice, LayerTime, Limits, NONE, Output,
    SeqView, Stats, Step, StepResult, Ticket, check, check_commit, check_states,
};
use densil_core::lang::{self, Lang};
use densil_core::{
    DraftConfig, DraftKind, Drafter, Error, LayerConfig, ModelConfig, Result, Structure,
    TensorRole, pick, tr,
};
use densil_format::dnst::{Dnst, Entry, Index};
use std::ffi::{CStr, c_char, c_void};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// 起動時に決める設定。担当の値は `densil_plan::Place` と同じ。
#[derive(Debug, Clone, PartialEq)]
pub struct NativeConfig {
    /// 使う GPU の、CUDA での番号(`GPU-…`)。空なら、CUDA が最初に挙げるもの。
    pub gpu: String,
    pub context: u32,
    pub max_batch: u32,
    pub max_picks: u32,
    pub max_seqs: u32,
    pub global_blocks: u32,
    pub local_blocks: u32,
    /// 0 なら自動。
    pub threads: u32,
    pub igpu: bool,
    pub vram_budget: u64,
    pub pinned_budget: u64,
    pub places: Vec<u32>,
    /// 層ごとの、FFN の重みを置いておく場所(1 << 担当 のビット)。
    pub copies: Vec<u32>,
    /// Attention の重みを転送する層。
    pub attn_streamed: Vec<bool>,
    /// 使うドラフター。
    pub draft: Option<Drafter>,
    /// 線形 Attention の状態を、VRAM と RAM に置く数。線形 Attention のないモデルでは使わない。
    pub states: u32,
    pub saved_states: u32,
}

/// 起動後に分かる値。
#[derive(Debug, Clone, PartialEq)]
pub struct Info {
    pub gpu: String,
    /// 内蔵 GPU を使わないときは空。
    pub igpu: String,
    pub note: String,
    pub vram_used: u64,
    pub vram_budget: u64,
    pub pinned_used: u64,
    pub shared_used: u64,
    /// PCIe の実測上限(バイト/秒)。
    pub pcie_peak: f64,
    pub threads: u32,
    pub avx_vnni: bool,
}

/// 計算エンジン本体。別のスレッドから取り消せるよう、共有して持つ。
struct Handle {
    e: *mut ffi::Engine,
    api: Api,
    /// 計算中のステップの番号。なければ 0。
    running: AtomicU64,
    // api の関数より後に解放されるよう、最後に置く
    _lib: libloading::Library,
}

// SAFETY: エンジンは特定のスレッドに結び付かず、内部で排他する。取り消し以外を同時に呼ばないことは、
// Native の &mut self が保証する。
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl Interrupt for Handle {
    fn interrupt(&self) {
        let t = self.running.load(Ordering::Acquire);
        if t != 0 {
            // SAFETY: e は有効。すでに終わったステップの番号は、エンジンが断る。
            unsafe { (self.api.cancel)(self.e, t) };
        }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        if !self.e.is_null() {
            // SAFETY: create が返したポインタを 1 度だけ渡す。
            unsafe { (self.api.destroy)(self.e) }
        }
    }
}

pub struct Native {
    h: Arc<Handle>,
    limits: Limits,
    pending: Option<Pending>,
}

#[derive(Clone, Copy)]
struct Pending {
    ticket: Ticket,
    picks: usize,
    logits: bool,
    needs_mask: bool,
}

const LIB: &str = if cfg!(windows) {
    "densil_engine.dll"
} else {
    "libdensil_engine.so"
};

/// 開発時のビルド先。配布版(`tools/package.ps1` が `DENSIL_PACKAGE` を付けてビルドする)では探さない。
const DEV: Option<&str> = match option_env!("DENSIL_PACKAGE") {
    Some(_) => None,
    None => Some(concat!(env!("CARGO_MANIFEST_DIR"), "/../../engine/build")),
};

/// 探す順に、`DENSIL_ENGINE`、実行ファイルと同じ場所、開発時のビルド先。
fn find() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("DENSIL_ENGINE") {
        return Ok(p.into());
    }
    let beside = std::env::current_exe()
        .ok()
        .and_then(|p| Some(p.parent()?.join(LIB)));
    let dev = DEV.map(|d| PathBuf::from(d).join(LIB));
    beside
        .into_iter()
        .chain(dev)
        .find(|p| p.is_file())
        .ok_or_else(|| {
            Error::unsupported(tr!(
                "compute engine {LIB} not found. Install Densil again. If you built it yourself, run tools\\engine.ps1, or set DENSIL_ENGINE to its location",
                "計算エンジン {LIB} が見つかりません。tools\\engine.ps1 でビルドするか、環境変数 DENSIL_ENGINE で場所を指定してください",
            ))
        })
}

fn features(s: &Structure) -> u32 {
    [
        (s.embed_norm, ffi::MODEL_EMBED_NORM),
        (s.attn_gate, ffi::MODEL_ATTN_GATE),
        (s.qk_norm, ffi::MODEL_QK_NORM),
        (s.post_norm, ffi::MODEL_POST_NORM),
        (s.half_rope, ffi::MODEL_HALF_ROPE),
        (!s.pre_norm, ffi::MODEL_NO_PRE_NORM),
        (s.wide_qk_norm, ffi::MODEL_WIDE_QK_NORM),
        (s.global_scaling, ffi::MODEL_GLOBAL_SCALING),
        (s.v_norm, ffi::MODEL_V_NORM),
        (s.gelu, ffi::MODEL_GELU),
    ]
    .iter()
    .map(|&(on, bit)| if on { bit } else { 0 })
    .sum()
}

/// エンジンに渡す、テンソルの説明。
fn describe(t: &Entry, draft: bool) -> Result<ffi::Tensor> {
    let id = if draft {
        DraftKind::parse(&t.name).map(|(k, l)| (k as u32, l))
    } else {
        TensorRole::parse(&t.name).map(|r| (r.kind as u32, r.layer))
    };
    let (kind, layer) =
        id.ok_or_else(|| Error::unsupported(tr!("tensor {}", "テンソル {}", t.name)))?;
    Ok(ffi::Tensor {
        kind,
        layer: layer.unwrap_or(ffi::NO_LAYER),
        encoding: t.encoding as u32,
        first_row: t.first_row,
        rows: t.rows,
        cols: t.cols,
        draft: draft.into(),
        factor: t.factor.unwrap_or(1.0),
        bytes: t.blob.len,
    })
}

fn text(s: &[c_char]) -> String {
    let b: Vec<u8> = s.iter().map(|&c| c as u8).take_while(|&c| c != 0).collect();
    String::from_utf8_lossy(&b).into_owned()
}

/// CUDA に、1 つの GPU だけを見せる。エンジンは、いつも最初の GPU を使う。
fn show_only(gpu: &str) {
    const KEY: &str = "CUDA_VISIBLE_DEVICES";
    if !gpu.is_empty() && std::env::var_os(KEY).is_none_or(|v| v != gpu) {
        // SAFETY: 書くのは最初のエンジンを作る前だけで、環境変数を使うほかのスレッドはまだない。
        unsafe { std::env::set_var(KEY, gpu) };
    }
}

fn open(gpu: &str) -> Result<(libloading::Library, Api)> {
    let path = find()?;
    show_only(gpu);
    let err = |e: libloading::Error| {
        Error::unsupported(tr!(
            "could not load the compute engine {} ({e}). Check your NVIDIA driver",
            "計算エンジン {} を読み込めません({e})。NVIDIA のドライバを確認してください",
            path.display()
        ))
    };
    // SAFETY: Densil の計算エンジンだけを読み込む。版が違う関数を呼ぶ前に ABI の番号を確かめる。
    unsafe {
        let lib = libloading::Library::new(&path).map_err(err)?;
        let version = *lib
            .get::<unsafe extern "C" fn() -> u32>(b"densil_abi_version\0")
            .map_err(err)?;
        let got = version();
        if got != ffi::ABI_VERSION {
            return Err(Error::unsupported(tr!(
                "the compute engine has a different ABI version ({} needed, but {} has {got}). Build it again",
                "計算エンジンの ABI の版が違います(必要 {}、{} は {got})。ビルドし直してください",
                ffi::ABI_VERSION,
                path.display()
            )));
        }
        let api = Api::load(&lib).map_err(err)?;
        (api.set_language)((lang::get() == Lang::Japanese).into());
        Ok((lib, api))
    }
}

impl Native {
    /// エンジンを作り、`.dnst` の重みを読み込む。`progress` には読み込んだバイト数を渡す。
    pub fn load(d: &Dnst, c: &NativeConfig, progress: &mut dyn FnMut(u64)) -> Result<Self> {
        let fill = &mut |t: &Entry, b: &mut [u8]| {
            d.read_into(t, b)?;
            progress(t.blob.len);
            Ok(())
        };
        Self::build(&d.index, c, fill)
    }

    /// 重みを `fill` で書き込んで、エンジンを作る。
    pub fn build(
        index: &Index,
        c: &NativeConfig,
        fill: &mut dyn FnMut(&Entry, &mut [u8]) -> Result<()>,
    ) -> Result<Self> {
        let m = &index.model;
        let mut found = index.drafters();
        let draft = found.find(|d| Some(d.config.kind) == c.draft);
        let all = index.tensors.iter().map(|t| (t, false));
        let all = all.chain(draft.iter().flat_map(|d| &d.tensors).map(|t| (t, true)));
        let entries: Vec<_> = all.collect();
        let list = entries
            .iter()
            .map(|&(t, draft)| describe(t, draft))
            .collect::<Result<Vec<_>>>()?;
        let mut n = Self::create(m, draft.map(|d| &d.config), c, &list)?;
        for ((t, _), desc) in entries.iter().zip(&list) {
            n.tensor(desc, |b| fill(t, b))?;
        }
        // SAFETY: e は有効。
        n.ok(unsafe { (n.h.api.ready)(n.h.e) })?;
        Ok(n)
    }

    fn create(
        m: &ModelConfig,
        d: Option<&DraftConfig>,
        c: &NativeConfig,
        tensors: &[ffi::Tensor],
    ) -> Result<Self> {
        let n = m.layers.len();
        if [c.places.len(), c.copies.len(), c.attn_streamed.len()] != [n; 3] {
            return Err(Error::invalid(pick(
                "the number of placements does not match the number of layers",
                "担当の数が層数と一致しません",
            )));
        }
        let (lib, api) = open(&c.gpu)?;
        let (states, saved_states) = match m.linear {
            Some(_) => (c.states, c.saved_states),
            None => (0, 0),
        };
        let layer = |l: &LayerConfig| ffi::Layer {
            ffn_place: 0,
            ffn_copies: 1,
            attn_place: 0,
            window: l.window.unwrap_or(0),
            rope_theta: l.rope_theta.unwrap_or(0.0),
            linear: l.linear.into(),
            out_scale: l.scale,
        };
        let layers: Vec<_> = (0..n)
            .map(|i| ffi::Layer {
                ffn_place: c.places[i],
                ffn_copies: c.copies[i],
                attn_place: c.attn_streamed[i].into(),
                ..layer(&m.layers[i])
            })
            .collect();
        let own: Vec<_> = d.map_or(&[][..], |d| &d.layers).iter().map(layer).collect();
        let draft = d.map(|d| ffi::DraftConfig {
            kind: d.kind as u32,
            d_model: d.d_model,
            layers: own.as_ptr(),
            n_layer: d.n_layer,
            d_ff: d.d_ff,
            n_head: d.n_head,
            n_kv_head: d.n_kv_head,
            block: d.block,
            top_k: d.top_k,
            rank: d.rank,
            conv_kernel: d.conv_kernel,
            conv_group: d.conv_group,
            window: d.window,
            mask_token: d.mask_token,
            n_targets: d.target_layers.len() as u32,
            rope_theta: d.rope_theta,
            norm_eps: d.norm_eps,
            targets: d.target_layers.as_ptr(),
        });
        let config = ffi::Config {
            struct_size: size_of::<ffi::Config>() as u32,
            n_layer: m.n_layer(),
            d_model: m.d_model,
            d_ff: m.d_ff,
            n_head: m.n_head,
            n_kv_head: m.n_kv_head,
            head_dim: m.head_dim,
            vocab: m.vocab,
            context: c.context,
            max_batch: c.max_batch,
            max_picks: c.max_picks,
            max_seqs: c.max_seqs,
            global_blocks: c.global_blocks,
            local_blocks: c.local_blocks,
            threads: c.threads,
            use_igpu: c.igpu.into(),
            norm_eps: m.norm_eps,
            post_norm_eps: m.post_norm_eps,
            logit_scale: m.logit_scale,
            logit_softcap: m.logit_softcap.unwrap_or(0.0),
            features: features(&m.structure),
            n_tensors: tensors.len() as u32,
            vram_budget: c.vram_budget,
            pinned_budget: c.pinned_budget,
            layers: layers.as_ptr(),
            draft: draft.as_ref().map_or(std::ptr::null(), |d| d),
            tensors: tensors.as_ptr(),
            rope_factors: match m.rope_factors.is_empty() {
                true => std::ptr::null(),
                false => m.rope_factors.as_ptr(),
            },
            rope_dims: m.rope_dims.unwrap_or(0),
            linear_heads: m.linear.map_or(0, |l| l.heads),
            linear_key_heads: m.linear.map_or(0, |l| l.key_heads),
            linear_kernel: m.linear.map_or(0, |l| l.kernel),
            states,
            saved_states,
            embed_scale: m.factors.embedding,
            residual_scale: m.factors.residual,
            attn_scale: m.factors.attention.unwrap_or(0.0),
            rope_scale: m.factors.rope,
            temp_beta: m.factors.temperature.map_or(0.0, |t| t.0),
            temp_origin: m.factors.temperature.map_or(0.0, |t| t.1 as f32),
            global_kv_heads: m.global.map_or(0, |g| g.kv),
            global_head_dim: m.global.map_or(0, |g| g.dim),
        };
        let windows = m.layers.iter().filter_map(|l| l.window);
        let limits = Limits {
            vocab: m.vocab,
            context: c.context,
            max_batch: c.max_batch,
            max_picks: c.max_picks,
            max_seqs: c.max_seqs,
            global_blocks: c.global_blocks,
            local_blocks: c.local_blocks,
            window: windows.chain(d.map(|d| d.window)).max().unwrap_or(0),
            states,
            saved_states,
            draft: d.map(|d| DraftLimits {
                depth: d.block - 1,
                top_k: d.top_k,
                chain: d.kind.chain(),
            }),
        };
        let mut e = std::ptr::null_mut();
        // SAFETY: config が指す領域は、呼び出しの間有効。
        let status = unsafe { (api.create)(&config, &mut e) };
        let n = Self {
            h: Arc::new(Handle {
                e,
                api,
                running: AtomicU64::new(0),
                _lib: lib,
            }),
            limits,
            pending: None,
        };
        n.ok(status)?;
        Ok(n)
    }

    fn ok(&self, s: ffi::Status) -> Result<()> {
        if s == 0 {
            return Ok(());
        }
        // SAFETY: 戻り値は 0 終端の文字列で、次の呼び出しまで有効。
        let m = unsafe { CStr::from_ptr((self.h.api.last_error)()) };
        let m = m.to_string_lossy().into_owned();
        Err(match s {
            ffi::UNSUPPORTED => Error::Unsupported(m),
            ffi::CANCELLED => Error::Cancelled,
            ffi::NO_MEMORY => Error::Engine(tr!(
                "could not allocate memory: {m}",
                "メモリを確保できません: {m}"
            )),
            _ => Error::Engine(m),
        })
    }

    fn tensor(
        &mut self,
        desc: &ffi::Tensor,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let mut dst: *mut c_void = std::ptr::null_mut();
        // SAFETY: 引数はすべて有効。成功すれば dst は bytes バイト以上の書き込める領域を指す。
        self.ok(unsafe { (self.h.api.tensor_begin)(self.h.e, desc, &mut dst) })?;
        // SAFETY: 領域は commit まで、このスレッドだけが使う。
        fill(unsafe { std::slice::from_raw_parts_mut(dst.cast(), desc.bytes as usize) })?;
        // SAFETY: e は有効。
        self.ok(unsafe { (self.h.api.tensor_commit)(self.h.e) })
    }

    pub fn info(&self) -> Result<Info> {
        let mut i = std::mem::MaybeUninit::<ffi::Info>::zeroed();
        // SAFETY: Info は 0 で埋めた状態が有効な値。
        let i = unsafe {
            self.ok((self.h.api.info)(self.h.e, i.as_mut_ptr()))?;
            i.assume_init()
        };
        Ok(Info {
            gpu: text(&i.gpu),
            igpu: text(&i.igpu),
            note: text(&i.note),
            vram_used: i.vram_used,
            vram_budget: i.vram_budget,
            pinned_used: i.pinned_used,
            shared_used: i.shared_used,
            pcie_peak: i.pcie_peak,
            threads: i.threads,
            avx_vnni: i.avx_vnni != 0,
        })
    }

    /// 内蔵 GPU が受け持つ行の割合を固定する。`None` で自動調整に戻す。
    pub fn set_igpu_share(&mut self, share: Option<(f32, f32)>) -> Result<()> {
        let (a, b) = share.unwrap_or((-1.0, -1.0));
        // SAFETY: e は有効。
        self.ok(unsafe { (self.h.api.set_igpu_share)(self.h.e, a, b) })
    }

    /// 直近のステップでの、RAM 側の層ごとの時刻。
    pub fn timeline(&self) -> Result<Vec<LayerTime>> {
        let mut v = vec![LayerTime::default(); 1024];
        let mut n = 0;
        // SAFETY: v は 1024 個分ある。
        self.ok(unsafe { (self.h.api.timeline)(self.h.e, v.as_mut_ptr(), 1024, &mut n) })?;
        v.truncate(n as usize);
        Ok(v)
    }
}

fn seq(s: &SeqView) -> ffi::Seq {
    ffi::Seq {
        global_blocks: s.global.as_ptr(),
        local_blocks: s.local.as_ptr(),
        n_blocks: s.global.len() as u32,
        length: s.length,
        state: s.state,
        reserved: 0,
    }
}

impl Backend for Native {
    fn limits(&self) -> Limits {
        self.limits
    }

    fn submit(&mut self, step: &Step) -> Result<Ticket> {
        if self.pending.is_some() {
            return Err(Error::invalid(pick(
                "the previous step has not finished",
                "前のステップが終わっていません",
            )));
        }
        check(step, self.limits)?;
        let seqs: Vec<_> = step.seqs.iter().map(seq).collect();
        let c = ffi::Step {
            seqs: seqs.as_ptr(),
            tokens: step.tokens.as_ptr(),
            picks: step.picks.as_ptr(),
            n_seqs: seqs.len() as u32,
            n_tokens: step.tokens.len() as u32,
            n_picks: step.picks.len() as u32,
            n_masks: step.masks,
            flags: if step.logits { ffi::STEP_LOGITS } else { 0 },
            reserved: 0,
        };
        let mut t = 0;
        // SAFETY: エンジンは戻る前に、渡した内容をすべて写し取る。
        self.ok(unsafe { (self.h.api.submit)(self.h.e, &c, &mut t) })?;
        self.h.running.store(t, Ordering::Release);
        self.pending = Some(Pending {
            ticket: Ticket(t),
            picks: step.picks.len(),
            logits: step.logits,
            needs_mask: step.masks > 0,
        });
        Ok(Ticket(t))
    }

    fn set_mask(&mut self, ticket: Ticket, bits: &[u32]) -> Result<()> {
        // SAFETY: 長さはエンジンが確かめる。
        self.ok(unsafe {
            (self.h.api.mask)(self.h.e, ticket.0, bits.as_ptr(), bits.len() as u32)
        })?;
        if let Some(p) = &mut self.pending {
            p.needs_mask = false;
        }
        Ok(())
    }

    fn wait(&mut self, ticket: Ticket) -> Result<StepResult> {
        let Some(p) = self.pending.filter(|p| p.ticket == ticket) else {
            return Err(Error::invalid(pick(
                "number of a step that was not submitted",
                "投入していないステップの番号",
            )));
        };
        if p.needs_mask {
            return Err(Error::invalid(pick(
                "waiting for the step before passing its masks",
                "マスクを渡す前に完了を待っています",
            )));
        }
        let logits = if p.logits { p.picks } else { 0 };
        let mut r = StepResult {
            outputs: vec![Output::default(); p.picks],
            logits: vec![0.0; logits * self.limits.vocab as usize],
        };
        let to = match logits {
            0 => std::ptr::null_mut(),
            _ => r.logits.as_mut_ptr(),
        };
        // SAFETY: outputs と logits は、投入時に指定した個数分ある。
        let s = unsafe { (self.h.api.wait)(self.h.e, ticket.0, r.outputs.as_mut_ptr(), to) };
        self.h.running.store(0, Ordering::Release);
        self.pending = None;
        self.ok(s)?;
        Ok(r)
    }

    fn commit(&mut self, ticket: Ticket, commits: &[Commit]) -> Result<()> {
        for c in commits {
            check_commit(c, self.limits)?;
        }
        let v: Vec<_> = commits
            .iter()
            .map(|c| ffi::Commit {
                seq: seq(&c.seq),
                tokens: c.tokens.as_ptr(),
                n_tokens: c.tokens.len() as u32,
                save_at: c.save.map_or(0, |s| s.at),
                save_to: c.save.map_or(NONE, |s| s.to),
                reserved: 0,
            })
            .collect();
        // SAFETY: v が指す領域は、呼び出しの間有効。
        self.ok(unsafe { (self.h.api.commit)(self.h.e, ticket.0, v.as_ptr(), v.len() as u32) })
    }

    fn draft(&mut self, drafts: &[Draft]) -> Result<Vec<Lattice>> {
        let Some(l) = self.limits.draft else {
            return Err(Error::invalid(pick(
                "no drafter is loaded",
                "ドラフターを読み込んでいません",
            )));
        };
        let (d, k) = (l.depth as usize, l.top_k as usize);
        let v: Vec<_> = drafts
            .iter()
            .map(|d| ffi::Draft {
                seq: seq(&d.seq),
                token: d.token,
                least: d.least,
            })
            .collect();
        let mut ids = vec![0; v.len() * d * k];
        // 1 つずつ出すドラフターは、前の候補の 1 番目に続く点数だけを返す
        let rows = if l.chain { 1 } else { k };
        let mut scores = vec![0.0; v.len() * d * rows * k];
        let mut depth = 0;
        // SAFETY: ids と scores は、系列の数だけの大きさがある。
        self.ok(unsafe {
            (self.h.api.draft)(
                self.h.e,
                v.as_ptr(),
                v.len() as u32,
                ids.as_mut_ptr(),
                scores.as_mut_ptr(),
                &mut depth,
            )
        })?;
        let n = (depth as usize).min(d);
        let parts = ids.chunks(d * k).zip(scores.chunks(d * rows * k));
        Ok(parts
            .map(|(i, s)| Lattice {
                top_k: k,
                chain: l.chain,
                ids: i[..n * k].to_vec(),
                scores: s[..n * rows * k].to_vec(),
            })
            .collect())
    }

    fn copy_blocks(&mut self, global: &[[u32; 2]], local: &[[u32; 2]]) -> Result<()> {
        let (g, l) = (global.as_flattened(), local.as_flattened());
        // SAFETY: 組の数だけの大きさがある。番号はエンジンが確かめる。
        self.ok(unsafe {
            (self.h.api.kv_copy)(
                self.h.e,
                g.as_ptr(),
                global.len() as u32,
                l.as_ptr(),
                local.len() as u32,
            )
        })
    }

    fn copy_states(&mut self, pairs: &[[u32; 2]]) -> Result<()> {
        check_states(pairs, self.limits)?;
        let p = pairs.as_flattened();
        // SAFETY: 組の数だけの大きさがある。
        self.ok(unsafe { (self.h.api.state_copy)(self.h.e, p.as_ptr(), pairs.len() as u32) })
    }

    fn set_places(&mut self, places: &[u32]) -> Result<()> {
        // SAFETY: 数はエンジンが確かめる。
        self.ok(unsafe { (self.h.api.set_places)(self.h.e, places.as_ptr(), places.len() as u32) })
    }

    fn interrupter(&self) -> Arc<dyn Interrupt> {
        self.h.clone()
    }

    fn stats(&self) -> Result<Stats> {
        let mut s = Stats::default();
        // SAFETY: e は有効。
        self.ok(unsafe { (self.h.api.stats)(self.h.e, &mut s) })?;
        Ok(s)
    }
}

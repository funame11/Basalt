//! 共有ライブラリの計算エンジンを使う実装。

use crate::ffi::{self, Api};
use crate::{Backend, LayerTime, Limits, Output, Stats, Step, StepResult, Ticket, check};
use basalt_core::{Encoding, Error, ModelConfig, Result, TensorRole};
use basalt_format::dnst::{Dnst, Entry};
use std::ffi::{CStr, c_char, c_void};
use std::path::PathBuf;

/// 起動時に決める設定。担当の値は `basalt_plan::Place` と同じ。
#[derive(Debug, Clone, PartialEq)]
pub struct NativeConfig {
    pub context: u32,
    pub max_batch: u32,
    pub max_outputs: u32,
    /// 0 なら自動。
    pub threads: u32,
    pub igpu: bool,
    pub vram_budget: u64,
    pub pinned_budget: u64,
    pub places: Vec<u32>,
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

pub struct Native {
    e: *mut ffi::Engine,
    api: Api,
    limits: Limits,
    length: u32,
    pending: Option<Pending>,
    // api の関数より後に解放されるよう、最後に置く
    _lib: libloading::Library,
}

#[derive(Clone, Copy)]
struct Pending {
    ticket: Ticket,
    outputs: usize,
    logits: bool,
    needs_mask: bool,
}

// SAFETY: エンジンは特定のスレッドに結び付かない。同時に呼ばないことは &mut self が保証する。
unsafe impl Send for Native {}

const LIB: &str = if cfg!(windows) {
    "basalt_engine.dll"
} else {
    "libbasalt_engine.so"
};

/// 探す順に、`BASALT_ENGINE`、実行ファイルと同じ場所、開発時のビルド先。
fn find() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("BASALT_ENGINE") {
        return Ok(p.into());
    }
    let beside = std::env::current_exe()
        .ok()
        .and_then(|p| Some(p.parent()?.join(LIB)));
    let dev = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../engine/build")).join(LIB);
    beside
        .into_iter()
        .chain([dev])
        .find(|p| p.is_file())
        .ok_or_else(|| {
            Error::unsupported(format!(
                "計算エンジン {LIB} が見つかりません。tools\\engine.ps1 でビルドするか、環境変数 BASALT_ENGINE で場所を指定してください"
            ))
        })
}

fn text(s: &[c_char]) -> String {
    let b: Vec<u8> = s.iter().map(|&c| c as u8).take_while(|&c| c != 0).collect();
    String::from_utf8_lossy(&b).into_owned()
}

fn open() -> Result<(libloading::Library, Api)> {
    let path = find()?;
    let err = |e: libloading::Error| {
        Error::unsupported(format!(
            "計算エンジン {} を読み込めません({e})。NVIDIA のドライバを確認してください",
            path.display()
        ))
    };
    // SAFETY: Basalt の計算エンジンだけを読み込む。版が違う関数を呼ぶ前に ABI の番号を確かめる。
    unsafe {
        let lib = libloading::Library::new(&path).map_err(err)?;
        let version = *lib
            .get::<unsafe extern "C" fn() -> u32>(b"basalt_abi_version\0")
            .map_err(err)?;
        let got = version();
        if got != ffi::ABI_VERSION {
            return Err(Error::unsupported(format!(
                "計算エンジンの ABI の版が違います(必要 {}、{} は {got})。ビルドし直してください",
                ffi::ABI_VERSION,
                path.display()
            )));
        }
        let api = Api::load(&lib).map_err(err)?;
        Ok((lib, api))
    }
}

impl Native {
    /// エンジンを作り、`.dnst` の重みを読み込む。`progress` には読み込んだバイト数を渡す。
    pub fn load(d: &Dnst, c: &NativeConfig, progress: &mut dyn FnMut(u64)) -> Result<Self> {
        let m = &d.index.model;
        let mut n = Self::create(m, c)?;
        for t in &d.index.tensors {
            let role = TensorRole::parse(&t.name)
                .ok_or_else(|| Error::unsupported(format!("テンソル {}", t.name)))?;
            n.tensor(role, t, |b| d.read_into(&t.name, &t.blob, b))?;
            progress(t.blob.len);
        }
        // SAFETY: e は有効。
        n.ok(unsafe { (n.api.ready)(n.e) })?;
        Ok(n)
    }

    fn create(m: &ModelConfig, c: &NativeConfig) -> Result<Self> {
        if c.places.len() != m.layers.len() {
            return Err(Error::invalid("担当の数が層数と一致しません"));
        }
        let (lib, api) = open()?;
        let layers: Vec<_> = m
            .layers
            .iter()
            .zip(&c.places)
            .map(|(l, &place)| ffi::Layer {
                place,
                window: l.window.unwrap_or(0),
                rope_theta: l.rope_theta.unwrap_or(0.0),
            })
            .collect();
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
            max_outputs: c.max_outputs,
            threads: c.threads,
            use_igpu: c.igpu.into(),
            norm_eps: m.norm_eps,
            post_norm_eps: m.post_norm_eps,
            logit_scale: m.logit_scale,
            logit_softcap: m.logit_softcap.unwrap_or(0.0),
            reserved: 0,
            vram_budget: c.vram_budget,
            pinned_budget: c.pinned_budget,
            layers: layers.as_ptr(),
        };
        let mut n = Self {
            e: std::ptr::null_mut(),
            api,
            limits: Limits {
                vocab: m.vocab,
                context: c.context,
                max_batch: c.max_batch,
                max_outputs: c.max_outputs,
                window: m.layers.iter().filter_map(|l| l.window).max().unwrap_or(0),
            },
            length: 0,
            pending: None,
            _lib: lib,
        };
        // SAFETY: config と layers は呼び出しの間有効。
        let s = unsafe { (n.api.create)(&config, &mut n.e) };
        n.ok(s)?;
        Ok(n)
    }

    fn ok(&self, s: ffi::Status) -> Result<()> {
        if s == 0 {
            return Ok(());
        }
        // SAFETY: 戻り値は 0 終端の文字列で、次の呼び出しまで有効。
        let m = unsafe { CStr::from_ptr((self.api.last_error)()) };
        let m = m.to_string_lossy().into_owned();
        Err(match s {
            ffi::UNSUPPORTED => Error::Unsupported(m),
            ffi::NO_MEMORY => Error::Engine(format!("メモリを確保できません: {m}")),
            _ => Error::Engine(m),
        })
    }

    fn tensor(
        &mut self,
        role: TensorRole,
        t: &Entry,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let encoding = match t.encoding {
            Encoding::F32 => ffi::ENC_F32,
            Encoding::Int4Group => ffi::ENC_INT4_GROUP,
            e => {
                return Err(Error::unsupported(format!(
                    "{} の形式 {}(計算できるのは {} だけです)",
                    t.name,
                    e.name(),
                    Encoding::Int4Group.name()
                )));
            }
        };
        let desc = ffi::Tensor {
            kind: role.kind as u32,
            layer: role.layer.unwrap_or(ffi::NO_LAYER),
            encoding,
            rows: t.rows,
            cols: t.cols,
            reserved: 0,
            bytes: t.blob.len,
        };
        let mut dst: *mut c_void = std::ptr::null_mut();
        // SAFETY: 引数はすべて有効。成功すれば dst は bytes バイト以上の書き込める領域を指す。
        self.ok(unsafe { (self.api.tensor_begin)(self.e, &desc, &mut dst) })?;
        // SAFETY: 領域は commit まで、このスレッドだけが使う。
        fill(unsafe { std::slice::from_raw_parts_mut(dst.cast(), t.blob.len as usize) })?;
        // SAFETY: e は有効。
        self.ok(unsafe { (self.api.tensor_commit)(self.e) })
    }

    pub fn info(&self) -> Result<Info> {
        let mut i = std::mem::MaybeUninit::<ffi::Info>::zeroed();
        // SAFETY: Info は 0 で埋めた状態が有効な値。
        let i = unsafe {
            self.ok((self.api.info)(self.e, i.as_mut_ptr()))?;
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
        self.ok(unsafe { (self.api.set_igpu_share)(self.e, a, b) })
    }

    /// 直近のステップでの、RAM 側の層ごとの時刻。
    pub fn timeline(&self) -> Result<Vec<LayerTime>> {
        let mut v = vec![LayerTime::default(); 1024];
        let mut n = 0;
        // SAFETY: v は 1024 個分ある。
        self.ok(unsafe { (self.api.timeline)(self.e, v.as_mut_ptr(), 1024, &mut n) })?;
        v.truncate(n as usize);
        Ok(v)
    }
}

impl Backend for Native {
    fn limits(&self) -> Limits {
        self.limits
    }

    fn submit(&mut self, step: &Step) -> Result<Ticket> {
        if self.pending.is_some() {
            return Err(Error::invalid("前のステップが終わっていません"));
        }
        check(step, self.limits, self.length)?;
        let s = step.sampling;
        let c = ffi::Step {
            tokens: step.tokens.as_ptr(),
            outputs: step.outputs.as_ptr(),
            n_tokens: step.tokens.len() as u32,
            n_outputs: step.outputs.len() as u32,
            position: step.position,
            flags: if step.masked { ffi::STEP_MASK } else { 0 }
                | if step.logits { ffi::STEP_LOGITS } else { 0 },
            sampling: ffi::Sampling {
                seed: s.seed,
                temperature: s.temperature,
                top_p: s.top_p,
                min_p: s.min_p,
                top_k: s.top_k,
            },
        };
        let mut t = 0;
        // SAFETY: エンジンは戻る前にトークン列と位置を写し取る。
        self.ok(unsafe { (self.api.submit)(self.e, &c, &mut t) })?;
        self.length = step.position + c.n_tokens;
        self.pending = Some(Pending {
            ticket: Ticket(t),
            outputs: step.outputs.len(),
            logits: step.logits,
            needs_mask: step.masked,
        });
        Ok(Ticket(t))
    }

    fn set_mask(&mut self, ticket: Ticket, bits: &[u32]) -> Result<()> {
        // SAFETY: 長さはエンジンが確かめる。
        self.ok(unsafe { (self.api.mask)(self.e, ticket.0, bits.as_ptr(), bits.len() as u32) })?;
        if let Some(p) = &mut self.pending {
            p.needs_mask = false;
        }
        Ok(())
    }

    fn wait(&mut self, ticket: Ticket) -> Result<StepResult> {
        let Some(p) = self.pending.filter(|p| p.ticket == ticket) else {
            return Err(Error::invalid("投入していないステップの番号"));
        };
        if p.needs_mask {
            return Err(Error::invalid("マスクを渡す前に完了を待っています"));
        }
        let (n, logits) = (p.outputs, p.logits);
        let mut r = StepResult {
            outputs: vec![Output::default(); n],
            logits: if logits {
                vec![0.0; n * self.limits.vocab as usize]
            } else {
                Vec::new()
            },
        };
        let to = if logits {
            r.logits.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        // SAFETY: outputs と logits は、投入時に指定した個数分ある。
        let s = unsafe { (self.api.wait)(self.e, ticket.0, r.outputs.as_mut_ptr(), to) };
        self.pending = None;
        self.ok(s)?;
        Ok(r)
    }

    fn stats(&self) -> Result<Stats> {
        let mut s = Stats::default();
        // SAFETY: e は有効。
        self.ok(unsafe { (self.api.stats)(self.e, &mut s) })?;
        Ok(s)
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        if !self.e.is_null() {
            // SAFETY: create が返したポインタを 1 度だけ渡す。
            unsafe { (self.api.destroy)(self.e) }
        }
    }
}

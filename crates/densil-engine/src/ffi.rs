//! `engine/include/densil_abi.h` と同じ型。大きさはヘッダーの `static_assert` と一致させる。

use std::ffi::{c_char, c_void};

pub const ABI_VERSION: u32 = 9;
pub const NONE: u32 = u32::MAX;
pub const NO_LAYER: u32 = u32::MAX;

pub const MODEL_EMBED_NORM: u32 = 1;
pub const MODEL_ATTN_GATE: u32 = 2;
pub const MODEL_QK_NORM: u32 = 4;
pub const MODEL_POST_NORM: u32 = 8;
pub const MODEL_HALF_ROPE: u32 = 16;
pub const MODEL_NO_PRE_NORM: u32 = 32;
pub const MODEL_WIDE_QK_NORM: u32 = 64;
pub const MODEL_GLOBAL_SCALING: u32 = 128;
pub const MODEL_V_NORM: u32 = 256;
pub const MODEL_GELU: u32 = 512;

pub const STEP_LOGITS: u32 = 1;

pub const NO_MEMORY: i32 = 2;
pub const UNSUPPORTED: i32 = 3;
pub const CANCELLED: i32 = 5;

#[repr(C)]
pub struct Engine {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Layer {
    pub ffn_place: u32,
    pub ffn_copies: u32,
    pub attn_place: u32,
    pub window: u32,
    pub rope_theta: f32,
    /// 1 なら線形 Attention。
    pub linear: u32,
    /// 層の最後に掛ける値。
    pub out_scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DraftConfig {
    pub n_layer: u32,
    pub d_ff: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub block: u32,
    pub top_k: u32,
    pub rank: u32,
    pub conv_kernel: u32,
    pub conv_group: u32,
    pub window: u32,
    pub mask_token: u32,
    pub n_targets: u32,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub targets: *const u32,
    /// `Drafter` と同じ。
    pub kind: u32,
    /// ここから先は、本体の KV を読むドラフターだけが使う。
    pub d_model: u32,
    pub layers: *const Layer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub struct_size: u32,
    pub n_layer: u32,
    pub d_model: u32,
    pub d_ff: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub context: u32,
    pub max_batch: u32,
    pub max_picks: u32,
    pub max_seqs: u32,
    pub global_blocks: u32,
    pub local_blocks: u32,
    pub threads: u32,
    pub use_igpu: u32,
    pub norm_eps: f32,
    pub post_norm_eps: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
    /// `MODEL_*` の組み合わせ。
    pub features: u32,
    pub n_tensors: u32,
    pub vram_budget: u64,
    pub pinned_budget: u64,
    pub layers: *const Layer,
    pub draft: *const DraftConfig,
    /// これから渡すすべてのテンソル。
    pub tensors: *const Tensor,
    /// RoPE の周波数を割る値。NULL ならそのまま。
    pub rope_factors: *const f32,
    /// ヘッドの先頭から、RoPE で回す要素の数。0 は全部。
    pub rope_dims: u32,
    pub linear_heads: u32,
    pub linear_key_heads: u32,
    pub linear_kernel: u32,
    /// 線形 Attention の状態を、VRAM と RAM に置く数。
    pub states: u32,
    pub saved_states: u32,
    /// 入力埋め込みと、残差に足す値に掛ける値。
    pub embed_scale: f32,
    pub residual_scale: f32,
    /// Q と K の内積に掛ける値。0 なら 1 / √head_dim。
    pub attn_scale: f32,
    pub rope_scale: f32,
    pub temp_beta: f32,
    pub temp_origin: f32,
    /// グローバル層だけの寸法。0 なら `n_kv_head` と `head_dim` と同じ。
    pub global_kv_heads: u32,
    pub global_head_dim: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Tensor {
    pub kind: u32,
    pub layer: u32,
    pub encoding: u32,
    /// 行列のうち、この行から `rows` 行。
    pub first_row: u32,
    pub rows: u32,
    pub cols: u32,
    pub draft: u32,
    /// 行列積の結果に掛ける数。0 は 1 と同じ。
    pub factor: f32,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Seq {
    pub global_blocks: *const u32,
    pub local_blocks: *const u32,
    pub n_blocks: u32,
    pub length: u32,
    /// 線形 Attention の状態の番号。
    pub state: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub id: u32,
    /// 系列の添字。
    pub seq: u32,
    /// 直前のトークンの添字。[`NONE`] なら、確定した列の続き。
    pub parent: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub seed: u64,
    /// 0 なら最も確率の高いトークンを選ぶ。
    pub temperature: f32,
    /// 1 なら無効。
    pub top_p: f32,
    /// 0 なら無効。
    pub min_p: f32,
    /// 0 なら無効。
    pub top_k: u32,
}

impl Sampling {
    pub const GREEDY: Self = Self {
        seed: 0,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
    };
}

/// 次のトークンを選ぶ位置。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pick {
    /// トークンの添字(昇順)。
    pub token: u32,
    /// 使うマスクの番号。[`NONE`] ならなし。
    pub mask: u32,
    pub sampling: Sampling,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Step {
    pub seqs: *const Seq,
    pub tokens: *const Token,
    pub picks: *const Pick,
    pub n_seqs: u32,
    pub n_tokens: u32,
    pub n_picks: u32,
    pub n_masks: u32,
    pub flags: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Commit {
    pub seq: Seq,
    pub tokens: *const u32,
    pub n_tokens: u32,
    /// 先頭から `save_at` 個まで進めた状態を、`save_to` に写す。[`NONE`] なら写さない。
    pub save_at: u32,
    pub save_to: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Draft {
    pub seq: Seq,
    pub token: u32,
    pub least: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Output {
    pub token: u32,
    pub logprob: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Info {
    pub gpu: [c_char; 64],
    pub igpu: [c_char; 64],
    pub note: [c_char; 192],
    pub vram_used: u64,
    pub vram_budget: u64,
    pub pinned_used: u64,
    pub shared_used: u64,
    pub pcie_peak: f64,
    pub threads: u32,
    pub avx_vnni: u32,
}

/// 累積の計測値。時間はナノ秒。
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Stats {
    pub steps: u64,
    pub tokens: u64,
    pub step_ns: u64,
    pub gpu_busy_ns: u64,
    pub gpu_wait_ns: u64,
    pub ram_ns: u64,
    pub ram_bytes: u64,
    pub cpu_bytes: u64,
    pub igpu_bytes: u64,
    pub copy_ns: u64,
    pub copy_bytes: u64,
    pub resident_bytes: u64,
    pub streamed_bytes: u64,
    pub drafts: u64,
    pub draft_ns: u64,
    pub igpu_share: [f32; 2],
}

impl Stats {
    /// `before` からの増分。割合は現在の値。
    pub fn since(&self, b: &Self) -> Self {
        Self {
            steps: self.steps - b.steps,
            tokens: self.tokens - b.tokens,
            step_ns: self.step_ns - b.step_ns,
            gpu_busy_ns: self.gpu_busy_ns - b.gpu_busy_ns,
            gpu_wait_ns: self.gpu_wait_ns - b.gpu_wait_ns,
            ram_ns: self.ram_ns - b.ram_ns,
            ram_bytes: self.ram_bytes - b.ram_bytes,
            cpu_bytes: self.cpu_bytes - b.cpu_bytes,
            igpu_bytes: self.igpu_bytes - b.igpu_bytes,
            copy_ns: self.copy_ns - b.copy_ns,
            copy_bytes: self.copy_bytes - b.copy_bytes,
            resident_bytes: self.resident_bytes - b.resident_bytes,
            streamed_bytes: self.streamed_bytes - b.streamed_bytes,
            drafts: self.drafts - b.drafts,
            draft_ns: self.draft_ns - b.draft_ns,
            igpu_share: self.igpu_share,
        }
    }

    /// PCIe の実効利用率。転送量 ÷(実測上限帯域 × 経過時間)。経過時間はドラフトを含む。
    pub fn pcie_utilization(&self, peak: f64) -> f64 {
        let ns = self.step_ns + self.draft_ns;
        ratio(self.copy_bytes as f64, peak * ns as f64 / 1e9)
    }

    /// GPU が計算していた時間の割合。
    pub fn gpu_utilization(&self) -> f64 {
        ratio(
            self.gpu_busy_ns as f64,
            (self.step_ns + self.draft_ns) as f64,
        )
    }

    /// FFN の重みのうち、VRAM に常駐する層で済んだ割合。
    pub fn tier3_hit_rate(&self) -> f64 {
        let all = self.resident_bytes + self.streamed_bytes + self.ram_bytes;
        ratio(self.resident_bytes as f64, all as f64)
    }
}

fn ratio(a: f64, b: f64) -> f64 {
    if b > 0.0 { a / b } else { 0.0 }
}

/// RAM 側の 1 層の時刻。ステップの開始からのナノ秒。
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerTime {
    pub layer: u32,
    pub reserved: u32,
    pub begin: u64,
    pub cpu_done: u64,
    pub igpu_done: u64,
    pub end: u64,
}

pub type Status = i32;
type E = *mut Engine;

/// 共有ライブラリの関数の一覧から、読み込む処理もまとめて作る。
macro_rules! api {
    ($($name:ident = $symbol:literal: fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        #[derive(Clone, Copy)]
        pub struct Api { $(pub $name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)* }

        impl Api {
            /// # Safety
            /// `lib` は densil_abi.h と同じ版の共有ライブラリで、戻り値より長く読み込まれていること。
            pub unsafe fn load(lib: &libloading::Library) -> Result<Self, libloading::Error> {
                // SAFETY: 型はヘッダーと一致している。
                unsafe { Ok(Self { $($name: *lib.get($symbol)?,)* }) }
            }
        }
    };
}

api! {
    set_language = b"densil_set_language\0": fn(u32);
    last_error = b"densil_last_error\0": fn() -> *const c_char;
    create = b"densil_engine_create\0": fn(*const Config, *mut E) -> Status;
    destroy = b"densil_engine_destroy\0": fn(E);
    tensor_begin = b"densil_tensor_begin\0": fn(E, *const Tensor, *mut *mut c_void) -> Status;
    tensor_commit = b"densil_tensor_commit\0": fn(E) -> Status;
    ready = b"densil_engine_ready\0": fn(E) -> Status;
    submit = b"densil_step_submit\0": fn(E, *const Step, *mut u64) -> Status;
    mask = b"densil_step_mask\0": fn(E, u64, *const u32, u32) -> Status;
    wait = b"densil_step_wait\0": fn(E, u64, *mut Output, *mut f32) -> Status;
    cancel = b"densil_step_cancel\0": fn(E, u64) -> Status;
    commit = b"densil_step_commit\0": fn(E, u64, *const Commit, u32) -> Status;
    draft = b"densil_draft_run\0": fn(E, *const Draft, u32, *mut u32, *mut f32, *mut u32) -> Status;
    kv_copy = b"densil_kv_copy\0": fn(E, *const u32, u32, *const u32, u32) -> Status;
    state_copy = b"densil_state_copy\0": fn(E, *const u32, u32) -> Status;
    set_places = b"densil_engine_set_places\0": fn(E, *const u32, u32) -> Status;
    set_igpu_share = b"densil_engine_set_igpu_share\0": fn(E, f32, f32) -> Status;
    info = b"densil_engine_info\0": fn(E, *mut Info) -> Status;
    stats = b"densil_engine_stats\0": fn(E, *mut Stats) -> Status;
    timeline = b"densil_engine_timeline\0": fn(E, *mut LayerTime, u32, *mut u32) -> Status;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// C++ 側のコンパイラが確かめている大きさと、Rust 側の大きさを比べる。CUDA がなくても動く。
    #[test]
    fn sizes_match_the_header() {
        let header = include_str!("../../../engine/include/densil_abi.h");
        let size = |name: &str| -> usize {
            let key = format!("static_assert(sizeof({name}) == ");
            let at = header.find(&key).unwrap_or_else(|| panic!("{name}")) + key.len();
            let digits = header[at..].split(',').next().unwrap();
            digits.parse().unwrap()
        };
        assert_eq!(size("densil_layer"), size_of::<Layer>());
        assert_eq!(size("densil_config"), size_of::<Config>());
        assert_eq!(size("densil_tensor"), size_of::<Tensor>());
        assert_eq!(size("densil_sampling"), size_of::<Sampling>());
        assert_eq!(size("densil_draft_config"), size_of::<DraftConfig>());
        assert_eq!(size("densil_seq"), size_of::<Seq>());
        assert_eq!(size("densil_token"), size_of::<Token>());
        assert_eq!(size("densil_pick"), size_of::<Pick>());
        assert_eq!(size("densil_step"), size_of::<Step>());
        assert_eq!(size("densil_commit"), size_of::<Commit>());
        assert_eq!(size("densil_draft"), size_of::<Draft>());
        assert_eq!(size("densil_output"), size_of::<Output>());
        assert_eq!(size("densil_info"), size_of::<Info>());
        assert_eq!(size("densil_stats"), size_of::<Stats>());
        assert_eq!(size("densil_layer_time"), size_of::<LayerTime>());
        assert_eq!(header.matches("static_assert(sizeof(").count(), 15);
        assert!(header.contains(&format!("DENSIL_ABI_VERSION {ABI_VERSION}u")));
    }

    #[test]
    fn encodings_match_the_header() {
        use densil_core::Encoding;
        let header = include_str!("../../../engine/include/densil_abi.h");
        for e in Encoding::ALL {
            let name = match e {
                Encoding::Int4Group => "INT4_GROUP",
                e => e.name(),
            };
            let line = format!("#define DENSIL_ENC_{name} {}u\n", e as u32);
            assert!(header.contains(&line), "{line}");
        }
        let all = header.matches("#define DENSIL_ENC_").count();
        assert_eq!(all, Encoding::ALL.len());
    }

    #[test]
    fn padding_is_where_we_expect() {
        assert_eq!(offset_of!(Config, vram_budget), 88);
        assert_eq!(offset_of!(DraftConfig, targets), 56);
        assert_eq!(offset_of!(Pick, sampling), 8);
        assert_eq!(offset_of!(Info, vram_used), 320);
    }
}

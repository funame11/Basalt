//! `engine/include/basalt_abi.h` と同じ型。大きさはヘッダーの `static_assert` と一致させる。

use std::ffi::{c_char, c_void};

pub const ABI_VERSION: u32 = 1;
pub const NO_LAYER: u32 = u32::MAX;
pub const ENC_F32: u32 = 0;
pub const ENC_INT4_GROUP: u32 = 1;
pub const STEP_MASK: u32 = 1;
pub const STEP_LOGITS: u32 = 2;

pub const NO_MEMORY: i32 = 2;
pub const UNSUPPORTED: i32 = 3;

#[repr(C)]
pub struct Engine {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Layer {
    pub place: u32,
    pub window: u32,
    pub rope_theta: f32,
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
    pub max_outputs: u32,
    pub threads: u32,
    pub use_igpu: u32,
    pub norm_eps: f32,
    pub post_norm_eps: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
    pub reserved: u32,
    pub vram_budget: u64,
    pub pinned_budget: u64,
    pub layers: *const Layer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Tensor {
    pub kind: u32,
    pub layer: u32,
    pub encoding: u32,
    pub rows: u32,
    pub cols: u32,
    pub reserved: u32,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Sampling {
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Step {
    pub tokens: *const u32,
    pub outputs: *const u32,
    pub n_tokens: u32,
    pub n_outputs: u32,
    pub position: u32,
    pub flags: u32,
    pub sampling: Sampling,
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
            igpu_share: self.igpu_share,
        }
    }

    /// PCIe の実効利用率。転送量 ÷(実測上限帯域 × 経過時間)。
    pub fn pcie_utilization(&self, peak: f64) -> f64 {
        ratio(self.copy_bytes as f64, peak * self.step_ns as f64 / 1e9)
    }

    /// GPU が計算していた時間の割合。
    pub fn gpu_utilization(&self) -> f64 {
        ratio(self.gpu_busy_ns as f64, self.step_ns as f64)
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
            /// `lib` は basalt_abi.h と同じ版の共有ライブラリで、戻り値より長く読み込まれていること。
            pub unsafe fn load(lib: &libloading::Library) -> Result<Self, libloading::Error> {
                // SAFETY: 型はヘッダーと一致している。
                unsafe { Ok(Self { $($name: *lib.get($symbol)?,)* }) }
            }
        }
    };
}

api! {
    last_error = b"basalt_last_error\0": fn() -> *const c_char;
    create = b"basalt_engine_create\0": fn(*const Config, *mut E) -> Status;
    destroy = b"basalt_engine_destroy\0": fn(E);
    tensor_begin = b"basalt_tensor_begin\0": fn(E, *const Tensor, *mut *mut c_void) -> Status;
    tensor_commit = b"basalt_tensor_commit\0": fn(E) -> Status;
    ready = b"basalt_engine_ready\0": fn(E) -> Status;
    submit = b"basalt_step_submit\0": fn(E, *const Step, *mut u64) -> Status;
    mask = b"basalt_step_mask\0": fn(E, u64, *const u32, u32) -> Status;
    wait = b"basalt_step_wait\0": fn(E, u64, *mut Output, *mut f32) -> Status;
    set_igpu_share = b"basalt_engine_set_igpu_share\0": fn(E, f32, f32) -> Status;
    info = b"basalt_engine_info\0": fn(E, *mut Info) -> Status;
    stats = b"basalt_engine_stats\0": fn(E, *mut Stats) -> Status;
    timeline = b"basalt_engine_timeline\0": fn(E, *mut LayerTime, u32, *mut u32) -> Status;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// C++ 側のコンパイラが確かめている大きさと、Rust 側の大きさを比べる。CUDA がなくても動く。
    #[test]
    fn sizes_match_the_header() {
        let header = include_str!("../../../engine/include/basalt_abi.h");
        let size = |name: &str| -> usize {
            let key = format!("static_assert(sizeof({name}) == ");
            let at = header.find(&key).unwrap_or_else(|| panic!("{name}")) + key.len();
            let digits = header[at..].split(',').next().unwrap();
            digits.parse().unwrap()
        };
        assert_eq!(size("basalt_layer"), size_of::<Layer>());
        assert_eq!(size("basalt_config"), size_of::<Config>());
        assert_eq!(size("basalt_tensor"), size_of::<Tensor>());
        assert_eq!(size("basalt_sampling"), size_of::<Sampling>());
        assert_eq!(size("basalt_step"), size_of::<Step>());
        assert_eq!(size("basalt_output"), size_of::<Output>());
        assert_eq!(size("basalt_info"), size_of::<Info>());
        assert_eq!(size("basalt_stats"), size_of::<Stats>());
        assert_eq!(size("basalt_layer_time"), size_of::<LayerTime>());
        assert_eq!(header.matches("static_assert(sizeof(").count(), 9);
        assert!(header.contains(&format!("BASALT_ABI_VERSION {ABI_VERSION}u")));
    }

    #[test]
    fn padding_is_where_we_expect() {
        assert_eq!(offset_of!(Config, vram_budget), 72);
        assert_eq!(offset_of!(Step, sampling), 32);
        assert_eq!(offset_of!(Info, vram_used), 320);
    }
}

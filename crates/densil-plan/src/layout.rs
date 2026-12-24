//! モデルが必要とする容量。作業領域の式は engine/src の確保量と対応させる。

use crate::plan::Place;
use densil_core::{
    DraftConfig, DraftKind, Drafter, Error, LinearConfig, ModelConfig, Result, TensorKind,
    tensor::GROUP, tr,
};
use densil_format::dnst::{Draft, Entry, Index};

/// 1 回にまとめて計算するトークン数の上限。
pub const MAX_BATCH: u32 = 64;
/// KV を管理する単位(トークン数)。
pub const KV_BLOCK: u32 = 256;
/// 送り先を交互に使うための段数。
pub const RING_SLOTS: u64 = 2;
/// 計算エンジンが確保の単位として使う大きさ。端数はこれに切り上げられる。
const PAGE: u64 = 4096;

/// 同時に扱う量。KV と作業領域の大きさはこれで決まる。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// 1 つの系列の長さの上限。
    pub context: u32,
    /// 同時に進める系列の数。
    pub sequences: u32,
    /// 1 ステップで次のトークンを選ぶ位置の上限。
    pub picks: u32,
    pub global_blocks: u32,
    pub local_blocks: u32,
}

impl Shape {
    /// `kv_tokens` は、すべての系列を合わせて KV に置けるトークン数。0 なら、系列の数から決める。
    pub fn new(
        c: &ModelConfig,
        draft: Option<&DraftConfig>,
        context: u32,
        sequences: u32,
        kv_tokens: u32,
    ) -> Result<Self> {
        if context == 0 || context > c.context {
            return Err(Error::invalid(tr!(
                "context of {context} tokens (must be 1 to {})",
                "コンテキスト長 {context}(1〜{} で指定してください)",
                c.context
            )));
        }
        if !(1..=MAX_BATCH).contains(&sequences) {
            return Err(Error::invalid(tr!(
                "{sequences} requests at once (must be 1 to {MAX_BATCH})",
                "同時に進める数 {sequences}(1〜{MAX_BATCH} で指定してください)"
            )));
        }
        let tokens = match kv_tokens {
            0 => context.max(sequences.saturating_mul(1024)),
            n => n.max(context),
        };
        let global_blocks = tokens.div_ceil(KV_BLOCK).max(sequences);
        let window = c.layers.iter().filter_map(|l| l.window);
        let window = window.chain(draft.map(|d| d.window)).max().unwrap_or(0);
        // 1 つの系列が範囲内に持つブロックは、端の 2 つを含めてこの数まで
        let each = (window / KV_BLOCK + 2).min(context.div_ceil(KV_BLOCK));
        Ok(Self {
            context,
            sequences,
            picks: if sequences == 1 { 16 } else { 32 }.min(context),
            global_blocks,
            local_blocks: (each * sequences).min(global_blocks),
        })
    }
}

/// FFN 1 層分の重みの大きさ。形式は行列ごとに違ってよい。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ffn {
    /// VRAM と固定メモリに置くとき。
    pub native: u64,
    /// CPU と内蔵 GPU が計算するときの並び。
    pub ram: u64,
    /// RAM 用の並びから、元の重みを作れるか。
    pub same: bool,
}

impl Ffn {
    /// 常駐する層を、実行中に RAM へ移して戻すために、RAM に要る大きさ。
    pub fn backed(&self) -> u64 {
        // RAM の並びからは戻せないなら、外している間は元の重みも置く
        self.ram + if self.same { 0 } else { self.native }
    }
}

/// ある分担で、1 ステップに読む FFN の重み。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Load {
    /// RAM 側が計算する量。
    pub ram: u64,
    /// PCIe で送る量。
    pub sent: u64,
    /// GPU が計算する層の数。
    pub gpu: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sizes {
    pub ffn: Vec<Ffn>,
    /// Attention と正規化の重み 1 層分。種類の違う層があれば、最大のもの。
    pub attn_layer: u64,
    /// 全層の Attention と正規化。
    pub attn_total: u64,
    /// 出力ヘッドと最後の正規化。
    pub head: u64,
    /// 入力埋め込みと、ドラフターの候補選択表。
    pub embedding: u64,
    /// ドラフターの重み、KV、作業領域。
    pub draft: u64,
    pub kv: u64,
    pub work: u64,
    /// 線形 Attention の、系列 1 つの全層の状態。
    pub state: u64,
}

impl Sizes {
    /// `draft` には、使えることを確かめたドラフターだけを渡す。
    pub fn new(i: &Index, draft: Option<&Draft>, shape: Shape) -> Self {
        let c = &i.model;
        // GPU の行列は、32 行の倍数に切り上げて置く
        let native = |t: &Entry| -> u64 {
            let rows = match t.rows {
                1 => 1,
                n => (n as usize).next_multiple_of(32),
            };
            let n = t.encoding.bytes(rows, t.cols as usize);
            n.map_or(t.blob.len, |n| n as u64).next_multiple_of(PAGE)
        };
        let get = |k, l| -> u64 { i.pieces(k, l).map(native).sum() };
        let ffn = |l| {
            let kinds = TensorKind::ALL.into_iter().filter(|k| k.is_ffn_weight());
            let all = kinds.flat_map(move |k| i.pieces(k, Some(l)));
            let zero = Ffn {
                native: 0,
                ram: 0,
                same: true,
            };
            all.fold(zero, |f, t| {
                let n = t.encoding.ram_bytes(t.rows as usize, t.cols as usize);
                let n = n.map_or(t.blob.len, |n| n as u64);
                Ffn {
                    native: f.native + native(t),
                    ram: f.ram + n.next_multiple_of(PAGE),
                    same: f.same && n == t.blob.len,
                }
            })
        };
        // どの層を外しても足りるよう、Attention は最大の層に合わせる
        let attn = |l| -> u64 {
            let kinds = TensorKind::ALL.into_iter();
            let own = kinds.filter(|k| k.per_layer() && !k.is_ffn_weight());
            own.map(|k| get(k, Some(l))).sum()
        };
        // 一部の形式の計算に使う、32 要素ごとの和
        let mut all = i
            .tensors
            .iter()
            .chain(draft.iter().flat_map(|d| &d.tensors));
        let uses_sums = all.any(|t| t.encoding.uses_sums());
        let sums = u64::from(widest(c)) / 32 * u64::from(MAX_BATCH) * 4;
        let table = |t: &&Entry| DraftKind::parse(&t.name).is_some_and(|k| k.0.in_ram());
        let bytes = |ram: bool| -> u64 {
            let all = draft.iter().flat_map(|d| &d.tensors);
            all.filter(|t| table(t) == ram)
                .map(|t| t.blob.len.next_multiple_of(PAGE))
                .sum()
        };
        Self {
            ffn: (0..c.n_layer()).map(ffn).collect(),
            attn_layer: (0..c.n_layer()).map(attn).max().unwrap_or(0),
            attn_total: (0..c.n_layer()).map(attn).sum(),
            head: get(TensorKind::Output, None) + get(TensorKind::OutputNorm, None),
            embedding: get(TensorKind::TokenEmbd, None) + bytes(true),
            draft: draft.map_or(0, |d| bytes(false) + draft_bytes(&d.config, shape, c)),
            kv: kv_bytes(c, shape),
            work: work_bytes(c, shape) + if uses_sums { sums } else { 0 },
            state: state_bytes(c),
        }
    }

    pub fn n_layer(&self) -> u32 {
        self.ffn.len() as u32
    }

    /// VRAM に置く FFN の、全層の合計。
    pub fn ffn_total(&self) -> u64 {
        self.ffn.iter().map(|f| f.native).sum()
    }

    /// 担当が `places` のときに読む量。
    pub fn load(&self, places: &[Place]) -> Load {
        let mut v = Load::default();
        for (f, p) in self.ffn.iter().zip(places) {
            match p {
                Place::Ram => v.ram += f.ram,
                Place::Streamed => v.sent += f.native,
                Place::Resident => {}
            }
            v.gpu += u32::from(*p != Place::Ram);
        }
        v
    }

    /// 行参照する入力埋め込みを除いた、毎ステップ読む重みの合計。
    pub fn weights(&self) -> u64 {
        self.tier2() + self.ffn_total()
    }

    /// すべてを VRAM に置いて動かすときに使う量。
    pub fn all_in_vram(&self) -> u64 {
        self.kv + self.work + self.weights()
    }

    /// Attention と出力ヘッド。
    pub fn tier2(&self) -> u64 {
        self.attn_total + self.head
    }
}

/// 1 ステップの間の値を置く領域を含む、KV の大きさ。`each` は 1 ヘッド 1 位置の K か V のバイト数。
fn pool(layers: u64, heads: u32, blocks: u32, each: u64) -> u64 {
    let rows = u64::from(blocks) * u64::from(KV_BLOCK) + u64::from(MAX_BATCH);
    2 * layers * u64::from(heads) * rows * each + 8 * PAGE
}

/// ローカル層は f16、グローバル層は 1 ベクトルごとに係数を持つ INT8。
pub fn kv_bytes(c: &ModelConfig, s: Shape) -> u64 {
    let local = c.layers.iter().filter(|l| l.window.is_some()).count() as u64;
    let linear = c.layers.iter().filter(|l| l.linear).count() as u64;
    let global = c.layers.len() as u64 - local - linear;
    let (l, g) = (c.heads(true), c.heads(false));
    pool(local, l.kv, s.local_blocks, u64::from(l.dim) * 2)
        + pool(global, g.kv, s.global_blocks, u64::from(g.dim) + 4)
}

/// 線形 Attention の、系列 1 つの全層の状態。行列と、畳み込みがさかのぼる入力(f16)。
fn state_bytes(c: &ModelConfig) -> u64 {
    let Some(l) = &c.linear else { return 0 };
    let layers = c.layers.iter().filter(|l| l.linear).count() as u64;
    let dim = u64::from(LinearConfig::HEAD_DIM);
    let past = u64::from(l.channels()) * u64::from(l.kernel - 1) * 2;
    let layer = u64::from(l.heads) * dim * dim * 4 + past.next_multiple_of(256);
    (layer * layers).next_multiple_of(PAGE)
}

/// 線形 Attention が、1 ステップの間の更新量を置く領域。
fn linear_work_bytes(c: &ModelConfig) -> u64 {
    let Some(l) = &c.linear else { return 0 };
    let layers = c.layers.iter().filter(|l| l.linear).count() as u64;
    let (heads, keys) = (u64::from(l.heads), u64::from(l.key_heads));
    let dim = u64::from(LinearConfig::HEAD_DIM);
    // 畳み込みの入力、K、更新量は f16。減衰は f32
    let each = (u64::from(l.channels()) + (keys + heads) * dim) * 2 + heads * 4;
    let once = ((keys + heads) * dim + 2 * heads) * 4;
    (layers * each + once) * u64::from(MAX_BATCH) + 6 * PAGE
}

/// 行列の入力の、最大の幅。
fn widest(c: &ModelConfig) -> u32 {
    let linear = c.linear.map_or(0, |l| l.width());
    c.d_model.max(c.d_ff).max(c.widest().0).max(linear)
}

/// ドラフターの KV と、ドラフターがあるときだけ増える作業領域。
fn draft_bytes(d: &DraftConfig, s: Shape, c: &ModelConfig) -> u64 {
    let t = u64::from(MAX_BATCH);
    if d.kind == Drafter::Mtp {
        let (dim, width) = (u64::from(d.head_dim), u64::from(d.d_model));
        let kv = pool(1, d.n_kv_head, s.global_blocks, dim + 4);
        // 本体の最後の特徴と、まとめる前の入力。系列ごとの、最後のトークンの特徴
        let floats = 4 * width * t + width * u64::from(s.sequences);
        let wider = (2 * width).saturating_sub(widest(c).into());
        return kv + floats * 4 + wider * t * 3 + 8 * PAGE;
    }
    if d.kind == Drafter::Assistant {
        let width = u64::from(c.d_model);
        // 本体の最後の特徴と、まとめる前の入力。KV のブロックごとの、最後のトークンの特徴
        let q = d.n_head * d.head_dim.max(d.global_head_dim);
        let more = |own: u32, main: u32| u64::from(own.saturating_sub(main));
        let floats = 3 * width + more(q, c.widest().0) + 3 * more(d.d_ff, c.d_ff);
        let kept = (width * 4).next_multiple_of(PAGE) * u64::from(s.global_blocks);
        let wider = more((2 * c.d_model).max(d.d_ff).max(q), widest(c));
        return kept + floats * t * 4 + wider * t * 3 + 8 * PAGE;
    }
    let features = u64::from(d.d_model) * d.target_layers.len() as u64;
    let taps = u64::from(2 * d.conv_kernel * (d.d_model / d.conv_group));
    let kv = pool(
        d.n_layer.into(),
        d.n_kv_head,
        s.local_blocks,
        u64::from(d.head_dim) * 2,
    );
    // Q、K、V の幅は本体より大きいことがある
    let qkv = u64::from((d.n_head + 2 * d.n_kv_head) * d.head_dim);
    let floats = features + taps + qkv + u64::from(3 * d.d_ff);
    kv + floats * t * 4 + features * t * 2
}

pub fn work_bytes(c: &ModelConfig, s: Shape) -> u64 {
    let t = u64::from(MAX_BATCH);
    let (d, ff, q, kv) = (
        u64::from(c.d_model),
        u64::from(c.d_ff),
        u64::from(c.widest().0),
        u64::from(c.widest().1),
    );
    let widest = u64::from(widest(c));
    let (into, out) = c
        .linear
        .map_or((0, 0), |l| (l.channels() + l.width(), l.width()));
    let quantized = widest * t + widest / GROUP as u64 * t * 8;
    // 隠れ状態、正規化の途中、FFN の出力 / QKV とゲート、Q、Attention の出力 / gate と up、その積
    let floats = 3 * d + (2 * q + 2 * kv).max(into.into()) + 2 * q.max(out.into()) + 3 * ff;
    let vocab = u64::from(c.vocab);
    // 補正前後のロジットと、サンプリングのための整列と累積和
    let logits = (vocab * 8 + 40_000) * u64::from(s.picks) + vocab * 40;
    let states = state_bytes(c) * u64::from(s.sequences) + linear_work_bytes(c);
    quantized + floats * t * 4 + logits + states + (16 << 20)
}

//! モデルが必要とする容量。作業領域の式は engine/src の確保量と対応させる。

use basalt_core::{DraftConfig, DraftKind, Error, ModelConfig, Result, TensorKind, tensor::GROUP};
use basalt_format::dnst::{Draft, Entry, Index};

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
            return Err(Error::invalid(format!(
                "コンテキスト長 {context}(1〜{} で指定してください)",
                c.context
            )));
        }
        if !(1..=MAX_BATCH).contains(&sequences) {
            return Err(Error::invalid(format!(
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sizes {
    pub n_layer: u32,
    /// FFN 1 層分の重み。
    pub ffn_layer: u64,
    /// Attention と正規化の重み 1 層分。
    pub attn_layer: u64,
    /// 出力ヘッドと最後の正規化。
    pub head: u64,
    /// 入力埋め込みと、ドラフターの候補選択表。
    pub embedding: u64,
    /// ドラフターの重み、KV、作業領域。
    pub draft: u64,
    pub kv: u64,
    pub work: u64,
    /// すべて VRAM に置く必要があるモデルの、(Attention と正規化, FFN) の全層の合計。
    pub fixed: Option<(u64, u64)>,
}

impl Sizes {
    /// `draft` には、使えることを確かめたドラフターだけを渡す。
    pub fn new(i: &Index, draft: Option<&Draft>, shape: Shape) -> Self {
        let c = &i.model;
        let get = |k, l| i.tensor(k, l).map_or(0, |t| t.blob.len);
        // 層によって大きさが違うモデルでも足りるよう、最大の層に合わせる
        let each = |ffn: bool| {
            (0..c.n_layer()).map(move |l| -> u64 {
                TensorKind::ALL
                    .into_iter()
                    .filter(|k| k.per_layer() && k.is_ffn_weight() == ffn)
                    .map(|k| get(k, Some(l)).next_multiple_of(PAGE))
                    .sum()
            })
        };
        let layer = |ffn| each(ffn).max().unwrap_or(0);
        let fixed = i.block_weights();
        // Q4_K の計算に使う、32 要素ごとの和
        let sums = u64::from(c.d_model.max(c.d_ff).max(c.q_dim())) / 32 * u64::from(MAX_BATCH) * 4;
        let table = |t: &&Entry| DraftKind::parse(&t.name).is_some_and(|k| k.0.in_ram());
        let bytes = |ram: bool| -> u64 {
            let all = draft.iter().flat_map(|d| &d.tensors);
            all.filter(|t| table(t) == ram)
                .map(|t| t.blob.len.next_multiple_of(PAGE))
                .sum()
        };
        Self {
            n_layer: c.n_layer(),
            ffn_layer: layer(true),
            attn_layer: layer(false),
            head: get(TensorKind::Output, None) + get(TensorKind::OutputNorm, None),
            embedding: get(TensorKind::TokenEmbd, None) + bytes(true),
            draft: draft.map_or(0, |d| bytes(false) + draft_bytes(&d.config, shape)),
            kv: kv_bytes(c, shape),
            work: work_bytes(c, shape) + if fixed { sums } else { 0 },
            fixed: fixed.then(|| (each(false).sum(), each(true).sum())),
        }
    }

    /// 行参照する入力埋め込みを除いた、毎ステップ読む重みの合計。
    pub fn weights(&self) -> u64 {
        let ffn = self
            .fixed
            .map_or(u64::from(self.n_layer) * self.ffn_layer, |f| f.1);
        self.tier2() + ffn
    }

    /// Attention と出力ヘッド。
    pub fn tier2(&self) -> u64 {
        let attn = self
            .fixed
            .map_or(u64::from(self.n_layer) * self.attn_layer, |f| f.0);
        attn + self.head
    }
}

/// 1 ステップの間の値を置く領域を含む、KV の大きさ。`each` は 1 ヘッド 1 位置の K か V のバイト数。
fn pool(layers: u64, heads: u32, blocks: u32, each: u64) -> u64 {
    let rows = u64::from(blocks) * u64::from(KV_BLOCK) + u64::from(MAX_BATCH);
    2 * layers * u64::from(heads) * rows * each + 8 * PAGE
}

/// ローカル層は f16、グローバル層は 1 ベクトルごとに係数を持つ INT8。
pub fn kv_bytes(c: &ModelConfig, s: Shape) -> u64 {
    let (dim, heads) = (u64::from(c.head_dim), c.n_kv_head);
    let local = c.layers.iter().filter(|l| l.window.is_some()).count() as u64;
    let global = c.layers.len() as u64 - local;
    pool(local, heads, s.local_blocks, dim * 2) + pool(global, heads, s.global_blocks, dim + 4)
}

/// ドラフターの KV と、ドラフターがあるときだけ増える作業領域。
fn draft_bytes(d: &DraftConfig, s: Shape) -> u64 {
    let t = u64::from(MAX_BATCH);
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
        u64::from(c.q_dim()),
        u64::from(c.kv_dim()),
    );
    let widest = d.max(ff).max(q);
    let quantized = widest * t + widest / GROUP as u64 * t * 8;
    // 隠れ状態、正規化の途中、FFN の出力 / QKV とゲート、Q、Attention の出力 / gate と up、その積
    let floats = 3 * d + (2 * q + 2 * kv) + 2 * q + 3 * ff;
    let vocab = u64::from(c.vocab);
    // 補正前後のロジットと、サンプリングのための整列と累積和
    let logits = (vocab * 8 + 40_000) * u64::from(s.picks) + vocab * 40;
    quantized + floats * t * 4 + logits + (16 << 20)
}

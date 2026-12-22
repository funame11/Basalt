//! モデルが必要とする容量。作業領域の式は engine/src の確保量と対応させる。

use basalt_core::{Error, ModelConfig, Result, TensorKind, tensor::GROUP};
use basalt_format::dnst::Index;

/// 1 回にまとめて計算するトークン数の上限。ローカル層の循環バッファの余裕もこの数で決まる。
pub const MAX_BATCH: u32 = 64;
/// 1 回にロジットを求める位置の上限。
pub const MAX_OUTPUTS: u32 = 16;
/// グローバル層の KV を管理する単位(トークン数)。
pub const KV_BLOCK: u32 = 256;
/// 送り先を交互に使うための段数。
pub const RING_SLOTS: u64 = 2;
/// 計算エンジンが確保の単位として使う大きさ。端数はこれに切り上げられる。
const PAGE: u64 = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sizes {
    pub n_layer: u32,
    /// FFN 1 層分の重み。
    pub ffn_layer: u64,
    /// Attention と正規化の重み 1 層分。
    pub attn_layer: u64,
    /// 出力ヘッドと最後の正規化。
    pub head: u64,
    pub embedding: u64,
    pub draft: u64,
    pub kv: u64,
    pub work: u64,
}

impl Sizes {
    pub fn new(i: &Index, context: u32) -> Result<Self> {
        let c = &i.model;
        if context == 0 || context > c.context {
            return Err(Error::invalid(format!(
                "コンテキスト長 {context}(1〜{} で指定してください)",
                c.context
            )));
        }
        let get = |k, l| i.tensor(k, l).map_or(0, |t| t.blob.len);
        // 層によって大きさが違うモデルでも足りるよう、最大の層に合わせる
        let layer = |ffn: bool| {
            let sum = |l| -> u64 {
                TensorKind::ALL
                    .into_iter()
                    .filter(|k| k.per_layer() && k.is_ffn_weight() == ffn)
                    .map(|k| get(k, Some(l)).next_multiple_of(PAGE))
                    .sum()
            };
            (0..c.n_layer()).map(sum).max().unwrap_or(0)
        };
        Ok(Self {
            n_layer: c.n_layer(),
            ffn_layer: layer(true),
            attn_layer: layer(false),
            head: get(TensorKind::Output, None) + get(TensorKind::OutputNorm, None),
            embedding: get(TensorKind::TokenEmbd, None),
            draft: i
                .draft
                .iter()
                .flat_map(|d| &d.tensors)
                .map(|t| t.blob.len)
                .sum(),
            kv: kv_bytes(c, context),
            work: work_bytes(c),
        })
    }

    /// 行参照する入力埋め込みを除いた、毎ステップ読む重みの合計。
    pub fn weights(&self) -> u64 {
        self.tier2() + u64::from(self.n_layer) * self.ffn_layer
    }

    /// Attention と出力ヘッド。
    pub fn tier2(&self) -> u64 {
        u64::from(self.n_layer) * self.attn_layer + self.head
    }
}

/// ローカル層は f16 の循環バッファ、グローバル層は 1 ベクトルごとに係数を持つ INT8。
pub fn kv_bytes(c: &ModelConfig, context: u32) -> u64 {
    let (dim, heads) = (u64::from(c.kv_dim()), u64::from(c.n_kv_head));
    c.layers
        .iter()
        .map(|l| match l.window {
            Some(w) => u64::from(w.min(context) + MAX_BATCH) * dim * 2 * 2,
            None => u64::from(context.next_multiple_of(KV_BLOCK)) * (dim + heads * 4) * 2,
        })
        .map(|b| b.next_multiple_of(PAGE))
        .sum()
}

pub fn work_bytes(c: &ModelConfig) -> u64 {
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
    let logits = vocab * 8 * u64::from(MAX_OUTPUTS) + vocab * 40;
    quantized + floats * t * 4 + logits + (16 << 20)
}

//! モデルの構造。寸法と係数はすべてモデルファイルから読む。

use crate::error::{Error, Result};
use crate::meta::Meta;
use crate::tensor::TensorKind;
use serde::{Deserialize, Serialize};

/// 層ごとに変わる性質。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayerConfig {
    /// 直近何トークンまで見るか。`None` は全体を見るグローバル層。
    pub window: Option<u32>,
    /// RoPE の基数。`None` は位置の回転をしない層。
    pub rope_theta: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub arch: String,
    pub d_model: u32,
    pub d_ff: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub context: u32,
    pub norm_eps: f32,
    /// Attention と FFN の出力にかける正規化の eps。
    pub post_norm_eps: f32,
    /// ロジットに掛ける係数。
    pub logit_scale: f32,
    /// `c * tanh(x / c)` でロジットを抑える値。`None` なら抑えない。
    pub logit_softcap: Option<f32>,
    pub layers: Vec<LayerConfig>,
}

pub const MUSE_GLIMMER: &str = "muse-glimmer";

impl ModelConfig {
    pub fn from_meta(m: &Meta) -> Result<Self> {
        let arch = m.str("general.architecture")?;
        if arch != MUSE_GLIMMER {
            return Err(Error::unsupported(format!(
                "モデルの構造 {arch}(対応しているのは {MUSE_GLIMMER} だけです)"
            )));
        }
        let k = |s: &str| format!("{arch}.{s}");
        let n_layer = m.u32(&k("block_count"))?;
        if !(1..=1024).contains(&n_layer) {
            return Err(Error::format(format!("層数 {n_layer} が範囲外です")));
        }
        let head_dim = m.u32(&k("attention.key_length"))?;
        if m.u32(&k("attention.value_length"))? != head_dim {
            return Err(Error::unsupported("K と V でヘッドの次元が異なるモデル"));
        }
        if let Some(d) = m.u32_opt(&k("rope.dimension_count"))?
            && d != head_dim
        {
            return Err(Error::unsupported(format!(
                "ヘッドの一部だけを回転する RoPE({d} / {head_dim} 次元)"
            )));
        }
        if let Some(crate::Value::Str(s)) = m.get(&k("rope.scaling.type"))
            && s != "none"
        {
            return Err(Error::unsupported(format!("RoPE のスケーリング方式 {s}")));
        }
        let window = m.u32(&k("attention.sliding_window"))?;
        let theta = m.f32(&k("rope.freq_base"))?;
        let theta_local = m.f32_opt(&k("rope.freq_base_swa"))?.unwrap_or(theta);
        // この構造では、ローカル層だけが RoPE を使う(llama.cpp の muse-glimmer.cpp と同じ)
        let layers = m
            .bools(&k("attention.sliding_window_pattern"), n_layer as usize)?
            .into_iter()
            .map(|local| LayerConfig {
                window: local.then_some(window),
                rope_theta: local.then_some(theta_local),
            })
            .collect();
        let c = Self {
            arch: arch.to_owned(),
            d_model: m.u32(&k("embedding_length"))?,
            d_ff: m.u32(&k("feed_forward_length"))?,
            n_head: m.u32(&k("attention.head_count"))?,
            n_kv_head: m.u32(&k("attention.head_count_kv"))?,
            head_dim,
            vocab: m.u32(&k("vocab_size"))?,
            context: m.u32(&k("context_length"))?,
            norm_eps: m.f32(&k("attention.layer_norm_rms_epsilon"))?,
            // GGUF には入っていない、この構造に固有の定数(同上)
            post_norm_eps: 1e-8,
            logit_scale: m.f32(&k("logit_scale"))?,
            logit_softcap: m
                .f32_opt(&k("final_logit_softcapping"))?
                .filter(|&c| c != 0.0),
            layers,
        };
        c.validate()?;
        Ok(c)
    }

    /// 計算エンジンが扱える寸法かを確かめる。
    pub fn validate(&self) -> Result<()> {
        let no = |m: String| Err(Error::unsupported(m));
        for (name, v, unit) in [
            ("埋め込み次元", self.d_model, 512),
            ("FFN の次元", self.d_ff, 512),
            ("Attention の次元", self.q_dim(), 512),
            ("KV の次元", self.kv_dim(), 32),
            ("語彙数", self.vocab, 32),
        ] {
            if v == 0 || v % unit != 0 {
                return no(format!("{name} {v}({unit} の倍数だけに対応)"));
            }
        }
        if self.head_dim != 128 {
            return no(format!("ヘッドの次元 {}(128 だけに対応)", self.head_dim));
        }
        if self.n_kv_head == 0 || !self.n_head.is_multiple_of(self.n_kv_head) {
            return no(format!(
                "ヘッド数 {} が KV ヘッド数 {} で割り切れないモデル",
                self.n_head, self.n_kv_head
            ));
        }
        if !(self.n_head / self.n_kv_head).is_multiple_of(8) {
            return no(format!(
                "1 つの KV を {} ヘッドで共有するモデル(8 の倍数だけに対応)",
                self.n_head / self.n_kv_head
            ));
        }
        if self.layers.is_empty() {
            return Err(Error::format("層がありません"));
        }
        if self.layers.iter().any(|l| l.window == Some(0)) {
            return Err(Error::format("sliding window が 0 です"));
        }
        let positive = [self.norm_eps, self.post_norm_eps, self.logit_scale];
        let bases = self.layers.iter().filter_map(|l| l.rope_theta);
        if positive
            .into_iter()
            .chain(self.logit_softcap)
            .chain(bases)
            .any(|x| !(x.is_finite() && x > 0.0))
        {
            return Err(Error::format(
                "正規化、ロジット、RoPE の係数は正の値である必要があります",
            ));
        }
        Ok(())
    }

    pub fn n_layer(&self) -> u32 {
        self.layers.len() as u32
    }
    pub fn q_dim(&self) -> u32 {
        self.n_head.saturating_mul(self.head_dim)
    }
    pub fn kv_dim(&self) -> u32 {
        self.n_kv_head.saturating_mul(self.head_dim)
    }

    /// テンソルの (行数, 列数)。ベクトルは 1 行とする。
    pub fn shape(&self, kind: TensorKind) -> (u32, u32) {
        use TensorKind::*;
        let (d, ff) = (self.d_model, self.d_ff);
        match kind {
            TokenEmbd | Output => (self.vocab, d),
            OutputNorm | AttnNorm | AttnPostNorm | FfnNorm | FfnPostNorm => (1, d),
            AttnQNorm | AttnKNorm => (1, self.head_dim),
            AttnQ | AttnGate => (self.q_dim(), d),
            AttnK | AttnV => (self.kv_dim(), d),
            AttnOutput => (d, self.q_dim()),
            FfnGate | FfnUp => (ff, d),
            FfnDown => (d, ff),
        }
    }
}

/// DFlash-2 ドラフターの設定。推論は Phase 2 で実装する。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftConfig {
    pub n_layer: u32,
    pub d_model: u32,
    pub block: u32,
    pub top_k: u32,
    /// 中間特徴を受け取る本体の層。
    pub target_layers: Vec<u32>,
}

impl DraftConfig {
    pub fn from_meta(m: &Meta) -> Result<Self> {
        let arch = m.str("general.architecture")?;
        if arch != "dflash" {
            return Err(Error::unsupported(format!("ドラフターの構造 {arch}")));
        }
        Ok(Self {
            n_layer: m.u32("dflash.block_count")?,
            d_model: m.u32("dflash.embedding_length")?,
            block: m.u32("dflash.block_size")?,
            top_k: m.u32("dflash.selector_top_k")?,
            target_layers: m.u32s("dflash.target_layers")?,
        })
    }

    /// 本体と組み合わせられるかを確かめる。
    pub fn check_target(&self, c: &ModelConfig) -> Result<()> {
        if self.d_model != c.d_model {
            return Err(Error::unsupported(format!(
                "ドラフターの次元 {} が本体の {} と異なる組み合わせ",
                self.d_model, c.d_model
            )));
        }
        if let Some(l) = self.target_layers.iter().find(|&&l| l >= c.n_layer()) {
            return Err(Error::unsupported(format!(
                "ドラフターが、本体にない層 {l} を参照する組み合わせ"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::meta::Value;

    fn meta() -> Meta {
        let mut m = Meta::default();
        let mut set = |k: &str, v: Value| m.0.insert(format!("muse-glimmer.{k}"), v);
        for (k, v) in [
            ("block_count", 4),
            ("embedding_length", 6656),
            ("feed_forward_length", 19968),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("attention.sliding_window", 2048),
            ("rope.dimension_count", 128),
            ("vocab_size", 202048),
            ("context_length", 1 << 20),
        ] {
            set(k, Value::U64(v));
        }
        for (k, v) in [
            ("rope.freq_base", 5e5),
            ("attention.layer_norm_rms_epsilon", 1e-5),
            ("logit_scale", 0.196),
            ("final_logit_softcapping", 20.0),
        ] {
            set(k, Value::F64(v));
        }
        let pattern = [true, true, true, false].map(Value::Bool).to_vec();
        set("attention.sliding_window_pattern", Value::Array(pattern));
        m.0.insert(
            "general.architecture".into(),
            Value::Str(MUSE_GLIMMER.into()),
        );
        m
    }

    fn with(k: &str, v: Value) -> Result<ModelConfig> {
        let mut m = meta();
        m.0.insert(k.into(), v);
        ModelConfig::from_meta(&m)
    }

    #[test]
    fn reads_layers_and_logit_correction() {
        let c = ModelConfig::from_meta(&meta()).unwrap();
        assert_eq!(c.layers[0].window, Some(2048));
        assert_eq!(c.layers[0].rope_theta, Some(5e5));
        assert_eq!((c.layers[3].window, c.layers[3].rope_theta), (None, None));
        assert_eq!(c.logit_softcap, Some(20.0));
        assert_eq!(c.shape(TensorKind::FfnDown), (6656, 19968));
        assert_eq!((c.q_dim(), c.kv_dim()), (4096, 256));
    }

    #[test]
    fn rejects_with_a_reason() {
        for (k, v, want) in [
            (
                "general.architecture",
                Value::Str("mixtral".into()),
                "mixtral",
            ),
            ("muse-glimmer.embedding_length", Value::U64(6600), "6600"),
            (
                "muse-glimmer.attention.key_length",
                Value::U64(64),
                "K と V",
            ),
            ("muse-glimmer.attention.head_count_kv", Value::U64(3), "3"),
            ("muse-glimmer.attention.head_count_kv", Value::U64(0), "KV"),
            (
                "muse-glimmer.rope.scaling.type",
                Value::Str("yarn".into()),
                "yarn",
            ),
        ] {
            match with(k, v) {
                Err(Error::Unsupported(m)) => assert!(m.contains(want), "{m}"),
                r => panic!("{k}: {r:?}"),
            }
        }
    }

    #[test]
    fn rejects_broken_values() {
        for (k, v) in [
            ("muse-glimmer.block_count", Value::U64(0)),
            ("muse-glimmer.block_count", Value::U64(u64::MAX)),
            ("muse-glimmer.block_count", Value::U64(5)),
            ("muse-glimmer.logit_scale", Value::F64(f64::NAN)),
            ("muse-glimmer.rope.freq_base", Value::F64(-1.0)),
            ("muse-glimmer.vocab_size", Value::Str("x".into())),
        ] {
            assert!(matches!(with(k, v), Err(Error::Format(_))), "{k}");
        }
        let mut m = meta();
        m.0.remove("muse-glimmer.vocab_size");
        assert!(ModelConfig::from_meta(&m).is_err());
    }

    #[test]
    fn checks_the_drafter() {
        let c = ModelConfig::from_meta(&meta()).unwrap();
        let d = |d_model, layer| DraftConfig {
            n_layer: 5,
            d_model,
            block: 16,
            top_k: 16,
            target_layers: vec![1, layer],
        };
        assert!(d(6656, 3).check_target(&c).is_ok());
        assert!(d(6656, 4).check_target(&c).is_err());
        assert!(d(4096, 3).check_target(&c).is_err());
    }
}

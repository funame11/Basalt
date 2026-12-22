//! モデルの構造。寸法と係数はすべてモデルファイルから読む。

use crate::error::{Error, Result};
use crate::meta::Meta;
use crate::tensor::{DraftKind, TensorKind};
use serde::{Deserialize, Serialize};

/// 層ごとに変わる性質。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayerConfig {
    /// 直近何トークンまで見るか。`None` は全体を見るグローバル層。
    pub window: Option<u32>,
    /// RoPE の基数。`None` は位置の回転をしない層。
    pub rope_theta: Option<f32>,
}

/// 系列(アーキテクチャ)による計算の違い。既定は Muse Glimmer のもの。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Structure {
    /// 入力埋め込みを正規化する。
    pub embed_norm: bool,
    /// Attention の出力にゲートを掛ける。
    pub attn_gate: bool,
    /// Q と K をヘッドごとに正規化する。
    pub qk_norm: bool,
    /// Attention と FFN の出力を、残差に足す前にも正規化する。
    pub post_norm: bool,
    /// RoPE で、ヘッドの前半と後半の要素を組にする。`false` なら隣どうし。
    pub half_rope: bool,
}

impl Default for Structure {
    fn default() -> Self {
        Self {
            embed_norm: true,
            attn_gate: true,
            qk_norm: true,
            post_norm: true,
            half_rope: false,
        }
    }
}

impl Structure {
    /// 追加の処理がない、Llama の構造。
    const PLAIN: Self = Self {
        embed_norm: false,
        attn_gate: false,
        qk_norm: false,
        post_norm: false,
        half_rope: false,
    };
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
    #[serde(default)]
    pub structure: Structure,
    /// RoPE の周波数を割る値(ヘッドの次元の半分の個数)。空ならそのまま。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rope_factors: Vec<f32>,
}

pub const MUSE_GLIMMER: &str = "muse-glimmer";
/// 形を読める構造の一覧。
pub const ARCHITECTURES: [&str; 3] = [MUSE_GLIMMER, "llama", "qwen3"];

impl ModelConfig {
    pub fn from_meta(m: &Meta) -> Result<Self> {
        let arch = m.str("general.architecture")?;
        let muse = arch == MUSE_GLIMMER;
        let structure = match arch {
            MUSE_GLIMMER => Structure::default(),
            // GGUF の Llama は、隣どうしを組にする順に並べ替えてある
            "llama" => Structure::PLAIN,
            "qwen3" => Structure {
                qk_norm: true,
                half_rope: true,
                ..Structure::PLAIN
            },
            _ => {
                return Err(Error::unsupported(format!(
                    "モデルの構造 {arch}(対応しているのは {} だけです)",
                    ARCHITECTURES.join("、")
                )));
            }
        };
        let k = |s: &str| format!("{arch}.{s}");
        let n_layer = m.u32(&k("block_count"))?;
        if !(1..=1024).contains(&n_layer) {
            return Err(Error::format(format!("層数 {n_layer} が範囲外です")));
        }
        let (d_model, n_head) = (
            m.u32(&k("embedding_length"))?,
            m.u32(&k("attention.head_count"))?,
        );
        let head_dim = match m.u32_opt(&k("attention.key_length"))? {
            Some(d) => d,
            None if n_head > 0 => d_model / n_head,
            None => return Err(Error::format("ヘッド数が 0 です")),
        };
        if m.u32_opt(&k("attention.value_length"))?
            .is_some_and(|d| d != head_dim)
        {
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
        // 方式を書かずに倍率だけがあるときは、一様に引き伸ばす方式を表す
        if m.get(&k("rope.scaling.type")).is_none()
            && let Some(f) = m.f32_opt(&k("rope.scaling.factor"))?
            && f != 1.0
        {
            return Err(Error::unsupported(format!("RoPE のスケーリング({f} 倍)")));
        }
        let layers = if muse {
            let window = m.u32(&k("attention.sliding_window"))?;
            let theta = m.f32(&k("rope.freq_base"))?;
            let theta_local = m.f32_opt(&k("rope.freq_base_swa"))?.unwrap_or(theta);
            // この構造では、ローカル層だけが RoPE を使う(llama.cpp の muse-glimmer.cpp と同じ)
            m.bools(&k("attention.sliding_window_pattern"), n_layer as usize)?
                .into_iter()
                .map(|local| LayerConfig {
                    window: local.then_some(window),
                    rope_theta: local.then_some(theta_local),
                })
                .collect()
        } else {
            let theta = m.f32_opt(&k("rope.freq_base"))?.unwrap_or(1e4);
            let global = LayerConfig {
                window: None,
                rope_theta: Some(theta),
            };
            vec![global; n_layer as usize]
        };
        let vocab = match (m.u32_opt(&k("vocab_size"))?, m.get("tokenizer.ggml.tokens")) {
            (Some(n), _) => n,
            (None, Some(crate::Value::Array(a))) => a.len() as u32,
            _ => return Err(Error::format("語彙数がありません")),
        };
        let norm_eps = m.f32(&k("attention.layer_norm_rms_epsilon"))?;
        let c = Self {
            arch: arch.to_owned(),
            d_model,
            d_ff: m.u32(&k("feed_forward_length"))?,
            n_head,
            n_kv_head: m.u32_opt(&k("attention.head_count_kv"))?.unwrap_or(n_head),
            head_dim,
            vocab,
            context: m.u32(&k("context_length"))?,
            norm_eps,
            // GGUF には入っていない、Muse Glimmer に固有の定数(同上)
            post_norm_eps: if muse { 1e-8 } else { norm_eps },
            logit_scale: match muse {
                true => m.f32(&k("logit_scale"))?,
                false => 1.0,
            },
            logit_softcap: m
                .f32_opt(&k("final_logit_softcapping"))?
                .filter(|&c| c != 0.0),
            layers,
            structure,
            rope_factors: Vec::new(),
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
        let half = self.head_dim as usize / 2;
        if !self.rope_factors.is_empty() && self.rope_factors.len() != half {
            return Err(Error::format("RoPE の周波数の係数の個数が不正です"));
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
            .chain(self.rope_factors.iter().copied())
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

    /// この構造に、その役割のテンソルがあるか。
    pub fn has(&self, kind: TensorKind) -> bool {
        use TensorKind::*;
        let s = &self.structure;
        match kind {
            AttnGate => s.attn_gate,
            AttnQNorm | AttnKNorm => s.qk_norm,
            AttnPostNorm | FfnPostNorm => s.post_norm,
            _ => true,
        }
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

/// DFlash-2 ドラフターの設定。
///
/// Phase 1 で変換した `.dnst` には一部の値がなく、0 になる。その場合はドラフターを使わずに動く。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DraftConfig {
    pub n_layer: u32,
    pub d_model: u32,
    pub d_ff: u32,
    pub n_head: u32,
    pub n_kv_head: u32,
    pub head_dim: u32,
    pub vocab: u32,
    /// 1 回に扱う位置の数。先頭は確定済みのトークン。
    pub block: u32,
    /// 位置ごとの候補の数。
    pub top_k: u32,
    /// 候補どうしの相性を求める表の幅。
    pub rank: u32,
    pub conv_kernel: u32,
    pub conv_group: u32,
    pub window: u32,
    pub mask_token: u32,
    pub rope_theta: f32,
    pub norm_eps: f32,
    /// 中間特徴を受け取る本体の層。
    pub target_layers: Vec<u32>,
}

impl DraftConfig {
    pub fn from_meta(m: &Meta) -> Result<Self> {
        let arch = m.str("general.architecture")?;
        if arch != "dflash" {
            return Err(Error::unsupported(format!("ドラフターの構造 {arch}")));
        }
        let n = |k: &str| m.u32(&format!("dflash.{k}"));
        if n("attention.value_length")? != n("attention.key_length")? {
            return Err(Error::unsupported(
                "K と V でヘッドの次元が異なるドラフター",
            ));
        }
        let vocab = match m.get("tokenizer.ggml.tokens") {
            Some(crate::Value::Array(a)) => a.len() as u32,
            _ => return Err(Error::format("ドラフターに語彙がありません")),
        };
        Ok(Self {
            n_layer: n("block_count")?,
            d_model: n("embedding_length")?,
            d_ff: n("feed_forward_length")?,
            n_head: n("attention.head_count")?,
            n_kv_head: n("attention.head_count_kv")?,
            head_dim: n("attention.key_length")?,
            vocab,
            block: n("block_size")?,
            top_k: n("selector_top_k")?,
            rank: n("selector_rank")?,
            conv_kernel: n("conv_kernel_size")?,
            conv_group: n("conv_group_size")?,
            window: n("attention.sliding_window")?,
            mask_token: m.u32("tokenizer.ggml.mask_token_id")?,
            rope_theta: m.f32("dflash.rope.freq_base")?,
            norm_eps: m.f32("dflash.attention.layer_norm_rms_epsilon")?,
            target_layers: m.u32s("dflash.target_layers")?,
        })
    }

    /// 本体と組み合わせて計算できるかを確かめる。
    pub fn check_target(&self, c: &ModelConfig) -> Result<()> {
        let no = |m: String| Err(Error::Unsupported(m));
        if self.rank == 0 || self.rope_theta <= 0.0 {
            return no(
                "古い形式で変換したドラフター。basalt convert で変換し直してください".into(),
            );
        }
        for (what, a, b) in [
            ("隠れ層の次元", self.d_model, c.d_model),
            ("語彙数", self.vocab, c.vocab),
            ("ヘッドの次元", self.head_dim, c.head_dim),
        ] {
            if a != b {
                return no(format!(
                    "ドラフターの{what} {a} が本体の {b} と異なる組み合わせ"
                ));
            }
        }
        if let Some(l) = self.target_layers.iter().find(|&&l| l >= c.n_layer()) {
            return no(format!(
                "ドラフターが、本体にない層 {l} を参照する組み合わせ"
            ));
        }
        let ordered = self.target_layers.windows(2).all(|w| w[0] < w[1]);
        let ok = ordered
            && !self.target_layers.is_empty()
            && (1..=64).contains(&self.n_layer)
            && self.d_ff > 0
            && self.d_ff.is_multiple_of(512)
            && self.n_kv_head > 0
            && self.n_head.is_multiple_of(4 * self.n_kv_head)
            && (2..=64).contains(&self.block)
            && (1..=64).contains(&self.top_k)
            && self.rank.is_multiple_of(8)
            && self.conv_kernel > 0
            && self.conv_group > 0
            && self.d_model.is_multiple_of(self.conv_group)
            && self.window > 0
            && self.mask_token < self.vocab
            && self.norm_eps > 0.0;
        if ok {
            Ok(())
        } else {
            no(format!("ドラフターの設定 {self:?}"))
        }
    }

    /// テンソルの (行数, 列数)。ベクトルは 1 行とする。
    pub fn shape(&self, kind: DraftKind) -> (u32, u32) {
        use DraftKind::*;
        let (d, ff) = (self.d_model, self.d_ff);
        let (q, kv) = (self.n_head * self.head_dim, self.n_kv_head * self.head_dim);
        // 前後 2 回の畳み込みの係数
        let taps = 2 * self.conv_kernel;
        match kind {
            OutputNorm | FeatureNorm | AttnNorm | FfnNorm => (1, d),
            FeatureProj => (d, self.target_layers.len() as u32 * d),
            SelectorHidden => (self.rank, d),
            SelectorPrev | SelectorNext => (self.vocab, self.rank),
            AttnQ => (q, d),
            AttnK | AttnV => (kv, d),
            AttnOutput => (d, q),
            AttnQNorm | AttnKNorm => (1, self.head_dim),
            FfnGate | FfnUp => (ff, d),
            FfnDown => (d, ff),
            AttnConvBase | FfnConvBase => (taps, d),
            AttnConvProj | FfnConvProj => (taps * (d / self.conv_group), d),
        }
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

    /// GGUF の、Llama 系と Qwen3 の設定。語彙数やヘッドの次元は書かれていないことがある。
    fn other(arch: &str, more: &[(&str, Value)]) -> Result<ModelConfig> {
        let mut m = Meta::default();
        m.0.insert("general.architecture".into(), Value::Str(arch.into()));
        let token = Value::Str("t".into());
        m.0.insert(
            "tokenizer.ggml.tokens".into(),
            Value::Array(vec![token; 64]),
        );
        for (k, v) in [
            ("block_count", 3),
            ("embedding_length", 4096),
            ("feed_forward_length", 12288),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 8),
            ("context_length", 40960),
        ] {
            m.0.insert(format!("{arch}.{k}"), Value::U64(v));
        }
        let eps = "attention.layer_norm_rms_epsilon";
        m.0.insert(format!("{arch}.{eps}"), Value::F64(1e-6));
        m.0.insert(format!("{arch}.rope.freq_base"), Value::F64(1e6));
        for (k, v) in more {
            m.0.insert(format!("{arch}.{k}"), v.clone());
        }
        ModelConfig::from_meta(&m)
    }

    #[test]
    fn reads_llama_and_qwen3() {
        let q = other("qwen3", &[]).unwrap();
        assert_eq!((q.head_dim, q.vocab, q.n_layer()), (128, 64, 3));
        assert_eq!((q.logit_scale, q.post_norm_eps), (1.0, q.norm_eps));
        let l = q.layers[2];
        assert_eq!((l.window, l.rope_theta), (None, Some(1e6)));
        let has = |c: &ModelConfig| {
            [
                TensorKind::AttnQNorm,
                TensorKind::AttnGate,
                TensorKind::FfnPostNorm,
                TensorKind::AttnQ,
            ]
            .map(|k| c.has(k))
        };
        assert_eq!(has(&q), [true, false, false, true]);
        let l = other("llama", &[]).unwrap();
        assert_eq!(has(&l), [false, false, false, true]);
        assert!(q.structure.half_rope && !l.structure.half_rope);
        let scaled = other("llama", &[("rope.scaling.factor", Value::F64(4.0))]);
        assert!(matches!(scaled, Err(Error::Unsupported(_))));
        let small = other("qwen3", &[("attention.key_length", Value::U64(64))]);
        assert!(matches!(small, Err(Error::Unsupported(m)) if m.contains("64")));
    }

    #[test]
    fn old_files_have_the_structure_of_muse_glimmer() {
        let c = ModelConfig::from_meta(&meta()).unwrap();
        let mut v = serde_json::to_value(&c).unwrap();
        v.as_object_mut().unwrap().remove("structure").unwrap();
        assert_eq!(serde_json::from_value::<ModelConfig>(v).unwrap(), c);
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
            d_ff: 19968,
            n_head: 32,
            n_kv_head: 8,
            head_dim: 128,
            vocab: 202048,
            block: 16,
            top_k: 16,
            rank: 256,
            conv_kernel: 2,
            conv_group: 16,
            window: 2048,
            mask_token: 201818,
            rope_theta: 5e5,
            norm_eps: 1e-5,
            target_layers: vec![1, layer],
        };
        assert!(d(6656, 3).check_target(&c).is_ok());
        assert!(d(6656, 4).check_target(&c).is_err());
        assert!(d(4096, 3).check_target(&c).is_err());
        assert!(d(6656, 1).check_target(&c).is_err());
        assert_eq!(d(6656, 3).shape(DraftKind::AttnConvProj), (1664, 6656));
        // Phase 1 の形式は、読めるがドラフターとしては使えない
        let old = r#"{"n_layer":5,"d_model":6656,"block":16,"top_k":16,"target_layers":[2]}"#;
        let old: DraftConfig = serde_json::from_str(old).unwrap();
        let e = old.check_target(&c).unwrap_err().to_string();
        assert!(e.contains("変換し直して"), "{e}");
    }
}

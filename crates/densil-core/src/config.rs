//! モデルの構造。寸法と係数はすべてモデルファイルから読む。

use crate::error::{Error, Result};
use crate::meta::Meta;
use crate::tensor::{DraftKind, Drafter, TensorKind};
use crate::{pick, tr};
use serde::{Deserialize, Serialize};

/// 層ごとに変わる性質。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LayerConfig {
    /// 直近何トークンまで見るか。`None` は全体を見るグローバル層。
    /// [`Self::WHOLE`] は、全体を見るが、KV をローカル層と同じ f16 で持つ層。
    pub window: Option<u32>,
    /// RoPE の基数。`None` は位置の回転をしない層。
    pub rope_theta: Option<f32>,
    /// KV の代わりに、大きさの決まった状態を持つ線形 Attention の層。
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub linear: bool,
}

impl LayerConfig {
    /// どの長さの文章よりも広い範囲。
    pub const WHOLE: u32 = 1 << 30;
}

/// 線形 Attention(Gated DeltaNet)の寸法。ヘッドの次元は 128 で、Q と K のヘッドは、V のヘッドが
/// 番号の余りで分け合う。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearConfig {
    pub heads: u32,
    pub key_heads: u32,
    /// 深さごとの畳み込みの長さ。
    pub kernel: u32,
}

impl LinearConfig {
    pub const HEAD_DIM: u32 = 128;

    /// 畳み込みを通す Q、K、V の幅。
    pub fn channels(&self) -> u32 {
        (2 * self.key_heads + self.heads) * Self::HEAD_DIM
    }
    /// V と出力の幅。
    pub fn width(&self) -> u32 {
        self.heads * Self::HEAD_DIM
    }
}

/// 系列(アーキテクチャ)による計算の違い。既定は Muse Glimmer のもの。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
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
    /// Attention と FFN の前で正規化する。
    pub pre_norm: bool,
    /// `qk_norm` を、ヘッドごとではなく全ヘッドをまとめて行う。
    pub wide_qk_norm: bool,
    /// Q、K、V に値を足す。
    pub qkv_bias: bool,
    /// RoPE の補正(`rope_factors` と `Factors::rope`)を、グローバル層だけに使う。
    pub global_scaling: bool,
}

impl Default for Structure {
    fn default() -> Self {
        Self {
            embed_norm: true,
            attn_gate: true,
            qk_norm: true,
            post_norm: true,
            half_rope: false,
            pre_norm: true,
            wide_qk_norm: false,
            qkv_bias: false,
            global_scaling: false,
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
        pre_norm: true,
        wide_qk_norm: false,
        qkv_bias: false,
        global_scaling: false,
    };

    fn of(arch: &str) -> Option<Self> {
        let half = Self {
            half_rope: true,
            ..Self::PLAIN
        };
        // GGUF の Llama は、隣どうしを組にする順に並べ替えてある。`half` でないほかの系列も同じ
        Some(match arch {
            MUSE_GLIMMER => Self::default(),
            "llama" | "mistral3" | "granite" => Self::PLAIN,
            "qwen2" | "seed_oss" => Self {
                qkv_bias: true,
                ..half
            },
            "qwen3" => Self {
                qk_norm: true,
                ..half
            },
            QWEN35 => Self {
                attn_gate: true,
                qk_norm: true,
                ..half
            },
            GLM4 => Self {
                post_norm: true,
                ..Self::PLAIN
            },
            OLMO2 => Self {
                qk_norm: true,
                wide_qk_norm: true,
                post_norm: true,
                pre_norm: false,
                global_scaling: true,
                ..half
            },
            EXAONE4 => Self {
                qk_norm: true,
                post_norm: true,
                pre_norm: false,
                ..half
            },
            _ => return None,
        })
    }
}

/// 系列によって途中の値に掛ける係数。既定は、何も変えない値。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Factors {
    /// 入力埋め込み。
    pub embedding: f32,
    /// 残差に足す値。
    pub residual: f32,
    /// Q と K の内積。`None` なら 1 / √(ヘッドの次元)。
    pub attention: Option<f32>,
    /// RoPE の余弦と正弦。
    pub rope: f32,
    /// `(b, n)` なら、Q に `1 + b * ln(1 + ⌊位置 / n⌋)` を掛ける。
    pub temperature: Option<(f32, u32)>,
}

impl Default for Factors {
    fn default() -> Self {
        Self {
            embedding: 1.0,
            residual: 1.0,
            attention: None,
            rope: 1.0,
            temperature: None,
        }
    }
}

impl Factors {
    fn none(&self) -> bool {
        *self == Self::default()
    }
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
    /// ヘッドの先頭から、RoPE で回す要素の数。`None` なら全部。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_dims: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear: Option<LinearConfig>,
    #[serde(default, skip_serializing_if = "Factors::none")]
    pub factors: Factors,
}

pub const MUSE_GLIMMER: &str = "muse-glimmer";
/// Qwen3.5 から Qwen3.8 まで。4 層に 3 層が線形 Attention。
pub const QWEN35: &str = "qwen35";
pub const GLM4: &str = "glm4";
/// OLMo 2 と OLMo 3。
pub const OLMO2: &str = "olmo2";
pub const EXAONE4: &str = "exaone4";
/// 形を読める構造の一覧。
pub const ARCHITECTURES: [&str; 11] = [
    MUSE_GLIMMER,
    "llama",
    "qwen2",
    "qwen3",
    QWEN35,
    "mistral3",
    "granite",
    GLM4,
    OLMO2,
    "seed_oss",
    EXAONE4,
];

/// YaRN による RoPE の補正。周波数を割る値と、余弦と正弦に掛ける値。
///
/// 長い文章のために周期を伸ばす。短い周期(先頭の要素)は変えず、長い周期ほど `factor` 倍に近づける。
/// 計算は llama.cpp の `ggml_rope_yarn_corr_dims` と `get_yarn_attn_factor` に合わせる。
fn yarn(m: &Meta, arch: &str, dims: u32, theta: f32, context: u32) -> Result<(Vec<f32>, f32)> {
    let k = |s: &str| format!("{arch}.rope.scaling.{s}");
    let get = |s: &str, d: f32| Ok::<_, Error>(m.f32_opt(&k(s))?.unwrap_or(d) as f64);
    let factor = f64::from(m.f32(&k("factor"))?);
    let origin = f64::from(m.u32_opt(&k("original_context_length"))?.unwrap_or(context));
    let n = f64::from(dims);
    let fits = factor >= 1.0 && origin >= 1.0 && theta > 1.0;
    if !fits || get("yarn_ext_factor", 1.0)? != 1.0 {
        return Err(Error::unsupported(tr!(
            "RoPE scaling (factor {factor}, from {origin} tokens)",
            "RoPE のスケーリング({factor} 倍、元は {origin} トークン)"
        )));
    }
    let edge = |turns: f64| {
        let x = origin / (turns * 2.0 * std::f64::consts::PI);
        n * x.ln() / (2.0 * f64::from(theta).ln())
    };
    let low = edge(get("yarn_beta_fast", 32.0)?).floor().max(0.0);
    let high = edge(get("yarn_beta_slow", 1.0)?).ceil().min(n - 1.0);
    let list = (0..dims / 2).map(|i| {
        let y = (f64::from(i) - low) / (high - low).max(1e-3);
        let kept = 1.0 - y.clamp(0.0, 1.0);
        (1.0 / (kept + (1.0 - kept) / factor)) as f32
    });
    let size = |by: f64| 0.1 * by * factor.ln() + 1.0;
    let own = get("attn_factor", 1.0)?;
    let scale = match get("yarn_log_multiplier", 0.0)? {
        // 古い変換器は、OLMo 3 の最終的な値をここに書いた
        _ if arch == OLMO2 && own != 1.0 => own,
        0.0 => size(1.0) * own,
        by => size(1.0) / size(by) * own,
    };
    Ok((list.collect(), scale as f32))
}

impl ModelConfig {
    pub fn from_meta(m: &Meta) -> Result<Self> {
        let arch = m.str("general.architecture")?;
        let muse = arch == MUSE_GLIMMER;
        let structure = Structure::of(arch).ok_or_else(|| {
            Error::unsupported(tr!(
                "model structure {arch} (only {} can be used)",
                "モデルの構造 {arch}(対応しているのは {} だけです)",
                ARCHITECTURES.join(pick(", ", "、"))
            ))
        })?;
        let k = |s: &str| format!("{arch}.{s}");
        // 複数のトークンを予測するための層は、最後に付いている。使わないので数えない
        let extra = m.u32_opt(&k("nextn_predict_layers"))?.unwrap_or(0);
        let n_layer = m.u32(&k("block_count"))?.saturating_sub(extra);
        if !(1..=1024).contains(&n_layer) {
            return Err(Error::format(tr!(
                "the number of layers, {n_layer}, is out of range",
                "層数 {n_layer} が範囲外です"
            )));
        }
        let (d_model, n_head) = (
            m.u32(&k("embedding_length"))?,
            m.u32(&k("attention.head_count"))?,
        );
        let head_dim = match m.u32_opt(&k("attention.key_length"))? {
            Some(d) => d,
            None if n_head > 0 => d_model / n_head,
            None => {
                return Err(Error::format(pick(
                    "the number of heads is 0",
                    "ヘッド数が 0 です",
                )));
            }
        };
        if m.u32_opt(&k("attention.value_length"))?
            .is_some_and(|d| d != head_dim)
        {
            return Err(Error::unsupported(pick(
                "a model whose K and V have different head dimensions",
                "K と V でヘッドの次元が異なるモデル",
            )));
        }
        let rope_dims = m.u32_opt(&k("rope.dimension_count"))?;
        let rope_dims = rope_dims.filter(|&d| d != head_dim);
        if let Some(d) = rope_dims
            && ![QWEN35, GLM4].contains(&arch)
        {
            return Err(Error::unsupported(tr!(
                "RoPE that rotates only part of a head ({d} of {head_dim} dimensions)",
                "ヘッドの一部だけを回転する RoPE({d} / {head_dim} 次元)"
            )));
        }
        if arch == GLM4 && m.get(&k("rope.dimension_sections")).is_some() {
            return Err(Error::unsupported(pick("RoPE for images", "画像用の RoPE")));
        }
        let context = m.u32(&k("context_length"))?;
        let theta = m.f32_opt(&k("rope.freq_base"))?.unwrap_or(1e4);
        let mut factors = Factors::default();
        let mut rope_factors = Vec::new();
        match m.get(&k("rope.scaling.type")) {
            Some(crate::Value::Str(s)) if s == "yarn" && ["mistral3", OLMO2].contains(&arch) => {
                let dims = rope_dims.unwrap_or(head_dim);
                (rope_factors, factors.rope) = yarn(m, arch, dims, theta, context)?;
            }
            Some(crate::Value::Str(s)) if s != "none" => {
                return Err(Error::unsupported(tr!(
                    "RoPE scaling method {s}",
                    "RoPE のスケーリング方式 {s}"
                )));
            }
            _ => {}
        }
        if arch == "mistral3"
            && let Some(b) = m.f32_opt(&k("attention.temperature_scale"))?
            && b != 0.0
        {
            let n = m.u32_opt(&k("rope.scaling.original_context_length"))?;
            factors.temperature = Some((b, n.unwrap_or(context)));
        }
        if arch == "granite" {
            let some = |s: &str| Ok::<_, Error>(m.f32_opt(&k(s))?.filter(|&x| x != 0.0));
            factors.embedding = some("embedding_scale")?.unwrap_or(1.0);
            factors.residual = some("residual_scale")?.unwrap_or(1.0);
            factors.attention = some("attention.scale")?;
        }
        // 方式を書かずに倍率だけがあるときは、一様に引き伸ばす方式を表す
        if m.get(&k("rope.scaling.type")).is_none()
            && let Some(f) = m.f32_opt(&k("rope.scaling.factor"))?
            && f != 1.0
        {
            return Err(Error::unsupported(tr!(
                "RoPE scaling (factor {f})",
                "RoPE のスケーリング({f} 倍)"
            )));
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
                    linear: false,
                })
                .collect()
        } else {
            let turns =
                arch != "granite" || m.bool_opt(&k("rope.scaling.finetuned"))? != Some(false);
            // Q、K、V のバイアスがあると、K や V の一部の要素だけが大きくなる。1 つの係数を分け合う
            // INT8 の KV では、残りの要素の精度が落ちるので、f16 で持つ(docs/QUALITY.md)
            let global = LayerConfig {
                window: structure.qkv_bias.then_some(LayerConfig::WHOLE),
                rope_theta: turns.then_some(theta),
                linear: false,
            };
            let mut v = vec![global; n_layer as usize];
            let window = m.u32_opt(&k("attention.sliding_window"))?;
            if let Some(w) = window.filter(|&w| w > 0 && [OLMO2, EXAONE4].contains(&arch)) {
                let listed = k("attention.sliding_window_pattern");
                let local = match m.get(&listed) {
                    Some(crate::Value::Array(_)) => m.bools(&listed, (n_layer + extra) as usize)?,
                    _ => {
                        let every = m.u32_opt(&listed)?.unwrap_or(4).max(1);
                        (1..=n_layer).map(|i| i % every != 0).collect()
                    }
                };
                let own = m.f32_opt(&k("rope.freq_base_swa"))?.unwrap_or(theta);
                for (l, local) in v.iter_mut().zip(local) {
                    match local {
                        true => (l.window, l.rope_theta) = (Some(w), Some(own)),
                        // EXAONE 4 では、ローカル層だけが RoPE を使う
                        false if arch == EXAONE4 => l.rope_theta = None,
                        false => {}
                    }
                }
            }
            if arch == QWEN35 {
                let every = m.u32_opt(&k("full_attention_interval"))?.unwrap_or(4);
                let listed = k("attention.recurrent_layers");
                let linear = match m.get(&listed) {
                    Some(_) => m.bools(&listed, (n_layer + extra) as usize)?,
                    None if every > 0 => (1..=n_layer).map(|i| i % every != 0).collect(),
                    None => {
                        return Err(Error::format(pick(
                            "the interval between ordinary attention layers is 0",
                            "通常の Attention の間隔が 0 です",
                        )));
                    }
                };
                for (l, _) in v.iter_mut().zip(linear).filter(|x| x.1) {
                    l.linear = true;
                    l.rope_theta = None;
                }
            }
            v
        };
        let linear = if layers.iter().any(|l: &LayerConfig| l.linear) {
            let ssm = |s: &str| m.u32(&k(&format!("ssm.{s}")));
            let c = LinearConfig {
                heads: ssm("time_step_rank")?,
                key_heads: ssm("group_count")?,
                kernel: ssm("conv_kernel")?,
            };
            let (state, inner) = (ssm("state_size")?, ssm("inner_size")?);
            if state != LinearConfig::HEAD_DIM || Some(inner) != c.heads.checked_mul(state) {
                return Err(Error::unsupported(tr!(
                    "linear attention dimensions (head dimension {state}, width {inner})",
                    "線形 Attention の寸法(ヘッドの次元 {state}、幅 {inner})"
                )));
            }
            Some(c)
        } else {
            None
        };
        let vocab = match (m.u32_opt(&k("vocab_size"))?, m.get("tokenizer.ggml.tokens")) {
            (Some(n), _) => n,
            (None, Some(crate::Value::Array(a))) => a.len() as u32,
            _ => {
                return Err(Error::format(pick(
                    "there is no vocabulary size",
                    "語彙数がありません",
                )));
            }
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
            context,
            norm_eps,
            // GGUF には入っていない、Muse Glimmer に固有の定数(同上)
            post_norm_eps: if muse { 1e-8 } else { norm_eps },
            logit_scale: match arch {
                MUSE_GLIMMER => m.f32(&k("logit_scale"))?,
                // Granite では、割る値が書かれている
                "granite" => 1.0 / m.f32(&k("logit_scale"))?,
                _ => 1.0,
            },
            logit_softcap: m
                .f32_opt(&k("final_logit_softcapping"))?
                .filter(|&c| c != 0.0),
            layers,
            structure,
            rope_factors,
            rope_dims,
            linear,
            factors,
        };
        c.validate()?;
        Ok(c)
    }

    /// 計算エンジンが扱える寸法かを確かめる。
    pub fn validate(&self) -> Result<()> {
        let no = |m: String| Err(Error::unsupported(m));
        for (name, v, unit) in [
            (pick("embedding size", "埋め込み次元"), self.d_model, 256),
            (pick("FFN size", "FFN の次元"), self.d_ff, 256),
            (
                pick("attention size", "Attention の次元"),
                self.q_dim(),
                256,
            ),
            (pick("KV size", "KV の次元"), self.kv_dim(), 32),
            (pick("vocabulary size", "語彙数"), self.vocab, 1),
        ] {
            if v == 0 || v % unit != 0 {
                return no(tr!(
                    "{name} {v} (must be a multiple of {unit})",
                    "{name} {v}({unit} の倍数だけに対応)"
                ));
            }
        }
        if !matches!(self.head_dim, 128 | 256) {
            return no(tr!(
                "head dimension {} (only 128 and 256 can be used)",
                "ヘッドの次元 {}(128 と 256 だけに対応)",
                self.head_dim
            ));
        }
        let turned = self.rope_dims.unwrap_or(self.head_dim);
        if turned == 0 || turned > self.head_dim || !turned.is_multiple_of(2) {
            return Err(Error::format(tr!(
                "the number of elements RoPE rotates is {turned}",
                "RoPE で回す要素の数 {turned}"
            )));
        }
        if self.linear.is_none() && self.layers.iter().any(|l| l.linear) {
            return Err(Error::format(pick(
                "there are no linear attention dimensions",
                "線形 Attention の寸法がありません",
            )));
        }
        if let Some(l) = &self.linear {
            let fits = (1..=1024).contains(&l.heads)
                && l.heads % 16 == 0
                && l.key_heads > 0
                && l.heads.is_multiple_of(l.key_heads)
                && (2..=16).contains(&l.kernel);
            if !fits {
                return no(tr!(
                    "linear attention dimensions {l:?}",
                    "線形 Attention の寸法 {l:?}"
                ));
            }
        }
        if self.n_kv_head == 0 || !self.n_head.is_multiple_of(self.n_kv_head) {
            return no(tr!(
                "a model whose {} heads cannot be divided evenly among {} KV heads",
                "ヘッド数 {} が KV ヘッド数 {} で割り切れないモデル",
                self.n_head,
                self.n_kv_head
            ));
        }
        let half = turned as usize / 2;
        if !self.rope_factors.is_empty() && self.rope_factors.len() != half {
            return Err(Error::format(pick(
                "wrong number of RoPE frequency factors",
                "RoPE の周波数の係数の個数が不正です",
            )));
        }
        if self.layers.is_empty() {
            return Err(Error::format(pick("there are no layers", "層がありません")));
        }
        if self.layers.iter().any(|l| l.window == Some(0)) {
            return Err(Error::format(pick(
                "the sliding window is 0",
                "sliding window が 0 です",
            )));
        }
        let f = &self.factors;
        if f.temperature
            .is_some_and(|(b, n)| !(b.is_finite() && b > 0.0 && n > 0))
        {
            return Err(Error::format(pick(
                "the attention temperature is out of range",
                "Attention の温度が範囲外です",
            )));
        }
        let positive = [
            self.norm_eps,
            self.post_norm_eps,
            self.logit_scale,
            f.embedding,
            f.residual,
            f.attention.unwrap_or(1.0),
            f.rope,
        ];
        let bases = self.layers.iter().filter_map(|l| l.rope_theta);
        if positive
            .into_iter()
            .chain(self.logit_softcap)
            .chain(bases)
            .chain(self.rope_factors.iter().copied())
            .any(|x| !(x.is_finite() && x > 0.0))
        {
            return Err(Error::format(pick(
                "the normalization, logit and RoPE coefficients must be positive",
                "正規化、ロジット、RoPE の係数は正の値である必要があります",
            )));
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

    /// その層(層によらないものは `None`)に、その役割のテンソルがあるか。
    pub fn has(&self, kind: TensorKind, layer: Option<u32>) -> bool {
        use TensorKind::*;
        let s = &self.structure;
        let config = layer.map(|l| self.layers.get(l as usize));
        let linear = match config {
            None => return !kind.per_layer(),
            Some(None) => return false,
            Some(Some(l)) => l.linear,
        };
        if !kind.per_layer() || (linear && kind.is_softmax()) || (!linear && kind.is_linear()) {
            return false;
        }
        match kind {
            AttnGate => s.attn_gate,
            AttnQNorm | AttnKNorm => s.qk_norm,
            AttnPostNorm | FfnPostNorm => s.post_norm,
            AttnNorm | FfnNorm => s.pre_norm,
            AttnQBias | AttnKBias | AttnVBias => s.qkv_bias,
            _ => true,
        }
    }

    /// テンソルの (行数, 列数)。ベクトルは 1 行とする。
    pub fn shape(&self, kind: TensorKind) -> (u32, u32) {
        use TensorKind::*;
        let (d, ff) = (self.d_model, self.d_ff);
        let l = self.linear.unwrap_or(LinearConfig {
            heads: 0,
            key_heads: 0,
            kernel: 0,
        });
        match kind {
            LinearIn => (l.channels() + l.width(), d),
            LinearCtl => (2 * l.heads, d),
            LinearConv => (l.channels(), l.kernel),
            LinearDecay | LinearBias => (1, l.heads),
            LinearNorm => (1, LinearConfig::HEAD_DIM),
            LinearOut => (d, l.width()),
            TokenEmbd | Output => (self.vocab, d),
            OutputNorm | AttnNorm | AttnPostNorm | FfnNorm | FfnPostNorm => (1, d),
            AttnQNorm if self.structure.wide_qk_norm => (1, self.q_dim()),
            AttnKNorm if self.structure.wide_qk_norm => (1, self.kv_dim()),
            AttnQNorm | AttnKNorm => (1, self.head_dim),
            AttnQBias => (1, self.q_dim()),
            AttnKBias | AttnVBias => (1, self.kv_dim()),
            AttnQ | AttnGate => (self.q_dim(), d),
            AttnK | AttnV => (self.kv_dim(), d),
            AttnOutput => (d, self.q_dim()),
            FfnGate | FfnUp => (ff, d),
            FfnDown => (d, ff),
        }
    }
}

/// ドラフターの設定。MTP では、`rank` から `mask_token` までと `target_layers` を使わない。
///
/// Phase 1 で変換した `.dnst` には一部の値がなく、0 になる。その場合はドラフターを使わずに動く。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DraftConfig {
    pub kind: Drafter,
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
            return Err(Error::unsupported(tr!(
                "drafter structure {arch}",
                "ドラフターの構造 {arch}"
            )));
        }
        let n = |k: &str| m.u32(&format!("dflash.{k}"));
        if n("attention.value_length")? != n("attention.key_length")? {
            return Err(Error::unsupported(pick(
                "a drafter whose K and V have different head dimensions",
                "K と V でヘッドの次元が異なるドラフター",
            )));
        }
        let vocab = match m.get("tokenizer.ggml.tokens") {
            Some(crate::Value::Array(a)) => a.len() as u32,
            _ => {
                return Err(Error::format(pick(
                    "the drafter has no vocabulary",
                    "ドラフターに語彙がありません",
                )));
            }
        };
        Ok(Self {
            kind: Drafter::Dflash2,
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

    /// 本体に付属する MTP。大きさは本体の層と同じ。
    pub fn mtp(c: &ModelConfig) -> Self {
        Self {
            kind: Drafter::Mtp,
            n_layer: 1,
            d_model: c.d_model,
            d_ff: c.d_ff,
            n_head: c.n_head,
            n_kv_head: c.n_kv_head,
            head_dim: c.head_dim,
            vocab: c.vocab,
            block: 9,
            top_k: 8,
            rope_theta: c.layers.iter().find_map(|l| l.rope_theta).unwrap_or(0.0),
            norm_eps: c.norm_eps,
            ..Self::default()
        }
    }

    /// 本体と組み合わせて計算できるかを確かめる。
    pub fn check_target(&self, c: &ModelConfig) -> Result<()> {
        let no = |m: String| Err(Error::Unsupported(m));
        if self.kind == Drafter::Mtp {
            // 本体の最後の特徴を、線形 Attention の状態と一緒に系列ごとに持つ
            let same = Self {
                block: self.block,
                top_k: self.top_k,
                ..Self::mtp(c)
            };
            let ok = *self == same
                && c.linear.is_some()
                && c.structure.attn_gate
                && c.structure.qk_norm
                && !c.structure.post_norm
                && self.rope_theta > 0.0
                && (2..=17).contains(&self.block)
                && (1..=64).contains(&self.top_k);
            return match ok {
                true => Ok(()),
                false => no(pick("MTP for this architecture", "この構造の MTP").into()),
            };
        }
        if self.rank == 0 || self.rope_theta <= 0.0 {
            return no(pick(
                "a drafter converted to an old format. Convert it again with densil convert",
                "古い形式で変換したドラフター。densil convert で変換し直してください",
            )
            .into());
        }
        for (what, a, b) in [
            (pick("hidden size", "隠れ層の次元"), self.d_model, c.d_model),
            (pick("vocabulary size", "語彙数"), self.vocab, c.vocab),
            (pick("head dimension", "ヘッドの次元"), self.head_dim, 128),
        ] {
            if a != b {
                return no(tr!(
                    "a drafter whose {what} is {a} (this model needs {b})",
                    "ドラフターの{what} {a}({b} だけに対応)の組み合わせ"
                ));
            }
        }
        if let Some(l) = self.target_layers.iter().find(|&&l| l >= c.n_layer()) {
            return no(tr!(
                "a drafter that refers to layer {l}, which the main model does not have",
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
            no(tr!(
                "drafter settings {self:?}",
                "ドラフターの設定 {self:?}"
            ))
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
            OutputNorm | FeatureNorm | AttnNorm | FfnNorm | MtpEmbedNorm | MtpHiddenNorm => (1, d),
            MtpIn => (d, 2 * d),
            FeatureProj => (d, self.target_layers.len() as u32 * d),
            SelectorHidden => (self.rank, d),
            SelectorPrev | SelectorNext => (self.vocab, self.rank),
            AttnQ | AttnGate => (q, d),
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
            .map(|k| c.has(k, Some(0)))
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
    fn reads_the_factors_of_granite_and_mistral3() {
        let f = Value::F64;
        let mut more = vec![
            ("logit_scale", f(16.0)),
            ("embedding_scale", f(12.0)),
            ("residual_scale", f(0.22)),
            ("attention.scale", f(0.0078125)),
        ];
        let g = other("granite", &more).unwrap();
        assert_eq!((g.logit_scale, g.factors.embedding), (0.0625, 12.0));
        assert_eq!(g.factors.attention, Some(0.0078125));
        more[2].1 = f(-1.0);
        assert!(matches!(other("granite", &more), Err(Error::Format(_))));

        // Ministral 3 と同じ補正。短い周期は変わらず、長い周期は 16 倍になる
        let m = [
            ("rope.scaling.type", Value::Str("yarn".into())),
            ("rope.scaling.factor", f(16.0)),
            ("rope.scaling.original_context_length", Value::U64(16384)),
            ("rope.scaling.yarn_log_multiplier", f(1.0)),
            ("attention.temperature_scale", f(0.1)),
        ];
        let c = other("mistral3", &m).unwrap();
        assert_eq!(c.factors.temperature, Some((0.1, 16384)));
        assert_eq!(c.factors.rope, 1.0);
        assert_eq!((c.rope_factors[0], c.rope_factors[63]), (1.0, 16.0));
        assert!(c.rope_factors.is_sorted() && c.rope_factors.len() == 64);
        let c = other("mistral3", &m[..3]).unwrap();
        assert!((c.factors.rope - 1.277_259).abs() < 1e-6);
        assert!(other("qwen3", &m).is_err());
    }

    #[test]
    fn reads_the_layers_of_olmo_and_exaone() {
        let w = [("attention.sliding_window", Value::U64(4096))];
        let more = [w.as_slice(), &[("block_count", Value::U64(5))]].concat();
        let kinds = |arch: &str| -> Vec<_> {
            let c = other(arch, &more).unwrap();
            let l = c.layers.iter();
            l.map(|l| (l.window.is_some(), l.rope_theta.is_some()))
                .collect()
        };
        let (local, all, still) = ((true, true), (false, true), (false, false));
        assert_eq!(kinds(OLMO2), [local, local, local, all, local]);
        assert_eq!(kinds(EXAONE4), [local, local, local, still, local]);
        let c = other(OLMO2, &w).unwrap();
        use TensorKind::*;
        assert!(!c.has(AttnNorm, Some(0)) && c.has(AttnPostNorm, Some(0)));
        assert_eq!(c.shape(AttnQNorm), (1, 4096));
        assert_eq!(c.shape(AttnKNorm), (1, 1024));
        let q = other("qwen2", &[]).unwrap();
        assert!(q.has(AttnVBias, Some(0)) && !c.has(AttnVBias, Some(0)));
        assert_eq!(q.shape(AttnVBias), (1, 1024));
        assert_eq!(q.layers[0].window, Some(LayerConfig::WHOLE));
        assert_eq!(q.layers[0].rope_theta, Some(1e6));
    }

    /// Qwen3.8-27B の GGUF と同じ設定。
    #[test]
    fn reads_the_hybrid_layers_of_qwen35() {
        let n = Value::U64;
        let mut more = vec![
            ("block_count", n(9)),
            ("nextn_predict_layers", n(1)),
            ("full_attention_interval", n(4)),
            ("embedding_length", n(5120)),
            ("feed_forward_length", n(17408)),
            ("attention.head_count", n(24)),
            ("attention.head_count_kv", n(4)),
            ("attention.key_length", n(256)),
            ("attention.value_length", n(256)),
            ("rope.dimension_count", n(64)),
            ("ssm.conv_kernel", n(4)),
            ("ssm.state_size", n(128)),
            ("ssm.group_count", n(16)),
            ("ssm.time_step_rank", n(48)),
            ("ssm.inner_size", n(6144)),
        ];
        let c = other(QWEN35, &more).unwrap();
        let kinds: Vec<_> = c.layers.iter().map(|l| l.linear).collect();
        assert_eq!(kinds, [true, true, true, false].repeat(2));
        assert_eq!(
            (c.layers[0].rope_theta, c.layers[3].rope_theta),
            (None, Some(1e6))
        );
        assert_eq!(
            (c.head_dim, c.rope_dims, c.q_dim(), c.kv_dim()),
            (256, Some(64), 6144, 1024)
        );
        assert_eq!(c.shape(TensorKind::LinearIn), (16384, 5120));
        assert_eq!(c.shape(TensorKind::LinearCtl), (96, 5120));
        assert_eq!(c.shape(TensorKind::LinearConv), (10240, 4));
        use TensorKind::*;
        assert!(c.has(LinearIn, Some(0)) && !c.has(LinearIn, Some(3)) && !c.has(LinearIn, None));
        assert!(c.has(AttnGate, Some(3)) && !c.has(AttnGate, Some(0)) && !c.has(AttnGate, Some(8)));
        assert!(c.has(FfnUp, Some(0)) && c.has(Output, None) && !c.has(AttnPostNorm, Some(0)));
        let list = [false, true, true, true, true, true, true, true, false];
        more.push((
            "attention.recurrent_layers",
            Value::Array(list.map(Value::Bool).to_vec()),
        ));
        assert!(!other(QWEN35, &more).unwrap().layers[0].linear);
        more.push(("ssm.state_size", n(64)));
        assert!(matches!(other(QWEN35, &more), Err(Error::Unsupported(_))));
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
                "K and V",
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
            kind: Drafter::Dflash2,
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
        assert!(e.contains("Convert it again"), "{e}");
    }
}

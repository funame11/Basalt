use serde::{Deserialize, Serialize};

/// 量子化の単位。1 群 = 256 要素。
pub const GROUP: usize = 256;

/// 重みの格納形式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Encoding {
    F32,
    F16,
    Bf16,
    /// 群ごとに係数を 1 組だけ持つ INT4(4.156 bit)。並びは docs/FORMAT.md にある。
    Int4Group,
    /// ggml の Q4_K(4.5 bit)。
    Q4K,
    /// ggml の Q6_K(6.5625 bit)。
    Q6K,
}

impl Encoding {
    /// `cols` 要素の行が `rows` 行あるときのバイト数。桁あふれか、端数が出る寸法なら `None`。
    pub fn bytes(self, rows: usize, cols: usize) -> Option<usize> {
        let n = rows.checked_mul(cols)?;
        let grouped = |b: usize| {
            cols.is_multiple_of(GROUP)
                .then(|| (n / GROUP).checked_mul(b))
                .flatten()
        };
        match self {
            Self::F32 => n.checked_mul(4),
            Self::F16 | Self::Bf16 => n.checked_mul(2),
            Self::Int4Group => grouped(133),
            Self::Q4K => grouped(144),
            Self::Q6K => grouped(210),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::Int4Group => "INT4_G256",
            Self::Q4K => "Q4_K",
            Self::Q6K => "Q6_K",
        }
    }
}

/// 本体のテンソルの役割。値は C ABI と共有する(docs/ABI.md)。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u32)]
pub enum TensorKind {
    TokenEmbd = 0,
    OutputNorm = 1,
    Output = 2,
    AttnNorm = 3,
    AttnQ = 4,
    AttnK = 5,
    AttnV = 6,
    AttnGate = 7,
    AttnOutput = 8,
    AttnQNorm = 9,
    AttnKNorm = 10,
    AttnPostNorm = 11,
    FfnNorm = 12,
    FfnGate = 13,
    FfnUp = 14,
    FfnDown = 15,
    FfnPostNorm = 16,
}

impl TensorKind {
    pub const ALL: [Self; 17] = [
        Self::TokenEmbd,
        Self::OutputNorm,
        Self::Output,
        Self::AttnNorm,
        Self::AttnQ,
        Self::AttnK,
        Self::AttnV,
        Self::AttnGate,
        Self::AttnOutput,
        Self::AttnQNorm,
        Self::AttnKNorm,
        Self::AttnPostNorm,
        Self::FfnNorm,
        Self::FfnGate,
        Self::FfnUp,
        Self::FfnDown,
        Self::FfnPostNorm,
    ];

    pub fn per_layer(self) -> bool {
        !matches!(self, Self::TokenEmbd | Self::OutputNorm | Self::Output)
    }

    pub fn is_ffn_weight(self) -> bool {
        matches!(self, Self::FfnGate | Self::FfnUp | Self::FfnDown)
    }

    /// 内部名。GGUF の名前と同じにする。
    pub fn stem(self) -> &'static str {
        match self {
            Self::TokenEmbd => "token_embd",
            Self::OutputNorm => "output_norm",
            Self::Output => "output",
            Self::AttnNorm => "attn_norm",
            Self::AttnQ => "attn_q",
            Self::AttnK => "attn_k",
            Self::AttnV => "attn_v",
            Self::AttnGate => "attn_gate",
            Self::AttnOutput => "attn_output",
            Self::AttnQNorm => "attn_q_norm",
            Self::AttnKNorm => "attn_k_norm",
            Self::AttnPostNorm => "post_attention_norm",
            Self::FfnNorm => "ffn_norm",
            Self::FfnGate => "ffn_gate",
            Self::FfnUp => "ffn_up",
            Self::FfnDown => "ffn_down",
            Self::FfnPostNorm => "post_ffw_norm",
        }
    }
}

/// 本体のどの層の、どのテンソルか。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TensorRole {
    pub kind: TensorKind,
    pub layer: Option<u32>,
}

impl TensorRole {
    pub fn name(self) -> String {
        match self.layer {
            Some(l) => format!("blk.{l}.{}.weight", self.kind.stem()),
            None => format!("{}.weight", self.kind.stem()),
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        let stem = name.strip_suffix(".weight")?;
        let (layer, stem) = match stem.strip_prefix("blk.") {
            Some(rest) => {
                let (l, s) = rest.split_once('.')?;
                (Some(l.parse().ok()?), s)
            }
            None => (None, stem),
        };
        let kind = TensorKind::ALL.into_iter().find(|k| k.stem() == stem)?;
        (kind.per_layer() == layer.is_some()).then_some(Self { kind, layer })
    }
}

/// ドラフターのテンソルの役割。値は C ABI と共有し、本体と同じ役割には同じ値を使う。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum DraftKind {
    OutputNorm = 1,
    AttnNorm = 3,
    AttnQ = 4,
    AttnK = 5,
    AttnV = 6,
    AttnOutput = 8,
    AttnQNorm = 9,
    AttnKNorm = 10,
    FfnNorm = 12,
    FfnGate = 13,
    FfnUp = 14,
    FfnDown = 15,
    /// 本体の中間特徴をまとめる行列。
    FeatureProj = 17,
    FeatureNorm = 18,
    SelectorHidden = 19,
    SelectorPrev = 20,
    SelectorNext = 21,
    AttnConvBase = 22,
    AttnConvProj = 23,
    FfnConvBase = 24,
    FfnConvProj = 25,
}

impl DraftKind {
    /// 役割と、GGUF での名前。`blk.` で始まる層番号は含まない。
    pub const ALL: [(Self, &str); 21] = [
        (Self::OutputNorm, "output_norm.weight"),
        (Self::FeatureProj, "fc.weight"),
        (Self::FeatureNorm, "enc.output_norm.weight"),
        (Self::SelectorHidden, "selector_hidden.weight"),
        (Self::SelectorPrev, "selector_predecessor.weight"),
        (Self::SelectorNext, "selector_successor.weight"),
        (Self::AttnNorm, "attn_norm.weight"),
        (Self::AttnQ, "attn_q.weight"),
        (Self::AttnK, "attn_k.weight"),
        (Self::AttnV, "attn_v.weight"),
        (Self::AttnOutput, "attn_output.weight"),
        (Self::AttnQNorm, "attn_q_norm.weight"),
        (Self::AttnKNorm, "attn_k_norm.weight"),
        (Self::AttnConvBase, "attn_conv_base"),
        (Self::AttnConvProj, "attn_conv_proj.weight"),
        (Self::FfnNorm, "ffn_norm.weight"),
        (Self::FfnGate, "ffn_gate.weight"),
        (Self::FfnUp, "ffn_up.weight"),
        (Self::FfnDown, "ffn_down.weight"),
        (Self::FfnConvBase, "ffn_conv_base"),
        (Self::FfnConvProj, "ffn_conv_proj.weight"),
    ];

    pub fn per_layer(self) -> bool {
        use DraftKind::*;
        !matches!(
            self,
            OutputNorm | FeatureProj | FeatureNorm | SelectorHidden | SelectorPrev | SelectorNext
        )
    }

    /// 候補を選ぶ表。行参照するだけなので RAM に置く。
    pub fn in_ram(self) -> bool {
        matches!(self, Self::SelectorPrev | Self::SelectorNext)
    }

    /// 名前から、役割と層番号を求める。
    pub fn parse(name: &str) -> Option<(Self, Option<u32>)> {
        let (layer, stem) = match name.strip_prefix("blk.") {
            Some(rest) => {
                let (l, s) = rest.split_once('.')?;
                (Some(l.parse().ok()?), s)
            }
            None => (None, name),
        };
        let kind = Self::ALL.iter().find(|k| k.1 == stem)?.0;
        (kind.per_layer() == layer.is_some()).then_some((kind, layer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for kind in TensorKind::ALL {
            let r = TensorRole {
                kind,
                layer: kind.per_layer().then_some(17),
            };
            assert_eq!(TensorRole::parse(&r.name()), Some(r));
        }
        for bad in [
            "blk.0.output.weight",
            "attn_q.weight",
            "blk.x.attn_q.weight",
            "blk.0.attn_q.bias",
            "",
        ] {
            assert_eq!(TensorRole::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn drafter_names() {
        let p = DraftKind::parse;
        assert_eq!(p("fc.weight"), Some((DraftKind::FeatureProj, None)));
        assert_eq!(
            p("blk.4.attn_conv_base"),
            Some((DraftKind::AttnConvBase, Some(4)))
        );
        for bad in ["attn_q.weight", "blk.1.fc.weight", "blk.0.attn_gate.weight"] {
            assert_eq!(p(bad), None, "{bad}");
        }
        // 本体と同じ名前の役割は、値も同じ
        for (k, name) in DraftKind::ALL {
            let same = TensorKind::ALL
                .into_iter()
                .find(|t| name.strip_suffix(".weight") == Some(t.stem()));
            assert!(same.is_none_or(|t| t as u32 == k as u32), "{name}");
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(Encoding::Int4Group.bytes(2, 512), Some(532));
        assert_eq!(Encoding::Q4K.bytes(1, 256), Some(144));
        assert_eq!(Encoding::Q6K.bytes(1, 256), Some(210));
        assert_eq!(Encoding::Q4K.bytes(1, 255), None);
        assert_eq!(Encoding::F32.bytes(usize::MAX, 2), None);
    }
}

use serde::{Deserialize, Serialize};

/// 量子化の単位。1 群 = 256 要素。
pub const GROUP: usize = 256;

/// 重みの格納形式。値は C ABI と共有する(`DENSIL_ENC_*`)。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u32)]
pub enum Encoding {
    F32 = 0,
    F16 = 5,
    Bf16 = 2,
    /// 群ごとに係数を 1 組だけ持つ INT4(4.156 bit)。並びは docs/FORMAT.md にある。
    Int4Group = 1,
    // ここから下は ggml と同じ並び
    Q2K = 6,
    Q3K = 7,
    Q4K = 3,
    Q5K = 8,
    Q6K = 4,
    #[serde(rename = "q8_0")]
    Q80 = 9,
    Iq1S = 10,
    Iq1M = 11,
    Iq2Xxs = 12,
    Iq2Xs = 13,
    Iq2S = 14,
    Iq3Xxs = 15,
    Iq3S = 16,
    Iq4Xs = 17,
    Iq4Nl = 18,
    #[serde(rename = "q2_0")]
    Q20 = 19,
    #[serde(rename = "q4_0")]
    Q40 = 20,
    #[serde(rename = "q4_1")]
    Q41 = 21,
    #[serde(rename = "q5_0")]
    Q50 = 22,
    #[serde(rename = "q5_1")]
    Q51 = 23,
    Mxfp4 = 24,
    Nvfp4 = 25,
}

impl Encoding {
    pub const ALL: [Self; 26] = [
        Self::F32,
        Self::Int4Group,
        Self::Bf16,
        Self::Q4K,
        Self::Q6K,
        Self::F16,
        Self::Q2K,
        Self::Q3K,
        Self::Q5K,
        Self::Q80,
        Self::Iq1S,
        Self::Iq1M,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq2S,
        Self::Iq3Xxs,
        Self::Iq3S,
        Self::Iq4Xs,
        Self::Iq4Nl,
        Self::Q20,
        Self::Q40,
        Self::Q41,
        Self::Q50,
        Self::Q51,
        Self::Mxfp4,
        Self::Nvfp4,
    ];

    /// `cols` 要素の行が `rows` 行あるときのバイト数。桁あふれか、端数が出る寸法なら `None`。
    pub fn bytes(self, rows: usize, cols: usize) -> Option<usize> {
        let (elements, bytes) = self.block();
        let n = rows.checked_mul(cols)?;
        (cols.is_multiple_of(elements)).then(|| (n / elements).checked_mul(bytes))?
    }

    /// 1 ブロックの要素数とバイト数。
    fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Int4Group => (GROUP, 133),
            Self::Q2K => (GROUP, 84),
            Self::Q3K => (GROUP, 110),
            Self::Q4K => (GROUP, 144),
            Self::Q5K => (GROUP, 176),
            Self::Q6K => (GROUP, 210),
            Self::Q80 => (32, 34),
            Self::Iq1S => (GROUP, 50),
            Self::Iq1M => (GROUP, 56),
            Self::Iq2Xxs => (GROUP, 66),
            Self::Iq2Xs => (GROUP, 74),
            Self::Iq2S => (GROUP, 82),
            Self::Iq3Xxs => (GROUP, 98),
            Self::Iq3S => (GROUP, 110),
            Self::Iq4Xs => (GROUP, 136),
            Self::Iq4Nl => (32, 18),
            Self::Q20 => (64, 18),
            Self::Q40 => (32, 18),
            Self::Q41 => (32, 20),
            Self::Q50 => (32, 22),
            Self::Q51 => (32, 24),
            Self::Mxfp4 => (32, 17),
            Self::Nvfp4 => (64, 36),
        }
    }

    /// 量子化された形式か。計算エンジンは、どれもそのままの精度で行列積を計算できる。
    pub fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::Bf16)
    }

    /// GPU での計算に、活性値の 32 要素ごとの和を使うか(`engine/src/common.hpp` の `uses_sub`)。
    pub fn uses_sums(self) -> bool {
        use Encoding::*;
        matches!(self, Q4K | Q5K | Q20 | Iq1S | Q40 | Q41 | Q50 | Q51)
    }

    /// CPU と内蔵 GPU が計算するときのバイト数。復元の重い形式は、値を変えずに開いて置く
    /// (`engine/src/common.hpp` の `ram_form`)。
    pub fn ram_bytes(self, rows: usize, cols: usize) -> Option<usize> {
        let group = match self {
            Self::F32 | Self::F16 | Self::Bf16 | Self::Int4Group | Self::Q4K => {
                return self.bytes(rows, cols);
            }
            Self::Q2K => 168,
            Self::Q5K => 296,
            Self::Q6K => 276,
            Self::Q80 | Self::Q50 => 288,
            Self::Q51 => 320,
            Self::Q41 => 192,
            Self::Iq4Nl | Self::Q20 | Self::Q40 | Self::Mxfp4 | Self::Nvfp4 => 160,
            _ => 148,
        };
        (rows.checked_mul(cols)? / GROUP).checked_mul(group)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::Int4Group => "INT4_G256",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q80 => "Q8_0",
            Self::Iq1S => "IQ1_S",
            Self::Iq1M => "IQ1_M",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq2S => "IQ2_S",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq3S => "IQ3_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::Iq4Nl => "IQ4_NL",
            Self::Q20 => "Q2_0",
            Self::Q40 => "Q4_0",
            Self::Q41 => "Q4_1",
            Self::Q50 => "Q5_0",
            Self::Q51 => "Q5_1",
            Self::Mxfp4 => "MXFP4",
            Self::Nvfp4 => "NVFP4",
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
    // 17〜25 はドラフターだけにある([`DraftKind`])
    /// 線形 Attention の Q、K、V と、出力のゲート。
    LinearIn = 26,
    /// 線形 Attention の β と α。
    LinearCtl = 27,
    LinearConv = 28,
    LinearDecay = 29,
    LinearBias = 30,
    LinearNorm = 31,
    LinearOut = 32,
    /// Q、K、V に足す値。
    AttnQBias = 33,
    AttnKBias = 34,
    AttnVBias = 35,
}

impl TensorKind {
    /// 層ごとの、量子化して計算する大きな行列か。
    pub fn is_matrix(self) -> bool {
        use TensorKind::*;
        self.is_ffn_weight()
            || matches!(
                self,
                AttnQ | AttnK | AttnV | AttnGate | AttnOutput | LinearIn | LinearOut
            )
    }

    pub const ALL: [Self; 27] = [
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
        Self::AttnQBias,
        Self::AttnKBias,
        Self::AttnVBias,
        Self::FfnNorm,
        Self::FfnGate,
        Self::FfnUp,
        Self::FfnDown,
        Self::FfnPostNorm,
        Self::LinearIn,
        Self::LinearCtl,
        Self::LinearConv,
        Self::LinearDecay,
        Self::LinearBias,
        Self::LinearNorm,
        Self::LinearOut,
    ];

    pub fn per_layer(self) -> bool {
        !matches!(self, Self::TokenEmbd | Self::OutputNorm | Self::Output)
    }

    pub fn is_ffn_weight(self) -> bool {
        matches!(self, Self::FfnGate | Self::FfnUp | Self::FfnDown)
    }

    /// 線形 Attention の層だけにあるか。
    pub fn is_linear(self) -> bool {
        (Self::LinearIn as u32..=Self::LinearOut as u32).contains(&(self as u32))
    }

    /// 通常の Attention の層だけにあるか。
    pub fn is_softmax(self) -> bool {
        use TensorKind::*;
        matches!(
            self,
            AttnQ
                | AttnK
                | AttnV
                | AttnGate
                | AttnOutput
                | AttnQNorm
                | AttnKNorm
                | AttnQBias
                | AttnKBias
                | AttnVBias
        )
    }

    /// 内部名。GGUF の名前と同じにする。違う名前の構造は、変換するときに読み替える。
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
            Self::LinearIn => "attn_qkv_gate",
            Self::LinearCtl => "ssm_beta_alpha",
            Self::LinearConv => "ssm_conv1d",
            Self::LinearDecay => "ssm_a",
            Self::LinearBias => "ssm_dt",
            Self::LinearNorm => "ssm_norm",
            Self::LinearOut => "ssm_out",
            Self::AttnQBias => "attn_q",
            Self::AttnKBias => "attn_k",
            Self::AttnVBias => "attn_v",
        }
    }

    /// 内部名の最後に付ける語。
    pub fn suffix(self) -> &'static str {
        match self {
            Self::AttnQBias | Self::AttnKBias | Self::AttnVBias => "bias",
            _ => "weight",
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
            Some(l) => format!("blk.{l}.{}.{}", self.kind.stem(), self.kind.suffix()),
            None => format!("{}.{}", self.kind.stem(), self.kind.suffix()),
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        let (stem, suffix) = name.rsplit_once('.')?;
        let (layer, stem) = match stem.strip_prefix("blk.") {
            Some(rest) => {
                let (l, s) = rest.split_once('.')?;
                (Some(l.parse().ok()?), s)
            }
            None => (None, stem),
        };
        let kind = TensorKind::ALL
            .into_iter()
            .find(|k| k.stem() == stem && k.suffix() == suffix)?;
        (kind.per_layer() == layer.is_some()).then_some(Self { kind, layer })
    }
}

/// 続きの候補を出すモデルの種類。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u32)]
pub enum Drafter {
    /// 本体とは別に配布される、専用のドラフター。続きを一度に出す。
    #[default]
    Dflash2 = 0,
    /// 本体に付属する 1 層。続きを 1 つずつ出す。
    Mtp = 1,
    /// 本体の KV を読む小さな数層。本体とは別のファイルで配布される、Gemma 4 の MTP。
    Assistant = 2,
}

impl Drafter {
    /// 続きを 1 つずつ出すか。
    pub fn chain(self) -> bool {
        self != Self::Dflash2
    }
}

/// ドラフターのテンソルの役割。値は C ABI と共有し、本体と同じ役割には同じ値を使う。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum DraftKind {
    OutputNorm = 1,
    /// 自分の出力ヘッド。`Drafter::Assistant` だけにある。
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
    /// 次のトークンの埋め込みと、本体の最後の特徴を 1 つにまとめる行列。
    MtpIn = 36,
    MtpEmbedNorm = 37,
    MtpHiddenNorm = 38,
    /// 次の候補に渡す特徴を、本体の幅に戻す行列。
    MtpOut = 39,
}

impl DraftKind {
    /// 役割と、GGUF での名前。`blk.` で始まる層番号は含まない。
    pub const ALL: [(Self, &str); 29] = [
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
        (Self::AttnGate, "attn_gate.weight"),
        (Self::MtpIn, "nextn.eh_proj.weight"),
        (Self::MtpEmbedNorm, "nextn.enorm.weight"),
        (Self::MtpHiddenNorm, "nextn.hnorm.weight"),
        (Self::MtpOut, "nextn.post_projection.weight"),
        (Self::Output, "output.weight"),
        (Self::AttnPostNorm, "post_attention_norm.weight"),
        (Self::FfnPostNorm, "post_ffw_norm.weight"),
    ];

    /// `d` にあるテンソルか。
    pub fn is_in(self, d: Drafter) -> bool {
        use DraftKind::*;
        match self {
            OutputNorm | AttnNorm | AttnQ | AttnOutput | AttnQNorm | FfnNorm | FfnGate | FfnUp
            | FfnDown => true,
            AttnK | AttnV | AttnKNorm => d != Drafter::Assistant,
            MtpIn => d.chain(),
            AttnGate | MtpEmbedNorm | MtpHiddenNorm => d == Drafter::Mtp,
            Output | AttnPostNorm | FfnPostNorm | MtpOut => d == Drafter::Assistant,
            _ => d == Drafter::Dflash2,
        }
    }

    pub fn per_layer(self) -> bool {
        use DraftKind::*;
        !matches!(
            self,
            OutputNorm
                | Output
                | FeatureProj
                | FeatureNorm
                | SelectorHidden
                | SelectorPrev
                | SelectorNext
                | MtpIn
                | MtpEmbedNorm
                | MtpHiddenNorm
                | MtpOut
        )
    }

    /// 候補を選ぶ表。行参照するだけなので RAM に置く。
    pub fn in_ram(self) -> bool {
        matches!(self, Self::SelectorPrev | Self::SelectorNext)
    }

    /// 量子化して計算する行列か。残りは、ベクトルか、精度を落とさない小さな行列。
    pub fn is_matrix(self) -> bool {
        use DraftKind::*;
        matches!(
            self,
            FeatureProj
                | Output
                | MtpIn
                | MtpOut
                | AttnQ
                | AttnK
                | AttnV
                | AttnGate
                | AttnOutput
                | FfnGate
                | FfnUp
                | FfnDown
        )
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
            "blk.0.ffn_up.bias",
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
        for bad in [
            "attn_q.weight",
            "blk.1.fc.weight",
            "blk.0.nextn.enorm.weight",
        ] {
            assert_eq!(p(bad), None, "{bad}");
        }
        // 本体と同じ名前の役割は、値も同じ
        for (k, name) in DraftKind::ALL {
            let same = TensorKind::ALL
                .into_iter()
                .find(|t| name.strip_suffix(".weight") == Some(t.stem()));
            assert!(same.is_none_or(|t| t as u32 == k as u32), "{name}");
            let all = [Drafter::Dflash2, Drafter::Mtp, Drafter::Assistant];
            assert!(all.into_iter().any(|d| k.is_in(d)), "{name}");
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(Encoding::Int4Group.bytes(2, 512), Some(532));
        assert_eq!(Encoding::Q4K.bytes(1, 256), Some(144));
        assert_eq!(Encoding::Q6K.bytes(1, 256), Some(210));
        assert_eq!(Encoding::Q4K.bytes(1, 255), None);
        assert_eq!(Encoding::Q4K.ram_bytes(1, 256), Some(144));
        assert_eq!(Encoding::Q6K.ram_bytes(2, 512), Some(4 * 276));
        assert_eq!(Encoding::Q80.bytes(2, 64), Some(136));
        assert_eq!(Encoding::Q80.bytes(1, 33), None);
        assert_eq!(Encoding::Iq3S.bytes(3, 256), Some(330));
        assert_eq!(Encoding::Q20.bytes(1, 128), Some(36));
        assert_eq!(Encoding::F32.bytes(usize::MAX, 2), None);
    }
}

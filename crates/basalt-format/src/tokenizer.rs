//! モデルファイルから取り出したトークナイザの定義。解釈は basalt-text が行う。

use basalt_core::{Error, Meta, Result, Value};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TokenizerSpec {
    /// 分割規則の名前(GGUF の `tokenizer.ggml.pre`)。
    pub pre: String,
    pub tokens: Vec<String>,
    /// ggml のトークン種別(1 = 通常、3 = 制御、4 = 利用者定義)。
    pub types: Vec<u32>,
    pub merges: Vec<String>,
    pub bos: Option<u32>,
    /// 生成を止めるトークン。
    pub stops: Vec<u32>,
    pub add_bos: bool,
    pub chat_template: Option<String>,
    /// Hugging Face の `tokenizer.json`。ある場合は、上の語彙の代わりに使う。
    pub hf_json: Option<String>,
}

impl TokenizerSpec {
    pub fn from_meta(m: &Meta) -> Result<Self> {
        let model = m.str("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(Error::unsupported(format!(
                "トークナイザ {model}(BPE だけに対応)"
            )));
        }
        let tokens = m.strings("tokenizer.ggml.tokens")?;
        let types = m.u32s("tokenizer.ggml.token_type")?;
        if types.len() != tokens.len() {
            return Err(Error::format("トークンの数と種別の数が一致しません"));
        }
        let id = |k: &str| -> Result<Option<u32>> {
            let v = m.u32_opt(&format!("tokenizer.ggml.{k}"))?;
            match v {
                Some(i) if i as usize >= tokens.len() => {
                    Err(Error::format(format!("{k} = {i} が語彙の範囲外です")))
                }
                v => Ok(v),
            }
        };
        let mut stops: Vec<u32> = [id("eos_token_id")?, id("eot_token_id")?]
            .into_iter()
            .flatten()
            .collect();
        stops.dedup();
        let bos = id("bos_token_id")?;
        Ok(Self {
            pre: m.str("tokenizer.ggml.pre")?.to_owned(),
            merges: m.strings("tokenizer.ggml.merges")?,
            bos,
            stops,
            add_bos: m.bool_opt("tokenizer.ggml.add_bos_token")?.unwrap_or(false),
            chat_template: match m.get("tokenizer.chat_template") {
                Some(Value::Str(s)) => Some(s.clone()),
                _ => None,
            },
            tokens,
            types,
            hf_json: None,
        })
    }
}

//! モデルファイルから取り出したトークナイザの定義。解釈は densil-text が行う。

use densil_core::{Error, Meta, Result, Value, pick, tr};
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
    /// 文字列を NFC(合成済みの形)に正規化してから分割する。
    #[serde(default)]
    pub nfc: bool,
    /// Hugging Face の `tokenizer.json`。ある場合は、上の語彙の代わりに使う。
    pub hf_json: Option<String>,
}

/// ggml のトークン種別のうち、制御トークン。
const CONTROL: u32 = 3;
/// 応答の終わりを示すトークン。
const ENDS: [&str; 7] = [
    "<|eot_id|>",
    "<|eom_id|>",
    "<|im_end|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    // GLM-4 は、次の話者の印を出して終える
    "<|user|>",
    "<|observation|>",
];
/// Llama 3 の分割規則の名前。
pub const LLAMA3: [&str; 3] = ["llama-bpe", "llama3", "llama-v3"];
/// Gemma 4 の語彙。空白を「▁」で表し、語彙にない文字は `<0xE3>` のようなバイトのトークンで書く。
pub const GEMMA4: &str = "gemma4";
/// Mistral の分割規則の名前。
pub const TEKKEN: [&str; 2] = ["tekken", "pixtral"];

impl TokenizerSpec {
    pub fn from_meta(m: &Meta) -> Result<Self> {
        let model = m.str("tokenizer.ggml.model")?;
        if !["gpt2", GEMMA4].contains(&model) {
            return Err(Error::unsupported(tr!(
                "tokenizer {model} (only BPE can be used)",
                "トークナイザ {model}(BPE だけに対応)"
            )));
        }
        let tokens = m.strings("tokenizer.ggml.tokens")?;
        let mut types = m.u32s("tokenizer.ggml.token_type")?;
        if types.len() != tokens.len() {
            return Err(Error::format(pick(
                "the numbers of tokens and token types do not match",
                "トークンの数と種別の数が一致しません",
            )));
        }
        let id = |k: &str| -> Result<Option<u32>> {
            let v = m.u32_opt(&format!("tokenizer.ggml.{k}"))?;
            match v {
                Some(i) if i as usize >= tokens.len() => Err(Error::format(tr!(
                    "{k} = {i} is outside the vocabulary",
                    "{k} = {i} が語彙の範囲外です"
                ))),
                v => Ok(v),
            }
        };
        let mut stops: Vec<u32> = [id("eos_token_id")?, id("eot_token_id")?]
            .into_iter()
            .flatten()
            .collect();
        // eos が 1 つしか書かれていなくても、会話の区切りで止まれるようにする
        for (i, t) in tokens.iter().enumerate() {
            if types[i] == CONTROL && ENDS.contains(&t.as_str()) {
                stops.push(i as u32);
            }
        }
        let bos = id("bos_token_id")?;
        // 分割規則の名前はなく、終わりの印にも制御トークンの種別が付いていない
        let gemma = model == GEMMA4;
        if gemma {
            stops.extend(tokens.iter().enumerate().filter_map(|(i, t)| {
                let end = ["<eos>", "<turn|>", "<|tool_response>"].contains(&t.as_str());
                end.then_some(i as u32)
            }));
            for &s in &stops {
                types[s as usize] = CONTROL;
            }
        }
        let pre = match gemma {
            true => GEMMA4,
            false => m.str("tokenizer.ggml.pre")?,
        };
        let mut seen = std::collections::HashSet::new();
        stops.retain(|&t| seen.insert(t));
        Ok(Self {
            pre: pre.to_owned(),
            merges: m.strings("tokenizer.ggml.merges")?,
            bos,
            stops,
            // 書かれていなければ、llama.cpp と同じく Llama 3 と Mistral の語彙でだけ付ける
            add_bos: m
                .bool_opt("tokenizer.ggml.add_bos_token")?
                .unwrap_or_else(|| LLAMA3.contains(&pre) || TEKKEN.contains(&pre))
                || gemma,
            chat_template: match m.get("tokenizer.chat_template") {
                Some(Value::Str(s)) => Some(s.clone()),
                _ => None,
            },
            tokens,
            types,
            nfc: m
                .bool_opt("tokenizer.ggml.normalizer.nfc")?
                .unwrap_or(pre == "qwen35"),
            hf_json: None,
        })
    }
}

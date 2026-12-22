//! BPE トークナイザ。分割規則は llama.cpp a902b6a89 の `llama-vocab.cpp` に合わせる。

use basalt_core::{Error, Result};
use basalt_format::tokenizer::TokenizerSpec;
use serde_json::{Map, Value, json};
use tokenizers::{DecodeOptions, EncodeOptions};

/// ggml のトークン種別
const CONTROL: u32 = 3;
const USER_DEFINED: u32 = 4;

/// GGUF の分割規則の名前から、正規表現と「語彙に丸ごとある語は結合規則を使わない」設定を得る。
fn pre_tokenizer(name: &str) -> Result<(String, bool)> {
    const CASED: &str = r"[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])*(?:(?=[\p{L}\p{M}])[^A-Z])+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])+(?:(?=[\p{L}\p{M}])[^A-Z])*(?i:'s|'t|'re|'ve|'m|'ll|'d)?";
    const TAIL: &str = r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    match name {
        "inkling2" => Ok((format!("{CASED}{TAIL}"), true)),
        "gpt-4o" | "llama4" => Ok((format!("{CASED}{TAIL}"), false)),
        n => Err(Error::unsupported(format!("トークナイザの分割規則 {n}"))),
    }
}

#[derive(Clone)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    bos: Option<u32>,
    stops: Vec<u32>,
}

fn bad(e: impl std::fmt::Display) -> Error {
    Error::format(format!("トークナイザ: {e}"))
}

impl Tokenizer {
    pub fn new(spec: &TokenizerSpec) -> Result<Self> {
        let text = match &spec.hf_json {
            Some(s) => s.clone(),
            None => to_json(spec)?,
        };
        Ok(Self {
            inner: tokenizers::from_bytes(text.as_bytes()).map_err(bad)?,
            bos: spec.bos,
            stops: spec.stops.clone(),
        })
    }

    /// 文章をトークン列にする。`<|eot|>` のような制御トークンの表記も 1 トークンとして読む。
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let e = self
            .inner
            .encode(text, &EncodeOptions::no_specials())
            .wait()
            .map_err(bad)?;
        Ok(e.first().map_or_else(Vec::new, |e| e.ids().to_vec()))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, &DecodeOptions::keep_specials())
            .map_err(bad)
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn bos(&self) -> Option<u32> {
        self.bos
    }

    pub fn bos_text(&self) -> String {
        self.bos
            .and_then(|b| self.inner.id_to_token(b))
            .unwrap_or_default()
    }

    /// 生成を止めるトークン。
    pub fn stops(&self) -> &[u32] {
        &self.stops
    }

    pub fn decoder(&self) -> Decoder {
        Decoder {
            t: self.clone(),
            ids: Vec::new(),
        }
    }
}

/// 1 トークンずつ文字列にする。文字の途中で切れている間は、そろうまで待つ。
pub struct Decoder {
    t: Tokenizer,
    ids: Vec<u32>,
}

impl Decoder {
    pub fn push(&mut self, id: u32) -> Result<String> {
        self.ids.push(id);
        let s = self.t.decode(&self.ids)?;
        // UTF-8 の 1 文字は最長 4 バイトなので、4 トークンを超えて待つのは壊れた出力だけ
        if s.ends_with('\u{FFFD}') && self.ids.len() < 4 {
            return Ok(String::new());
        }
        self.ids.clear();
        Ok(s)
    }

    /// 残っている分を返す。
    pub fn finish(&mut self) -> Result<String> {
        let ids = std::mem::take(&mut self.ids);
        self.t.decode(&ids)
    }
}

/// GGUF の語彙から、`tokenizer.json`(1.0 形式)と同じ内容を作る。
fn to_json(spec: &TokenizerSpec) -> Result<String> {
    let (pattern, ignore_merges) = pre_tokenizer(&spec.pre)?;
    let mut vocab = Map::with_capacity(spec.tokens.len());
    let mut added = Vec::new();
    for (id, (token, &ty)) in spec.tokens.iter().zip(&spec.types).enumerate() {
        if matches!(ty, CONTROL | USER_DEFINED) {
            added.push(json!({
                "id": id, "content": token, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": ty == CONTROL,
            }));
        } else if vocab.insert(token.clone(), Value::from(id)).is_some() {
            return Err(Error::format(format!(
                "トークン {token:?} が重複しています"
            )));
        }
    }
    let merges = spec
        .merges
        .iter()
        .map(|m| {
            m.split_once(' ')
                .map(|(a, b)| json!([a, b]))
                .ok_or_else(|| Error::format(format!("結合規則 {m:?} が不正です")))
        })
        .collect::<Result<Vec<_>>>()?;
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false});
    Ok(json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added, "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false},
            byte_level,
        ]},
        "post_processor": null, "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": ignore_merges, "vocab": vocab, "merges": merges,
        },
    })
    .to_string())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// 1 バイト = 1 トークンの語彙に、結合規則と制御トークンを少し加えたもの。
    pub(crate) fn tiny() -> TokenizerSpec {
        // GPT-2 のバイト表記: 表示できる文字はそのまま、残りは U+0100 以降に順に割り当てる
        let shown = |b: u32| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
        let mut next = 0x100;
        let mut tokens: Vec<String> = (0..256)
            .map(|b| {
                let c = if shown(b) { b } else { next };
                next += u32::from(!shown(b));
                char::from_u32(c).unwrap().to_string()
            })
            .collect();
        tokens.extend(["ab", "abc", "<|eot|>"].map(String::from));
        let mut types = vec![1; 258];
        types.push(CONTROL);
        TokenizerSpec {
            pre: "inkling2".into(),
            tokens,
            types,
            merges: vec!["a b".into()],
            stops: vec![258],
            ..Default::default()
        }
    }

    #[test]
    fn merges_whole_words_and_control_tokens() {
        let t = Tokenizer::new(&tiny()).unwrap();
        // 「abc」は結合規則では作れないが、語彙に丸ごとあるので 1 トークンになる
        assert_eq!(t.encode("abc").unwrap(), [257]);
        assert_eq!(t.encode("abd<|eot|>").unwrap(), [256, u32::from(b'd'), 258]);
        assert_eq!(t.encode("").unwrap(), [0; 0]);
        assert_eq!(t.id("<|eot|>"), Some(258));
    }

    #[test]
    fn decoder_waits_for_whole_characters() {
        let t = Tokenizer::new(&tiny()).unwrap();
        let text = "日本 é👍<|eot|>x";
        let ids = t.encode(text).unwrap();
        assert_eq!(t.decode(&ids).unwrap(), text);
        let (mut d, mut s) = (t.decoder(), String::new());
        for &i in &ids {
            let p = d.push(i).unwrap();
            assert!(!p.contains('\u{FFFD}'));
            s += &p;
        }
        assert_eq!(s, text);
        d.push(ids[0]).unwrap();
        assert_eq!(d.finish().unwrap(), "\u{FFFD}");
    }

    #[test]
    fn unknown_rules_are_refused() {
        let mut s = tiny();
        s.pre = "qwen2".into();
        assert!(matches!(Tokenizer::new(&s), Err(Error::Unsupported(_))));
    }
}

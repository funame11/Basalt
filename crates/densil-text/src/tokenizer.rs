//! BPE トークナイザ。分割規則は llama.cpp a902b6a89 の `llama-vocab.cpp` に合わせる。

use densil_core::{Error, Result, tr};
use densil_format::tokenizer::{GEMMA4, LLAMA3, TEKKEN, TokenizerSpec};
use serde_json::{Map, Value, json};
use std::borrow::Cow;
use std::collections::HashMap;
use tokenizers::{DecodeOptions, EncodeOptions};

/// ggml のトークン種別
const CONTROL: u32 = 3;
const USER_DEFINED: u32 = 4;

/// GGUF の分割規則の名前から、正規表現と「語彙に丸ごとある語は結合規則を使わない」設定を得る。
fn pre_tokenizer(name: &str) -> Result<(String, bool)> {
    // 大文字と小文字の境目で分ける。区別するのは ASCII だけ。`end` は語の後ろに付ける短縮形
    let cased = |end: &str, digits: &str| {
        format!(
            r"[^\r\n\p{{L}}\p{{N}}]?(?:(?=[\p{{L}}\p{{M}}])[^a-z])*(?:(?=[\p{{L}}\p{{M}}])[^A-Z])+{end}|[^\r\n\p{{L}}\p{{N}}]?(?:(?=[\p{{L}}\p{{M}}])[^a-z])+(?:(?=[\p{{L}}\p{{M}}])[^A-Z])*{end}|{digits}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
    };
    const SHORT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)?";
    // Llama 3 と Qwen2。違いは、まとめる数字の桁数だけ
    let words = |digits: &str| {
        format!(
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{{L}}\p{{N}}]?\p{{L}}+|{digits}| ?[^\s\p{{L}}\p{{N}}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
    };
    match name {
        n if LLAMA3.contains(&n) => Ok((words(r"\p{N}{1,3}"), true)),
        // 語彙に丸ごとある語でも、結合規則だけで作る
        "dbrx" => Ok((words(r"\p{N}{1,3}"), false)),
        // GLM-4
        "glm4" => Ok((words(r"\p{N}{1,3}"), true)),
        "qwen2" | "deepseek-r1-qwen" => Ok((words(r"\p{N}"), false)),
        // qwen2 との違いは、記号に続く改行を分けることだけ
        "seed-coder" => Ok((
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+".into(),
            false,
        )),
        // GPT-2 と同じ。数字は何桁でもまとめる
        "exaone4" => Ok((
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+".into(),
            false,
        )),
        // qwen2 との違いは、結合文字を文字に含めることと、記号の扱い
        "qwen35" => Ok((
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+".into(),
            false,
        )),
        "inkling2" => Ok((cased(SHORT, r"\p{N}{1,3}"), true)),
        "gpt-4o" | "llama4" => Ok((cased(SHORT, r"\p{N}{1,3}"), false)),
        // 改行の並びと、それ以外を分けるだけ
        GEMMA4 => Ok((r"[^\n]+|\n+".into(), false)),
        n if TEKKEN.contains(&n) => Ok((cased("", r"\p{N}"), true)),
        n => Err(Error::unsupported(tr!("tokenizer splitting rules {n}", "トークナイザの分割規則 {n}"))),
    }
}

#[derive(Clone)]
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    bos: Option<u32>,
    stops: Vec<u32>,
    /// 語彙の 1 文字が 1 バイトではなく、そのままの文字を表す(Gemma 4)。
    plain: bool,
}

/// `<0xE3>` のようなトークンが表すバイト。
fn byte_token(t: &str) -> Option<u8> {
    let hex = t.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok().filter(|_| hex.len() == 2)
}

fn bad(e: impl std::fmt::Display) -> Error {
    Error::format(tr!("tokenizer: {e}", "トークナイザ: {e}"))
}

impl Tokenizer {
    pub fn new(spec: &TokenizerSpec) -> Result<Self> {
        let spec = &*named(spec);
        let text = match &spec.hf_json {
            Some(s) => s.clone(),
            None => to_json(spec)?,
        };
        let inner = tokenizers::from_bytes(text.as_bytes()).map_err(bad)?;
        // 番号がずれると、エラーにならずに出力だけがおかしくなる
        let marks = spec.tokens.iter().zip(&spec.types).enumerate();
        for (id, (t, _)) in marks.filter(|(_, (_, ty))| matches!(**ty, CONTROL | USER_DEFINED)) {
            if inner.token_to_id(t) != Some(id as u32) {
                return Err(bad(tr!(
                    "{t:?} does not get the number {id}",
                    "{t:?} の番号が {id} になりません"
                )));
            }
        }
        Ok(Self {
            inner,
            bos: spec.bos,
            stops: spec.stops.clone(),
            plain: spec.pre == GEMMA4,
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

    /// 応答の終わりを示すトークン。
    pub fn eos_text(&self) -> String {
        let id = self.stops.first();
        id.and_then(|&s| self.inner.id_to_token(s))
            .unwrap_or_default()
    }

    /// 生成を止めるトークン。
    pub fn stops(&self) -> &[u32] {
        &self.stops
    }

    /// 語彙の各トークンが表すバイト列。制御トークンは先頭に 0xFF を付ける。使わない番号は空にする。
    pub(crate) fn pieces(&self, vocab: usize) -> Vec<Vec<u8>> {
        let mut v = vec![Vec::new(); vocab];
        let mut set = |id: u32, b: Vec<u8>| {
            if let Some(p) = v.get_mut(id as usize) {
                *p = b;
            }
        };
        let bytes = byte_values();
        for (token, id) in self.inner.get_vocab(false) {
            if self.plain {
                let text = || token.replace('▁', " ").into_bytes();
                set(id, byte_token(&token).map_or_else(text, |b| vec![b]));
                continue;
            }
            // ByteLevel の語彙では、1 文字が 1 バイトを表す
            if let Some(b) = token.chars().map(|c| bytes.get(&c).copied()).collect() {
                set(id, b);
            }
        }
        for (id, t) in self.inner.get_added_vocabulary().get_added_tokens_decoder() {
            let mark: &[u8] = if t.special { b"\xFF" } else { b"" };
            set(id, [mark, t.content.as_bytes()].concat());
        }
        v
    }

    /// どの番号も同じトークンを表すか。片方だけにある番号は、どちらも使わない余りとみなす。
    pub fn agrees(&self, o: &Self, vocab: usize) -> bool {
        let mut both = self.pieces(vocab).into_iter().zip(o.pieces(vocab));
        both.all(|(a, b)| a == b || a.is_empty() || b.is_empty())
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

/// Mistral の古い語彙では、ツールの呼び出しに使う制御トークンに、まだ名前が付いていない。
///
/// そのままでは、テンプレートの `[ARGS]` が普通の文字として読まれ、モデルの出力とも合わない。
fn named(spec: &TokenizerSpec) -> Cow<'_, TokenizerSpec> {
    const NAMES: [(&str, &str); 2] = [("<SPECIAL_32>", "[ARGS]"), ("<SPECIAL_33>", "[CALL_ID]")];
    let at = |name: &str| spec.tokens.iter().position(|t| t == name);
    let mut out = Cow::Borrowed(spec);
    let uses = |name: &str| {
        spec.chat_template
            .as_ref()
            .is_some_and(|t| t.contains(name))
    };
    if spec.hf_json.is_none() && at("[TOOL_CALLS]").is_some() {
        for (old, new) in NAMES {
            if let Some(i) = at(old)
                && uses(new)
                && at(new).is_none()
            {
                out.to_mut().tokens[i] = new.into();
            }
        }
    }
    out
}

/// GPT-2 のバイト表記: 表示できる文字はそのまま、残りは U+0100 以降に順に割り当てる。
fn byte_values() -> HashMap<char, u8> {
    let shown = |b: u8| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut next = 0x100;
    let all = (0..=255u8).map(|b| {
        let c = if shown(b) { u32::from(b) } else { next };
        next += u32::from(!shown(b));
        (char::from_u32(c).expect("less than U+0200"), b)
    });
    all.collect()
}

/// GGUF の語彙から、`tokenizer.json`(1.0 形式)と同じ内容を作る。
fn to_json(spec: &TokenizerSpec) -> Result<String> {
    let plain = spec.pre == GEMMA4;
    let (pattern, ignore_merges) = pre_tokenizer(&spec.pre)?;
    let mut vocab = Map::with_capacity(spec.tokens.len());
    let mut added = Vec::new();
    for (id, (token, &ty)) in spec.tokens.iter().zip(&spec.types).enumerate() {
        if matches!(ty, CONTROL | USER_DEFINED) {
            added.push(json!({
                "id": id, "content": token, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": ty == CONTROL,
            }));
        }
        // 制御トークンも語彙に入れる。入れないと、番号が語彙の最後から振り直される
        if vocab.insert(token.clone(), Value::from(id)).is_some() {
            return Err(Error::format(tr!(
                "token {token:?} appears twice",
                "トークン {token:?} が重複しています"
            )));
        }
    }
    // 特別なトークンは先に取り出されるので、それを含む文字列を作る規則は使われない。
    // 語彙の一部を特別なトークンに置き換えた配布物では、そのような規則だけが残っている
    let bytes = byte_values();
    let unreachable = |text: &str| {
        let text: Option<Vec<u8>> = text.chars().map(|c| bytes.get(&c).copied()).collect();
        let special = spec.tokens.iter().zip(&spec.types);
        let mut special = special.filter(|(_, ty)| matches!(**ty, CONTROL | USER_DEFINED));
        text.is_some_and(|b| {
            special.any(|(t, _)| !t.is_empty() && b.windows(t.len()).any(|w| w == t.as_bytes()))
        })
    };
    let mut merges = Vec::with_capacity(spec.merges.len());
    for m in &spec.merges {
        let (a, b) = m.split_once(' ').ok_or_else(|| {
            Error::format(tr!("invalid merge rule {m:?}", "結合規則 {m:?} が不正です"))
        })?;
        let whole = format!("{a}{b}");
        // 語彙にない文字列を作る規則が使われうるなら、読み込むときにエラーになる
        if [a, b, &whole].iter().all(|t| vocab.contains_key(*t)) || !unreachable(&whole) {
            merges.push(json!([a, b]));
        }
    }
    let replace = |from: &str, to: &str| json!({"type": "Replace", "pattern": {"String": from}, "content": to});
    let normalizer = match plain {
        true => Some(replace(" ", "▁")),
        false => spec.nfc.then(|| json!({"type": "NFC"})),
    };
    let split = json!({"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false});
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false});
    let (splits, decoder) = match plain {
        true => (
            vec![split],
            json!({"type": "Sequence", "decoders": [replace("▁", " "), {"type": "ByteFallback"}, {"type": "Fuse"}]}),
        ),
        false => (vec![split, byte_level.clone()], byte_level),
    };
    Ok(json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added, "normalizer": normalizer,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": splits},
        "post_processor": null, "decoder": decoder,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": plain,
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
        let mut bytes: Vec<_> = byte_values().into_iter().map(|(c, b)| (b, c)).collect();
        bytes.sort_unstable();
        let mut tokens: Vec<String> = bytes.into_iter().map(|(_, c)| c.into()).collect();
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

    /// 制御トークンの後にも語彙が続くモデルで、番号がずれない。
    #[test]
    fn control_tokens_keep_their_ids() {
        let mut s = tiny();
        s.tokens.insert(3, "<x>".into());
        s.types.insert(3, USER_DEFINED);
        let t = Tokenizer::new(&s).unwrap();
        assert_eq!(
            t.encode("<x>a<|eot|>").unwrap(),
            [3, u32::from(b'a') + 1, 259]
        );
        assert_eq!(t.pieces(260)[3], b"<x>");
        assert_eq!(t.pieces(260)[259], b"\xFF<|eot|>");
    }

    #[test]
    fn vocabularies_agree_only_when_every_number_means_the_same() {
        let t = |s: &TokenizerSpec| Tokenizer::new(s).unwrap();
        let (mut longer, mut swapped) = (tiny(), tiny());
        longer.tokens.push("<extra>".into());
        longer.types.push(CONTROL);
        swapped.tokens.swap(10, 11);
        assert!(t(&tiny()).agrees(&t(&longer), 300));
        assert!(!t(&tiny()).agrees(&t(&swapped), 300));
    }

    #[test]
    fn names_the_tool_tokens_of_old_mistral_vocabularies() {
        let mut s = tiny();
        for t in ["[TOOL_CALLS]", "<SPECIAL_32>", "<SPECIAL_33>"] {
            s.tokens.push(t.into());
            s.types.push(CONTROL);
        }
        let ids = |s: &TokenizerSpec| {
            let t = Tokenizer::new(s).unwrap();
            (t.id("[ARGS]"), t.id("[CALL_ID]"), t.id("<SPECIAL_33>"))
        };
        assert_eq!(ids(&s), (None, None, Some(261)));
        s.chat_template = Some("[TOOL_CALLS]…[CALL_ID]…[ARGS]".into());
        assert_eq!(ids(&s), (Some(260), Some(261), None));
        // すでに名前が付いているものは変えない
        s.tokens[261] = "[CALL_ID]".into();
        s.tokens[260] = "[ARGS]".into();
        assert_eq!(ids(&s), (Some(260), Some(261), None));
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
    fn rules_split_words_and_digits() {
        // 分かれ目が見えるように、結合できる組をすべて登録する
        let split = |pre: &str| {
            let mut s = tiny();
            s.pre = pre.into();
            for w in ["12", "it", "'S", "\u{120}x"] {
                s.types.push(1);
                s.tokens.push(w.into());
                let at = w.char_indices().nth(1).unwrap().0;
                s.merges.push(format!("{} {}", &w[..at], &w[at..]));
            }
            let t = Tokenizer::new(&s).unwrap();
            let ids = t.encode("it'S x12").unwrap();
            ids.iter()
                .map(|&i| t.decode(&[i]).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(split("qwen2"), ["it", "'S", " x", "1", "2"]);
        assert_eq!(split("llama-bpe"), ["it", "'S", " x", "12"]);
        assert_eq!(split("dbrx"), ["it", "'S", " x", "12"]);
        assert_eq!(split("glm4"), ["it", "'S", " x", "12"]);
        assert_eq!(split("seed-coder"), ["it", "'S", " x", "1", "2"]);
        // 短縮形は小文字だけ
        assert_eq!(split("exaone4"), ["it", "'", "S", " x", "12"]);
        // 短縮形をまとめる規則はないが、「'S」は記号の付いた 1 語になる
        assert_eq!(split("tekken"), ["it", "'S", " x", "1", "2"]);
    }

    /// 結合規則で作れない語を語彙から丸ごと取るかは、規則の名前で決まる。
    #[test]
    fn only_some_rules_take_whole_words() {
        let ids = |pre: &str| {
            let mut s = tiny();
            s.pre = pre.into();
            Tokenizer::new(&s).unwrap().encode("abc").unwrap()
        };
        assert_eq!(ids("tekken"), [257]);
        assert_eq!(ids("llama-bpe"), [257]);
        assert_eq!(ids("dbrx"), [256, u32::from(b'c')]);
    }

    /// phi-4 の配布物は、U+FFFD の番号を特別なトークンに置き換え、結合規則を残している。
    #[test]
    fn drops_only_merges_that_can_never_apply() {
        let mut s = tiny();
        s.tokens
            .extend(["\u{EF}\u{BF}", "\u{FFFD}"].map(String::from));
        s.types.extend([1, CONTROL]);
        let rules = [
            "\u{EF} \u{BF}",
            "\u{EF}\u{BF} \u{BD}",
            "\u{EF}\u{BF}\u{BD} a",
        ];
        s.merges.extend(rules.map(String::from));
        let t = Tokenizer::new(&s).unwrap();
        assert_eq!(
            t.encode("a\u{FFFD}ab").unwrap(),
            [u32::from(b'a'), 260, 256]
        );
        // 使われうる規則が語彙にない文字列を作るなら、黙って外さずに断る
        s.merges.push("a c".into());
        assert!(Tokenizer::new(&s).is_err());
    }

    #[test]
    fn composes_characters_when_asked() {
        let mut s = tiny();
        let ids = |s: &TokenizerSpec, x: &str| Tokenizer::new(s).unwrap().encode(x).unwrap();
        let (one, two) = ("\u{30AC}<|eot|>", "\u{30AB}\u{3099}<|eot|>");
        assert_ne!(ids(&s, one), ids(&s, two));
        s.nfc = true;
        assert_eq!(ids(&s, one), ids(&s, two));
    }

    /// Gemma 4 の語彙は、空白を「▁」で書き、語彙にない文字だけをバイトのトークンで書く。
    #[test]
    fn plain_vocabularies_fall_back_to_bytes() {
        let mut tokens: Vec<String> = (0..=255u8).map(|b| format!("<0x{b:02X}>")).collect();
        tokens.extend(["a", "b", "▁", "▁a", "日", "\n", "\n\n", "<turn|>"].map(String::from));
        let mut types = vec![6; 256];
        types.extend([1, 1, 1, 1, 1, 1, 1, CONTROL]);
        let t = Tokenizer::new(&TokenizerSpec {
            pre: GEMMA4.into(),
            tokens,
            types,
            merges: vec!["▁ a".into(), "\n \n".into()],
            stops: vec![263],
            ..Default::default()
        })
        .unwrap();
        let text = " a  b\n\n\n日本<turn|>";
        let ids = t.encode(text).unwrap();
        let want = [259, 258, 258, 257, 262, 261, 260, 0xE6, 0x9C, 0xAC, 263];
        assert_eq!(ids, want);
        assert_eq!(t.decode(&ids).unwrap(), text);
        let mut d = t.decoder();
        let parts: Vec<_> = ids.iter().map(|&i| d.push(i).unwrap()).collect();
        assert_eq!(parts[7..10], ["", "", "本"]);
        assert_eq!(parts.concat(), text);
        let p = t.pieces(300);
        assert_eq!((&p[0xE6][..], &p[259][..]), (&b"\xE6"[..], &b" a"[..]));
        assert_eq!(p[263], b"\xFF<turn|>");
    }

    #[test]
    fn unknown_rules_are_refused() {
        let mut s = tiny();
        s.pre = "unknown".into();
        assert!(matches!(Tokenizer::new(&s), Err(Error::Unsupported(_))));
    }
}

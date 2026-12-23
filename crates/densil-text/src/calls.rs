//! ツールの呼び出しを、モデルの書式から JSON の引数へ、届いた分ずつ変える。
//!
//! ```text
//! <atem:function_calls>
//! <atem:invoke name="get_weather">
//! <atem:parameter name="city">東京</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls>
//! ```
//!
//! Qwen は同じ内容を `<tool_call>\n<function=get_weather>\n<parameter=city>\n東京\n</parameter>\n</function>\n</tool_call>`
//! と書く。文字列はそのまま、ほかの値は JSON で書かれる。どちらかは、関数の定義で決まる。
//!
//! Qwen3 と Mistral は、引数の全体を 1 つの JSON のオブジェクトで書く。

use crate::grammar::{Function, Kind, kind};
use serde_json::Value;

/// 呼び出しの書式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Syntax {
    Tags(&'static Tags),
    Json(&'static Json),
}

/// 引数を 1 つずつタグで囲む書式。`invoke` + 名前 + `named` + 改行、`parameter` + 名前 + `value` + 値 + `close` + 改行の
/// 繰り返し、`end` の順に並ぶ。
#[derive(Debug, PartialEq, Eq)]
pub struct Tags {
    /// 書き出しと、最後に付くもの。
    pub(crate) before: &'static str,
    pub(crate) after: &'static str,
    pub(crate) invoke: &'static str,
    pub(crate) named: &'static str,
    pub(crate) parameter: &'static str,
    pub(crate) value: &'static str,
    pub(crate) close: &'static str,
    pub(crate) end: &'static str,
    /// 名前の中の記号を、`&lt;` のように書き換えるか。
    pub(crate) escaped: bool,
}

pub static MUSE: Tags = Tags {
    before: "<atem:function_calls>\n",
    after: "\n</atem:function_calls>",
    invoke: "<atem:invoke name=\"",
    named: "\">",
    parameter: "<atem:parameter name=\"",
    value: "\">",
    close: "</atem:parameter>",
    end: "</atem:invoke>",
    escaped: true,
};

/// `<tool_call>` に続く部分。
pub static QWEN: Tags = Tags {
    before: "\n",
    after: "\n</tool_call>",
    invoke: "<function=",
    named: ">",
    parameter: "<parameter=",
    value: ">\n",
    close: "\n</parameter>",
    end: "</function>",
    escaped: false,
};

/// 引数を 1 つの JSON で書く書式。`mark` + `open` + 名前 + `named` + JSON + `end` の順に並ぶ。
#[derive(Debug, PartialEq, Eq)]
pub struct Json {
    pub(crate) mark: &'static str,
    /// `mark` と `named` が制御トークンか。
    pub(crate) special: bool,
    /// 続けて呼ぶときに、間に書くもの。
    pub(crate) between: &'static str,
    pub(crate) open: &'static str,
    pub(crate) named: &'static str,
    pub(crate) end: &'static str,
}

pub static QWEN3: Json = Json {
    mark: "<tool_call>",
    special: false,
    between: "\n",
    open: "\n{\"name\": \"",
    named: "\", \"arguments\": ",
    end: "}\n</tool_call>",
};

/// 名前と `[ARGS]` の間に、`[CALL_ID]` と 9 文字の番号が入ることもある。
pub static MISTRAL: Json = Json {
    mark: "[TOOL_CALLS]",
    special: true,
    between: "",
    open: "",
    named: "[ARGS]",
    end: "",
};

pub(crate) const CALL_ID: &str = "[CALL_ID]";

/// 分かれて届く JSON の、最初の値(オブジェクト)が終わる位置を探す。
#[derive(Default)]
pub(crate) struct Object {
    depth: usize,
    string: bool,
    escape: bool,
}

impl Object {
    /// `s` の中で終われば、その次の位置を返す。
    pub(crate) fn end(&mut self, s: &str) -> Option<usize> {
        for (i, b) in s.bytes().enumerate() {
            match (self.string, b) {
                (true, _) if self.escape => self.escape = false,
                (true, b'\\') => self.escape = true,
                (_, b'"') => self.string = !self.string,
                (false, b'{' | b'[') => self.depth += 1,
                (false, b'}' | b']') => {
                    self.depth = self.depth.saturating_sub(1);
                    if self.depth == 0 {
                        return Some(i + 1);
                    }
                }
                _ => {}
            }
        }
        None
    }
}

enum State {
    /// 引数がそのまま JSON で届く。
    Json(Object),
    /// 関数の名前を待っている。
    Head,
    /// 次の引数か、終わりを待っている。
    Between,
    /// 値の途中。
    Value(Kind),
    Done,
}

/// 1 回の呼び出し。返す断片をつなぐと、JSON のオブジェクトになる。
pub struct Arguments {
    /// 引数が JSON で届くときは使わない。
    syntax: &'static Tags,
    /// 関数の定義。知らない関数なら `None`。
    function: Option<Function>,
    state: State,
    buffer: String,
    any: bool,
}

/// JSON の文字列の、引用符を除いた中身。
fn escaped(s: &str) -> String {
    let q = Value::from(s).to_string();
    q[1..q.len() - 1].to_owned()
}

fn unescape(s: &str) -> String {
    [
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", "\""),
        ("&#39;", "'"),
        ("&amp;", "&"),
    ]
    .iter()
    .fold(s.to_owned(), |s, (a, b)| s.replace(a, b))
}

/// `s` の末尾のうち、`mark` の書き出しかもしれない部分の長さ。
pub fn partial(s: &str, mark: &str) -> usize {
    let most = s.len().min(mark.len().saturating_sub(1));
    (1..=most)
        .rev()
        .find(|&n| s.is_char_boundary(s.len() - n) && mark.starts_with(&s[s.len() - n..]))
        .unwrap_or(0)
}

impl Arguments {
    pub fn new(function: Option<Function>, syntax: Syntax) -> Self {
        let (syntax, state) = match syntax {
            Syntax::Tags(t) => (t, State::Head),
            Syntax::Json(_) => (&QWEN, State::Json(Object::default())),
        };
        Self {
            syntax,
            function,
            state,
            buffer: String::new(),
            any: false,
        }
    }

    /// 呼び出しが最後まで書かれたか。
    pub fn is_complete(&self) -> bool {
        matches!(self.state, State::Done)
    }

    fn kind(&self, name: &str) -> Kind {
        let Some(f) = &self.function else {
            return Kind::Either;
        };
        let s = f.properties().and_then(|p| p.get(name));
        s.map_or(Kind::Either, |s| kind(s, &f.parameters))
    }

    /// `mark` の次から、`end` の手前までを取り出す。
    fn attribute(&mut self, mark: &str, end: &str) -> Option<String> {
        let from = self.buffer.find(mark)? + mark.len();
        let to = from + self.buffer[from..].find(end)?;
        let name = &self.buffer[from..to];
        let name = match self.syntax.escaped {
            true => unescape(name),
            false => name.to_owned(),
        };
        self.buffer.drain(..to + end.len());
        Some(name)
    }

    pub fn push(&mut self, text: &str) -> String {
        if let State::Json(o) = &mut self.state {
            if o.end(text).is_some() {
                self.state = State::Done;
            }
            return text.to_owned();
        }
        self.buffer.push_str(text);
        let mut out = String::new();
        let syntax = self.syntax;
        loop {
            match self.state {
                State::Json(_) => unreachable!("handled above"),
                State::Head => {
                    if self.attribute(syntax.invoke, syntax.named).is_none() {
                        return out;
                    }
                    out.push('{');
                    self.state = State::Between;
                }
                State::Between => {
                    let end = self.buffer.find(syntax.end);
                    let next = self.buffer.find(syntax.parameter);
                    if end.is_some_and(|e| next.is_none_or(|n| e < n)) {
                        out.push('}');
                        self.state = State::Done;
                        continue;
                    }
                    let Some(name) = self.attribute(syntax.parameter, syntax.value) else {
                        return out;
                    };
                    out.push_str(if self.any { ", " } else { "" });
                    self.any = true;
                    out.push_str(&Value::from(name.as_str()).to_string());
                    out.push_str(": ");
                    let kind = self.kind(&name);
                    if kind == Kind::Text {
                        out.push('"');
                    }
                    self.state = State::Value(kind);
                }
                State::Value(Kind::Text) => {
                    let end = self.buffer.find(syntax.close);
                    // 閉じるタグの書き出しかもしれない部分は、続きを見るまで送らない
                    let safe = self.buffer.len() - partial(&self.buffer, syntax.close);
                    let text: String = self.buffer.drain(..end.unwrap_or(safe)).collect();
                    out.push_str(&escaped(&text));
                    if end.is_none() {
                        return out;
                    }
                    self.buffer.drain(..syntax.close.len());
                    out.push('"');
                    self.state = State::Between;
                }
                State::Value(_) => {
                    // 正しい JSON だと分かるまで送らない
                    let Some(end) = self.buffer.find(syntax.close) else {
                        return out;
                    };
                    let text: String = self.buffer.drain(..end).collect();
                    self.buffer.drain(..syntax.close.len());
                    match serde_json::from_str::<serde::de::IgnoredAny>(&text) {
                        Ok(_) => out.push_str(text.trim()),
                        Err(_) => out.push_str(&Value::from(text).to_string()),
                    }
                    self.state = State::Between;
                }
                State::Done => {
                    self.buffer.clear();
                    return out;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn function() -> Function {
        Function {
            name: "f".into(),
            parameters: json!({"$defs": {"n": {"type": "integer"}}, "properties": {
                "text": {"type": "string"}, "n": {"$ref": "#/$defs/n"},
                "list": {"type": "array"}, "a\"<&": {"type": "string"}, "maybe": {"type": ["string", "null"]}}}),
        }
    }

    const TEXT: &str = "<atem:function_calls>\n<atem:invoke name=\"f\">\n\
        <atem:parameter name=\"text\"> 12 \n\"</atem:para\\日本</atem:parameter>\n\
        <atem:parameter name=\"n\">3</atem:parameter>\n\
        <atem:parameter name=\"list\">[1, {\"a\": \"<b>\"}]</atem:parameter>\n\
        <atem:parameter name=\"a&quot;&lt;&amp;\"></atem:parameter>\n\
        <atem:parameter name=\"maybe\">null</atem:parameter>\n\
        </atem:invoke>\n</atem:function_calls>";

    #[test]
    fn arguments_are_valid_json_however_they_are_split() {
        let want = json!({"text": " 12 \n\"</atem:para\\日本", "n": 3, "list": [1, {"a": "<b>"}],
            "a\"<&": "", "maybe": null});
        let chars: Vec<char> = TEXT.chars().collect();
        for n in [1, 2, 3, 7, 20, chars.len()] {
            let mut a = Arguments::new(Some(function()), Syntax::Tags(&MUSE));
            let out: String = chars
                .chunks(n)
                .map(|c| a.push(&c.iter().collect::<String>()))
                .collect();
            assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), want, "{n}");
            assert!(a.is_complete());
        }
    }

    #[test]
    fn the_other_syntax_gives_the_same_json() {
        let text = "\n<function=f>\n<parameter=text>\n 1\n</para \"&lt;\n\n</parameter>\n\
            <parameter=n>\n3\n</parameter>\n<parameter=list>\n[1]\n</parameter>\n</function>\n</tool_call>";
        let want = json!({"text": " 1\n</para \"&lt;\n", "n": 3, "list": [1]});
        let chars: Vec<char> = text.chars().collect();
        for n in [1, 2, 5, chars.len()] {
            let mut a = Arguments::new(Some(function()), Syntax::Tags(&QWEN));
            let parts = chars.chunks(n).map(|c| c.iter().collect::<String>());
            let out: String = parts.map(|c| a.push(&c)).collect();
            assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), want, "{n}");
            assert!(a.is_complete());
        }
    }

    #[test]
    fn strings_stream_without_waiting_for_the_end() {
        let mut a = Arguments::new(Some(function()), Syntax::Tags(&MUSE));
        let head = a.push("<atem:invoke name=\"f\">\n<atem:parameter name=\"text\">ab<");
        assert_eq!(head, "{\"text\": \"ab");
        assert_eq!(a.push("c"), "<c");
        assert!(!a.is_complete());
    }

    #[test]
    fn unknown_functions_still_give_json() {
        let mut a = Arguments::new(None, Syntax::Tags(&MUSE));
        let out = a.push("<atem:invoke name=\"g\"><atem:parameter name=\"x\">a b</atem:parameter><atem:parameter name=\"y\">1</atem:parameter></atem:invoke>");
        assert_eq!(out, "{\"x\": \"a b\", \"y\": 1}");
        let mut a = Arguments::new(None, Syntax::Tags(&MUSE));
        assert_eq!(a.push("<atem:invoke name=\"g\">\n</atem:invoke>"), "{}");
    }
}

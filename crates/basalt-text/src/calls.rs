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
//! 文字列はそのまま、ほかの値は JSON で書かれる。どちらかは、関数の定義で決まる。

use crate::grammar::{Function, Kind, kind};
use serde_json::Value;

const INVOKE: &str = "<atem:invoke name=\"";
const PARAMETER: &str = "<atem:parameter name=\"";
const END: &str = "</atem:invoke>";
const CLOSE: &str = "</atem:parameter>";

enum State {
    /// `<atem:invoke …>` を待っている。
    Head,
    /// 次の引数か、終わりを待っている。
    Between,
    /// 値の途中。
    Value(Kind),
    Done,
}

/// 1 回の呼び出し。返す断片をつなぐと、JSON のオブジェクトになる。
pub struct Arguments {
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
    pub fn new(function: Option<Function>) -> Self {
        Self {
            function,
            state: State::Head,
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
    fn attribute(&mut self, mark: &str) -> Option<String> {
        let from = self.buffer.find(mark)? + mark.len();
        let to = from + self.buffer[from..].find("\">")?;
        let name = unescape(&self.buffer[from..to]);
        self.buffer.drain(..to + 2);
        Some(name)
    }

    pub fn push(&mut self, text: &str) -> String {
        self.buffer.push_str(text);
        let mut out = String::new();
        loop {
            match self.state {
                State::Head => {
                    if self.attribute(INVOKE).is_none() {
                        return out;
                    }
                    out.push('{');
                    self.state = State::Between;
                }
                State::Between => {
                    let end = self.buffer.find(END);
                    let next = self.buffer.find(PARAMETER);
                    if end.is_some_and(|e| next.is_none_or(|n| e < n)) {
                        out.push('}');
                        self.state = State::Done;
                        continue;
                    }
                    let Some(name) = self.attribute(PARAMETER) else {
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
                    let end = self.buffer.find(CLOSE);
                    // 閉じるタグの書き出しかもしれない部分は、続きを見るまで送らない
                    let safe = self.buffer.len() - partial(&self.buffer, CLOSE);
                    let text: String = self.buffer.drain(..end.unwrap_or(safe)).collect();
                    out.push_str(&escaped(&text));
                    if end.is_none() {
                        return out;
                    }
                    self.buffer.drain(..CLOSE.len());
                    out.push('"');
                    self.state = State::Between;
                }
                State::Value(_) => {
                    // 正しい JSON だと分かるまで送らない
                    let Some(end) = self.buffer.find(CLOSE) else {
                        return out;
                    };
                    let text: String = self.buffer.drain(..end).collect();
                    self.buffer.drain(..CLOSE.len());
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
            let mut a = Arguments::new(Some(function()));
            let out: String = chars
                .chunks(n)
                .map(|c| a.push(&c.iter().collect::<String>()))
                .collect();
            assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), want, "{n}");
            assert!(a.is_complete());
        }
    }

    #[test]
    fn strings_stream_without_waiting_for_the_end() {
        let mut a = Arguments::new(Some(function()));
        let head = a.push("<atem:invoke name=\"f\">\n<atem:parameter name=\"text\">ab<");
        assert_eq!(head, "{\"text\": \"ab");
        assert_eq!(a.push("c"), "<c");
        assert!(!a.is_complete());
    }

    #[test]
    fn unknown_functions_still_give_json() {
        let mut a = Arguments::new(None);
        let out = a.push("<atem:invoke name=\"g\"><atem:parameter name=\"x\">a b</atem:parameter><atem:parameter name=\"y\">1</atem:parameter></atem:invoke>");
        assert_eq!(out, "{\"x\": \"a b\", \"y\": 1}");
        let mut a = Arguments::new(None);
        assert_eq!(a.push("<atem:invoke name=\"g\">\n</atem:invoke>"), "{}");
    }
}

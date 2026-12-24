//! モデルの出力を、宛先(推論、途中経過、利用者への返答、ツール)ごとに分ける。
//!
//! Muse Glimmer は `assistant to=self<|message|>…<|eom|><|start|>assistant to=user<|message|>…<|eot|>`
//! のように、1 回の応答に複数のメッセージを並べる。ほかのモデルは `<think>…</think>` の後に本文を書き、
//! ツールの呼び出しは、その本文の最後に `<tool_call>…</tool_call>` で並べる。Gemma 4 は同じ並びで、記号だけが違う。

use crate::calls::{GEMMA, Json, MISTRAL, MUSE, Object, QWEN, QWEN3, Syntax, partial};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Channel {
    /// 利用者には見せない推論。
    Reasoning,
    Commentary,
    Answer,
    Tool(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// 新しいメッセージが始まった。
    Start(Channel),
    Text(String),
}

/// 推論を囲む記号。
#[derive(Debug, PartialEq, Eq)]
pub struct Marks {
    pub(crate) open: &'static str,
    /// `open` に続けて必ず書く見出し。
    pub(crate) title: &'static str,
    pub(crate) end: &'static str,
}

pub static THINK: Marks = Marks {
    open: "<think>",
    title: "",
    end: "</think>",
};

pub static CHANNEL: Marks = Marks {
    open: "<|channel>",
    title: "thought\n",
    end: "<channel|>",
};

/// 応答の書き方。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Style {
    /// Muse Glimmer の、宛先の付いた複数のメッセージ。
    #[default]
    Messages,
    /// `marks` で囲んだ推論と、それに続く本文。`open` なら、推論の中から始まる。`done` なら、
    /// 推論は入力の中で終わっている。`calls` があれば、本文に続けてツールを呼び出せる。
    Think {
        marks: &'static Marks,
        open: bool,
        done: bool,
        calls: Option<Syntax>,
    },
    /// 本文と、ツールの呼び出しだけ。
    Plain { calls: Option<Syntax> },
}

impl Style {
    /// `prompt` は、テンプレートを展開した文字列。
    pub fn of(t: &Tokenizer, prompt: &str) -> Self {
        // ツールを渡したときは、書き方の説明が入力に入る。利用者の文章にも出てくることがあるので、先に出たほうを選ぶ
        let first = |s: &str| prompt.find(s).unwrap_or(usize::MAX);
        let (tags, json) = (first(QWEN.invoke), first("<tool_call>\n{\"name\":"));
        let calls = match () {
            _ if t.id(CALL).is_some() && tags < json => Some(Syntax::Tags(&QWEN)),
            _ if t.id(CALL).is_some() && json < tags => Some(Syntax::Json(&QWEN3)),
            _ if t.id(MISTRAL.mark).is_some()
                && t.id(MISTRAL.named).is_some()
                && prompt.contains("[AVAILABLE_TOOLS]") =>
            {
                Some(Syntax::Json(&MISTRAL))
            }
            _ if t.id(GEMMA.mark).is_some() && prompt.contains("<|tool>declaration:") => {
                Some(Syntax::Json(&GEMMA))
            }
            _ => None,
        };
        let known = |m: &&Marks| t.id(m.open).is_some() && t.id(m.end).is_some();
        if t.id("<|message|>").is_some() {
            Self::Messages
        } else if let Some(marks) = [&THINK, &CHANNEL].into_iter().find(known) {
            let (end, open) = (prompt.trim_end(), format!("{}{}", marks.open, marks.title));
            Self::Think {
                marks,
                open: end.ends_with(open.trim_end()),
                done: end.ends_with(marks.end),
                calls,
            }
        } else {
            Self::Plain { calls }
        }
    }

    /// ツールの呼び出しの書式。対応していなければ `None`。
    pub fn syntax(self) -> Option<Syntax> {
        match self {
            Self::Messages => Some(Syntax::Tags(&MUSE)),
            Self::Think { calls, .. } | Self::Plain { calls } => calls,
        }
    }

    pub(crate) fn marks(self) -> &'static Marks {
        match self {
            Self::Think { marks, .. } => marks,
            _ => &THINK,
        }
    }
}

pub(crate) const CALL: &str = "<tool_call>";
const END_CALL: &str = "</tool_call>";

/// 本文と、それに続くツールの呼び出しのどこにいるか。
#[derive(Clone, Copy, PartialEq, Eq)]
enum At {
    Answer,
    /// 関数の名前を待っている。
    Head,
    /// 次の引数か、終わりを待っている。
    Between,
    /// 引数の値の途中。中に `</tool_call>` があっても、終わりではない。
    Value,
    /// JSON の引数が終わり、呼び出しを閉じる記号を待っている。
    Close,
    /// 次の呼び出しを待っている。
    After,
}

/// 1 トークン分の文字列を順に渡すと、区切りを取り除いて返す。
pub struct Channels {
    style: Style,
    /// `<|message|>` を待っている間の見出し。本文の中では `None`。
    header: Option<String>,
    /// `Messages` 以外での、いまの宛先。始まる前は `None`。
    now: Option<Channel>,
    /// 推論の見出しのうち、まだ届いていない部分。
    title: &'static str,
    /// 区切りの直後の改行を捨てる。
    trim: bool,
    /// 本文に続く呼び出しを探すための、位置と、まだ返していない文字列。
    at: At,
    held: String,
    /// JSON で書かれた引数の、いまの深さ。
    object: Object,
}

fn channel(header: &str) -> Channel {
    let to = header
        .split_whitespace()
        .find_map(|w| w.strip_prefix("to="))
        .unwrap_or("user");
    match to {
        "self" => Channel::Reasoning,
        "commentary" => Channel::Commentary,
        "user" => Channel::Answer,
        t => Channel::Tool(t.to_owned()),
    }
}

impl Channels {
    pub fn new(style: Style) -> Self {
        Self {
            style,
            // テンプレートは `<|start|>assistant` で終わるので、見出しの途中から始まる
            header: Some(String::new()),
            now: None,
            title: "",
            trim: matches!(style, Style::Think { open: true, .. }),
            at: At::Answer,
            held: String::new(),
            object: Object::default(),
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        match self.style {
            Style::Messages => self.message(text).into_iter().collect(),
            _ => self.thought(text),
        }
    }

    fn message(&mut self, text: &str) -> Option<Piece> {
        match text {
            "<|message|>" => {
                let h = self.header.take()?;
                return Some(Piece::Start(channel(&h)));
            }
            "<|start|>" => self.header = Some(String::new()),
            "<|eom|>" | "<|eot|>" => {}
            t => match &mut self.header {
                Some(h) => h.push_str(t),
                None if !t.is_empty() => return Some(Piece::Text(t.to_owned())),
                None => {}
            },
        }
        None
    }

    fn thought(&mut self, text: &str) -> Vec<Piece> {
        let open = matches!(self.style, Style::Think { open: true, .. });
        let first = if open {
            Channel::Reasoning
        } else {
            Channel::Answer
        };
        let marks = self.style.marks();
        let to = match (text, &self.now) {
            ("", _) => return Vec::new(),
            (t, None) if t == marks.open && !matches!(self.style, Style::Plain { .. }) => {
                self.title = marks.title;
                Some(Channel::Reasoning)
            }
            (t, Some(Channel::Reasoning)) if t == marks.end => Some(Channel::Answer),
            (t, None) if t == marks.end && open => Some(Channel::Answer),
            _ => None,
        };
        if let Some(c) = to {
            self.trim = true;
            self.now = Some(c.clone());
            return vec![Piece::Start(c)];
        }
        let mut out = Vec::new();
        if self.now.is_none() {
            self.now = Some(first.clone());
            out.push(Piece::Start(first));
        }
        let mut t = text;
        if !self.title.is_empty() && self.now == Some(Channel::Reasoning) {
            if let Some(rest) = self.title.strip_prefix(t) {
                self.title = rest;
                return out;
            }
            t = t.strip_prefix(self.title).unwrap_or(t);
            self.title = "";
        }
        if self.trim {
            t = t.trim_start_matches('\n');
        }
        if !t.is_empty() {
            self.trim = false;
            match self.style.syntax() {
                Some(s) if self.now == Some(Channel::Answer) => {
                    self.held.push_str(t);
                    self.answer(s, &mut out);
                }
                _ => out.push(Piece::Text(t.to_owned())),
            }
        }
        out
    }

    /// 本文と呼び出しを分ける。
    fn answer(&mut self, syntax: Syntax, out: &mut Vec<Piece>) {
        let json: Option<&Json> = match syntax {
            Syntax::Json(j) => Some(j),
            Syntax::Tags(_) => None,
        };
        let mark = json.map_or(CALL, |j| j.mark);
        let text = |held: &mut String, n: usize, out: &mut Vec<Piece>| {
            if n > 0 {
                out.push(Piece::Text(held.drain(..n).collect()));
            }
        };
        loop {
            let held = &mut self.held;
            // `mark` の次の位置
            let after = |mark: &str| held.find(mark).map(|i| i + mark.len());
            self.at = match self.at {
                At::Answer => {
                    let end = held.find(mark);
                    let n = end.unwrap_or(held.len() - partial(held, mark));
                    // 呼び出しの前の空行は、本文に入れない
                    let shown = held[..n].trim_end_matches('\n').len();
                    text(held, shown, out);
                    if end.is_none() {
                        return;
                    }
                    held.drain(..n - shown + mark.len());
                    At::Head
                }
                At::Head if let Some(j) = json => {
                    let Some(n) = held.find(j.named) else { return };
                    // 名前には使えない文字なので、番号が続いていても、その手前で切れる
                    let name = held[..n].strip_prefix(j.open).unwrap_or(&held[..n]);
                    let name = name.split('[').next().unwrap_or_default().to_owned();
                    held.drain(..if j.gemma { n } else { n + j.named.len() });
                    out.push(Piece::Start(Channel::Tool(name)));
                    self.object = Object::new(j.gemma);
                    At::Value
                }
                At::Value if json.is_some() => {
                    let end = self.object.end(held);
                    text(held, end.unwrap_or(held.len()), out);
                    if end.is_none() {
                        return;
                    }
                    At::Close
                }
                At::Close => {
                    let end = json.map_or("", |j| j.end);
                    if held.len() < end.len() && end.starts_with(held.as_str()) {
                        return;
                    }
                    held.drain(..if held.starts_with(end) { end.len() } else { 0 });
                    At::After
                }
                At::Head => {
                    let from = after(QWEN.invoke);
                    let name = from.and_then(|i| Some(i..i + held[i..].find(QWEN.named)?));
                    let Some(name) = name else { return };
                    out.push(Piece::Start(Channel::Tool(held[name.clone()].to_owned())));
                    text(held, name.end + QWEN.named.len(), out);
                    At::Between
                }
                At::Between => {
                    let (next, end) = (after(QWEN.parameter), after(END_CALL));
                    let Some(n) = next.into_iter().chain(end).min() else {
                        return;
                    };
                    text(held, n, out);
                    if next == Some(n) {
                        At::Value
                    } else {
                        At::After
                    }
                }
                At::Value => {
                    let end = after(QWEN.close);
                    text(
                        held,
                        end.unwrap_or(held.len() - partial(held, QWEN.close)),
                        out,
                    );
                    if end.is_none() {
                        return;
                    }
                    At::Between
                }
                At::After => {
                    held.drain(..held.len() - held.trim_start_matches('\n').len());
                    if held.starts_with(mark) {
                        held.drain(..mark.len());
                        At::Head
                    } else if mark.starts_with(held.as_str()) {
                        return;
                    } else {
                        out.push(Piece::Start(Channel::Answer));
                        At::Answer
                    }
                }
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_messages_by_recipient() {
        let mut c = Channels::new(Style::Messages);
        let out: Vec<_> = [
            " to",
            "=self",
            "<|message|>",
            "考え",
            "中",
            "<|eom|>",
            "<|start|>",
            "assistant",
            "<|message|>",
            "はい",
            "",
            "<|eom|>",
            "<|start|>",
            "assistant",
            " to=f.g",
            "<|message|>",
            "x",
            "<|eot|>",
        ]
        .into_iter()
        .flat_map(|t| c.push(t))
        .collect();
        let t = |s: &str| Piece::Text(s.into());
        assert_eq!(
            out,
            [
                Piece::Start(Channel::Reasoning),
                t("考え"),
                t("中"),
                Piece::Start(Channel::Answer),
                t("はい"),
                Piece::Start(Channel::Tool("f.g".into())),
                t("x"),
            ]
        );
    }

    #[test]
    fn separates_thoughts() {
        let run = |style, text: &[&str]| -> Vec<Piece> {
            let mut c = Channels::new(style);
            text.iter().flat_map(|t| c.push(t)).collect()
        };
        let t = |s: &str| Piece::Text(s.into());
        let (think, answer) = (
            Piece::Start(Channel::Reasoning),
            Piece::Start(Channel::Answer),
        );
        let all = [
            think.clone(),
            t("考え"),
            t("\n"),
            answer.clone(),
            t("はい"),
            t("\n\n"),
        ];
        let closed = Style::Think {
            marks: &THINK,
            open: false,
            done: false,
            calls: None,
        };
        let rest = ["\n", "考え", "\n", "</think>", "\n\n", "はい", "\n\n"];
        assert_eq!(run(closed, &[&["<think>"], &rest[..]].concat()), all);
        let open = Style::Think {
            marks: &THINK,
            open: true,
            done: false,
            calls: None,
        };
        assert_eq!(run(open, &rest), all);
        // 推論を省いた応答と、本文の中に出てきた区切り
        let plain = [answer, t("a"), t("<think>")];
        assert_eq!(run(closed, &["a", "<think>"]), plain);
        assert_eq!(run(Style::Plain { calls: None }, &["a", "<think>"]), plain);
    }

    /// どこで切れて届いても、呼び出しと本文を同じように分ける。
    #[test]
    fn separates_calls_from_the_answer() {
        let style = Style::Think {
            marks: &THINK,
            open: true,
            done: false,
            calls: Some(Syntax::Tags(&QWEN)),
        };
        let one = "\n<function=f>\n<parameter=x>\n</tool_call> と\n<tool_call>\n</parameter>\n</function>\n</tool_call>";
        let two = "\n<function=g>\n</function>\n</tool_call>";
        let text = format!("調べます<tool\n\n。\n\n<tool_call>{one}\n<tool_call>{two}");
        for size in [1, 2, 3, 7, 50, 1000] {
            let mut c = Channels::new(style);
            let mut pieces: Vec<_> = ["考え", "</think>", "\n\n"]
                .into_iter()
                .flat_map(|t| c.push(t))
                .collect();
            let chars: Vec<char> = text.chars().collect();
            for part in chars.chunks(size) {
                pieces.extend(c.push(&part.iter().collect::<String>()));
            }
            let mut got: Vec<(Channel, String)> = Vec::new();
            for p in pieces {
                match p {
                    Piece::Start(c) => got.push((c, String::new())),
                    Piece::Text(t) => got.last_mut().unwrap().1.push_str(&t),
                }
            }
            let tool = |s: &str| Channel::Tool(s.into());
            let want = [
                (Channel::Reasoning, "考え"),
                (Channel::Answer, "調べます<tool\n\n。"),
                (tool("f"), one),
                (tool("g"), two),
            ];
            let want = want.map(|(c, t)| (c, t.to_owned()));
            assert_eq!(got, want, "{size} 文字ずつ");
        }
    }

    /// JSON で書かれた引数は、文字列の中に閉じる記号があっても、終わりを取り違えない。
    #[test]
    fn separates_calls_written_as_json() {
        let (one, two) = ("{\"a\": \"}\\\"\n</tool_call>\", \"b\": [{}]}", "{}");
        let qwen = format!(
            "調べます\n<tool_call>\n{{\"name\": \"f\", \"arguments\": {one}}}\n</tool_call>\n<tool_call>\n{{\"name\": \"g\", \"arguments\": {two}}}\n</tool_call>"
        );
        let mistral =
            format!("調べます[TOOL_CALLS]f[CALL_ID]abcdefghi[ARGS]{one}[TOOL_CALLS]g[ARGS]{two}");
        for (j, text) in [(&QWEN3, qwen), (&MISTRAL, mistral)] {
            let chars: Vec<char> = text.chars().collect();
            for size in [1, 2, 3, 7, 50, 1000] {
                let mut c = Channels::new(Style::Plain {
                    calls: Some(Syntax::Json(j)),
                });
                let mut got: Vec<(Channel, String)> = Vec::new();
                for part in chars.chunks(size) {
                    for p in c.push(&part.iter().collect::<String>()) {
                        match p {
                            Piece::Start(c) => got.push((c, String::new())),
                            Piece::Text(t) => got.last_mut().unwrap().1.push_str(&t),
                        }
                    }
                }
                let tool = |s: &str, t: &str| (Channel::Tool(s.into()), t.to_owned());
                let want = [
                    (Channel::Answer, "調べます".to_owned()),
                    tool("f", one),
                    tool("g", two),
                ];
                assert_eq!(got, want, "{size} 文字ずつ");
            }
        }
    }

    /// Gemma 4 の応答。推論の見出しは、返す文字列に入れない。
    #[test]
    fn separates_the_channels_of_gemma() {
        let style = Style::Think {
            marks: &CHANNEL,
            open: false,
            done: false,
            calls: Some(Syntax::Json(&GEMMA)),
        };
        let (one, two) = ("{a:<|\"|>}<tool_call|>\"<|\"|>,b:[{}]}", "{}");
        let rest = format!(
            "調べます<|tool_call>call:f{one}<tool_call|><|tool_call>call:g{two}<tool_call|>"
        );
        let chars: Vec<char> = rest.chars().collect();
        for size in [1, 2, 3, 7, 50, 1000] {
            let mut c = Channels::new(style);
            let start = ["<|channel>", "thought", "\n", "考え", "<channel|>"];
            let parts = chars.chunks(size).map(|p| p.iter().collect::<String>());
            let mut got: Vec<(Channel, String)> = Vec::new();
            for part in start.map(String::from).into_iter().chain(parts) {
                for p in c.push(&part) {
                    match p {
                        Piece::Start(c) => got.push((c, String::new())),
                        Piece::Text(t) => got.last_mut().unwrap().1.push_str(&t),
                    }
                }
            }
            let tool = |s: &str| Channel::Tool(s.into());
            let want = [
                (Channel::Reasoning, "考え"),
                (Channel::Answer, "調べます"),
                (tool("f"), one),
                (tool("g"), two),
            ];
            assert_eq!(got, want.map(|(c, t)| (c, t.to_owned())), "{size} 文字ずつ");
        }
    }
}

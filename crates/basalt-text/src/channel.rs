//! モデルの出力を、宛先(推論、途中経過、利用者への返答、ツール)ごとに分ける。
//!
//! Muse Glimmer は `assistant to=self<|message|>…<|eom|><|start|>assistant to=user<|message|>…<|eot|>`
//! のように、1 回の応答に複数のメッセージを並べる。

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

/// 応答の書き方。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Style {
    /// Muse Glimmer の、宛先の付いた複数のメッセージ。
    #[default]
    Messages,
    /// `<think>…</think>` の推論と、それに続く本文。`open` なら、推論の中から始まる。
    Think { open: bool },
    /// 本文だけ。
    Plain,
}

impl Style {
    /// `prompt` は、テンプレートを展開した文字列。
    pub fn of(t: &Tokenizer, prompt: &str) -> Self {
        if t.id("<|message|>").is_some() {
            Self::Messages
        } else if t.id(THINK).is_some() {
            Self::Think {
                open: prompt.trim_end().ends_with(THINK),
            }
        } else {
            Self::Plain
        }
    }
}

pub(crate) const THINK: &str = "<think>";
pub(crate) const END_THINK: &str = "</think>";

/// 1 トークン分の文字列を順に渡すと、区切りを取り除いて返す。
pub struct Channels {
    style: Style,
    /// `<|message|>` を待っている間の見出し。本文の中では `None`。
    header: Option<String>,
    /// `Messages` 以外での、いまの宛先。始まる前は `None`。
    now: Option<Channel>,
    /// 区切りの直後の改行を捨てる。
    trim: bool,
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
            trim: style == Style::Think { open: true },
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
        let open = self.style == Style::Think { open: true };
        let first = if open {
            Channel::Reasoning
        } else {
            Channel::Answer
        };
        let to = match (text, &self.now) {
            ("", _) => return Vec::new(),
            (THINK, None) if self.style != Style::Plain => Some(Channel::Reasoning),
            (END_THINK, Some(Channel::Reasoning)) => Some(Channel::Answer),
            (END_THINK, None) if open => Some(Channel::Answer),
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
        let t = match self.trim {
            true => text.trim_start_matches('\n'),
            false => text,
        };
        if !t.is_empty() {
            self.trim = false;
            out.push(Piece::Text(t.to_owned()));
        }
        out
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
        let closed = Style::Think { open: false };
        let rest = ["\n", "考え", "\n", "</think>", "\n\n", "はい", "\n\n"];
        assert_eq!(run(closed, &[&["<think>"], &rest[..]].concat()), all);
        assert_eq!(run(Style::Think { open: true }, &rest), all);
        // 推論を省いた応答と、本文の中に出てきた区切り
        let plain = [answer, t("a"), t("<think>")];
        assert_eq!(run(closed, &["a", "<think>"]), plain);
        assert_eq!(run(Style::Plain, &["a", "<think>"]), plain);
    }
}

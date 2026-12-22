//! モデルの出力を、宛先(推論、途中経過、利用者への返答、ツール)ごとに分ける。
//!
//! Muse Glimmer は `assistant to=self<|message|>…<|eom|><|start|>assistant to=user<|message|>…<|eot|>`
//! のように、1 回の応答に複数のメッセージを並べる。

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

/// 1 トークン分の文字列を順に渡すと、区切りを取り除いて返す。
pub struct Channels {
    /// `<|message|>` を待っている間の見出し。本文の中では `None`。
    header: Option<String>,
}

impl Default for Channels {
    /// テンプレートは `<|start|>assistant` で終わるので、見出しの途中から始まる。
    fn default() -> Self {
        Self {
            header: Some(String::new()),
        }
    }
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
    pub fn push(&mut self, text: &str) -> Option<Piece> {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_messages_by_recipient() {
        let mut c = Channels::default();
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
        .filter_map(|t| c.push(t))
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
}

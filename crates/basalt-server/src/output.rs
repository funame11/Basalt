//! 生成したトークンを、API で返す差分へ変える。

use basalt_core::Result;
use basalt_text::calls::{Arguments, partial};
use basalt_text::grammar::Function;
use basalt_text::{Channel, Channels, Decoder, Piece, Style, Tokenizer};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    /// `index` 番目の呼び出しが始まった。
    Call {
        index: usize,
        name: String,
    },
    /// その引数の続き。
    Arguments {
        index: usize,
        text: String,
    },
}

/// 指定された文字列が出たら、その手前で打ち切る。
#[derive(Default)]
struct Cut {
    marks: Vec<String>,
    held: String,
    hit: bool,
}

impl Cut {
    fn push(&mut self, text: &str) -> String {
        if self.hit {
            return String::new();
        }
        self.held.push_str(text);
        let first = self.marks.iter().filter_map(|m| self.held.find(m)).min();
        if let Some(at) = first {
            self.hit = true;
            self.held.truncate(at);
            return std::mem::take(&mut self.held);
        }
        // 途中まで一致している部分は、続きを見るまで送らない
        let keep = self.marks.iter().map(|m| partial(&self.held, m)).max();
        self.held
            .drain(..self.held.len() - keep.unwrap_or(0))
            .collect()
    }
    fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// チャットの応答の、宛先ごとの状態。
struct Chat {
    channels: Channels,
    style: Style,
    now: Channel,
    /// 本文を JSON だけにする。途中経過は推論に回す。
    strict: bool,
    functions: Vec<Function>,
    arguments: Option<Arguments>,
}

pub struct Assembler {
    decoder: Decoder,
    /// ただの続きなら `None`。
    chat: Option<Box<Chat>>,
    cut: Cut,
    pub calls: usize,
    /// 推論に使ったトークン。
    pub reasoning_tokens: u32,
    /// 本文を返したか。
    answered: bool,
}

impl Assembler {
    pub fn chat(
        t: &Tokenizer,
        style: Style,
        stops: Vec<String>,
        functions: Vec<Function>,
        strict: bool,
    ) -> Self {
        let chat = Chat {
            channels: Channels::new(style),
            style,
            now: Channel::Reasoning,
            strict,
            functions,
            arguments: None,
        };
        Self::new(t, stops, Some(Box::new(chat)))
    }

    pub fn plain(t: &Tokenizer, stops: Vec<String>) -> Self {
        Self::new(t, stops, None)
    }

    fn new(t: &Tokenizer, marks: Vec<String>, chat: Option<Box<Chat>>) -> Self {
        Self {
            decoder: t.decoder(),
            chat,
            cut: Cut {
                marks,
                ..Cut::default()
            },
            calls: 0,
            reasoning_tokens: 0,
            answered: false,
        }
    }

    /// 打ち切りの文字列が出たか。
    pub fn is_cut(&self) -> bool {
        self.cut.hit
    }

    /// `stop` は、終わりを示すトークンか。本文には入れない。
    pub fn push(&mut self, token: u32, stop: bool) -> Result<Vec<Delta>> {
        let mut out = Vec::new();
        if !stop {
            let text = self.decoder.push(token)?;
            self.text(&text, &mut out);
        }
        let chat = self.chat.as_ref();
        if chat.is_some_and(|c| c.now == Channel::Reasoning) {
            self.reasoning_tokens += 1;
        }
        Ok(out)
    }

    /// 送らずに持っていた分を返す。
    pub fn finish(&mut self) -> Result<Vec<Delta>> {
        let mut out = Vec::new();
        let text = self.decoder.finish()?;
        self.text(&text, &mut out);
        let rest = self.cut.finish();
        if !rest.is_empty() {
            out.push(Delta::Content(rest));
        }
        Ok(out)
    }

    fn text(&mut self, text: &str, out: &mut Vec<Delta>) {
        let Some(chat) = &mut self.chat else {
            let t = self.cut.push(text);
            if !t.is_empty() {
                out.push(Delta::Content(t));
            }
            return;
        };
        let Chat {
            channels,
            style,
            now,
            strict,
            functions,
            arguments,
        } = &mut **chat;
        let content = |t: &str, cut: &mut Cut, out: &mut Vec<Delta>| {
            let t = cut.push(t);
            if !t.is_empty() {
                out.push(Delta::Content(t));
            }
        };
        for piece in channels.push(text) {
            let t = match piece {
                Piece::Text(t) => t,
                Piece::Start(c) => {
                    let shown = |c: &Channel| match c {
                        Channel::Answer => true,
                        Channel::Commentary => !*strict,
                        _ => false,
                    };
                    if shown(&c) && self.answered {
                        // 途中経過と返答が続くときは、段落を分ける
                        content("\n\n", &mut self.cut, out);
                    }
                    if let Channel::Tool(name) = &c {
                        let f = functions.iter().find(|f| &f.name == name);
                        *arguments = style.syntax().map(|s| Arguments::new(f.cloned(), s));
                        out.push(Delta::Call {
                            index: self.calls,
                            name: name.clone(),
                        });
                        self.calls += 1;
                    }
                    *now = c;
                    continue;
                }
            };
            match now {
                Channel::Reasoning => out.push(Delta::Reasoning(t)),
                Channel::Commentary if *strict => out.push(Delta::Reasoning(t)),
                Channel::Answer | Channel::Commentary => {
                    self.answered = true;
                    content(&t, &mut self.cut, out);
                }
                Channel::Tool(_) => {
                    let text = arguments.as_mut().map_or(String::new(), |a| a.push(&t));
                    if !text.is_empty() {
                        out.push(Delta::Arguments {
                            index: self.calls - 1,
                            text,
                        });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stops_before_the_marks() {
        let mut c = Cut {
            marks: vec!["END".into(), "\n\n".into()],
            ..Cut::default()
        };
        let got: Vec<_> = ["ab", "cE", "N", "x\n", "y E", "ND z", "more"]
            .map(|t| c.push(t))
            .into();
        assert_eq!(got, ["ab", "c", "", "ENx", "\ny ", "", ""]);
        assert!(c.hit);
        let mut c = Cut {
            marks: vec!["END".into()],
            ..Cut::default()
        };
        assert_eq!((c.push("xEN"), c.finish()), ("x".into(), "EN".into()));
    }
}

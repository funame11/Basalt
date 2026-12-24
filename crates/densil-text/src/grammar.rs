//! 文法による出力の制約。JSON Schema とツールの定義から、応答全体の文法を組み立てる。
//!
//! 応答は推論や途中経過を含む複数のメッセージからなる(`channel.rs`)。制約は本文だけでなく、
//! 見出しも含めた全体にかける。区切りの制御トークンは、文法で書いた場所にしか出ない。

use crate::calls::{CALL_ID, Json, QUOTE, Syntax, Tags};
use crate::channel::{CALL, CHANNEL, Style, THINK};
use crate::tokenizer::Tokenizer;
use densil_core::{Error, Result, pick, tr};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenizerEnv};
use llguidance::{Matcher, ParserFactory};
use serde_json::{Map, Value, json};
use std::fmt::Write;
use std::sync::Arc;

struct Env {
    trie: TokTrie,
}

impl TokenizerEnv for Env {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }
    fn tokenize_bytes(&self, s: &[u8]) -> Vec<u32> {
        self.trie.greedy_tokenize(s)
    }
    /// 分割の仕方はモデルに選ばせるので、決まった文字列を先回りして埋めない。
    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

/// 語彙に合わせて準備した、文法のコンパイラ。リクエストの間で共有する。
pub struct Grammars {
    factory: ParserFactory,
    words: usize,
    /// `</think>` のような推論の終わりと、推論の間に出してよいトークン。終わりが 1 トークンでないモデルでは `None`。
    thought: Option<(u32, Arc<[u32]>)>,
}

impl Grammars {
    /// `vocab` はモデルが出すロジットの数。
    pub fn new(t: &Tokenizer, vocab: u32) -> Result<Self> {
        let Some(&eos) = t.stops().first() else {
            return Err(Error::unsupported(pick(
                "a model without an end token",
                "終わりを示すトークンのないモデル",
            )));
        };
        let info = TokRxInfo::new(vocab, eos);
        let pieces = t.pieces(vocab as usize);
        let trie = TokTrie::from(&info, &pieces).with_eos_tokens(t.stops());
        let env: TokEnv = Arc::new(Env { trie });
        let mut factory =
            ParserFactory::new_simple(&env).map_err(|e| Error::format(format!("{e:#}")))?;
        factory.quiet();
        factory.limits_mut().verbose_errors = false;
        let mut g = Self {
            factory,
            words: vocab.div_ceil(32) as usize,
            thought: None,
        };
        if let Some(end) = [&THINK, &CHANNEL].iter().find_map(|m| t.id(m.end)) {
            // 文字の途中から始まるトークンも含める。1 文字がいくつかのトークンに分かれるとき、2 つ目以降に要る
            let mut mask = vec![0; g.words];
            for (i, p) in pieces.iter().enumerate() {
                if !matches!(p.first(), None | Some(0xFF)) && !t.stops().contains(&(i as u32)) {
                    mask[i / 32] |= 1 << (i % 32);
                }
            }
            g.thought = Some((end, mask.into()));
        }
        Ok(g)
    }

    /// 応答の文法を作る。未対応か不正な定義は [`Error::Invalid`] になる。
    pub fn compile(&self, r: &Rules) -> Result<Grammar> {
        let mut r = r.clone();
        // 推論の間は何でも書ける。文法に含めると、トークンごとに語彙の全体を調べ直すことになる
        let inside = match &mut r.style {
            Style::Think { open, done, .. } if *open && self.thought.is_some() => {
                (*open, *done) = (false, true);
                true
            }
            _ => false,
        };
        let trie = self.factory.tok_env().tok_trie();
        self.start(r.lark(&|t| trie.get_special_token(t))?, inside)
    }

    fn start(&self, lark: String, inside: bool) -> Result<Grammar> {
        // 2 行目からは、内部で組み立てた文法の全文
        let bad = |e: String| {
            let first = e.lines().next().unwrap_or_default();
            Error::invalid(tr!(
                "this definition cannot be turned into a grammar: {first}",
                "文法にできない定義です: {first}"
            ))
        };
        let parser = self
            .factory
            .create_parser(TopLevelGrammar::from_lark(lark))
            .map_err(|e| bad(format!("{e:#}")))?;
        let mut m = Matcher::new(Ok(parser));
        // 最初のマスクまで求めて、大きすぎる文法もここで断る
        m.compute_mask().map_err(|e| bad(format!("{e:#}")))?;
        Ok(Grammar {
            m,
            words: self.words,
            stops: self.factory.tok_env().tok_trie().eos_tokens().to_vec(),
            closed: false,
            thought: self.thought.clone().filter(|_| inside),
            inside,
            after: 0,
        })
    }
}

/// 1 つのリクエストの、文法の状態。
pub struct Grammar {
    m: Matcher,
    words: usize,
    /// 終わりを示すトークン。文法の終端に達した matcher は受け取らないので、ここで管理する。
    stops: Vec<u32>,
    closed: bool,
    /// 推論から始まるときの、[`Grammars::thought`]。
    thought: Option<(u32, Arc<[u32]>)>,
    /// まだ推論の中か。文法は、推論が終わってから始まる。
    inside: bool,
    /// 推論の後に進めた数。
    after: usize,
}

fn broken(e: impl std::fmt::Display) -> Error {
    Error::invalid(tr!(
        "could not process the grammar: {e:#}",
        "文法の処理に失敗しました: {e:#}"
    ))
}

impl Grammar {
    /// 次に `token` を出してよければ進めて `true` を返す。だめなら何も変えない。
    pub fn push(&mut self, token: u32) -> Result<bool> {
        if let (true, Some((end, mask))) = (self.inside, &self.thought) {
            self.inside = token != *end;
            let word = mask.get(token as usize / 32).copied().unwrap_or(0);
            return Ok(!self.inside || word >> (token % 32) & 1 == 1);
        }
        let ok = self.advance(token)?;
        self.after += usize::from(ok);
        Ok(ok)
    }

    fn advance(&mut self, token: u32) -> Result<bool> {
        if self.closed {
            return Ok(false);
        }
        if self.stops.contains(&token) {
            self.closed = self.m.is_accepting().map_err(broken)?;
            return Ok(self.closed);
        }
        if self.m.is_stopped() && !self.m.is_error() {
            return Ok(false);
        }
        Ok(self.m.try_consume_tokens(&[token]).map_err(broken)? == 1)
    }

    /// 最後に進めた `n` 個を取り消す。
    pub fn pop(&mut self, n: usize) -> Result<()> {
        // 文法の始まりより前に戻るなら、推論の中に戻る
        self.inside |= self.thought.is_some() && n > self.after;
        let n = match self.thought {
            Some(_) => n.min(self.after),
            None => n,
        };
        self.after = self.after.saturating_sub(n);
        let end = usize::from(self.closed && n > 0);
        self.closed &= n == 0;
        self.m.rollback(n - end).map_err(broken)
    }

    /// 次に出してよいトークンのビット列を書く。終わっていれば、終わりを示すトークンだけになる。
    pub fn mask(&mut self, out: &mut [u32]) -> Result<()> {
        if let (true, Some((end, mask))) = (self.inside, &self.thought) {
            out.copy_from_slice(mask);
            out[*end as usize / 32] |= 1 << (end % 32);
            return Ok(());
        }
        if self.closed {
            out.fill(0);
            for &t in &self.stops {
                out[t as usize / 32] |= 1 << (t % 32);
            }
            return Ok(());
        }
        let v: SimpleVob = self.m.compute_mask_or_eos().map_err(broken)?;
        let v = &v.as_slice()[..self.words];
        if v.iter().all(|&w| w == 0) {
            return Err(broken(pick(
                "no token can follow",
                "続けられるトークンがありません",
            )));
        }
        out.copy_from_slice(v);
        Ok(())
    }

    /// `mask` が書く長さ。
    pub fn words(&self) -> usize {
        self.words
    }
}

/// 利用者への返答の形。
#[derive(Debug, Clone, Default, PartialEq)]
pub enum Format {
    #[default]
    Text,
    /// どんな形でもよい JSON のオブジェクト。
    JsonObject,
    JsonSchema(Value),
}

/// ツールを呼ぶかどうか。
#[derive(Debug, Clone, Default, PartialEq)]
pub enum Choice {
    #[default]
    Auto,
    None,
    /// どれかを必ず呼ぶ。
    Required,
    /// 決まった関数を必ず呼ぶ。
    Function(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub name: String,
    /// 引数の JSON Schema。省略すると、引数はない。
    pub parameters: Value,
}

impl Function {
    pub fn properties(&self) -> Option<&Map<String, Value>> {
        self.parameters.get("properties")?.as_object()
    }
}

/// 応答全体の決まり。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rules {
    pub format: Format,
    pub functions: Vec<Function>,
    pub choice: Choice,
    /// 1 回の応答で、続けて複数を呼んでよいか。
    pub parallel: bool,
    pub style: Style,
}

type Ids<'a> = &'a dyn Fn(&str) -> Option<u32>;

/// 制御トークンを、番号で書く。`[ARGS]` のような名前は、Lark では別の意味になる。
fn special(name: &str, id: Ids) -> Result<String> {
    let id = id(name).ok_or_else(|| {
        Error::unsupported(tr!(
            "a model without the token {name}",
            "トークン {name} のないモデル"
        ))
    })?;
    Ok(format!("<[{id}]>"))
}

/// Lark の文字列にする。書式は JSON の文字列と同じ。
fn quoted(s: &str) -> String {
    Value::from(s).to_string()
}

/// 値をどう書くか。文字列はそのまま、ほかは JSON で書く決まりになっている。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Text,
    Json,
    /// 文字列かもしれないし、ほかの値かもしれない。
    Either,
}

/// `root` は、`$ref` の起点になる定義全体。
pub fn kind(schema: &Value, root: &Value) -> Kind {
    kind_at(schema, root, 0)
}

fn kind_at(schema: &Value, root: &Value, depth: usize) -> Kind {
    let merge = |k: Vec<Kind>| match k.first() {
        Some(&first) if k.iter().all(|&x| x == first) => first,
        _ => Kind::Either,
    };
    let of = |text: bool| if text { Kind::Text } else { Kind::Json };
    // 自分自身を参照する定義でも止まるようにする
    if depth > 16 {
        return Kind::Either;
    }
    match schema.get("type") {
        Some(Value::Array(a)) => return merge(a.iter().map(|t| of(t == "string")).collect()),
        Some(t) => return of(t == "string"),
        None => {}
    }
    if let Some(c) = schema.get("const") {
        return of(c.is_string());
    }
    if let Some(Value::Array(a)) = schema.get("enum") {
        return merge(a.iter().map(|v| of(v.is_string())).collect());
    }
    if let Some(r) = schema.get("$ref").and_then(Value::as_str) {
        let to = r.strip_prefix('#').and_then(|p| root.pointer(p));
        return to.map_or(Kind::Either, |s| kind_at(s, root, depth + 1));
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(a)) = schema.get(key) {
            return merge(a.iter().map(|s| kind_at(s, root, depth + 1)).collect());
        }
    }
    // すべてを満たす値なので、種類の決まるものが 1 つあればよい
    let all = schema.get("allOf").and_then(Value::as_array);
    let mut all = all
        .into_iter()
        .flatten()
        .map(|s| kind_at(s, root, depth + 1));
    all.find(|&k| k != Kind::Either).unwrap_or(Kind::Either)
}

/// 値の間に置ける空白。1 つの空白か、改行と字下げ。JSON の空白をすべて許すと、モデルが別の書き方を
/// したいときに、意味のない空白を延々と続けることがある(実際のモデルで確認)。
const SPACE: &str = r"\x20|\x0A\x20{0,32}";

/// 文法に埋め込む形の JSON Schema。検査を緩める独自の指定は受け付けない。
fn schema(s: &Value, defs: Option<&Value>) -> Result<String> {
    let mut m = match s {
        Value::Object(m) => m.clone(),
        Value::Bool(true) => Map::new(),
        _ => {
            return Err(Error::invalid(pick(
                "the JSON Schema must be an object",
                "JSON Schema はオブジェクトで指定してください",
            )));
        }
    };
    // 引数の 1 つだけを取り出しても、共通の定義を参照できるようにする
    for key in ["$defs", "definitions"] {
        if let Some(d) = defs.and_then(|d| d.get(key)) {
            m.entry(key).or_insert_with(|| d.clone());
        }
    }
    m.insert("x-guidance".into(), json!({"whitespace_pattern": SPACE}));
    Ok(format!("%json {}", Value::from(m)))
}

/// 正規表現の中に、そのままの文字列として書く。
fn literal(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            c if r"/|\()[]{}.*+?^$&~#-".contains(c) => out.extend(['\\', c]),
            c => out.push(c),
        }
    }
    out
}

/// 属性の値の書き方。モデルのテンプレートと同じ順に置き換える。
pub(crate) fn attribute(s: &str) -> String {
    [
        ("\r", " "),
        ("\n", " "),
        ("&", "&amp;"),
        ("\"", "&quot;"),
        ("'", "&#39;"),
        ("<", "&lt;"),
        (">", "&gt;"),
    ]
    .iter()
    .fold(s.to_owned(), |s, (a, b)| s.replace(a, b))
}

impl Rules {
    /// 制約が要らなければ `false`。
    pub fn needed(&self) -> bool {
        self.format != Format::Text || !self.functions.is_empty()
    }

    /// 応答全体の文法(Lark)。`id` は、制御トークンの番号を返す。
    pub fn lark(&self, id: Ids) -> Result<String> {
        let calls: Vec<usize> = match &self.choice {
            Choice::None => Vec::new(),
            Choice::Auto | Choice::Required => (0..self.functions.len()).collect(),
            Choice::Function(name) => {
                let at = self.functions.iter().position(|f| &f.name == name);
                vec![at.ok_or_else(|| {
                    Error::invalid(tr!(
                        "function {name} is not in tools",
                        "関数 {name} は tools にありません"
                    ))
                })?]
            }
        };
        let forced = matches!(self.choice, Choice::Required | Choice::Function(_));
        if forced && calls.is_empty() {
            return Err(Error::invalid(pick(
                "there is no function to call",
                "呼び出せる関数がありません",
            )));
        }
        let syntax = match self.style.syntax() {
            Some(s) => Some(s),
            None if self.functions.is_empty() => None,
            None => {
                return Err(Error::unsupported(pick(
                    "tool calls for this model (only the formats of Muse Glimmer, Qwen3 or later, Mistral and Gemma 4 work)",
                    "このモデルのツール呼び出し(対応しているのは、Muse Glimmer、Qwen3 以降、Mistral、Gemma 4 の書式です)",
                )));
            }
        };
        let again =
            self.parallel && !calls.is_empty() && !matches!(self.choice, Choice::Function(_));
        let mut g = String::from("TEXT: /(?s:.*)/\n");
        let mut line = |s: String| g.push_str(&(s + "\n"));
        let body = match &self.format {
            Format::Text => "TEXT".into(),
            Format::JsonObject => schema(&json!({"type": "object"}), None)?,
            Format::JsonSchema(s) => schema(s, None)?,
        };
        line(format!("answer: {body}"));
        if self.style != Style::Messages {
            let marks = self.style.marks();
            line(format!("thought[lazy]: /(?s:.*){}/", literal(marks.end)));
            line("gap: /\\n{0,4}/".into());
            line(match self.style {
                Style::Think { open: true, .. } => "start: thought gap body".into(),
                // 閉じた推論をもう一度始めさせない。始められると、JSON を書きたくないモデルが逃げ込む
                Style::Think { done: false, .. } => {
                    format!("start: ({} thought gap)? body", quoted(marks.open))
                }
                Style::Think { .. } => "start: gap body".into(),
                _ => "start: body".into(),
            });
            let (Some(syntax), false) = (syntax, calls.is_empty()) else {
                line("body: answer".into());
                return Ok(g);
            };
            // 呼び出しの前に説明を書いてよいのは、本文の形が決まっていないときだけ
            let shown = match syntax {
                Syntax::Json(j) => j.mark,
                Syntax::Tags(_) => CALL,
            };
            let (mark, between, apart) = match syntax {
                Syntax::Json(j) if j.special => (special(j.mark, id)?, j.between, true),
                Syntax::Json(j) => (quoted(j.mark), j.between, false),
                Syntax::Tags(_) => (quoted(CALL), "\n", false),
            };
            let between = match between {
                "" => String::new(),
                s => quoted(s),
            };
            let list = match again {
                true => format!("call ({between} {mark} call)*"),
                false => "call".into(),
            };
            let body = match (forced, self.format == Format::Text) {
                (true, _) => format!("body: {mark} {list}"),
                (_, false) => format!("body: answer | {mark} {list}"),
                // 制御トークンは、本文には出ない
                _ if apart => format!("body: TEXT | TEXT {mark} {list}"),
                _ => {
                    let mark = literal(shown);
                    line(format!("into[lazy]: /(?s:.*){mark}/"));
                    line(format!("PLAIN: /(?s:.*)/ & ~/(?s:.*){mark}(?s:.*)/"));
                    format!("body: PLAIN | into {list}")
                }
            };
            line(body);
            self.calls(&calls, syntax, id, &mut g)?;
            return Ok(g);
        }
        line("private: \" to=\" (\"self\" | \"commentary\") <|message|> TEXT".into());
        let answer = "\" to=user\" <|message|> answer";
        let last = match (calls.is_empty(), forced) {
            (true, _) => answer.into(),
            (_, true) => "call".into(),
            _ => format!("{answer} | call"),
        };
        line(format!(
            "before: {}",
            if again { "private | call" } else { "private" }
        ));
        line(format!("last: {last}"));
        line("start: (before <|eom|> <|start|> \"assistant\")* last".into());
        if let (Some(syntax), false) = (syntax, calls.is_empty()) {
            self.calls(&calls, syntax, id, &mut g)?;
        }
        Ok(g)
    }

    /// `calls` 番目の関数のどれかを呼ぶ規則。
    fn calls(&self, calls: &[usize], syntax: Syntax, id: Ids, g: &mut String) -> Result<()> {
        let names: Vec<_> = calls.iter().map(|i| format!("call{i}")).collect();
        g.push_str(&format!("call: {}\n", names.join(" | ")));
        if matches!(syntax, Syntax::Json(j) if j.gemma) {
            g.push_str(&gemma_values());
        }
        for &i in calls {
            let f = &self.functions[i];
            // 宛先のあるモデルでは、メッセージの見出しも書く
            let head = match self.style {
                Style::Messages => format!("{} <|message|> ", quoted(&format!(" to={}", f.name))),
                _ => String::new(),
            };
            f.check()?;
            match syntax {
                Syntax::Json(j) if j.gemma => f.gemma(i, j, g)?,
                Syntax::Tags(t) => f.tags(i, &head, t, g)?,
                Syntax::Json(j) => f.json(i, j, id, g)?,
            }
        }
        Ok(())
    }
}

impl Function {
    fn bad<T>(&self, m: &str) -> Result<T> {
        Err(Error::invalid(tr!(
            "function {}: {m}",
            "関数 {} の{m}",
            self.name
        )))
    }

    /// 名前と定義の形を確かめる。
    fn check(&self) -> Result<()> {
        let named = |c: char| c.is_ascii_alphanumeric() || "_-.".contains(c);
        if self.name.is_empty() || self.name.len() > 128 || !self.name.chars().all(named) {
            return self.bad(pick(
                "names can only use letters, digits and _ - . and be up to 128 characters long",
                "名前には、英数字と _ - . だけを 128 文字まで使えます",
            ));
        }
        if !self.parameters.is_null() && !self.parameters.is_object() {
            return self.bad(pick(
                "parameters must be an object",
                " parameters はオブジェクトで指定してください",
            ));
        }
        Ok(())
    }

    /// 引数の全体を 1 つの JSON で書く呼び出しの規則。
    fn json(&self, i: usize, j: &Json, id: Ids, g: &mut String) -> Result<()> {
        let mut m = self.parameters.as_object().cloned().unwrap_or_default();
        m.entry("type").or_insert("object".into());
        // 定義にない引数を書かせない。許すと書いてあれば従う
        m.entry("properties").or_insert_with(|| json!({}));
        m.entry("additionalProperties").or_insert(false.into());
        let value = schema(&Value::from(m), None)?;
        let head = match j.special {
            true => format!(
                "{} ({} /[A-Za-z0-9]{{9}}/)? {}",
                quoted(&self.name),
                special(CALL_ID, id)?,
                special(j.named, id)?
            ),
            false => quoted(&format!("{}{}{}", j.open, self.name, j.named)),
        };
        let end = match j.end {
            "" => String::new(),
            s => quoted(s),
        };
        g.push_str(&format!("call{i}: {head} val{i} {end}\nval{i}: {value}\n"));
        Ok(())
    }

    /// 引数の全体を Gemma の書き方で書く呼び出しの規則。
    fn gemma(&self, i: usize, j: &Json, g: &mut String) -> Result<()> {
        let mut v = GemmaValues {
            function: self,
            prefix: format!("val{i}"),
            rules: String::new(),
            count: 0,
            known: Vec::new(),
        };
        let empty = Map::new();
        let args = v.object(self.parameters.as_object().unwrap_or(&empty), false)?;
        let head = quoted(&format!("{}{}", j.open, self.name));
        g.push_str(&format!("call{i}: {head} {args} {}\n", quoted(j.end)));
        g.push_str(&v.rules);
        Ok(())
    }

    /// 引数を 1 つずつタグで囲む呼び出しの規則。引数は、どの順に書いてもよいが、同じものは 1 度だけ。
    fn tags(&self, i: usize, head: &str, syntax: &Tags, g: &mut String) -> Result<()> {
        let whole = &self.parameters;
        let bad = |m: &str| self.bad(m);
        let empty = Map::new();
        let props = self.properties().unwrap_or(&empty);
        if props.len() > 64 {
            return bad(pick("more than 64 arguments", "引数が 64 個を超えています"));
        }
        let must: Vec<&str> = whole
            .get("required")
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |a| a.iter().filter_map(Value::as_str).collect());
        if let Some(m) = must.iter().find(|m| !props.contains_key(**m)) {
            return bad(&tr!(
                "the required argument {m} is not in properties",
                "必須の引数 {m} が properties にありません"
            ));
        }
        // 名前を閉じる記号を含むと、書かれた呼び出しを読み取れない
        if !syntax.escaped
            && let Some(p) = props.keys().find(|p| p.contains(['>', '\n']))
        {
            return bad(&tr!(
                "the argument name {p:?} contains characters this model cannot use",
                "引数の名前 {p:?} には、このモデルでは使えない文字があります"
            ));
        }
        let written = |s: &str| match syntax.escaped {
            true => attribute(s),
            false => s.to_owned(),
        };
        let close = format!("{}\n", syntax.close);
        let open = format!(
            "{}{}{}{}\n",
            syntax.before,
            syntax.invoke,
            written(&self.name),
            syntax.named
        );
        let end = format!("{}{}", syntax.end, syntax.after);
        let mut line = |s: String| writeln!(g, "{s}").expect("writing to a String cannot fail");
        let (open, end) = (quoted(&open), quoted(&end));
        if props.is_empty() {
            line(format!("call{i}: {head}{open} {end}"));
            return Ok(());
        }
        line(format!("call{i}: {head}{open} args{i}::0x0"));
        let done = must
            .iter()
            .filter_map(|m| props.keys().position(|k| k == m))
            .map(|k| format!("bit_set({k})"))
            .reduce(|a, b| format!("and({a}, {b})"));
        let done = done.map_or(String::new(), |d| format!(" %if {d}"));
        let mut rule = format!("args{i}::_: {end}{done}");
        for k in 0..props.len() {
            write!(
                rule,
                "\n  | arg{i}_{k} args{i}::set_bit({k}) %if bit_clear({k})"
            )
            .expect("writing to a String cannot fail");
        }
        line(rule);
        for (k, (name, s)) in props.iter().enumerate() {
            let open = format!("{}{}{}", syntax.parameter, written(name), syntax.value);
            let open = quoted(&open);
            let choices = |v: &Value| -> Option<Vec<String>> {
                let text = |v: &Value| v.as_str().map(|s| quoted(&format!("{s}{close}")));
                match (v.get("const"), v.get("enum")) {
                    (Some(c), _) => Some(vec![text(c)?]),
                    (_, Some(Value::Array(a))) => a.iter().map(text).collect(),
                    _ => None,
                }
            };
            match kind(s, whole) {
                Kind::Json => {
                    line(format!("arg{i}_{k}: {open} val{i}_{k} {}", quoted(&close)));
                    line(format!("val{i}_{k}: {}", schema(s, Some(whole))?));
                }
                // 選択肢があれば、そのどれかにする
                Kind::Text if choices(s).is_some_and(|c| !c.is_empty()) => {
                    let c = choices(s).unwrap_or_default();
                    line(format!("arg{i}_{k}: {open} ({})", c.join(" | ")));
                }
                // 閉じるタグが出るまでが値になる
                _ => {
                    line(format!("arg{i}_{k}: {open} val{i}_{k}"));
                    line(format!("val{i}_{k}[lazy]: /(?s:.*){}/", literal(&close)));
                }
            }
        }
        Ok(())
    }
}

/// Gemma の書き方での、どんな形でもよい値。
fn gemma_values() -> String {
    let (q, end) = (quoted(QUOTE), literal(QUOTE));
    format!(
        r#"gemma_str: {q} gemma_rest
gemma_rest[lazy]: /(?s:.*){end}/
gemma_key: /[^\s:,<>\[\]{{}}"]+/
gemma_num: /-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+\-]?[0-9]+)?/
gemma_any: gemma_str | gemma_num | "true" | "false" | "null" | gemma_list | gemma_map
gemma_list: "[" (gemma_any ("," gemma_any)*)? "]"
gemma_map: "{{" (gemma_key ":" gemma_any ("," gemma_key ":" gemma_any)*)? "}}"
"#
    )
}

/// JSON の値を、Gemma の書き方にする。
fn gemma_text(v: &Value) -> String {
    let list = |v: Vec<String>| v.join(",");
    match v {
        Value::String(s) => format!("{QUOTE}{s}{QUOTE}"),
        Value::Array(a) => format!("[{}]", list(a.iter().map(gemma_text).collect())),
        Value::Object(m) => {
            let each = m.iter().map(|(k, v)| format!("{k}:{}", gemma_text(v)));
            format!("{{{}}}", list(each.collect()))
        }
        v => v.to_string(),
    }
}

/// JSON Schema から、Gemma の書き方の値の規則を作る。
///
/// 型、選択肢、オブジェクトのキーと必須の指定、配列の要素を守らせる。文字列の長さや形、配列の長さは見ない。
struct GemmaValues<'a> {
    function: &'a Function,
    prefix: String,
    rules: String,
    count: usize,
    /// すでに規則にした `$ref` と、その規則の名前。自分自身を参照する定義でも止まる。
    known: Vec<(String, String)>,
}

impl GemmaValues<'_> {
    fn name(&mut self) -> String {
        self.count += 1;
        format!("{}_{}", self.prefix, self.count)
    }

    fn rule(&mut self, body: &str) -> String {
        let name = self.name();
        self.rules.push_str(&format!("{name}: {body}\n"));
        name
    }

    fn any_of(&mut self, all: &[Value]) -> Result<String> {
        let each: Result<Vec<_>> = all.iter().map(|s| self.value(s)).collect();
        Ok(format!("({})", each?.join(" | ")))
    }

    /// 値の規則か、その名前。
    fn value(&mut self, schema: &Value) -> Result<String> {
        let any = || Ok("gemma_any".to_owned());
        let Value::Object(m) = schema else {
            return any();
        };
        if let Some(r) = m.get("$ref").and_then(Value::as_str) {
            if let Some((_, name)) = self.known.iter().find(|k| k.0 == r) {
                return Ok(name.clone());
            }
            let to = r.strip_prefix('#');
            let to = to.and_then(|p| self.function.parameters.pointer(p));
            let Some(to) = to.cloned() else {
                return self.function.bad(&tr!(
                    "reference {r} cannot be found",
                    "参照 {r} が見つかりません"
                ));
            };
            let name = self.name();
            self.known.push((r.to_owned(), name.clone()));
            let body = self.value(&to)?;
            self.rules.push_str(&format!("{name}: {body}\n"));
            return Ok(name);
        }
        if let Some(c) = m.get("const") {
            return Ok(quoted(&gemma_text(c)));
        }
        if let Some(Value::Array(a)) = m.get("enum").filter(|e| **e != json!([])) {
            let all: Vec<_> = a.iter().map(|v| quoted(&gemma_text(v))).collect();
            return Ok(format!("({})", all.join(" | ")));
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(Value::Array(a)) = m.get(key).filter(|e| **e != json!([])) {
                return self.any_of(a);
            }
        }
        if let Some([one]) = m.get("allOf").and_then(Value::as_array).map(Vec::as_slice) {
            return self.value(one);
        }
        let of = |t: &str| m.get("type").and_then(Value::as_str) == Some(t);
        match m.get("type") {
            Some(Value::Array(a)) if !a.is_empty() => {
                let each = a.iter().map(|t| {
                    let mut m = m.clone();
                    m.insert("type".into(), t.clone());
                    Value::from(m)
                });
                self.any_of(&each.collect::<Vec<_>>())
            }
            _ if of("string") => Ok("gemma_str".into()),
            _ if ["integer", "number", "boolean", "null"].into_iter().any(of) => {
                let body = self::schema(schema, None)?;
                Ok(self.rule(&body))
            }
            _ if of("array") => {
                let one = self.value(m.get("items").unwrap_or(&Value::Null))?;
                Ok(self.rule(&format!("\"[\" ({one} (\",\" {one})*)? \"]\"")))
            }
            _ if of("object") || m.contains_key("properties") => self.object(m, true),
            _ => any(),
        }
    }

    /// 決まったキーを、どの順でも、1 度ずつ。`free` なら、キーの定義がないときは何を書いてもよい。
    fn object(&mut self, m: &Map<String, Value>, free: bool) -> Result<String> {
        let bad = |m: &str| self.function.bad(m);
        let empty = Map::new();
        let props = m.get("properties").and_then(Value::as_object);
        let props = props.unwrap_or(&empty);
        let must = m.get("required").and_then(Value::as_array);
        let must: Vec<&str> = must
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        if props.len() > 64 {
            return bad(pick("more than 64 arguments", "引数が 64 個を超えています"));
        }
        if let Some(m) = must.iter().find(|m| !props.contains_key(**m)) {
            return bad(&tr!(
                "the required argument {m} is not in properties",
                "必須の引数 {m} が properties にありません"
            ));
        }
        // キーは引用符で囲まないので、区切りの記号を含むと読み取れない
        let odd = |c: char| c.is_whitespace() || ":,<>[]{}\"".contains(c);
        if let Some(p) = props.keys().find(|p| p.is_empty() || p.contains(odd)) {
            return bad(&tr!(
                "the argument name {p:?} contains characters this model cannot use",
                "引数の名前 {p:?} には、このモデルでは使えない文字があります"
            ));
        }
        if props.is_empty() {
            return match m.get("additionalProperties") {
                Some(v) if free && *v != Value::Bool(false) => {
                    let v = self.value(v)?;
                    let one = format!("gemma_key \":\" {v}");
                    Ok(self.rule(&format!("\"{{\" ({one} (\",\" {one})*)? \"}}\"")))
                }
                None if free => Ok("gemma_map".into()),
                _ => Ok("\"{}\"".into()),
            };
        }
        let mut each = Vec::new();
        for (k, s) in props {
            let v = self.value(s)?;
            each.push(format!("{} {v}", quoted(&format!("{k}:"))));
        }
        let rest = self.name();
        let done = must
            .iter()
            .filter_map(|m| props.keys().position(|k| k == m))
            .map(|k| format!("bit_set({k})"))
            .reduce(|a, b| format!("and({a}, {b})"));
        let done = done.map_or(String::new(), |d| format!(" %if {d}"));
        let mut rule = format!("{rest}::_: \"}}\"{done}");
        for (k, e) in each.iter().enumerate() {
            rule += &format!("\n  | \",\" {e} {rest}::set_bit({k}) %if bit_clear({k})");
        }
        self.rules.push_str(&(rule + "\n"));
        let mut first: Vec<_> = each
            .iter()
            .enumerate()
            .map(|(k, e)| format!("{e} {rest}::{:#x}", 1u64 << k))
            .collect();
        if must.is_empty() {
            first.push("\"}\"".into());
        }
        Ok(self.rule(&format!("\"{{\" ({})", first.join(" | "))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calls::{GEMMA, MISTRAL, QWEN, QWEN3};
    use crate::tokenizer::tests::tiny;

    /// 1 バイト = 1 トークンの語彙に、応答の区切りを加えたもの。
    fn setup() -> (Tokenizer, Grammars) {
        let mut spec = tiny();
        for t in ["<|eom|>", "<|start|>", "<|message|>"] {
            spec.tokens.push(t.into());
            spec.types.push(3);
        }
        let t = Tokenizer::new(&spec).unwrap();
        // モデルの語彙は、トークナイザより大きいことがある
        let g = Grammars::new(&t, 320).unwrap();
        (t, g)
    }

    /// `</think>` が 1 トークンのモデルでは、推論を文法の外で扱う。結果は変わらない。
    #[test]
    fn thoughts_can_be_one_token() {
        let mut spec = tiny();
        for (t, ty) in [("<think>", 4), ("</think>", 4), ("<|x|>", 3)] {
            spec.tokens.push(t.into());
            spec.types.push(ty);
        }
        let t = Tokenizer::new(&spec).unwrap();
        let s = (t.clone(), Grammars::new(&t, 320).unwrap());
        let open = Rules {
            format: Format::JsonSchema(person()),
            style: Style::Think {
                marks: &THINK,
                open: true,
                done: false,
                calls: None,
            },
            ..Rules::default()
        };
        let ok = "{\"name\": \"a\", \"age\": 3}";
        // 語彙は 1 バイト = 1 トークンなので、日本語の 1 文字は 3 つに分かれる
        check(&s, &open, &format!("考え <think> {ok}\n</think>\n\n{ok}")).unwrap();
        assert_eq!(check(&s, &open, &format!("a</think>{ok}{ok}")), Err(25));
        assert_eq!(check(&s, &open, "ab<|x|>"), Err(1));
        assert_eq!(check(&s, &open, "a"), Err(1));

        // 推論の終わりをまたいで戻る
        let ids = t.encode(&format!("ab</think>{ok}<|eot|>")).unwrap();
        let mut m = s.1.compile(&open).unwrap();
        for n in 1..=ids.len() {
            for &id in &ids {
                assert!(m.push(id).unwrap());
            }
            m.pop(n).unwrap();
            for &id in &ids[ids.len() - n..] {
                assert!(m.push(id).unwrap());
            }
            m.pop(ids.len()).unwrap();
        }
    }

    /// 出力全体が文法に合うか。途中までしか合わなければ、合った文字数を返す。
    fn check((t, g): &(Tokenizer, Grammars), r: &Rules, text: &str) -> Result<(), usize> {
        let mut m = g.compile(r).unwrap();
        let mut bits = vec![0; m.words()];
        let ids = t.encode(&format!("{text}<|eot|>")).unwrap();
        for (i, &id) in ids.iter().enumerate() {
            m.mask(&mut bits).unwrap();
            let allowed = bits[id as usize / 32] >> (id % 32) & 1 == 1;
            // 進めて戻しても、状態は変わらない
            assert_eq!(m.push(id).unwrap(), allowed, "{text:?} の {i}");
            if !allowed {
                return Err(i);
            }
            m.pop(1).unwrap();
            assert!(m.push(id).unwrap());
        }
        assert!(!m.push(ids[0]).unwrap(), "終わったあとは続かない");
        m.mask(&mut bits).unwrap();
        assert_eq!(bits.iter().map(|b| b.count_ones()).sum::<u32>(), 1);
        Ok(())
    }

    fn person() -> Value {
        json!({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"], "additionalProperties": false})
    }

    #[test]
    fn thoughts_come_before_the_answer() {
        let s = setup();
        let ok = "{\"name\": \"a\", \"age\": 3}";
        let rules = |style| Rules {
            format: Format::JsonSchema(person()),
            style,
            ..Rules::default()
        };
        let closed = rules(Style::Think {
            marks: &THINK,
            open: false,
            done: false,
            calls: None,
        });
        let think = "\nまず {考える <b>\n</think>\n\n";
        check(&s, &closed, &format!("<think>{think}{ok}")).unwrap();
        check(&s, &closed, ok).unwrap();
        assert!(check(&s, &closed, "<think>\n</think>\n\nはい").is_err());
        let open = rules(Style::Think {
            marks: &THINK,
            open: true,
            done: false,
            calls: None,
        });
        check(&s, &open, &format!("{think}{ok}")).unwrap();
        assert!(check(&s, &open, ok).is_err());
        let done = rules(Style::Think {
            marks: &THINK,
            open: false,
            done: true,
            calls: None,
        });
        check(&s, &done, ok).unwrap();
        assert!(check(&s, &done, &format!("<think>{think}{ok}")).is_err());
        check(&s, &rules(Style::Plain { calls: None }), ok).unwrap();
        assert!(check(&s, &rules(Style::Plain { calls: None }), "<think>").is_err());
        let tools = Rules {
            functions: vec![Function {
                name: "f".into(),
                parameters: Value::Null,
            }],
            ..closed
        };
        assert!(matches!(s.1.compile(&tools), Err(Error::Unsupported(_))));
    }

    #[test]
    fn answers_follow_the_schema_after_free_reasoning() {
        let s = setup();
        let r = Rules {
            format: Format::JsonSchema(person()),
            ..Rules::default()
        };
        let think = " to=self<|message|>まず {考える\n<|eom|><|start|>assistant";
        let ok = "{\"name\": \"山田\",\n \"age\": 30}";
        check(&s, &r, &format!("{think} to=user<|message|>{ok}")).unwrap();
        check(&s, &r, &format!(" to=user<|message|>{ok}")).unwrap();
        let indented = "{\n  \"name\": \"a\",\n  \"age\": 1\n}";
        check(&s, &r, &format!(" to=user<|message|>{indented}")).unwrap();
        for bad in [
            format!("{think} to=user<|message|>はい"),
            " to=user<|message|>{\"age\": 30}".into(),
            " to=user<|message|>{\"name\": \"a\", \"age\": \"30\"}".into(),
            format!(" to=user<|message|>{ok}<|eom|>"),
            " to=other<|message|>".into(),
            think.into(),
            "<|message|>".into(),
            " to=user<|message|>{\n\n\"name\"".into(),
            " to=user<|message|>{  \"name\"".into(),
        ] {
            assert!(check(&s, &r, &bad).is_err(), "{bad}");
        }
        let any = Rules {
            format: Format::JsonObject,
            ..Rules::default()
        };
        check(&s, &any, " to=user<|message|>{\"a\": [1, {\"b\": null}]}").unwrap();
        assert!(check(&s, &any, " to=user<|message|>[1]").is_err());
    }

    fn tools(choice: Choice, parallel: bool) -> Rules {
        let f = |name: &str, parameters| Function {
            name: name.into(),
            parameters,
        };
        Rules {
            functions: vec![
                f(
                    "get_weather",
                    json!({"type": "object", "required": ["city"], "$defs": {"n": {"type": "integer", "minimum": 1}},
                        "properties": {"city": {"type": "string"}, "days": {"$ref": "#/$defs/n"},
                            "unit": {"enum": ["c", "f"]}, "tags": {"type": "array", "items": {"type": "string"}}}}),
                ),
                f("now", Value::Null),
            ],
            choice,
            parallel,
            ..Rules::default()
        }
    }

    fn call(name: &str, args: &[(&str, &str)]) -> String {
        let args: String = args
            .iter()
            .map(|(k, v)| format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n"))
            .collect();
        format!(
            " to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{args}</atem:invoke>\n</atem:function_calls>"
        )
    }

    #[test]
    fn calls_match_the_definitions() {
        let s = setup();
        let r = tools(Choice::Auto, true);
        let next = "<|eom|><|start|>assistant";
        let city = ("city", "<東京>\n& \"x\"");
        let good = [
            call("now", &[]),
            call("get_weather", &[city]),
            // 順序は問わない
            call("get_weather", &[("days", "3"), ("unit", "f"), city]),
            call("get_weather", &[city, ("tags", "[\"a\", \"b\"]")]),
            format!(
                " to=commentary<|message|>調べます{next}{}{next}{}",
                call("now", &[]),
                call("get_weather", &[city])
            ),
            format!("{}{next} to=user<|message|>終わり", call("now", &[])),
            " to=user<|message|>こんにちは".into(),
        ];
        for t in good {
            check(&s, &r, &t).unwrap_or_else(|i| panic!("{i}: {t}"));
        }
        let bad = [
            call("missing", &[]),
            call("now", &[city]),
            call("get_weather", &[]),
            call("get_weather", &[city, city]),
            call("get_weather", &[city, ("days", "0")]),
            call("get_weather", &[city, ("days", "\"3\"")]),
            call("get_weather", &[city, ("unit", "k")]),
            call("get_weather", &[city, ("other", "1")]),
            call("now", &[]).replace("invoke name=\"now", "invoke name=\"get_weather"),
        ];
        for t in bad {
            assert!(check(&s, &r, &t).is_err(), "{t}");
        }
    }

    /// 同じ決まりを、本文の最後に呼び出しを並べる書式で確かめる。
    #[test]
    fn calls_can_follow_the_answer() {
        let s = setup();
        let rules = |choice, parallel| Rules {
            style: Style::Think {
                marks: &THINK,
                open: true,
                done: false,
                calls: Some(Syntax::Tags(&QWEN)),
            },
            ..tools(choice, parallel)
        };
        let call = |name: &str, args: &[(&str, &str)]| {
            let args = args.iter();
            let args = args.map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n"));
            let args: String = args.collect();
            format!("<tool_call>\n<function={name}>\n{args}</function>\n</tool_call>")
        };
        let think = "まず\n</think>\n\n";
        let city = ("city", "<東京>\n</tool_call> \"x\"");
        let now = call("now", &[]);
        let weather = call("get_weather", &[("days", "3"), ("unit", "f"), city]);
        let r = rules(Choice::Auto, true);
        for t in [
            "こんにちは <tool_cal です".to_owned(),
            now.clone(),
            format!("調べます。\n\n{weather}\n{now}"),
            call("get_weather", &[city, ("tags", "[\"a\"]")]),
        ] {
            check(&s, &r, &format!("{think}{t}")).unwrap_or_else(|i| panic!("{i}: {t}"));
        }
        for t in [
            call("missing", &[]),
            call("now", &[city]),
            call("get_weather", &[]),
            call("get_weather", &[city, city]),
            call("get_weather", &[city, ("days", "0")]),
            call("get_weather", &[city, ("unit", "k")]),
            format!("{now}終わり"),
            "説明 <tool_call> です".into(),
        ] {
            assert!(check(&s, &r, &format!("{think}{t}")).is_err(), "{t}");
        }
        let two = format!("{now}\n{now}");
        let named = Choice::Function("now".into());
        for (choice, parallel, want) in [
            (Choice::Auto, false, [true, true, true, false]),
            (Choice::None, true, [true, true, true, true]),
            (Choice::Required, true, [false, true, true, true]),
            (named, true, [false, true, false, false]),
        ] {
            let r = rules(choice, parallel);
            let got = ["はい", &now, &weather, &two];
            let got = got.map(|t| check(&s, &r, &format!("{think}{t}")).is_ok());
            assert_eq!(got, want, "{:?} {parallel}", r.choice);
        }
        let json = Rules {
            format: Format::JsonObject,
            ..rules(Choice::Auto, true)
        };
        check(&s, &json, &format!("{think}{{}}")).unwrap();
        check(&s, &json, &format!("{think}{now}")).unwrap();
        assert!(check(&s, &json, &format!("{think}はい")).is_err());
    }

    /// 引数の全体を JSON で書く 2 つの書式。
    #[test]
    fn calls_can_be_written_as_json() {
        let mut spec = tiny();
        for t in ["[TOOL_CALLS]", "[CALL_ID]", "[ARGS]"] {
            spec.tokens.push(t.into());
            spec.types.push(3);
        }
        let t = Tokenizer::new(&spec).unwrap();
        let s = (t.clone(), Grammars::new(&t, 320).unwrap());
        let qwen = |name: &str, args: &str| {
            format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>")
        };
        let mistral = |name: &str, args: &str| format!("[TOOL_CALLS]{name}[ARGS]{args}");
        type Write<'a> = &'a dyn Fn(&str, &str) -> String;
        for (j, between, call) in [
            (&QWEN3, "\n", &qwen as Write),
            (&MISTRAL, "", &mistral as Write),
        ] {
            let rules = |choice, parallel| Rules {
                style: Style::Plain {
                    calls: Some(Syntax::Json(j)),
                },
                ..tools(choice, parallel)
            };
            let now = call("now", "{}");
            let weather = call("get_weather", "{\"city\": \"}\\\"東京\", \"days\": 3}");
            let two = format!("{now}{between}{weather}");
            let r = rules(Choice::Auto, true);
            for t in ["こんにちは {}", &now, &two, &format!("調べます。{weather}")] {
                check(&s, &r, t).unwrap_or_else(|i| panic!("{i}: {t}"));
            }
            for t in [
                call("missing", "{}"),
                call("now", "{\"city\": \"x\"}"),
                call("get_weather", "{}"),
                call("get_weather", "{\"city\": 3}"),
                call("get_weather", "{\"city\": \"x\", \"days\": 0}"),
                format!("{now}終わり"),
            ] {
                assert!(check(&s, &r, &t).is_err(), "{t}");
            }
            for (choice, parallel, want) in [
                (Choice::Auto, false, [true, true, true, false]),
                (Choice::Required, true, [false, true, true, true]),
                (
                    Choice::Function("now".into()),
                    true,
                    [false, true, false, false],
                ),
            ] {
                let r = rules(choice, parallel);
                let got = ["はい", &now, &weather, &two].map(|t| check(&s, &r, t).is_ok());
                assert_eq!(got, want, "{:?} {parallel}", r.choice);
            }
        }
        let r = Rules {
            style: Style::Plain {
                calls: Some(Syntax::Json(&MISTRAL)),
            },
            ..tools(Choice::Auto, true)
        };
        check(&s, &r, "[TOOL_CALLS]now[CALL_ID]abc123XYZ[ARGS]{}").unwrap();
        assert!(check(&s, &r, "[TOOL_CALLS]now[CALL_ID]abc[ARGS]{}").is_err());
        // 制御トークンのない語彙では使えない
        assert!(matches!(setup().1.compile(&r), Err(Error::Unsupported(_))));
    }

    /// Gemma の書き方でも、定義に合う呼び出しだけを書かせる。
    #[test]
    fn calls_can_be_written_in_the_way_of_gemma() {
        let mut spec = tiny();
        for t in [
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<tool_call|>",
            QUOTE,
        ] {
            spec.tokens.push(t.into());
            spec.types.push(4);
        }
        let t = Tokenizer::new(&spec).unwrap();
        let s = (t.clone(), Grammars::new(&t, 320).unwrap());
        let mut r = tools(Choice::Auto, true);
        r.functions.push(Function {
            name: "tree".into(),
            parameters: json!({"$defs": {"t": {"type": "object", "required": ["v"], "properties": {
                "v": {"type": ["integer", "null"]}, "next": {"$ref": "#/$defs/t"}}}},
                "properties": {"root": {"$ref": "#/$defs/t"}, "free": {}, "map": {"type": "object"}}}),
        });
        let call = |s: &str| {
            let s = s.replace('\'', QUOTE);
            format!("<|tool_call>call:{s}<tool_call|>")
        };
        let good = [
            "now{}",
            "get_weather{city:'}\" 東京'}",
            "get_weather{unit:'f',days:3,city:'x',tags:['a','b']}",
            "get_weather{city:'x',tags:[]}",
            "tree{}",
            "tree{root:{v:1,next:{next:{v:null},v:-2}}}",
            "tree{map:{a:1,b:{c:['d',true]}},free:[{},'x',2.5e3]}",
        ];
        let bad = [
            "missing{}",
            "now{city:'x'}",
            "get_weather{}",
            "get_weather{city:3}",
            "get_weather{city:'x',city:'y'}",
            "get_weather{city:'x',days:0}",
            "get_weather{city:'x',unit:'k'}",
            "get_weather{city:'x',}",
            "tree{root:{next:{v:1}}}",
        ];
        let marks = &CHANNEL;
        for (open, done, before) in [
            (false, true, ""),
            (false, false, "<|channel>thought\n考え\n<channel|>"),
            (true, false, "考え\n<channel|>"),
        ] {
            let calls = Some(Syntax::Json(&GEMMA));
            r.style = Style::Think {
                marks,
                open,
                done,
                calls,
            };
            for t in good.map(call) {
                for t in [format!("{before}{t}"), format!("{before}調べます。{t}{t}")] {
                    check(&s, &r, &t).unwrap_or_else(|i| panic!("{i}: {t}"));
                }
            }
            check(&s, &r, &format!("{before}はい {{}}")).unwrap();
            for t in bad.map(call) {
                assert!(check(&s, &r, &format!("{before}{t}")).is_err(), "{t}");
            }
        }
        r.functions[0].parameters = json!({"properties": {"a:b": {}}});
        assert!(matches!(s.1.compile(&r), Err(Error::Invalid(_))));
    }

    #[test]
    fn choices_limit_the_recipients() {
        let s = setup();
        let answer = " to=user<|message|>はい".to_owned();
        let (now, city) = (call("now", &[]), call("get_weather", &[("city", "x")]));
        let two = format!("{now}<|eom|><|start|>assistant{now}");
        let named = Choice::Function("now".into());
        for (choice, parallel, want) in [
            (Choice::Auto, true, [true, true, true, true]),
            (Choice::Auto, false, [true, true, true, false]),
            (Choice::None, true, [true, false, false, false]),
            (Choice::Required, true, [false, true, true, true]),
            (named, true, [false, true, false, false]),
        ] {
            let r = tools(choice, parallel);
            let got = [&answer, &now, &city, &two].map(|t| check(&s, &r, t).is_ok());
            assert_eq!(got, want, "{:?} {parallel}", r.choice);
        }
    }

    #[test]
    fn unusable_definitions_are_refused_before_starting() {
        let (_, g) = setup();
        let mut all = vec![
            Rules {
                choice: Choice::Required,
                ..Rules::default()
            },
            tools(Choice::Function("missing".into()), true),
        ];
        for s in [
            json!([]),
            json!({"type": "strange"}),
            json!({"type": "string", "pattern": "("}),
            json!({"type": "string", "format": "no-such-format"}),
            json!({"$ref": "https://example.com/x.json"}),
            json!({"not": {"type": "string"}}),
            // 独自の指定で、未対応の語を無視させることはできない
            json!({"x-guidance": {"lenient": true}, "not": {"type": "string"}}),
        ] {
            all.push(Rules {
                format: Format::JsonSchema(s),
                ..Rules::default()
            });
        }
        for (name, p) in [
            ("", json!({})),
            ("a b", json!({})),
            ("f", json!([])),
            ("f", json!({"properties": {}, "required": ["x"]})),
            ("f", json!({"properties": {"x": {"type": "strange"}}})),
        ] {
            let f = Function {
                name: name.into(),
                parameters: p,
            };
            all.push(Rules {
                functions: vec![f],
                ..Rules::default()
            });
        }
        for r in all {
            assert!(matches!(g.compile(&r), Err(Error::Invalid(_))), "{r:?}");
        }
    }

    #[test]
    fn kinds_follow_the_schema() {
        let root = json!({"$defs": {"n": {"type": "integer"}, "loop": {"$ref": "#/$defs/loop"}}});
        for (s, want) in [
            (json!({"$ref": "#/$defs/n"}), Kind::Json),
            (json!({"$ref": "#/$defs/loop"}), Kind::Either),
            (
                json!({"anyOf": [{"type": "string"}, {"enum": ["a"]}]}),
                Kind::Text,
            ),
            (
                json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
                Kind::Either,
            ),
            (
                json!({"allOf": [{"minimum": 1}, {"$ref": "#/$defs/n"}]}),
                Kind::Json,
            ),
            (json!({"type": "string"}), Kind::Text),
            (json!({"type": ["string", "null"]}), Kind::Either),
            (json!({"type": ["integer", "null"]}), Kind::Json),
            (json!({"enum": ["a", "b"]}), Kind::Text),
            (json!({"enum": ["a", 1]}), Kind::Either),
            (json!({"const": 3}), Kind::Json),
            (json!({}), Kind::Either),
        ] {
            assert_eq!(kind(&s, &root), want, "{s}");
        }
    }
}

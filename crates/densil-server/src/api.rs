//! OpenAI 互換のリクエストの解釈。
//!
//! 対応していない指定は、黙って無視すると結果が変わるので、理由を付けて断る。

use crate::App;
use crate::output::Assembler;
use densil_core::{Error, Result, pick, tr};
use densil_engine::Sampling;
use densil_sched::{Constraint, Params, Request};
use densil_text::Style;
use densil_text::grammar::{Choice, Format, Function, Rules};
use serde::Deserialize;
use serde_json::{Map, Value, json};

/// 数秒かかる処理を含まない、共通の指定。
#[derive(Debug, Default, Deserialize)]
struct Common {
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<u32>,
    min_p: Option<f32>,
    seed: Option<i64>,
    stop: Option<OneOrMany>,
    #[serde(default)]
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    /// Densil 独自。`strict` か `fast`。
    mode: Option<String>,
    n: Option<u32>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// 推論に渡せる形にした依頼。
pub struct Order {
    pub request: Request,
    pub constraint: Option<Box<dyn Constraint>>,
    pub assembler: Assembler,
    pub stream: bool,
    pub usage: bool,
    pub warnings: Vec<String>,
}

/// 既定と違う値なら断る。
const NEUTRAL: [(&str, f64); 2] = [("presence_penalty", 0.0), ("frequency_penalty", 0.0)];
const REFUSED: [&str; 8] = [
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "audio",
    "functions",
    "function_call",
    "suffix",
    "best_of",
];

fn no<T>(m: impl Into<String>) -> Result<T> {
    Err(Error::invalid(m))
}

fn read(body: Value) -> Result<Common> {
    if !body.is_object() {
        return no(pick(
            "the body must be a JSON object",
            "本文は JSON のオブジェクトにしてください",
        ));
    }
    let c: Common = serde_json::from_value(body).map_err(|e| Error::invalid(e.to_string()))?;
    if c.n.is_some_and(|n| n != 1) {
        return no(pick("n can only be 1", "n は 1 だけに対応しています"));
    }
    for (k, v) in NEUTRAL {
        if c.rest
            .get(k)
            .is_some_and(|x| !x.is_null() && x.as_f64() != Some(v))
        {
            return no(tr!("{k} is not supported", "{k} には対応していません"));
        }
    }
    for k in REFUSED {
        let empty = |v: &Value| match v {
            Value::Null | Value::Bool(false) => true,
            Value::Object(m) => m.is_empty(),
            Value::Number(n) => k == "best_of" && n.as_u64() == Some(1),
            _ => false,
        };
        if c.rest.get(k).is_some_and(|v| !empty(v)) {
            return no(tr!("{k} is not supported", "{k} には対応していません"));
        }
    }
    if let Some(Value::Array(m)) = c.rest.get("modalities")
        && m.iter().any(|m| m != "text")
    {
        return no(pick(
            "modalities can only be text",
            "modalities は text だけに対応しています",
        ));
    }
    Ok(c)
}

impl Common {
    /// 高速モードは品質を保てないため作っていない(docs/DESIGN.md 7 章)。
    fn warnings(&self) -> Result<Vec<String>> {
        match self.mode.as_deref() {
            None | Some("strict") => Ok(Vec::new()),
            Some("fast") => Ok(vec![fast_warning().into()]),
            Some(m) => no(tr!(
                "there is no mode {m} (use strict or fast)",
                "mode {m} はありません(strict か fast)"
            )),
        }
    }

    fn stops(&self) -> Result<Vec<String>> {
        let v = match &self.stop {
            None => Vec::new(),
            Some(OneOrMany::One(s)) => vec![s.clone()],
            Some(OneOrMany::Many(v)) => v.clone(),
        };
        if v.len() > 16 || v.iter().any(String::is_empty) {
            return no(pick(
                "stop takes up to 16 non-empty strings",
                "stop は、空でない文字列を 16 個まで指定できます",
            ));
        }
        Ok(v)
    }

    fn request(&self, app: &App, prompt: Vec<u32>) -> Result<Request> {
        let (h, n) = (&app.defaults, prompt.len());
        let context = app.context as usize;
        if n >= context {
            return no(tr!(
                "the input of {n} tokens does not fit in the context of {context}",
                "入力 {n} トークンが、コンテキスト長 {context} に収まりません"
            ));
        }
        let left = (context - n) as u32;
        let asked = self.max_completion_tokens.or(self.max_tokens);
        Ok(Request {
            prompt,
            params: Params {
                max_tokens: asked.unwrap_or(app.max_tokens).min(left),
                sampling: Sampling {
                    temperature: self.temperature.unwrap_or(h.temperature),
                    top_k: self.top_k.unwrap_or(h.top_k),
                    top_p: self.top_p.unwrap_or(h.top_p),
                    min_p: self.min_p.unwrap_or(h.min_p),
                    seed: self.seed.map_or_else(|| app.fresh(), |s| s as u64),
                },
                stops: app.tokenizer.stops().to_vec(),
            },
        })
        .and_then(checked)
    }
}

/// `mode: "fast"` への警告。
pub fn fast_warning() -> &'static str {
    pick(
        "There is no fast mode because it cannot keep the quality. This ran in strict mode",
        "高速モードは品質を保てないため用意していません。厳密モードで実行しました",
    )
}

fn checked(r: Request) -> Result<Request> {
    let s = &r.params.sampling;
    if !(0.0..=10.0).contains(&s.temperature) {
        return no(pick(
            "temperature must be from 0 to 10",
            "temperature は 0〜10 で指定してください",
        ));
    }
    if !(s.top_p > 0.0 && s.top_p <= 1.0) || !(0.0..=1.0).contains(&s.min_p) {
        return no(pick(
            "top_p must be above 0 and at most 1, and min_p from 0 to 1",
            "top_p は 0 より大きく 1 以下、min_p は 0〜1 で指定してください",
        ));
    }
    if r.params.max_tokens == 0 {
        return no(pick(
            "max_tokens must be 1 or more",
            "max_tokens は 1 以上にしてください",
        ));
    }
    Ok(r)
}

/// 会話の形を確かめる。テンプレートは知らない役割や種類を黙って捨てるため、先に断る。
fn messages(v: Option<Value>) -> Result<Value> {
    let Some(Value::Array(a)) = v else {
        return no(pick("messages is missing", "messages がありません"));
    };
    if a.is_empty() {
        return no(pick("messages is empty", "messages が空です"));
    }
    for (i, m) in a.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if !["system", "developer", "user", "assistant", "tool"].contains(&role) {
            return no(tr!(
                "messages[{i}]: role {role:?} is not supported",
                "messages[{i}] の role {role:?} には対応していません"
            ));
        }
        match m.get("content") {
            None | Some(Value::Null) if role == "assistant" => {}
            Some(Value::String(_)) => {}
            Some(Value::Array(p)) => {
                for p in p {
                    let t = p.get("type").and_then(Value::as_str).unwrap_or("");
                    let text = p.get("text").is_some_and(Value::is_string);
                    if !["text", "input_text", "output_text"].contains(&t) || !text {
                        return no(tr!(
                            "messages[{i}]: {t:?} is not supported (text only)",
                            "messages[{i}] の {t:?} には対応していません(文章だけを扱えます)"
                        ));
                    }
                }
            }
            _ => {
                return no(tr!(
                    "messages[{i}] has no content",
                    "messages[{i}] の content がありません"
                ));
            }
        }
    }
    Ok(Value::Array(a))
}

fn format(v: Option<&Value>) -> Result<Format> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(Format::Text);
    };
    match v.get("type").and_then(Value::as_str) {
        Some("text") => Ok(Format::Text),
        Some("json_object") => Ok(Format::JsonObject),
        Some("json_schema") => match v.pointer("/json_schema/schema") {
            Some(s) => Ok(Format::JsonSchema(s.clone())),
            None => no(pick(
                "response_format has no json_schema.schema",
                "response_format に json_schema.schema がありません",
            )),
        },
        t => no(tr!(
            "response_format type {t:?} is not supported",
            "response_format の type {t:?} には対応していません"
        )),
    }
}

fn functions(v: Option<&Value>) -> Result<Vec<Function>> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let Value::Array(a) = v else {
        return no(pick("tools must be an array", "tools は配列にしてください"));
    };
    let mut all: Vec<Function> = Vec::new();
    for t in a {
        if t.get("type").and_then(Value::as_str) != Some("function") {
            return no(pick(
                "tools can only contain functions",
                "tools は function だけに対応しています",
            ));
        }
        let Some(name) = t.pointer("/function/name").and_then(Value::as_str) else {
            return no(pick(
                "a function in tools has no name",
                "tools の関数に name がありません",
            ));
        };
        // モデルは宛先の名前で呼び分けるので、メッセージの宛先と同じ名前は使えない
        if ["self", "commentary", "user"].contains(&name) || all.iter().any(|f| f.name == name) {
            return no(tr!(
                "the function name {name} cannot be used, or appears twice",
                "関数の名前 {name} は使えないか、重複しています"
            ));
        }
        all.push(Function {
            name: name.into(),
            parameters: t
                .pointer("/function/parameters")
                .cloned()
                .unwrap_or(Value::Null),
        });
    }
    Ok(all)
}

fn choice(v: Option<&Value>) -> Result<Choice> {
    match v {
        None | Some(Value::Null) => Ok(Choice::Auto),
        Some(Value::String(s)) if s == "auto" => Ok(Choice::Auto),
        Some(Value::String(s)) if s == "none" => Ok(Choice::None),
        Some(Value::String(s)) if s == "required" => Ok(Choice::Required),
        Some(v) => match v.pointer("/function/name").and_then(Value::as_str) {
            Some(name) if v["type"] == "function" => Ok(Choice::Function(name.into())),
            _ => no(tr!(
                "tool_choice {v} is not supported",
                "tool_choice {v} には対応していません"
            )),
        },
    }
}

/// `/v1/chat/completions`。文法の準備を含むので、非同期の処理の外で呼ぶ。
pub fn chat(app: &App, body: Value) -> Result<Order> {
    let mut c = read(body)?;
    let messages = messages(c.rest.remove("messages"))?;
    let mut rules = Rules {
        format: format(c.rest.get("response_format"))?,
        functions: functions(c.rest.get("tools"))?,
        choice: choice(c.rest.get("tool_choice"))?,
        parallel: c.rest.get("parallel_tool_calls") != Some(&Value::Bool(false)),
        style: Style::default(),
    };
    let chat = app.chat.as_ref().ok_or_else(|| {
        Error::unsupported(pick(
            "a model without a chat template",
            "チャットテンプレートのないモデル",
        ))
    })?;
    let mut extra = Map::new();
    if let Some(Value::Object(m)) = c.rest.remove("chat_template_kwargs") {
        extra = m;
    }
    if let Some(e) = c.rest.remove("reasoning_effort").filter(|e| !e.is_null()) {
        extra.insert("reasoning_effort".into(), e);
    }
    if let Format::JsonSchema(s) = &rules.format {
        let v = json!({"type": "json_schema", "json_schema": {"schema": s}});
        extra.insert("response_format".into(), v);
    }
    let tools = c.rest.get("tools").filter(|_| !rules.functions.is_empty());
    let text = chat.render(&messages, tools, &extra)?;
    rules.style = Style::of(&app.tokenizer, &text);
    let request = c.request(app, app.tokenizer.encode(&text)?)?;
    let constraint =
        match rules.needed() || matches!(rules.choice, Choice::Required | Choice::Function(_)) {
            true => Some(Box::new(app.grammars()?.compile(&rules)?) as Box<dyn Constraint>),
            false => None,
        };
    let strict = rules.format != Format::Text;
    Ok(Order {
        assembler: Assembler::chat(
            &app.tokenizer,
            rules.style,
            c.stops()?,
            rules.functions,
            strict,
        ),
        request,
        constraint,
        stream: c.stream.unwrap_or(false),
        usage: c.stream_options.as_ref().is_some_and(|o| o.include_usage),
        warnings: c.warnings()?,
    })
}

/// `/v1/completions`。
pub fn completion(app: &App, body: Value) -> Result<Order> {
    let mut c = read(body)?;
    if c.rest.get("echo") == Some(&Value::Bool(true)) {
        return no(pick("echo is not supported", "echo には対応していません"));
    }
    let ids = |v: &Value| -> Option<Vec<u32>> { serde_json::from_value(v.clone()).ok() };
    let prompt = match c.rest.remove("prompt") {
        Some(Value::Array(mut a)) if a.len() == 1 && !a[0].is_number() => a.pop(),
        p => p,
    };
    let prompt = match prompt {
        Some(Value::String(s)) => {
            let bos = app.tokenizer.bos().filter(|_| app.add_bos);
            let ids = app.tokenizer.encode(&s)?;
            // すでに書かれていれば、重ねて付けない
            let bos = bos.filter(|b| ids.first() != Some(b));
            bos.into_iter().chain(ids).collect()
        }
        Some(v) => match ids(&v) {
            Some(v) => v,
            None => {
                return no(pick(
                    "prompt must be a single string or a single array of tokens",
                    "prompt は、文字列かトークンの配列を 1 つだけ指定してください",
                ));
            }
        },
        None => return no(pick("prompt is missing", "prompt がありません")),
    };
    Ok(Order {
        assembler: Assembler::plain(&app.tokenizer, c.stops()?),
        request: c.request(app, prompt)?,
        constraint: None,
        stream: c.stream.unwrap_or(false),
        usage: c.stream_options.as_ref().is_some_and(|o| o.include_usage),
        warnings: c.warnings()?,
    })
}

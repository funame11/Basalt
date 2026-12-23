//! 実際のモデルで、文法の制約が正しく、遅くならないことを確かめる。
//!
//! `cargo run --release -p densil-sched --example grammar -- <model.dnst> <same | speed> [n=トークン数]`
//!
//! - `same`: 投機なしと投機ありで、制約した出力のトークン列が一致する。最後まで生成したものは JSON として読める。
//! - `speed`: 制約しなくても同じ出力になる質問で、制約の有無による速度の差を交互に測る。

use densil_core::{Error, Result};
use densil_engine::{Backend, Sampling};
use densil_sched::{
    Config, Constraint, Event, Id, Options, Params, Prepared, Request, Runtime, Speculation, Stop,
};
use densil_text::channel::{Channel, Channels, Piece, Style};
use densil_text::grammar::{Choice, Format, Function, Rules};
use densil_text::{Grammar, Grammars};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

struct Case {
    name: &'static str,
    request: Request,
    rules: Rules,
}

fn case(
    r: &Runtime,
    name: &'static str,
    text: &str,
    mut rules: Rules,
    n: u32,
    seed: u64,
) -> Result<Case> {
    let mut extra = Map::new();
    extra.insert("reasoning_effort".into(), "low".into());
    let tools: Vec<Value> = rules
        .functions
        .iter()
        .map(|f| json!({"type": "function", "function": {"name": f.name, "parameters": f.parameters}}))
        .collect();
    let tools = (!tools.is_empty()).then(|| Value::from(tools));
    if let Format::JsonSchema(s) = &rules.format {
        let v = json!({"type": "json_schema", "json_schema": {"schema": s}});
        extra.insert("response_format".into(), v);
    }
    let chat = r
        .chat
        .as_ref()
        .ok_or_else(|| Error::unsupported("テンプレート"))?;
    let messages = json!([{"role": "user", "content": text}]);
    let hint = r.prepared.file.index.sampling;
    let prompt = chat.render(&messages, tools.as_ref(), &extra)?;
    rules.style = Style::of(&r.tokenizer, &prompt);
    Ok(Case {
        name,
        request: Request {
            prompt: r.tokenizer.encode(&prompt)?,
            params: Params {
                max_tokens: n,
                sampling: match seed {
                    0 => Sampling::GREEDY,
                    seed => Sampling {
                        seed,
                        temperature: hint.temperature.unwrap_or(1.0),
                        top_k: hint.top_k.unwrap_or(0),
                        top_p: hint.top_p.unwrap_or(1.0),
                        min_p: 0.0,
                    },
                },
                stops: r.tokenizer.stops().to_vec(),
            },
        },
        rules,
    })
}

type Answers = Vec<(Vec<u32>, Stop)>;

fn run(r: &mut Runtime, cases: &[&Case], rules: Option<&Grammars>) -> Result<Answers> {
    r.sched.forget();
    let mut out: Answers = vec![(Vec::new(), Stop::Cancelled); cases.len()];
    let mut ids = HashMap::<Id, usize>::new();
    for (i, c) in cases.iter().enumerate() {
        let g = rules.map(|g| g.compile(&c.rules)).transpose()?;
        let g = g.map(|g: Grammar| Box::new(g) as Box<dyn Constraint>);
        ids.insert(r.sched.submit_with(c.request.clone(), g)?, i);
    }
    while !r.sched.is_idle() {
        for e in r.step()? {
            match e {
                Event::Token { id, output } => out[ids[&id]].0.push(output.token),
                Event::Done { id, summary } => out[ids[&id]].1 = summary.stop,
            }
        }
    }
    Ok(out)
}

/// 利用者への返答の本文。
fn answer(r: &Runtime, style: Style, tokens: &[u32]) -> Result<String> {
    let (mut c, mut d) = (Channels::new(style), r.tokenizer.decoder());
    let (mut now, mut s) = (Channel::Reasoning, String::new());
    for &t in tokens {
        for p in c.push(&d.push(t)?) {
            match p {
                Piece::Start(n) => now = n,
                Piece::Text(t) if now == Channel::Answer => s += &t,
                Piece::Text(_) => {}
            }
        }
    }
    Ok(s)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or_else(|| Error::invalid("モデルのパスが必要です"))?;
    let part = args
        .next()
        .filter(|p| ["same", "speed"].contains(&p.as_str()));
    let part = part.ok_or_else(|| Error::invalid("same か speed を指定してください"))?;
    let mut n = 64;
    for a in args {
        let v = a.strip_prefix("n=").and_then(|v| v.parse().ok());
        n = v.ok_or_else(|| Error::invalid(format!("引数 {a}")))?;
    }
    let o = Options {
        context: 2048,
        parallel: 4,
        ..Options::default()
    };
    let mut r = Prepared::new(Path::new(&model), &o)?.start(Config::default(), &mut |_| {})?;
    let t = Instant::now();
    let g = Grammars::new(&r.tokenizer, r.engine.limits().vocab)?;
    println!("語彙の準備 {:.2} 秒", t.elapsed().as_secs_f64());

    if part == "same" {
        same(&mut r, &g, n)
    } else {
        speed(&mut r, &g, n)
    }
}

fn schema(v: Value) -> Rules {
    Rules {
        format: Format::JsonSchema(v),
        ..Rules::default()
    }
}

fn same(r: &mut Runtime, g: &Grammars, n: u32) -> Result<()> {
    let staff = json!({"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "object",
        "properties": {"id": {"type": "integer"}, "name": {"type": "string"}, "department": {"enum": ["営業", "開発", "人事"]},
            "skills": {"type": "array", "items": {"type": "string"}, "maxItems": 3}},
        "required": ["id", "name", "department", "skills"], "additionalProperties": false}});
    let review = json!({"type": "object", "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 5},
        "positive": {"type": "boolean"}, "summary": {"type": "string", "maxLength": 60}},
        "required": ["score", "positive", "summary"], "additionalProperties": false});
    let weather = Rules {
        functions: vec![Function {
            name: "get_weather".into(),
            parameters: json!({"type": "object", "required": ["city", "days"], "properties": {
                "city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 7}}}),
        }],
        choice: Choice::Auto,
        parallel: true,
        ..Rules::default()
    };
    // 半分は greedy、半分は抽選。最後の 1 つは、指示と形が合わない
    let cases = [
        case(
            r,
            "配列",
            "架空の社員 3 人分のデータを作ってください。",
            schema(staff),
            n,
            7,
        )?,
        case(
            r,
            "評価",
            "次の感想を評価してください: 味は良いが、待ち時間が長かった。",
            schema(review.clone()),
            n,
            0,
        )?,
        case(
            r,
            "ツール",
            "東京と大阪の、明日から 3 日間の天気を調べてください。",
            weather,
            n,
            7,
        )?,
        case(
            r,
            "合わない指示",
            "Write a haiku about the sea. Do not use JSON.",
            schema(review),
            n,
            0,
        )?,
    ];

    let mut bad = 0;
    let all: Vec<&Case> = cases.iter().collect();
    let mut results = Vec::new();
    for s in [Speculation::Off, Speculation::Auto] {
        r.sched.set_config(|c| c.speculation = s);
        let (t, before) = (Instant::now(), r.sched.counters());
        results.push(run(r, &all, Some(g))?);
        let c = r.sched.counters();
        println!(
            "{s:?}: {:.0} 秒、マスク {} 個、1 個あたり {:.0} µs",
            t.elapsed().as_secs_f64(),
            c.masks - before.masks,
            (c.mask_ns - before.mask_ns) as f64 / (c.masks - before.masks).max(1) as f64 / 1e3
        );
    }
    for (i, c) in cases.iter().enumerate() {
        let (a, b) = (&results[0][i], &results[1][i]);
        let text = answer(r, c.rules.style, &b.0)?;
        let tool = !c.rules.functions.is_empty();
        let valid = b.1 != Stop::Token || tool || serde_json::from_str::<Value>(&text).is_ok();
        let ok = a == b && valid && b.1 != Stop::Constraint;
        bad += usize::from(!ok);
        let shown = if tool {
            r.tokenizer.decode(&b.0)?
        } else {
            text
        };
        let mark = if ok { "一致" } else { "不一致" };
        println!(
            "{mark} {}({} トークン、{:?})\n  {}",
            c.name,
            b.0.len(),
            b.1,
            shown.replace('\n', " ")
        );
    }

    if bad > 0 {
        return Err(Error::Engine(format!("{bad} 件の不一致")));
    }
    Ok(())
}

fn speed(r: &mut Runtime, g: &Grammars, n: u32) -> Result<()> {
    let list = json!({"type": "array", "items": {"type": "object"}});
    let text = "次の情報を持つ架空の社員10人分のJSON配列を出力してください: id, name, department, email, skills(配列)。JSONのみ。コードブロックは使わないでください。";
    let c = case(r, "速度", text, schema(list), n, 0)?;
    run(r, &[&c], None)?;
    let mut total = [0.0; 2];
    for k in 0..3 {
        let mut got = Vec::new();
        for i in if k % 2 == 0 { [0, 1] } else { [1, 0] } {
            let t = Instant::now();
            got.push(run(r, &[&c], (i == 1).then_some(g))?);
            let t = t.elapsed().as_secs_f64();
            println!("制約{} {t:.2} 秒", ["なし", "あり"][i]);
            total[i] += t;
        }
        if got[0] != got[1] {
            return Err(Error::Engine(
                "出力が異なるので、速度を比べられません".into(),
            ));
        }
    }
    println!(
        "制約による速度の変化 {:+.1}%",
        (total[0] / total[1] - 1.0) * 100.0
    );
    Ok(())
}

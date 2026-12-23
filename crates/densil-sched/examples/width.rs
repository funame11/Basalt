//! 投機の幅の自動調整を、固定した幅と比べる。greedy なので、どの幅でも同じ文章になる。
//!
//! `cargo run --release -p densil-sched --example width -- <model.dnst> [widths=0,4,8,16,24] [n=128] [rounds=1]`
//!
//! 幅 0 は投機なし、`auto` は自動。出力は、質問の種類ごとの tok/s。

use densil_core::{Error, Result};
use densil_engine::Sampling;
use densil_sched::{Config, Options, Params, Prepared, Request, Speculation};
use serde_json::{Map, Value, json};
use std::ops::ControlFlow;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let bad = |s: &str| Error::invalid(format!("引数 {s}"));
    let model = args
        .next()
        .ok_or_else(|| Error::invalid("モデルのパスが必要です"))?;
    let mut widths: Vec<Option<usize>> = vec![Some(0), Some(4), Some(8), Some(16), Some(24)];
    let (mut n, mut rounds) = (128, 1);
    for a in args {
        match a.split_once('=') {
            Some(("widths", v)) => {
                widths = v.split(',').map(|x| x.parse().ok()).collect();
            }
            Some(("n", v)) => n = v.parse().map_err(|_| bad(&a))?,
            Some(("rounds", v)) => rounds = v.parse().map_err(|_| bad(&a))?,
            _ => return Err(bad(&a)),
        }
    }
    if !widths.contains(&None) {
        widths.push(None);
    }
    let text =
        std::fs::read("bench/prompts.json").map_err(|e| Error::io("bench/prompts.json", e))?;
    let prompts: Vec<Value> =
        serde_json::from_slice(&text).map_err(|e| Error::format(e.to_string()))?;
    let o = Options {
        context: 2048,
        ..Options::default()
    };
    let c = Config {
        reuse: false,
        ..Config::default()
    };
    let mut r = Prepared::new(Path::new(&model), &o)?.start(c, &mut |_| {})?;
    let mut sum = vec![vec![0.0; 4]; widths.len()];
    let mut texts: Vec<Option<Vec<u32>>> = vec![None; 4];
    println!(
        "幅      code    ja     en    json   平均  (トークン/ステップ、T、ステップ、ドラフト)"
    );
    for round in 0..rounds {
        // 発熱の影響が偏らないよう、回ごとに逆の順で測る
        let mut order: Vec<usize> = (0..widths.len()).collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for w in order {
            r.sched.set_config(|c| {
                c.fixed_tokens = widths[w].filter(|&w| w > 0);
                c.speculation = match widths[w] {
                    Some(0) => Speculation::Off,
                    _ => Speculation::Auto,
                };
            });
            let (first_stats, first_count) = (r.engine_stats()?, r.sched.counters());
            for (k, p) in prompts.iter().take(4).enumerate() {
                let mut extra = Map::new();
                extra.insert("reasoning_effort".into(), "low".into());
                let message = json!([{"role": "user", "content": p["text"]}]);
                let chat = r.chat.as_ref().ok_or_else(|| bad("テンプレート"))?;
                let prompt = r.tokenizer.encode(&chat.render(&message, None, &extra)?)?;
                let q = Request {
                    prompt,
                    params: Params {
                        max_tokens: n,
                        sampling: Sampling::GREEDY,
                        stops: Vec::new(),
                    },
                };
                let (mut first, mut out) = (None, Vec::new());
                r.generate(q, &mut |o| {
                    first.get_or_insert_with(Instant::now);
                    out.push(o.token);
                    ControlFlow::Continue(())
                })?;
                let sec = first.map_or(1.0, |f| f.elapsed().as_secs_f64());
                sum[w][k] += (out.len() - 1) as f64 / sec / f64::from(rounds);
                let same = texts[k].get_or_insert_with(|| out.clone());
                if let Some(i) = same.iter().zip(&out).position(|(a, b)| a != b) {
                    println!("  質問 {k}: {i} トークン目から文章が違います");
                }
            }
            let s = r.engine_stats()?.since(&first_stats);
            let c = r.sched.counters();
            let turns = (c.turns - first_count.turns).max(1) as f64;
            println!(
                "  {:>4}  {:.2}、{:.1}、{:.0} ms、{:.1} ms",
                widths[w].map_or("auto".into(), |w| w.to_string()),
                (c.generated - first_count.generated) as f64 / turns,
                s.tokens as f64 / s.steps as f64,
                s.step_ns as f64 / s.steps as f64 / 1e6,
                s.draft_ns as f64 / s.steps as f64 / 1e6,
            );
        }
    }
    let auto = widths.iter().position(Option::is_none).unwrap_or(0);
    for (w, v) in widths.iter().zip(&sum) {
        let name = w.map_or("auto".into(), |w| w.to_string());
        let each: String = v.iter().map(|x| format!("{x:6.2} ")).collect();
        println!("{name:>4}  {each} {:6.2}", v.iter().sum::<f64>() / 4.0);
    }
    let ratio: String = (0..4)
        .map(|k| {
            let best = (0..widths.len()).filter(|&w| w != auto).map(|w| sum[w][k]);
            format!("{:5.1}% ", sum[auto][k] / best.fold(0.0, f64::max) * 100.0)
        })
        .collect();
    println!("固定した幅の最良に対する自動の割合  {ratio}");
    Ok(())
}

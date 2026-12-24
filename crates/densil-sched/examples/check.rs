//! 実際のモデルで、進め方を変えても出力が変わらないことを確かめる。
//!
//! `cargo run --release -p densil-sched --example check -- <model.dnst> [n=40] [vram=MiB] [no-draft]`
//!
//! 単独・投機なしの結果を基準に、相乗り、投機、担当の移動、書き出しの共有、取り消しを順に試す。

use densil_core::{Error, Result};
use densil_engine::Sampling;
use densil_sched::{
    Config, Event, Id, Options, Params, Prepared, Request, Runtime, Speculation, Stop,
};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

type Answers = Vec<Vec<u32>>;

fn encode(r: &Runtime, system: Option<&str>, text: &Value) -> Result<Vec<u32>> {
    let mut m = Vec::new();
    if let Some(s) = system {
        m.push(json!({"role": "system", "content": s}));
    }
    m.push(json!({"role": "user", "content": text}));
    let mut extra = Map::new();
    extra.insert("reasoning_effort".into(), "low".into());
    let chat = r
        .chat
        .as_ref()
        .ok_or_else(|| Error::unsupported("テンプレート"))?;
    r.tokenizer
        .encode(&chat.render(&Value::from(m), None, &extra)?)
}

/// `all` を同時に `width` 件ずつ進める。`each` はステップごとに呼ぶ。
fn run(
    r: &mut Runtime,
    all: &[Request],
    width: usize,
    each: &mut dyn FnMut(&mut Runtime, usize) -> Result<()>,
) -> Result<Answers> {
    r.sched.forget();
    let (mut out, mut ids) = (vec![Vec::new(); all.len()], HashMap::<Id, usize>::new());
    let (mut next, mut step) = (0, 0);
    loop {
        while next < all.len() && r.sched.active() + r.sched.waiting() < width {
            ids.insert(r.sched.submit(all[next].clone())?, next);
            next += 1;
        }
        if r.sched.is_idle() {
            return Ok(out);
        }
        each(r, step)?;
        step += 1;
        for e in r.step()? {
            if let Event::Token { id, output } = e {
                out[ids[&id]].push(output.token);
            }
        }
    }
}

fn compare(name: &str, want: &Answers, got: &Answers, t: Instant) -> usize {
    let mut bad = 0;
    for (i, (a, b)) in want.iter().zip(got).enumerate() {
        let same = a.iter().zip(b).take_while(|(a, b)| a == b).count();
        if same < a.len() || a.len() != b.len() {
            println!("  質問 {i}: {same} / {} トークン目から違います", a.len());
            bad += 1;
        }
    }
    let n: usize = got.iter().map(Vec::len).sum();
    println!(
        "{name}: {} 件中 {} 件が一致({n} トークン、{:.0} 秒)",
        want.len(),
        want.len() - bad,
        t.elapsed().as_secs_f64()
    );
    bad
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or_else(|| Error::invalid("モデルのパスが必要です"))?;
    let mut o = Options {
        context: 2048,
        parallel: 8,
        kv_tokens: 8 * 1024,
        ..Options::default()
    };
    let (mut n, mut cancels) = (40, 100);
    for a in args {
        let bad = || Error::invalid(format!("引数 {a}"));
        match a.split_once('=') {
            Some(("n", v)) => n = v.parse().map_err(|_| bad())?,
            Some(("cancels", v)) => cancels = v.parse().map_err(|_| bad())?,
            Some(("vram", v)) => {
                o.vram_limit = Some(v.parse::<u64>().map_err(|_| bad())? << 20);
            }
            Some(("parallel", v)) => {
                o.parallel = v.parse().map_err(|_| bad())?;
                o.kv_tokens = o.parallel * 1024;
            }
            None if a == "no-draft" => o.draft = false,
            Some(("small", v)) => o.small = Some(v.into()),
            None if a == "mtp" => o.drafter = Some(densil_core::Drafter::Mtp),
            _ => return Err(bad()),
        }
    }
    let prepared = Prepared::new(Path::new(&model), &o)?;
    prepared
        .plan
        .notes
        .iter()
        .for_each(|n| println!("注意: {n}"));
    let mut r = prepared.start(Config::default(), &mut |_| {})?;
    let p = &r.prepared.plan;
    println!(
        "配置 {:?}、RAM に置く Attention {} 層、ドラフター {}、写し {}",
        p.region,
        p.attn_in_ram(),
        p.draft,
        p.backed
    );
    let text =
        std::fs::read("bench/prompts.json").map_err(|e| Error::io("bench/prompts.json", e))?;
    let prompts: Vec<Value> =
        serde_json::from_slice(&text).map_err(|e| Error::format(e.to_string()))?;
    let hint = r.prepared.file.index.sampling;
    let mut all = Vec::new();
    for (i, p) in prompts.iter().enumerate() {
        // 半分は greedy、半分はモデルの推奨値で抽選する
        let sampling = match i % 2 {
            0 => Sampling::GREEDY,
            _ => Sampling {
                seed: 1000 + i as u64,
                temperature: hint.temperature.unwrap_or(1.0),
                top_k: hint.top_k.unwrap_or(0),
                top_p: hint.top_p.unwrap_or(1.0),
                min_p: 0.0,
            },
        };
        all.push(Request {
            prompt: encode(&r, None, &p["text"])?,
            params: Params {
                max_tokens: n,
                sampling,
                stops: Vec::new(),
            },
        });
    }
    let mut nothing = |_: &mut Runtime, _| Ok(());
    let mut bad = 0;
    let set = |r: &mut Runtime, s| r.sched.set_config(|c| c.speculation = s);

    set(&mut r, Speculation::Off);
    let t = Instant::now();
    let want = run(&mut r, &all, 1, &mut nothing)?;
    compare("単独・投機なし(基準)", &want, &want, t);

    let most = o.parallel as usize;
    let t = Instant::now();
    let got = run(&mut r, &all, most, &mut nothing)?;
    bad += compare(&format!("{most} 件の相乗り・投機なし"), &want, &got, t);

    set(&mut r, Speculation::Ngram);
    let t = Instant::now();
    let got = run(&mut r, &all, 3, &mut nothing)?;
    bad += compare("3 件の相乗り・n-gram", &want, &got, t);

    set(&mut r, Speculation::Auto);
    for width in [1, most] {
        let t = Instant::now();
        let got = run(&mut r, &all, width, &mut nothing)?;
        bad += compare(&format!("{width} 件の相乗り・投機あり"), &want, &got, t);
    }

    // 進行中に、VRAM に常駐する層を外したり戻したりする
    if r.prepared.plan.backed {
        let t = Instant::now();
        let got = run(&mut r, &all, 4, &mut |r, step| match step % 5 {
            4 => r.evict([3, 0, 6, 1][step / 5 % 4]),
            _ => Ok(()),
        })?;
        bad += compare("推論中に層を移動・4 件の相乗り", &want, &got, t);
        r.evict(0)?;
    }

    // 共通のシステムメッセージ。使い回しの有無で比べる
    let system = "あなたは正確さを重んじる助手です。".repeat(60);
    let mut shared = Vec::new();
    for (p, q) in prompts.iter().zip(&all).take(4) {
        shared.push(Request {
            prompt: encode(&r, Some(&system), &p["text"])?,
            params: Params {
                max_tokens: 16,
                ..q.params.clone()
            },
        });
    }
    let mut runs = Vec::new();
    for reuse in [false, true] {
        r.sched.set_config(|c| c.reuse = reuse);
        let (t, before) = (Instant::now(), r.sched.counters().computed);
        runs.push(run(&mut r, &shared, 4, &mut nothing)?);
        println!(
            "  共通の書き出し {}: 計算したトークン {}、{:.1} 秒",
            if reuse {
                "使い回す"
            } else {
                "使い回さない"
            },
            r.sched.counters().computed - before,
            t.elapsed().as_secs_f64()
        );
    }
    bad += compare("書き出しの共有", &runs[0], &runs[1], Instant::now());

    // さまざまな時点で取り消す
    let (used, mut slow, mut count) = (r.engine.info()?.vram_used, Duration::ZERO, 0);
    while count < cancels {
        // 速いモデルでも、取り消す前に答え終わらない長さにする
        let mut q = all[count % 8].clone();
        q.params.max_tokens = 1000;
        let id = r.sched.submit(q)?;
        let c = r.sched.canceller();
        let wait = Duration::from_micros(count as u64 * 7919 % 400_000);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            std::thread::sleep(wait);
            let _ = tx.send(Instant::now());
            c.cancel(id);
        });
        let stop = 'done: loop {
            for e in r.step()? {
                if let Event::Done { summary, .. } = e {
                    break 'done summary.stop;
                }
            }
        };
        if stop != Stop::Cancelled {
            println!("  取り消しの結果が {stop:?}");
            bad += 1;
        }
        if let Ok(at) = rx.recv() {
            slow = slow.max(at.elapsed());
        }
        count += 1;
    }
    r.sched.forget();
    let left = r.sched.kv_used();
    println!(
        "取り消し {count} 回: 止まるまで最大 {:.0} ms、残った KV {left:?}、VRAM の増加 {} バイト",
        slow.as_secs_f64() * 1e3,
        r.engine.info()?.vram_used - used
    );
    bad += usize::from(left != (0, 0));
    let t = Instant::now();
    let got = run(&mut r, &all[..2], 2, &mut nothing)?;
    bad += compare("取り消しのあと", &want[..2].to_vec(), &got, t);
    println!(
        "{}",
        if bad == 0 {
            "すべて合格"
        } else {
            "不一致あり"
        }
    );
    if bad > 0 {
        return Err(Error::Engine(format!("{bad} 件の不一致")));
    }
    Ok(())
}

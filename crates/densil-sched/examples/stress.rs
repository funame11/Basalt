//! 実際のモデルで、長い入力が割り込んだときの間隔と、メモリが逼迫したときの縮退を確かめる。
//!
//! `cargo run --release -p densil-sched --example stress -- <model.dnst> [limit=0.6]`

use densil_core::{Error, Result};
use densil_engine::Sampling;
use densil_sched::{Config, Event, Id, Options, Params, Prepared, Request, Runtime};
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

fn request(r: &Runtime, text: &str, max_tokens: u32) -> Result<Request> {
    Ok(Request {
        prompt: r.tokenizer.encode(text)?,
        params: Params {
            max_tokens,
            sampling: Sampling::GREEDY,
            stops: Vec::new(),
        },
    })
}

/// 進めながら、リクエストごとの (出力, 出力の間隔) を集める。
#[derive(Default)]
struct Log {
    out: HashMap<Id, Vec<u32>>,
    last: HashMap<Id, Instant>,
    gaps: HashMap<Id, Vec<f64>>,
}

impl Log {
    fn step(&mut self, r: &mut Runtime) -> Result<()> {
        let events = r.step()?;
        let now = Instant::now();
        for e in events {
            if let Event::Token { id, output } = e {
                self.out.entry(id).or_default().push(output.token);
                if let Some(t) = self.last.insert(id, now)
                    && t != now
                {
                    let gap = (now - t).as_secs_f64();
                    self.gaps.entry(id).or_default().push(gap);
                }
            }
        }
        Ok(())
    }
    fn count(&self, id: Id) -> usize {
        self.out.get(&id).map_or(0, Vec::len)
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or_else(|| Error::invalid("モデルのパスが必要です"))?;
    let mut limit = 0.6;
    for a in args {
        let v = a.strip_prefix("limit=").and_then(|v| v.parse().ok());
        limit = v.ok_or_else(|| Error::invalid(format!("引数 {a}")))?;
    }
    let o = Options {
        context: 4096,
        parallel: 4,
        kv_tokens: 4 * 4096,
        ..Options::default()
    };
    let c = Config {
        itl_limit_s: limit,
        ..Config::default()
    };
    let mut r = Prepared::new(Path::new(&model), &o)?.start(c, &mut |_| {})?;

    // 1. 生成中の 2 件に、約 2,000 トークンの入力が割り込む
    let long: String = (0..220)
        .map(|i| format!("Item {i}: the quick brown fox. "))
        .collect();
    let mut log = Log::default();
    let short = [
        request(&r, "The history of Rome begins", 120)?,
        request(&r, "def quicksort(a):\n", 120)?,
    ];
    let a = short
        .iter()
        .map(|q| r.sched.submit(q.clone()))
        .collect::<Result<Vec<_>>>()?;
    while a.iter().any(|&i| log.count(i) < 20) {
        log.step(&mut r)?;
    }
    log.gaps.clear();
    let q = request(&r, &long, 4)?;
    let (n, t) = (q.prompt.len(), Instant::now());
    let b = r.sched.submit(q)?;
    let mut during = HashMap::new();
    while log.count(b) == 0 {
        log.step(&mut r)?;
        during = log.gaps.clone();
        if r.sched.is_idle() {
            break;
        }
    }
    let first = t.elapsed().as_secs_f64();
    let mut gaps: Vec<f64> = a
        .iter()
        .flat_map(|i| during.get(i).cloned().unwrap_or_default())
        .collect();
    gaps.sort_by(f64::total_cmp);
    let over = gaps.iter().filter(|&&g| g > limit).count();
    println!(
        "{n} トークンの入力が割り込む間の、ほかの 2 件の出力の間隔: 中央値 {:.0} ms、最大 {:.0} ms、上限 {:.0} ms を超えた回数 {over} / {}",
        gaps[gaps.len() / 2] * 1e3,
        gaps[gaps.len() - 1] * 1e3,
        limit * 1e3,
        gaps.len()
    );
    println!("割り込んだ入力の最初のトークンまで {first:.1} 秒");
    while !r.sched.is_idle() {
        log.step(&mut r)?;
    }

    // 2. 空きメモリの値だけを偽って、縮退と回復を起こす
    let all: Vec<_> = [
        "The history of Rome begins",
        "def quicksort(a):\n",
        "Once upon a time",
        "Water boils at",
        "The capital of France is",
        "In 1969,",
    ]
    .iter()
    .map(|t| request(&r, t, 100))
    .collect::<Result<_>>()?;
    let mut runs = Vec::new();
    for tight in [false, true] {
        r.sched.forget();
        let mut log = Log::default();
        let ids = all
            .iter()
            .map(|q| r.sched.submit(q.clone()))
            .collect::<Result<Vec<_>>>()?;
        let (start, mut most) = (Instant::now(), 0);
        if tight {
            // 最初の 9 秒は VRAM の空きがなく、その後は十分にある
            r.probe = Box::new(move || {
                let short = start.elapsed() < Duration::from_secs(9);
                Ok((if short { 8 << 20 } else { 8 << 30 }, 8 << 30))
            });
        }
        while !r.sched.is_idle() {
            log.step(&mut r)?;
            most = most.max(r.sched.active());
            for l in r.take_log() {
                println!(
                    "  {:5.1} 秒 同時 {} 件: {l}",
                    start.elapsed().as_secs_f64(),
                    r.sched.active()
                );
            }
        }
        println!(
            "{}: {:.1} 秒、同時に最大 {most} 件、中断 {} 回",
            if tight {
                "逼迫あり"
            } else {
                "逼迫なし"
            },
            start.elapsed().as_secs_f64(),
            r.sched.counters().preempted
        );
        runs.push(ids.iter().map(|i| log.out[i].clone()).collect::<Vec<_>>());
    }
    let same = runs[0].iter().zip(&runs[1]).filter(|(a, b)| a == b).count();
    println!("出力の一致 {same} / {} 件", all.len());
    // 余裕が続けば、段階は 15 秒ごとに 1 つずつ戻る
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(66) {
        r.watch_memory()?;
        std::thread::sleep(Duration::from_millis(100));
        for l in r.take_log() {
            println!("  回復 {:4.0} 秒: {l}", start.elapsed().as_secs_f64());
        }
    }
    if over > 0 || same < all.len() {
        return Err(Error::Engine("条件を満たしていません".into()));
    }
    Ok(())
}

//! 対話と速度の測定。

use crate::open::Open;
use basalt_core::{Error, Result};
use basalt_engine::{Backend, Sampling};
use basalt_sched::{Params, Runtime, Session, Stop, Summary};
use basalt_text::channel::{Channel, Channels, Piece};
use serde_json::{Map, Value, json};
use std::io::{BufRead, IsTerminal, Write};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(clap::Args)]
pub struct Run {
    #[command(flatten)]
    open: Open,
    /// 1 回だけ答えて終わる
    #[arg(short, long)]
    prompt: Option<String>,
    /// システムメッセージ
    #[arg(long)]
    system: Option<String>,
    /// 1 回の返答で生成する最大のトークン数
    #[arg(short = 'n', long, default_value_t = 2048)]
    max_tokens: u32,
    /// 0 なら常に最も確率の高いトークンを選ぶ。省略するとモデルの推奨値
    #[arg(long)]
    temperature: Option<f32>,
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long)]
    top_k: Option<u32>,
    #[arg(long)]
    min_p: Option<f32>,
    /// 省略すると毎回変わる
    #[arg(long)]
    seed: Option<u64>,
    /// 推論の強さ(low、medium、high など。モデルのテンプレートに渡す)
    #[arg(long)]
    reasoning: Option<String>,
    /// 推論の内容を表示しない
    #[arg(long)]
    hide_reasoning: bool,
}

#[derive(clap::Args)]
pub struct Bench {
    #[command(flatten)]
    open: Open,
    /// 質問の一覧
    #[arg(long, default_value = "bench/prompts.json")]
    prompts: PathBuf,
    #[arg(short = 'n', long, default_value_t = 64)]
    max_tokens: u32,
    /// 質問の代わりに、指定したトークン数のステップを繰り返し、時間の変化を見る
    #[arg(long, value_name = "トークン数", value_parser = clap::value_parser!(u32).range(1..=64))]
    steps: Option<u32>,
    /// --steps で繰り返す秒数
    #[arg(long, default_value_t = 40, requires = "steps")]
    seconds: u64,
    /// 結果を書き出す JSON ファイル
    #[arg(short, long)]
    out: Option<PathBuf>,
}

fn encode(r: &Runtime, messages: &[Value], reasoning: Option<&str>) -> Result<Vec<u32>> {
    let chat = r
        .chat
        .as_ref()
        .ok_or_else(|| Error::unsupported("チャットテンプレートのないモデル"))?;
    let mut extra = Map::new();
    if let Some(s) = reasoning {
        extra.insert("reasoning_effort".into(), s.into());
    }
    r.tokenizer
        .encode(&chat.render(&Value::from(messages), None, &extra)?)
}

pub fn run(a: Run) -> Result<()> {
    let mut r = a.open.start()?;
    let hint = r.prepared.file.index.sampling;
    let clock = SystemTime::now().duration_since(UNIX_EPOCH);
    let mut params = Params {
        max_tokens: a.max_tokens,
        sampling: Sampling {
            temperature: a.temperature.or(hint.temperature).unwrap_or(1.0),
            top_k: a.top_k.or(hint.top_k).unwrap_or(0),
            top_p: a.top_p.or(hint.top_p).unwrap_or(1.0),
            min_p: a.min_p.unwrap_or(0.0),
            seed: a.seed.unwrap_or(clock.map_or(0, |d| d.as_nanos() as u64)),
        },
        stops: r.tokenizer.stops().to_vec(),
    };
    let mut session = Session::new();
    let mut messages = Vec::new();
    if let Some(s) = &a.system {
        messages.push(json!({"role": "system", "content": s}));
    }
    let one_shot = a.prompt.is_some();
    let mut next = a.prompt.clone();
    let stdin = std::io::stdin();
    if !one_shot && stdin.is_terminal() {
        eprintln!("空行か Ctrl+Z で終了します");
    }
    loop {
        let text = match next.take() {
            Some(t) => t,
            None => {
                if stdin.is_terminal() {
                    eprint!("\n> ");
                }
                let mut line = String::new();
                let n = stdin
                    .lock()
                    .read_line(&mut line)
                    .map_err(|e| Error::io("標準入力", e))?;
                if n == 0 || line.trim().is_empty() {
                    return Ok(());
                }
                line.trim_end().to_owned()
            }
        };
        messages.push(json!({"role": "user", "content": text}));
        let prompt = encode(&r, &messages, a.reasoning.as_deref())?;
        let answer = reply(&mut r, &mut session, &prompt, &params, !a.hide_reasoning)?;
        messages.push(json!({"role": "assistant", "content": answer}));
        if one_shot {
            return Ok(());
        }
        params.sampling.seed = params.sampling.seed.wrapping_add(1);
    }
}

/// 1 回分の返答を表示しながら生成し、利用者向けの本文を返す。
fn reply(
    r: &mut Runtime,
    s: &mut Session,
    prompt: &[u32],
    p: &Params,
    reasoning: bool,
) -> Result<String> {
    let color = std::io::stdout().is_terminal();
    let (mut decoder, mut channels) = (r.tokenizer.decoder(), Channels::default());
    let (mut now, mut answer, mut failed) = (Channel::Answer, String::new(), None);
    let mut show = |text: &str| {
        match channels.push(text) {
            Some(Piece::Start(c)) => {
                if now != Channel::Answer && (reasoning || now != Channel::Reasoning) {
                    println!("{}", if color { "\x1b[0m" } else { "" });
                }
                if color && c != Channel::Answer {
                    print!("\x1b[90m");
                }
                if let Channel::Tool(t) = &c {
                    print!("[{t}] ");
                }
                now = c;
            }
            Some(Piece::Text(t)) => {
                if now == Channel::Answer {
                    answer.push_str(&t);
                }
                if reasoning || now != Channel::Reasoning {
                    print!("{t}");
                }
            }
            None => {}
        }
        let _ = std::io::stdout().flush();
    };
    let t0 = Instant::now();
    let mut first = None;
    let sum = s.generate(&mut r.engine, prompt, p, &mut |o| {
        first.get_or_insert_with(Instant::now);
        match decoder.push(o.token) {
            Ok(t) => {
                if !t.is_empty() {
                    show(&t);
                }
                ControlFlow::Continue(())
            }
            Err(e) => {
                failed = Some(e);
                ControlFlow::Break(())
            }
        }
    })?;
    show(&decoder.finish()?);
    println!("{}", if color { "\x1b[0m" } else { "" });
    if let Some(e) = failed {
        return Err(e);
    }
    let first = first.unwrap_or(t0);
    let why = match sum.stop {
        Stop::MaxTokens => "、最大の長さで終了",
        Stop::Context => "、コンテキスト長で終了",
        Stop::Token | Stop::Caller => "",
    };
    eprintln!(
        "[入力 {} トークン {:.1} 秒、生成 {} トークン {:.1} tok/s{why}]",
        sum.prefilled,
        (first - t0).as_secs_f64(),
        sum.generated,
        speed(&sum, first)
    );
    Ok(answer)
}

/// 最初のトークンが出たあとの速度。
fn speed(s: &Summary, first: Instant) -> f64 {
    f64::from(s.generated.saturating_sub(1)) / first.elapsed().as_secs_f64().max(1e-9)
}

fn soak(r: &mut Runtime, t: u32, seconds: u64) -> Result<()> {
    println!(
        "経過    ステップ(中央値、最大)  GPU 待ち  RAM 側      CPU / 内蔵 GPU     割合         PCIe"
    );
    let start = Instant::now();
    while start.elapsed().as_secs() < seconds {
        let (begin, first, mut times) = (Instant::now(), r.engine.stats()?, Vec::new());
        while begin.elapsed().as_secs_f64() < 2.5 {
            times.push(r.step(t)?);
        }
        times.sort_by(f64::total_cmp);
        let s = r.engine.stats()?.since(&first);
        let gb = |b: u64, ns: u64| b as f64 / ns.max(1) as f64;
        println!(
            "{:4} 秒  {:7.0}、{:5.0} ms       {:4.0} ms   {:4.1} GB/s   {:4.1} / {:4.1} GB/s   {:.2} / {:.2}  {:4.1} GB/s",
            start.elapsed().as_secs(),
            times[times.len() / 2] * 1e3,
            times[times.len() - 1] * 1e3,
            s.gpu_wait_ns as f64 / s.steps as f64 / 1e6,
            gb(s.ram_bytes, s.ram_ns),
            gb(s.cpu_bytes, s.ram_ns),
            gb(s.igpu_bytes, s.ram_ns),
            s.igpu_share[0],
            s.igpu_share[1],
            gb(s.copy_bytes, s.step_ns),
        );
    }
    Ok(())
}

pub fn bench(a: Bench) -> Result<()> {
    if let Some(t) = a.steps {
        return soak(&mut a.open.start()?, t, a.seconds);
    }
    let text = std::fs::read(&a.prompts).map_err(|e| Error::io(a.prompts.display(), e))?;
    let prompts: Vec<Value> = serde_json::from_slice(&text)
        .map_err(|e| Error::format(format!("{}: {e}", a.prompts.display())))?;
    let mut r = a.open.start()?;
    let params = Params {
        max_tokens: a.max_tokens,
        sampling: Sampling::GREEDY,
        stops: r.tokenizer.stops().to_vec(),
    };
    let warm = encode(
        &r,
        &[json!({"role": "user", "content": "こんにちは"})],
        Some("low"),
    )?;
    Session::new().generate(
        &mut r.engine,
        &warm,
        &Params {
            max_tokens: 12,
            ..params.clone()
        },
        &mut |_| ControlFlow::Continue(()),
    )?;
    println!("質問   入力   最初のトークン  生成   速度");
    let peak = r.engine.info()?.pcie_peak;
    let mut rows = Vec::new();
    let (mut rate, mut ttft) = (0.0, 0.0);
    let start = r.engine.stats()?;
    let wall = Instant::now();
    for p in &prompts {
        let q = encode(
            &r,
            &[json!({"role": "user", "content": p["text"]})],
            Some("low"),
        )?;
        let (t0, mut first, mut out) = (Instant::now(), None, Vec::new());
        // 質問ごとに新しい会話として始め、前の質問と共通する部分も計算し直す
        let s = Session::new().generate(&mut r.engine, &q, &params, &mut |o| {
            first.get_or_insert_with(Instant::now);
            out.push(o.token);
            ControlFlow::Continue(())
        })?;
        let first = first.unwrap_or(t0);
        let (tok_s, wait) = (speed(&s, first), (first - t0).as_secs_f64());
        let kind = p["kind"].as_str().unwrap_or("?");
        println!(
            "{kind:<6} {:<6} {wait:6.2} 秒       {:<6} {tok_s:.2} tok/s",
            s.prefilled, s.generated
        );
        rate += tok_s;
        ttft += wait;
        rows.push(json!({"kind": kind, "prompt": s.prefilled, "tokens": s.generated, "ttft_s": wait, "tok_s": tok_s,
            "text": r.tokenizer.decode(&out)?}));
    }
    let wall = wall.elapsed().as_secs_f64();
    let s = r.engine.stats()?.since(&start);
    let (n, sec) = (prompts.len() as f64, s.step_ns as f64 / 1e9);
    let total: f64 = rows.iter().filter_map(|r| r["tokens"].as_f64()).sum();
    let gb = |b: u64, ns: u64| b as f64 / ns.max(1) as f64;
    println!(
        "\n平均 {:.2} tok/s、最初のトークン {:.2} 秒、入力処理を含む全体 {:.2} tok/s",
        rate / n,
        ttft / n,
        total / wall
    );
    println!(
        "RAM 側 {:.1} GB/s(内蔵 GPU {:.0}%)、PCIe {:.1} GB/s(利用率 {:.0}%)、GPU 稼働 {:.0}%、Tier 3 ヒット率 {:.0}%",
        gb(s.ram_bytes, s.ram_ns),
        s.igpu_bytes as f64 / s.ram_bytes.max(1) as f64 * 100.0,
        s.copy_bytes as f64 / sec / 1e9,
        s.pcie_utilization(peak) * 100.0,
        s.gpu_utilization() * 100.0,
        s.tier3_hit_rate() * 100.0
    );
    if let Some(p) = &a.out {
        let v = json!({"concurrency": 1, "max_tokens": a.max_tokens, "request_tok_s_mean": rate / n, "ttft_s_mean": ttft / n,
            "total_tok_s_wall": total / wall, "ram_side_gb_s": gb(s.ram_bytes, s.ram_ns), "pcie_utilization": s.pcie_utilization(peak),
            "gpu_utilization": s.gpu_utilization(), "tier3_hit_rate": s.tier3_hit_rate(), "requests": rows});
        let v = serde_json::to_vec_pretty(&v).map_err(|e| Error::invalid(e.to_string()))?;
        std::fs::write(p, v).map_err(|e| Error::io(p.display(), e))?;
    }
    Ok(())
}

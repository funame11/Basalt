//! 対話と速度の測定。

use crate::open::Open;
use densil_core::{Error, Result, pick, say, tr};
use densil_engine::Sampling;
use densil_sched::{Config, Event, Id, Params, Request, Runtime, Speculation, Stop};
use densil_text::channel::{Channel, Channels, Piece, Style};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::{BufRead, IsTerminal, Write};
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(clap::Args)]
pub struct Run {
    #[command(flatten)]
    open: Open,
    /// Answer this once, then exit
    #[arg(short, long)]
    prompt: Option<String>,
    /// System message
    #[arg(long)]
    system: Option<String>,
    /// Most tokens to generate per reply
    #[arg(short = 'n', long, default_value_t = 2048)]
    max_tokens: u32,
    /// 0 always picks the most likely token. Defaults to the model's recommended value
    #[arg(long)]
    temperature: Option<f32>,
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long)]
    top_k: Option<u32>,
    #[arg(long)]
    min_p: Option<f32>,
    /// Changes every time if left out
    #[arg(long)]
    seed: Option<u64>,
    /// Reasoning effort, such as low, medium or high (passed to the model's template)
    #[arg(long)]
    reasoning: Option<String>,
    /// Hide the reasoning
    #[arg(long)]
    hide_reasoning: bool,
}

#[derive(clap::Args)]
pub struct Bench {
    #[command(flatten)]
    open: Open,
    /// List of prompts
    #[arg(long, default_value = "bench/prompts.json")]
    prompts: PathBuf,
    #[arg(short = 'n', long, default_value_t = 64)]
    max_tokens: u32,
    /// Requests to run at once
    #[arg(short, long, default_value_t = 1)]
    parallel: u32,
    /// How many prompts to use. Defaults to all
    #[arg(long)]
    count: Option<usize>,
    /// Speculation: off, ngram (repeats of earlier text only), or auto (also uses the drafter)
    #[arg(long, value_enum, default_value_t = Spec::Auto)]
    spec: Spec,
    /// Fix the number of tokens per step when speculating
    #[arg(long, value_name = "TOKENS")]
    width: Option<usize>,
    /// Reuse computation for prompts that start the same way
    #[arg(long)]
    reuse: bool,
    /// 0 means greedy
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    /// Instead of prompts, repeat steps of this many tokens and show how their time changes
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..=64))]
    steps: Option<u32>,
    /// How many seconds to repeat for with --steps
    #[arg(long, default_value_t = 40, requires = "steps")]
    seconds: u64,
    /// JSON file to write the results to
    #[arg(short, long)]
    out: Option<PathBuf>,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Spec {
    Off,
    Ngram,
    Auto,
}

fn encode(r: &Runtime, messages: &[Value], reasoning: Option<&str>) -> Result<(Vec<u32>, Style)> {
    let chat = r.chat.as_ref().ok_or_else(|| {
        Error::unsupported(pick(
            "a model without a chat template",
            "チャットテンプレートのないモデル",
        ))
    })?;
    let mut extra = Map::new();
    if let Some(s) = reasoning {
        extra.insert("reasoning_effort".into(), s.into());
    }
    let text = chat.render(&Value::from(messages), None, &extra)?;
    Ok((r.tokenizer.encode(&text)?, Style::of(&r.tokenizer, &text)))
}

pub fn run(a: Run) -> Result<()> {
    let mut r = a.open.start(1, Config::default())?;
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
    let mut messages = Vec::new();
    if let Some(s) = &a.system {
        messages.push(json!({"role": "system", "content": s}));
    }
    let one_shot = a.prompt.is_some();
    let mut next = a.prompt.clone();
    let stdin = std::io::stdin();
    if !one_shot && stdin.is_terminal() {
        eprintln!(
            "{}",
            pick(
                "Press Enter on an empty line, or Ctrl+Z, to quit",
                "空行か Ctrl+Z で終了します"
            )
        );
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
                    .map_err(|e| Error::io(pick("standard input", "標準入力"), e))?;
                if n == 0 || line.trim().is_empty() {
                    return Ok(());
                }
                line.trim_end().to_owned()
            }
        };
        messages.push(json!({"role": "user", "content": text}));
        let (prompt, style) = encode(&r, &messages, a.reasoning.as_deref())?;
        let (answer, thought) = reply(&mut r, prompt, style, &params, !a.hide_reasoning)?;
        let mut m = json!({"role": "assistant", "content": answer});
        if matches!(style, Style::Think { .. }) {
            // テンプレートが履歴に推論も入れるモデルでは、残さないと計算を使い回せない
            m["reasoning_content"] = thought.into();
        }
        messages.push(m);
        if one_shot {
            return Ok(());
        }
        params.sampling.seed = params.sampling.seed.wrapping_add(1);
    }
}

/// 1 回分の返答を表示しながら生成し、利用者向けの本文と、推論を返す。
fn reply(
    r: &mut Runtime,
    prompt: Vec<u32>,
    style: Style,
    p: &Params,
    reasoning: bool,
) -> Result<(String, String)> {
    let color = std::io::stdout().is_terminal();
    let (mut decoder, mut channels) = (r.tokenizer.decoder(), Channels::new(style));
    let (mut now, mut failed) = (Channel::Answer, None);
    let (mut answer, mut thought) = (String::new(), String::new());
    let mut show = |text: &str| {
        for piece in channels.push(text) {
            match piece {
                Piece::Start(c) => {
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
                Piece::Text(t) => {
                    match now {
                        Channel::Answer => answer.push_str(&t),
                        Channel::Reasoning => thought.push_str(&t),
                        _ => {}
                    }
                    if reasoning || now != Channel::Reasoning {
                        print!("{t}");
                    }
                }
            }
        }
        let _ = std::io::stdout().flush();
    };
    let t0 = Instant::now();
    let mut first = None;
    let q = Request {
        prompt,
        params: p.clone(),
    };
    let sum = r.generate(q, &mut |o| {
        first.get_or_insert_with(Instant::now);
        if p.stops.contains(&o.token) {
            return ControlFlow::Continue(());
        }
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
        Stop::MaxTokens => pick(", stopped at the length limit", "、最大の長さで終了"),
        Stop::Context => pick(", stopped at the context limit", "、コンテキスト長で終了"),
        Stop::Constraint => pick(
            ", stopped because the output constraint could not continue",
            "、出力の制約を続けられず終了",
        ),
        Stop::Token | Stop::Cancelled => "",
    };
    eprintln!(
        "{}",
        tr!(
            "[input: {} tokens in {:.1} s, output: {} tokens at {:.1} tok/s{why}]",
            "[入力 {} トークン {:.1} 秒、生成 {} トークン {:.1} tok/s{why}]",
            sum.prompt - sum.reused,
            (first - t0).as_secs_f64(),
            sum.generated,
            f64::from(sum.generated.saturating_sub(1)) / first.elapsed().as_secs_f64().max(1e-9)
        )
    );
    Ok((answer, thought))
}

fn soak(r: &mut Runtime, t: u32, seconds: u64) -> Result<()> {
    say!(
        "Time    Step (median, max)      GPU wait  RAM side    CPU / iGPU         Share        PCIe",
        "経過    ステップ(中央値、最大)  GPU 待ち  RAM 側      CPU / 内蔵 GPU     割合         PCIe"
    );
    let start = Instant::now();
    while start.elapsed().as_secs() < seconds {
        let (begin, first, mut times) = (Instant::now(), r.engine_stats()?, Vec::new());
        while begin.elapsed().as_secs_f64() < 2.5 {
            times.push(r.time_once(t)?);
        }
        times.sort_by(f64::total_cmp);
        let s = r.engine_stats()?.since(&first);
        let gb = |b: u64, ns: u64| b as f64 / ns.max(1) as f64;
        say!(
            "{:4} s  {:7.0}, {:5.0} ms       {:4.0} ms   {:4.1} GB/s   {:4.1} / {:4.1} GB/s   {:.2} / {:.2}  {:4.1} GB/s",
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

/// 測定した 1 リクエスト。
struct Row {
    kind: String,
    tokens: Vec<u32>,
    start: Instant,
    first: Option<Instant>,
    last: Instant,
    prompt: u32,
}

impl Row {
    fn ttft(&self) -> f64 {
        (self.first.unwrap_or(self.last) - self.start).as_secs_f64()
    }
    /// 最初のトークンが出たあとの速度。
    fn speed(&self) -> f64 {
        let t = (self.last - self.first.unwrap_or(self.last)).as_secs_f64();
        self.tokens.len().saturating_sub(1) as f64 / t.max(1e-9)
    }
}

pub fn bench(a: Bench) -> Result<()> {
    let config = Config {
        speculation: match a.spec {
            Spec::Off => Speculation::Off,
            Spec::Ngram => Speculation::Ngram,
            Spec::Auto => Speculation::Auto,
        },
        fixed_tokens: a.width,
        reuse: a.reuse,
        ..Config::default()
    };
    if let Some(t) = a.steps {
        return soak(&mut a.open.start(a.parallel, config)?, t, a.seconds);
    }
    let text = std::fs::read(&a.prompts).map_err(|e| Error::io(a.prompts.display(), e))?;
    let mut prompts: Vec<Value> = serde_json::from_slice(&text)
        .map_err(|e| Error::format(format!("{}: {e}", a.prompts.display())))?;
    prompts.truncate(a.count.unwrap_or(usize::MAX));
    let mut r = a.open.start(a.parallel, config)?;
    let params = Params {
        max_tokens: a.max_tokens,
        sampling: Sampling {
            temperature: a.temperature,
            seed: 1,
            ..Sampling::GREEDY
        },
        stops: r.tokenizer.stops().to_vec(),
    };
    let ask = |r: &Runtime, text: &Value, max_tokens: u32| -> Result<Request> {
        let message = json!({"role": "user", "content": text});
        Ok(Request {
            prompt: encode(r, &[message], Some("low"))?.0,
            params: Params {
                max_tokens,
                ..params.clone()
            },
        })
    };
    let warm = ask(&r, &"こんにちは".into(), 12)?;
    r.generate(warm, &mut |_| ControlFlow::Continue(()))?;
    let peak = r.engine.info()?.pcie_peak;
    let (start, before) = (r.engine_stats()?, r.sched.counters());
    let (mut rows, mut index): (Vec<Row>, HashMap<Id, usize>) = Default::default();
    let mut left = prompts.iter();
    let wall = Instant::now();
    loop {
        // 1 つ終わるたびに、次の質問を始める
        while r.sched.active() + r.sched.waiting() < a.parallel as usize {
            let Some(p) = left.next() else { break };
            let id = r.sched.submit(ask(&r, &p["text"], a.max_tokens)?)?;
            let now = Instant::now();
            index.insert(id, rows.len());
            rows.push(Row {
                kind: p["kind"].as_str().unwrap_or("?").into(),
                tokens: Vec::new(),
                start: now,
                first: None,
                last: now,
                prompt: 0,
            });
        }
        if r.sched.is_idle() {
            break;
        }
        for e in r.step()? {
            match e {
                Event::Token { id, output } => {
                    let row = &mut rows[index[&id]];
                    row.last = Instant::now();
                    row.first.get_or_insert(row.last);
                    row.tokens.push(output.token);
                }
                Event::Done { id, summary } => {
                    let row = &mut rows[index[&id]];
                    row.prompt = summary.prompt - summary.reused;
                    say!(
                        "{:<6} input {:<4} first token {:5.2} s  output {:<4} {:5.2} tok/s",
                        "{:<6} 入力 {:<4} 最初のトークン {:5.2} 秒  生成 {:<4} {:5.2} tok/s",
                        row.kind,
                        row.prompt,
                        row.ttft(),
                        row.tokens.len(),
                        row.speed()
                    );
                }
            }
        }
        for l in r.take_log() {
            say!("({:.0} s)", "({:.0} 秒)", wall.elapsed().as_secs_f64());
            println!("  {l}");
        }
    }
    let wall = wall.elapsed().as_secs_f64();
    let (s, c) = (r.engine_stats()?.since(&start), r.sched.counters());
    let n = rows.len().max(1) as f64;
    let (mean, turns) = (
        rows.iter().map(Row::speed).sum::<f64>() / n,
        (c.turns - before.turns).max(1) as f64,
    );
    let ttft = rows.iter().map(Row::ttft).sum::<f64>() / n;
    let total = rows.iter().map(|r| r.tokens.len()).sum::<usize>() as f64;
    let per_step = (c.generated - before.generated) as f64 / turns;
    if let Some(t) = &r.sched.tuner {
        say!(
            "\nStreamed FFN layers at the end: {}, changed {} times",
            "\n転送する FFN は最後に {} 層、変更 {} 回",
            t.streamed(),
            t.changes
        );
    }
    let gb = |b: u64, ns: u64| b as f64 / ns.max(1) as f64;
    let steps = s.steps.max(1) as f64;
    say!(
        "Average per request {mean:.2} tok/s, first token {ttft:.2} s, total with input {:.2} tok/s",
        "1 リクエストの平均 {mean:.2} tok/s、最初のトークン {ttft:.2} 秒、入力処理を含む全体 {:.2} tok/s",
        total / wall
    );
    say!(
        "Tokens advanced per step {per_step:.2}, tokens computed {:.1}, step {:.0} ms, draft {:.1} ms",
        "1 ステップで進むトークン {per_step:.2}、計算したトークン {:.1}、ステップ {:.0} ms、ドラフト {:.1} ms",
        s.tokens as f64 / steps,
        s.step_ns as f64 / steps / 1e6,
        s.draft_ns as f64 / steps / 1e6
    );
    say!(
        "RAM side {:.1} GB/s (integrated GPU {:.0}%), PCIe {:.1} GB/s ({:.0}% used), GPU busy {:.0}%, Tier 3 hit rate {:.0}%",
        "RAM 側 {:.1} GB/s(内蔵 GPU {:.0}%)、PCIe {:.1} GB/s(利用率 {:.0}%)、GPU 稼働 {:.0}%、Tier 3 ヒット率 {:.0}%",
        gb(s.ram_bytes, s.ram_ns),
        s.igpu_bytes as f64 / s.ram_bytes.max(1) as f64 * 100.0,
        gb(s.copy_bytes, s.step_ns + s.draft_ns),
        s.pcie_utilization(peak) * 100.0,
        s.gpu_utilization() * 100.0,
        s.tier3_hit_rate() * 100.0
    );
    if let Some(p) = &a.out {
        let requests = rows
            .iter()
            .map(|q| {
                Ok(json!({"kind": q.kind, "prompt": q.prompt, "tokens": q.tokens.len(), "ttft_s": q.ttft(),
                    "tok_s": q.speed(), "text": r.tokenizer.decode(&q.tokens)?}))
            })
            .collect::<Result<Vec<_>>>()?;
        let v = json!({"concurrency": a.parallel, "max_tokens": a.max_tokens, "request_tok_s_mean": mean,
            "ttft_s_mean": ttft, "total_tok_s_wall": total / wall, "tokens_per_step_mean": per_step,
            "step_ms": s.step_ns as f64 / steps / 1e6, "draft_ms": s.draft_ns as f64 / steps / 1e6,
            "computed_per_step": s.tokens as f64 / steps, "ram_side_gb_s": gb(s.ram_bytes, s.ram_ns),
            "pcie_utilization": s.pcie_utilization(peak), "gpu_utilization": s.gpu_utilization(),
            "tier3_hit_rate": s.tier3_hit_rate(), "early_steps": r.sched.times.early, "requests": requests});
        let v = serde_json::to_vec_pretty(&v).map_err(|e| Error::invalid(e.to_string()))?;
        std::fs::write(p, v).map_err(|e| Error::io(p.display(), e))?;
    }
    Ok(())
}

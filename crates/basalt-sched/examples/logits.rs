//! 既知のトークン列を Basalt に通し、一部の位置のロジットを書き出す(P1-21、P1-22)。
//!
//! 使い方: `logits <モデル.dnst> <入力.txt> <出力.bin> [vram=MiB] [stream=層数] [batch=T] [no-igpu]`
//! 入力の形式と位置の選び方は `tools/quality/llama_logits.cpp` と同じ。

use basalt_engine::{Backend, Sampling, Step};
use basalt_plan::Place;
use basalt_sched::{Options, Prepared};
use std::io::Write;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, input, output, rest @ ..] = &args[..] else {
        return Err("使い方: logits <モデル> <入力> <出力> [設定...]".into());
    };
    let text = std::fs::read_to_string(input)?;
    let mut nums = text.split_whitespace().map(str::parse::<u32>);
    let mut next = || nums.next().ok_or("入力が途中で終わっています");
    let mut seqs = Vec::new();
    for _ in 0..next()?? {
        let (_, n) = (next()??, next()??);
        seqs.push(
            (0..n)
                .map(|_| Ok(next()??))
                .collect::<Result<Vec<u32>, Box<dyn std::error::Error>>>()?,
        );
    }
    let longest = seqs.iter().map(Vec::len).max().unwrap_or(0) as u32;
    let mut o = Options {
        context: longest.div_ceil(256) * 256,
        ..Options::default()
    };
    let mut batch = 64;
    for a in rest {
        match a.split_once('=') {
            Some(("vram", v)) => o.vram_limit = Some(v.parse::<u64>()? << 20),
            Some(("stream", v)) => o.streamed = Some(v.parse()?),
            Some(("batch", v)) => batch = v.parse()?,
            None if a == "no-igpu" => o.no_igpu = true,
            _ => return Err(format!("不明な設定 {a}").into()),
        }
    }
    let mut r = Prepared::new(Path::new(model), &o)?.start(&mut |_| {})?;
    let places: String = r
        .prepared
        .plan
        .layers
        .iter()
        .map(|p| match p {
            Place::Resident => 'G',
            Place::Streamed => 'S',
            Place::Ram => 'R',
        })
        .collect();
    println!("担当 {places}(G: VRAM に常駐、S: 転送、R: RAM 側)");
    let mut out = std::io::BufWriter::new(std::fs::File::create(output)?);
    let start = std::time::Instant::now();
    for (s, t) in seqs.iter().enumerate() {
        let stride = if t.len() > 1024 { 16 } else { 8 };
        for (i, chunk) in t.chunks(batch).enumerate() {
            let at = i * batch;
            let outputs: Vec<u32> = (0..chunk.len())
                .filter(|j| (at + j) % stride == stride - 1)
                .map(|j| j as u32)
                .collect();
            let step = Step {
                tokens: chunk,
                position: at as u32,
                outputs: &outputs,
                sampling: Sampling::GREEDY,
                masked: false,
                logits: !outputs.is_empty(),
            };
            for v in r.engine.run(&step)?.logits {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        let sec = start.elapsed().as_secs_f64();
        println!("sequence {s}: {} tokens, {sec:.0} s", t.len());
    }
    out.flush()?;
    Ok(())
}

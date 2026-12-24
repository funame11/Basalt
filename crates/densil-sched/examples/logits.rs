//! 既知のトークン列を Densil に通し、一部の位置のロジットを書き出す(P1-21、P1-22)。
//!
//! 使い方: `logits <モデル.dnst> <入力.txt> <出力.bin> [vram=MiB] [stream=層数] [batch=T] [no-igpu] [draft]`
//! 入力の形式と位置の選び方は `tools/quality/llama_logits.cpp` と同じ。

use densil_engine::{Backend, Commit, NONE, Pick, Sampling, Step, Token};
use densil_plan::Place;
use densil_sched::kv::Kv;
use densil_sched::{Config, Options, Prepared};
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
        draft: false,
        adapt: false,
        ..Options::default()
    };
    let mut batch = 64;
    for a in rest {
        match a.split_once('=') {
            Some(("vram", v)) => o.vram_limit = Some(v.parse::<u64>()? << 20),
            Some(("stream", v)) => o.streamed = Some(v.parse()?),
            Some(("batch", v)) => batch = v.parse()?,
            None if a == "no-igpu" => o.no_igpu = true,
            None if a == "draft" => o.draft = true,
            _ => return Err(format!("不明な設定 {a}").into()),
        }
    }
    let mut r = Prepared::new(Path::new(model), &o)?.start(Config::default(), &mut |_| {})?;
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
    let sent = r.prepared.plan.attn_in_ram();
    println!("RAM に置く Attention {sent} 層");
    let mut kv = Kv::new(r.engine.limits());
    let mut out = std::io::BufWriter::new(std::fs::File::create(output)?);
    // 書き出す位置の間隔。llama_logits.cpp、compare.py と同じ値にする
    let every = std::env::var("STRIDE")
        .ok()
        .map(|v| v.parse())
        .transpose()?;
    let start = std::time::Instant::now();
    for (s, t) in seqs.iter().enumerate() {
        let stride = every.unwrap_or(if t.len() > 1024 { 16 } else { 8 });
        let mut track = kv.open(t, [].into_iter(), &mut r.engine)?;
        // 1 ステップで書き出せる位置の数を超えないように分ける
        let most = stride * r.engine.limits().max_picks as usize;
        for chunk in t.chunks(batch.min(most)) {
            let at = track.len();
            let tokens: Vec<_> = (0..chunk.len() as u32)
                .map(|i| Token {
                    id: chunk[i as usize],
                    seq: 0,
                    parent: i.checked_sub(1).unwrap_or(NONE),
                })
                .collect();
            let picks: Vec<_> = (0..chunk.len())
                .filter(|j| (at + j) % stride == stride - 1)
                .map(|j| Pick {
                    token: j as u32,
                    mask: NONE,
                    sampling: Sampling::GREEDY,
                })
                .collect();
            let step = Step {
                seqs: &[track.view()],
                tokens: &tokens,
                picks: &picks,
                masks: 0,
                logits: !picks.is_empty(),
            };
            let ticket = r.engine.submit(&step)?;
            for v in r.engine.wait(ticket)?.logits {
                out.write_all(&v.to_le_bytes())?;
            }
            kv.grow(&mut track, at + chunk.len())?;
            let all: Vec<u32> = (0..chunk.len() as u32).collect();
            let commit = Commit {
                seq: track.view(),
                tokens: &all,
                save: None,
            };
            r.engine.commit(ticket, &[commit])?;
            kv.advance(&mut track, chunk.iter().copied());
        }
        kv.close(track, false, &mut r.engine)?;
        let sec = start.elapsed().as_secs_f64();
        println!("sequence {s}: {} tokens, {sec:.0} s", t.len());
    }
    out.flush()?;
    Ok(())
}

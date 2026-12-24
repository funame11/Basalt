//! 合成モデルで測った PC の速さから見込んだ時間を、実物の時間と比べる。
//!
//! `cargo run --release -p densil-sched --example foresee -- measure=<回数> | [dry] [stream=<層の数>] <model.dnst>...`
//!
//! `dry` を付けると、動かさずに、測定どうしの差だけを見る。

use densil_core::Result;
use densil_plan::speed::Work;
use densil_plan::{Machine, Place, Speeds};
use densil_sched::{Config, Options, Prepared, measure::measure};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<()> {
    let (mut dry, mut streamed) = (false, None);
    let at = std::env::temp_dir().join("densil-speeds.json");
    for a in std::env::args().skip(1) {
        if let Some(n) = a.strip_prefix("measure=") {
            let mut saved = String::new();
            for _ in 0..n.parse().unwrap_or(1) {
                let start = Instant::now();
                let s = measure(&Machine::detect(None)?, 0, &mut |p| {
                    eprint!(
                        "{:.0} %: {:.1} 秒  ",
                        p * 100.0,
                        start.elapsed().as_secs_f64()
                    );
                })?;
                println!("{:.1} 秒", start.elapsed().as_secs_f64());
                let text = serde_json::to_string(&s).expect("JSON");
                println!("{text}");
                saved += &(text + "\n");
                std::fs::write(&at, &saved).expect("write");
            }
            continue;
        }
        if let Some(n) = a.strip_prefix("stream=") {
            streamed = n.parse().ok();
            continue;
        }
        if a == "dry" {
            dry = true;
            continue;
        }
        let text = std::fs::read_to_string(&at).expect("measure first");
        let speeds = text.lines().filter(|l| l.starts_with('{'));
        let speeds: Vec<Speeds> = speeds
            .map(|l| serde_json::from_str(l).expect("JSON"))
            .collect();
        let o = Options {
            context: 2048,
            streamed,
            ..Options::default()
        };
        let mut p = Prepared::new(Path::new(&a), &o)?;
        let ram = p.sizes.ffn.iter().map(|f| f.ram).sum();
        let all: Vec<_> = speeds
            .iter()
            .map(|s| s.calibration(&p.file.index, ram, true))
            .collect();
        p.forecast.calibration = all[0].clone();
        let count = |x| p.plan.count(x);
        println!(
            "{a}: 常駐 {} 転送 {} RAM {}",
            count(Place::Resident),
            count(Place::Streamed),
            count(Place::Ram)
        );
        if dry {
            for t in [1, 8, 16, 64] {
                let step = |c| p.plan.step(&p.sizes, c, &p.plan.layers, t.into()).step_s * 1e3;
                let v: Vec<f64> = all.iter().map(step).collect();
                let (lo, hi) = v
                    .iter()
                    .fold((f64::MAX, 0f64), |a, &x| (a.0.min(x), a.1.max(x)));
                println!("T {t:2}: 幅 {:.1} % {v:.1?}", (hi / lo - 1.0) * 100.0);
            }
            continue;
        }
        let mut r = p.start(Config::default(), &mut |_| {})?;
        for tokens in [1, 8, 16, 64] {
            let t = r.verify(&[tokens])?.remove(0);
            // 最後のステップの、RAM 側の層の合計と、間の GPU の合計
            let line = r.timeline()?;
            let index = &r.prepared.file.index;
            let ram: u64 = line.iter().map(|x| x.end - x.begin).sum();
            let ram_guess = |s: &Speeds| {
                let p = s.points.iter().find(|p| p.tokens == f64::from(tokens));
                let one = |x: &densil_engine::LayerTime| {
                    p.map_or(0.0, |p| p.ram_s(&Work::ffn(index, x.layer), true))
                };
                line.iter().map(one).sum::<f64>() * 1e3
            };
            let ram_guess: Vec<f64> = speeds.iter().map(ram_guess).collect();
            let share = r.engine_stats()?.igpu_share;
            println!(
                "      RAM 側 {} 層: 実測 {:.1} ms、予測 {ram_guess:.1?}、内蔵 GPU の分担 {share:.2?}",
                line.len(),
                ram as f64 / 1e6
            );
            let [m, lo, hi] = t.measured_s.map(|s| s * 1e3);
            let p = &r.prepared.forecast;
            let guess = |c| {
                let s = p.plan.step(&p.sizes, c, &p.plan.layers, t.tokens.into());
                format!(
                    "{:.1} ({:+.1} %)",
                    s.step_s * 1e3,
                    (s.step_s * 1e3 / m - 1.0) * 100.0
                )
            };
            let guess: Vec<_> = all.iter().map(guess).collect();
            println!(
                "T {:2}: 実測 {m:6.1} ({lo:.1}〜{hi:.1}) ms、予測 {}",
                t.tokens,
                guess.join("、")
            );
        }
    }
    Ok(())
}

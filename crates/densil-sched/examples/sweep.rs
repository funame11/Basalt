//! 転送する層の数を 1 つずつ変えて測り、自動調整の結果と比べる。括弧の中は予測。
//!
//! `cargo run --release -p densil-sched --example sweep -- <model.dnst> [T=1,8,16] [ctx=2048] [vram=MiB] [no-draft] [auto] [heat=秒]`
//!
//! `auto` なら、自動調整だけを測る。`heat` は、測る前に T = 8 のステップを続けて温度を上げる秒数。

use densil_core::{Error, Result};
use densil_engine::Backend;
use densil_plan::Place;
use densil_sched::{Config, Options, Prepared, Runtime};
use std::path::Path;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn place(r: &mut Runtime, v: &[Place]) -> Result<()> {
    let ids: Vec<u32> = v.iter().map(|&p| p as u32).collect();
    r.engine.set_places(&ids)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or_else(|| Error::invalid("モデルのパスが必要です"))?;
    let mut o = Options {
        context: 2048,
        ..Options::default()
    };
    let mut sizes = vec![1, 8, 16];
    let mut manual = true;
    let mut heat = 0;
    for a in args {
        let bad = || Error::invalid(format!("引数 {a}"));
        match a.split_once('=') {
            Some(("T", v)) => {
                let v = v
                    .split(',')
                    .map(str::parse)
                    .collect::<std::result::Result<_, _>>();
                sizes = v.map_err(|_| bad())?;
            }
            Some(("vram", v)) => {
                o.vram_limit = Some(v.parse::<u64>().map_err(|_| bad())? << 20);
            }
            Some(("ctx", v)) => o.context = v.parse().map_err(|_| bad())?,
            Some(("heat", v)) => heat = v.parse().map_err(|_| bad())?,
            None if a == "auto" => manual = false,
            None if a == "no-draft" => o.draft = false,
            Some(("small", v)) => o.small = Some(v.into()),
            None if a == "mtp" => o.drafter = Some(densil_core::Drafter::Mtp),
            _ => return Err(bad()),
        }
    }
    let mut r = Prepared::new(Path::new(&model), &o)?.start(Config::default(), &mut |_| {})?;
    let most = r.prepared.plan.movable.iter().filter(|&&m| m).count() as u32;
    let start = std::time::Instant::now();
    while start.elapsed().as_secs() < heat {
        r.time_once(8)?;
    }
    for &t in &sizes {
        let mut best = (0, f64::MAX);
        print!("T = {t:<3}");
        for k in (0..=most * u32::from(manual)).step_by(if t > 16 { 2 } else { 1 }) {
            let v = r.prepared.plan.rebalanced(k);
            let p = &r.prepared;
            let guess = p.plan.step(&p.sizes, &p.calibration, &v, t.into()).step_s;
            place(&mut r, &v)?;
            r.time_once(t)?;
            r.time_once(t)?;
            let v = (0..5).map(|_| r.time_once(t)).collect::<Result<_>>()?;
            let m = median(v);
            print!(" {k}:{:.0}({:.0})", m * 1e3, guess * 1e3);
            if m < best.1 {
                best = (k, m);
            }
        }
        // 自動調整。スケジューラーと同じ手順で、担当を選びながら進める
        let mut v = Vec::new();
        let rounds = if manual { 24 } else { 12 };
        let mut first = r.engine.stats()?;
        for i in 0..rounds {
            if i == rounds / 2 {
                first = r.engine.stats()?;
            }
            let tuner = r.sched.tuner.as_mut().expect("常にある");
            tuner.choose(t as usize);
            let places = tuner.places();
            place(&mut r, &places)?;
            let before = r.engine.stats()?;
            let s = r.time_once(t)?;
            let took = r.engine.stats()?.since(&before);
            let tuner = r.sched.tuner.as_mut().expect("常にある");
            tuner.observe(t as usize, &took)?;
            if i >= rounds / 2 {
                v.push(s);
            }
        }
        // 自動調整が落ち着いたあとの、RAM から読んだ重みの合計の帯域
        let s = r.engine.stats()?.since(&first);
        let gb = |b: u64, ns: u64| b as f64 / ns.max(1) as f64;
        let each = |x: u64| x as f64 / s.steps as f64;
        println!(
            "\n  合計 {:.1} GB/s、RAM 側 {:.2} GB を {:.0} ms({:.1} GB/s)、転送 {:.2} GB、GPU 待ち {:.0} ms、残り {:.0} ms",
            gb(s.ram_bytes + s.copy_bytes, s.step_ns),
            each(s.ram_bytes) / 1e9,
            each(s.ram_ns) / 1e6,
            gb(s.ram_bytes, s.ram_ns),
            each(s.copy_bytes) / 1e9,
            each(s.gpu_wait_ns) / 1e6,
            each(s.step_ns.saturating_sub(s.ram_ns + s.gpu_wait_ns)) / 1e6
        );
        let (auto, k) = (
            median(v),
            r.sched.tuner.as_ref().map_or(0, |t| t.streamed()),
        );
        if !manual {
            println!("  自動 {k} 層 {:.1} ms", auto * 1e3);
            continue;
        }
        println!(
            "  手動の最良 {} 層 {:.1} ms、自動 {k} 層 {:.1} ms({:.1}%)",
            best.0,
            best.1 * 1e3,
            auto * 1e3,
            best.1 / auto * 100.0
        );
    }
    Ok(())
}

//! ドラフターと同時数の組ごとに、見込みの速さを示す。引数: [threads=数] [no-igpu] [vram=MiB] モデル…
use densil_core::{Drafter, Result};
use densil_sched::{Options, Prepared};
use std::path::Path;

fn main() -> Result<()> {
    let mut base = Options {
        context: 2048,
        ..Options::default()
    };
    for m in std::env::args().skip(1) {
        match m.split_once('=') {
            Some(("threads", n)) => base.threads = n.parse().expect("threads"),
            Some(("vram", n)) => base.vram_limit = Some(n.parse::<u64>().expect("vram") << 20),
            _ if m == "no-igpu" => base.no_igpu = true,
            _ => show(&m, &base)?,
        }
    }
    Ok(())
}

fn show(m: &str, base: &Options) -> Result<()> {
    println!("{m}");
    for parallel in [1, 2, 4, 8] {
        let run = |draft, drafter| -> Result<String> {
            let o = Options {
                parallel,
                draft,
                drafter,
                ..base.clone()
            };
            let start = std::time::Instant::now();
            let p = Prepared::new(Path::new(m), &o)?;
            Ok(format!(
                "{:?} {:.1} tok/s (T = {}、{:.0} ms)",
                p.drafter,
                p.pace.speed,
                p.pace.tokens,
                start.elapsed().as_secs_f64() * 1e3
            ))
        };
        println!("  同時 {parallel}: 自動 {}", run(true, None)?);
        for d in [Drafter::Dflash2, Drafter::Mtp] {
            println!("    {}", run(true, Some(d))?);
        }
        println!("    {}", run(false, None)?);
    }
    Ok(())
}

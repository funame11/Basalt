//! モデルを開くときの共通の指定と、読み込みの表示。

use crate::measure;
use densil_core::{Drafter, Result, tr};
use densil_plan::{Machine, Place};
use densil_sched::{Config, Options, Prepared, Runtime};
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Once;
use std::time::Instant;

#[derive(Clone, Copy, clap::ValueEnum)]
enum Kind {
    #[value(name = "dflash2")]
    Dflash2,
    Mtp,
}

#[derive(clap::Args)]
pub struct Open {
    /// .dnst file
    pub model: PathBuf,
    #[command(flatten)]
    settings: Settings,
}

#[derive(clap::Args)]
pub struct Settings {
    /// Context length in tokens. Defaults to 8192 or the model's limit
    #[arg(short, long, default_value_t = 0, hide_default_value = true)]
    context: u32,
    /// Tokens to keep in the KV cache across all requests. Automatic if left out
    #[arg(
        long,
        default_value_t = 0,
        hide_default_value = true,
        value_name = "TOKENS"
    )]
    kv_tokens: u32,
    /// NVIDIA GPU to use: its number in `densil doctor`, or part of its name. Defaults to the one with the most VRAM
    #[arg(long, value_name = "GPU")]
    gpu: Option<String>,
    /// Most VRAM to use, in MiB
    #[arg(long, value_name = "MiB")]
    vram: Option<u64>,
    /// Most RAM to use, in MiB
    #[arg(long, value_name = "MiB")]
    ram: Option<u64>,
    /// Layers to send over PCIe every step. Automatic if left out
    #[arg(long, value_name = "LAYERS")]
    stream: Option<u32>,
    /// Don't use the integrated GPU
    #[arg(long)]
    no_igpu: bool,
    /// Don't load the drafter; use the VRAM for FFN layers instead
    #[arg(long)]
    no_draft: bool,
    /// Which drafter to use: the separate DFlash-2 one, or MTP (the layer that comes with the model, or Gemma 4's separate file). Automatic if left out
    #[arg(long, value_enum, conflicts_with = "no_draft")]
    drafter: Option<Kind>,
    /// Small .dnst model from the same family that drafts for this one, instead of the drafter that comes with it
    #[arg(long, value_name = "DNST", conflicts_with_all = ["no_draft", "drafter"])]
    draft_model: Option<PathBuf>,
    /// Don't move layers or change memory use while running
    #[arg(long)]
    fixed: bool,
    /// Don't measure this PC's speed on the first start; use standard values
    #[arg(long)]
    no_measure: bool,
    /// CPU threads. Defaults to the number of physical cores
    #[arg(long, default_value_t = 0, hide_default_value = true)]
    threads: u32,
}

impl Settings {
    pub fn options(&self, parallel: u32) -> Options {
        Options {
            context: self.context,
            parallel,
            kv_tokens: self.kv_tokens,
            gpu: self.gpu.clone(),
            vram_limit: self.vram.map(|m| m << 20),
            ram_limit: self.ram.map(|m| m << 20),
            streamed: self.stream,
            no_igpu: self.no_igpu,
            threads: self.threads,
            draft: !self.no_draft,
            drafter: self.drafter.map(|k| match k {
                Kind::Dflash2 => Drafter::Dflash2,
                Kind::Mtp => Drafter::Mtp,
            }),
            small: self.draft_model.clone(),
            adapt: !self.fixed,
        }
    }
}

impl Open {
    /// 要れば PC の速さを測ってから、計画を立てる。
    fn prepare(&self, parallel: u32) -> Result<Prepared> {
        static ONCE: Once = Once::new();
        let o = self.settings.options(parallel);
        let m = Machine::detect(o.gpu.as_deref())?;
        if !self.settings.no_measure {
            ONCE.call_once(|| measure::if_needed(&m, o.threads));
        }
        Prepared::on(m, &self.model, &o)
    }

    /// 1 件のときと比べて、ドラフターも PCIe での転送も失わずに済む、最大の同時数(4 まで)。
    ///
    /// 系列ごとの状態が大きいモデルでは、同時数を増やすと VRAM が足りなくなり、かえって遅くなる。
    pub fn most_parallel(&self) -> Result<u32> {
        let plan = |n| self.prepare(n).map(|p| p.forecast.plan);
        let key = |p: &densil_plan::Plan| (p.draft, p.count(Place::Streamed) > 0);
        let one = key(&plan(1)?);
        let fits = |&n: &u32| plan(n).is_ok_and(|p| key(&p) == one);
        Ok((2..=4).rev().find(fits).unwrap_or(1))
    }

    pub fn start(&self, parallel: u32, c: Config) -> Result<Runtime> {
        let p = self.prepare(parallel)?;
        for n in &p.plan.notes {
            eprintln!("{}", tr!("Note: {n}", "注意: {n}"));
        }
        start(p, c)
    }
}

pub fn start(p: Prepared, c: Config) -> Result<Runtime> {
    let live = std::io::stderr().is_terminal();
    let total = p.total_bytes();
    let (t0, mut done) = (Instant::now(), 0);
    let r = p.start(c, &mut |n| {
        done += n;
        if live {
            eprint!(
                "{}",
                tr!(
                    "\rLoading {:3.0}%",
                    "\r読み込み中 {:3.0}%",
                    done as f64 / total as f64 * 100.0
                )
            );
            let _ = std::io::stderr().flush();
        }
    })?;
    eprintln!(
        "{}",
        tr!(
            "\rLoaded {:.1} GB in {:.0} s",
            "\r{:.1} GB を {:.0} 秒で読み込みました",
            total as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        )
    );
    Ok(r)
}

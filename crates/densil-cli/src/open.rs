//! モデルを開くときの共通の指定と、読み込みの表示。

use densil_core::Result;
use densil_plan::Place;
use densil_sched::{Config, Options, Prepared, Runtime};
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Open {
    /// .dnst ファイル
    pub model: PathBuf,
    /// コンテキスト長(トークン)。省略すると 8192 かモデルの上限
    #[arg(short, long, default_value_t = 0)]
    context: u32,
    /// すべてのリクエストを合わせて KV に置くトークン数。省略すると自動
    #[arg(long, default_value_t = 0, value_name = "トークン数")]
    kv_tokens: u32,
    /// 使ってよい VRAM の上限(MiB)
    #[arg(long, value_name = "MiB")]
    vram: Option<u64>,
    /// 使ってよい RAM の上限(MiB)
    #[arg(long, value_name = "MiB")]
    ram: Option<u64>,
    /// 毎ステップ PCIe で転送する層の数。省略すると自動
    #[arg(long, value_name = "層数")]
    stream: Option<u32>,
    /// 内蔵 GPU を使わない
    #[arg(long)]
    no_igpu: bool,
    /// ドラフターを読み込まない。空いた VRAM には FFN を置く
    #[arg(long)]
    no_draft: bool,
    /// 実行中に、層の担当とメモリの使い方を見直さない
    #[arg(long)]
    fixed: bool,
    /// CPU のスレッド数。省略すると物理コアの数
    #[arg(long, default_value_t = 0)]
    threads: u32,
}

impl Open {
    pub fn options(&self, parallel: u32) -> Options {
        Options {
            context: self.context,
            parallel,
            kv_tokens: self.kv_tokens,
            vram_limit: self.vram.map(|m| m << 20),
            ram_limit: self.ram.map(|m| m << 20),
            streamed: self.stream,
            no_igpu: self.no_igpu,
            threads: self.threads,
            draft: !self.no_draft,
            adapt: !self.fixed,
        }
    }

    /// 1 件のときと比べて、ドラフターも PCIe での転送も失わずに済む、最大の同時数(4 まで)。
    ///
    /// 系列ごとの状態が大きいモデルでは、同時数を増やすと VRAM が足りなくなり、かえって遅くなる。
    pub fn most_parallel(&self) -> Result<u32> {
        let plan = |n| Prepared::new(&self.model, &self.options(n)).map(|p| p.plan);
        let key = |p: &densil_plan::Plan| (p.draft, p.count(Place::Streamed) > 0);
        let one = key(&plan(1)?);
        let fits = |&n: &u32| plan(n).is_ok_and(|p| key(&p) == one);
        Ok((2..=4).rev().find(fits).unwrap_or(1))
    }

    pub fn start(&self, parallel: u32, c: Config) -> Result<Runtime> {
        let p = Prepared::new(&self.model, &self.options(parallel))?;
        for n in &p.plan.notes {
            eprintln!("注意: {n}");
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
            eprint!("\r読み込み中 {:3.0}%", done as f64 / total as f64 * 100.0);
            let _ = std::io::stderr().flush();
        }
    })?;
    eprintln!(
        "\r{:.1} GB を {:.0} 秒で読み込みました",
        total as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );
    Ok(r)
}

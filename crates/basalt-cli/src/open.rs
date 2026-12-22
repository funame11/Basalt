//! モデルを開くときの共通の指定と、読み込みの表示。

use basalt_core::Result;
use basalt_sched::{Options, Prepared, Runtime};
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
    /// CPU のスレッド数。省略すると物理コアの数
    #[arg(long, default_value_t = 0)]
    threads: u32,
}

impl Open {
    pub fn options(&self, draft: bool) -> Options {
        Options {
            context: self.context,
            vram_limit: self.vram.map(|m| m << 20),
            ram_limit: self.ram.map(|m| m << 20),
            streamed: self.stream,
            no_igpu: self.no_igpu,
            threads: self.threads,
            draft,
        }
    }

    pub fn start(&self) -> Result<Runtime> {
        // ドラフターを使う投機デコードは Phase 2 で加える
        start(Prepared::new(&self.model, &self.options(false))?)
    }
}

pub fn start(p: Prepared) -> Result<Runtime> {
    let live = std::io::stderr().is_terminal();
    let total: u64 = p.file.index.tensors.iter().map(|t| t.blob.len).sum();
    let (t0, mut done) = (Instant::now(), 0);
    let r = p.start(&mut |n| {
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

//! `basalt serve`。

use crate::open::Open;
use basalt_core::Result;
use basalt_sched::Config;
use std::net::{IpAddr, SocketAddr};

#[derive(clap::Args)]
pub struct Serve {
    #[command(flatten)]
    open: Open,
    /// 待ち受けるアドレス。認証はないので、外に公開しない
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// 同時に進めるリクエストの数
    #[arg(short, long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=8))]
    parallel: u32,
    /// 待たせておくリクエストの上限。超えると 503 を返す
    #[arg(long, default_value_t = 256)]
    max_waiting: usize,
    /// 指定がないときの、1 回の返答で生成する最大のトークン数
    #[arg(short = 'n', long, default_value_t = 4096)]
    max_tokens: u32,
    /// API で名乗るモデルの名前。省略するとファイル名
    #[arg(long)]
    name: Option<String>,
}

pub fn serve(a: Serve) -> Result<()> {
    let c = Config {
        max_active: a.parallel as usize,
        max_waiting: a.max_waiting,
        ..Config::default()
    };
    let r = a.open.start(a.parallel, c)?;
    let stem = a.open.model.file_stem().map(|s| s.to_string_lossy().into());
    let o = basalt_server::Options {
        address: SocketAddr::new(a.host, a.port),
        name: a.name.or(stem).unwrap_or_else(|| "basalt".into()),
        max_tokens: a.max_tokens,
    };
    basalt_server::serve(r, o)
}

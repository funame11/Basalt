//! `densil serve`。

use crate::open::Open;
use densil_core::{Result, tr};
use densil_sched::Config;
use std::net::{IpAddr, SocketAddr};

#[derive(clap::Args)]
pub struct Serve {
    #[command(flatten)]
    open: Open,
    /// Address to listen on. There is no authentication, so don't expose it to a network
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Requests to run at once. Defaults to the most that costs no speed, up to 4
    #[arg(short, long, value_parser = clap::value_parser!(u32).range(1..=8))]
    parallel: Option<u32>,
    /// Most requests to keep waiting. Beyond this, the server returns 503
    #[arg(long, default_value_t = 256)]
    max_waiting: usize,
    /// Most tokens to generate per reply when a request doesn't say
    #[arg(short = 'n', long, default_value_t = 4096)]
    max_tokens: u32,
    /// Model name to report in the API. Defaults to the file name
    #[arg(long)]
    name: Option<String>,
}

pub fn serve(a: Serve) -> Result<()> {
    let parallel = match a.parallel {
        Some(n) => n,
        None => a.open.most_parallel()?,
    };
    eprintln!(
        "{}",
        tr!(
            "Requests at once: up to {parallel}",
            "同時に進めるリクエスト: {parallel} 件まで"
        )
    );
    let c = Config {
        max_active: parallel as usize,
        max_waiting: a.max_waiting,
        ..Config::default()
    };
    let r = a.open.start(parallel, c)?;
    let stem = a.open.model.file_stem().map(|s| s.to_string_lossy().into());
    let o = densil_server::Options {
        address: SocketAddr::new(a.host, a.port),
        name: a.name.or(stem).unwrap_or_else(|| "densil".into()),
        max_tokens: a.max_tokens,
    };
    densil_server::serve(r, o)
}

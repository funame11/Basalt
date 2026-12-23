//! OpenAI 互換 API とメトリクス。
//!
//! 推論は呼び出し側のスレッドで進め、HTTP は別のスレッドで受ける。

mod api;
mod http;
mod metrics;
mod output;
mod worker;

pub use api::fast_warning;
pub use metrics::{Metrics, Snapshot};
pub use worker::{Client, Core};

use densil_core::{Error, Result, pick, tr};
use densil_engine::{Backend, Sampling};
use densil_sched::Runtime;
use densil_text::{ChatTemplate, Grammars, Tokenizer};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{oneshot, watch};

/// HTTP の側が使うもの。
pub struct App {
    pub name: String,
    pub tokenizer: Tokenizer,
    pub chat: Option<ChatTemplate>,
    /// 補完の入力の先頭に、始まりを示すトークンを付ける。
    pub add_bos: bool,
    pub vocab: u32,
    pub context: u32,
    /// 指定がないときの、生成する長さの上限。
    pub max_tokens: u32,
    pub defaults: Sampling,
    pub client: Client,
    pub metrics: Arc<Metrics>,
    pub started: u64,
    grammars: OnceLock<Result<Grammars, String>>,
    seed: AtomicU64,
}

fn now() -> Duration {
    let d = SystemTime::now().duration_since(UNIX_EPOCH);
    d.unwrap_or_default()
}

impl App {
    pub fn new(
        name: String,
        tokenizer: Tokenizer,
        chat: Option<ChatTemplate>,
        [vocab, context]: [u32; 2],
        client: Client,
    ) -> Self {
        Self {
            name,
            tokenizer,
            chat,
            add_bos: false,
            vocab,
            context,
            max_tokens: context,
            defaults: Sampling {
                temperature: 1.0,
                ..Sampling::GREEDY
            },
            client,
            metrics: Arc::default(),
            started: now().as_secs(),
            grammars: OnceLock::new(),
            seed: AtomicU64::new(now().as_nanos() as u64),
        }
    }

    /// 語彙の準備に 1 秒ほどかかるので、最初に使うときに 1 度だけ作る。
    fn grammars(&self) -> Result<&Grammars> {
        let make = || Grammars::new(&self.tokenizer, self.vocab).map_err(|e| e.to_string());
        let g = self.grammars.get_or_init(make);
        g.as_ref().map_err(|e| Error::Engine(e.clone()))
    }

    /// 呼ぶたびに違う値。
    fn fresh(&self) -> u64 {
        let n = self
            .seed
            .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
        densil_engine::mock::mix(n)
    }
}

pub struct Options {
    pub address: SocketAddr,
    pub name: String,
    /// 指定がないときの、生成する長さの上限。
    pub max_tokens: u32,
}

/// Ctrl+C が押されるか、計算エンジンが動かなくなるまで、リクエストに応え続ける。
pub fn serve(mut r: Runtime, o: Options) -> Result<()> {
    let l = r.engine.limits();
    let (client, from) = Client::new(&r);
    let mut app = App::new(
        o.name,
        r.tokenizer.clone(),
        r.chat.take(),
        [l.vocab, l.context],
        client,
    );
    let hint = r.prepared.file.index.sampling;
    app.max_tokens = o.max_tokens;
    app.add_bos = r.prepared.file.tokenizer()?.add_bos;
    app.defaults.temperature = hint.temperature.unwrap_or(1.0);
    app.defaults.top_k = hint.top_k.unwrap_or(0);
    app.defaults.top_p = hint.top_p.unwrap_or(1.0);
    let metrics = app.metrics.clone();
    let app = Arc::new(app);
    let http = Http::start(app.clone(), o.address)?;
    eprintln!(
        "{}",
        tr!(
            "Listening on http://{} (Ctrl+C to stop)",
            "http://{} で待ち受けています(Ctrl+C で終了)",
            http.address
        )
    );
    if !o.address.ip().is_loopback() {
        eprintln!(
            "{}",
            pick(
                "Note: there is no authentication, so anyone who can reach this address can use it",
                "注意: 認証がないため、このアドレスに届く人は誰でも使えます"
            )
        );
    }
    std::thread::spawn(move || app.grammars().map(|_| ()));
    // HTTP が止まると依頼の送り手がなくなり、戻ってくる
    worker::run(&mut r, from, &metrics)
}

/// 終わるときに、応答の途中の接続を待つ長さ。
const GRACE: Duration = Duration::from_secs(1);

/// HTTP を受けるスレッド。捨てると止める。
pub struct Http {
    pub address: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Http {
    pub fn start(app: Arc<App>, address: SocketAddr) -> Result<Self> {
        let io = |e| Error::io(tr!("listening on {address}", "{address} での待ち受け"), e);
        let listener = std::net::TcpListener::bind(address).map_err(io)?;
        listener.set_nonblocking(true).map_err(io)?;
        let address = listener.local_addr().map_err(io)?;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(io)?;
        let listener = {
            let _in = rt.enter();
            tokio::net::TcpListener::from_std(listener).map_err(io)?
        };
        let router = http::router(app, address.ip().is_loopback());
        let (stop, stopped) = oneshot::channel::<()>();
        let thread = std::thread::spawn(move || {
            rt.block_on(async move {
                let (tx, mut rx) = watch::channel(false);
                let quit = async move { drop(rx.wait_for(|&x| x).await) };
                let server = axum::serve(listener, router).with_graceful_shutdown(quit);
                let end = async {
                    tokio::select! {
                        _ = stopped => {}
                        _ = tokio::signal::ctrl_c() => {}
                    }
                    let _ = tx.send(true);
                    tokio::time::sleep(GRACE).await;
                };
                tokio::select! {
                    _ = server.into_future() => {}
                    () = end => {}
                }
            });
            // 残った接続を捨てる。その依頼は取り消される
            rt.shutdown_timeout(GRACE);
        });
        Ok(Self {
            address,
            stop: Some(stop),
            thread: Some(thread),
        })
    }
}

impl Drop for Http {
    fn drop(&mut self) {
        if let Some(s) = self.stop.take() {
            let _ = s.send(());
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests;

//! 推論を進めるスレッド。HTTP からの依頼を受け取り、生成したトークンを依頼ごとに送り返す。

use crate::metrics::{Metrics, Snapshot};
use densil_core::{Error, Result, pick};
use densil_engine::Output;
use densil_sched::{Canceller, Constraint, Event, Id, Request, Runtime, Stop, Summary};
use std::collections::HashMap;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// 推論を進めるもの。試験では模擬の計算エンジンに差し替える。
pub trait Core {
    fn submit(&mut self, r: Request, c: Option<Box<dyn Constraint>>) -> Result<Id>;
    fn step(&mut self) -> Result<Vec<Event>>;
    fn is_idle(&self) -> bool;
    /// これ以上待たせられないか。
    fn is_full(&self) -> bool;
    fn canceller(&self) -> Canceller;
    fn snapshot(&self) -> Result<Snapshot>;
    /// することがない間、ときどき呼ばれる。
    fn rest(&mut self) -> Result<()> {
        Ok(())
    }
    /// 利用者に知らせる出来事。
    fn take_log(&mut self) -> Vec<String> {
        Vec::new()
    }
}

impl Core for Runtime {
    fn submit(&mut self, r: Request, c: Option<Box<dyn Constraint>>) -> Result<Id> {
        self.sched.submit_with(r, c)
    }
    fn step(&mut self) -> Result<Vec<Event>> {
        Runtime::step(self)
    }
    fn is_idle(&self) -> bool {
        self.sched.is_idle()
    }
    fn is_full(&self) -> bool {
        self.sched.is_full()
    }
    fn canceller(&self) -> Canceller {
        self.sched.canceller()
    }
    fn snapshot(&self) -> Result<Snapshot> {
        Snapshot::of(self)
    }
    fn rest(&mut self) -> Result<()> {
        self.watch_memory()
    }
    fn take_log(&mut self) -> Vec<String> {
        Runtime::take_log(self)
    }
}

/// 依頼への返事。最初は必ず `Accepted`、`Refused`、`Busy` のどれか。
#[derive(Debug)]
pub enum Reply {
    Accepted,
    Refused(Error),
    Busy,
    Token(Output),
    Done(Summary),
    /// 計算エンジンが動かなくなった。
    Failed(String),
}

enum Place {
    /// まだ推論のスレッドに届いていない。
    Queued,
    Running(Id),
    Gone,
}

pub struct Job {
    request: Request,
    constraint: Option<Box<dyn Constraint>>,
    to: UnboundedSender<Reply>,
    place: Arc<Mutex<Place>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// 依頼の受け取り口。捨てると、その依頼を取り消す。
pub struct Ticket {
    from: UnboundedReceiver<Reply>,
    /// 入力の長さ。
    pub prompt: u32,
    place: Arc<Mutex<Place>>,
    canceller: Canceller,
}

impl Ticket {
    /// 推論のスレッドが止まっていれば `Failed`。
    pub async fn next(&mut self) -> Reply {
        let r = self.from.recv().await;
        r.unwrap_or_else(|| {
            Reply::Failed(pick("inference has stopped", "推論が止まっています").into())
        })
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        // 終わった依頼の取り消しは、何も起こさない
        if let Place::Running(id) = std::mem::replace(&mut *lock(&self.place), Place::Gone) {
            self.canceller.cancel(id);
        }
    }
}

/// 推論のスレッドへの窓口。
#[derive(Clone)]
pub struct Client {
    to: Sender<Job>,
    canceller: Canceller,
}

impl Client {
    pub fn new(core: &dyn Core) -> (Self, Receiver<Job>) {
        let (to, from) = std::sync::mpsc::channel();
        let canceller = core.canceller();
        (Self { to, canceller }, from)
    }

    pub fn submit(&self, request: Request, constraint: Option<Box<dyn Constraint>>) -> Ticket {
        let (to, from) = unbounded_channel();
        let place = Arc::new(Mutex::new(Place::Queued));
        let ticket = Ticket {
            from,
            prompt: request.prompt.len() as u32,
            place: place.clone(),
            canceller: self.canceller.clone(),
        };
        // 送れなければ `to` が捨てられ、受け取り口は `Failed` を返す
        let _ = self.to.send(Job {
            request,
            constraint,
            to,
            place,
        });
        ticket
    }
}

struct Open {
    to: UnboundedSender<Reply>,
    start: Instant,
    last: Option<Instant>,
}

/// すべての [`Client`] がなくなり、受け付けた分が終わるまで進める。
pub fn run(core: &mut dyn Core, from: Receiver<Job>, metrics: &Metrics) -> Result<()> {
    let mut open: HashMap<Id, Open> = HashMap::new();
    let r = drive(core, &from, metrics, &mut open);
    if let Err(e) = &r {
        for o in open.values() {
            let _ = o.to.send(Reply::Failed(e.to_string()));
        }
    }
    r
}

fn drive(
    core: &mut dyn Core,
    from: &Receiver<Job>,
    metrics: &Metrics,
    open: &mut HashMap<Id, Open>,
) -> Result<()> {
    loop {
        if core.is_idle() {
            match from.recv_timeout(Duration::from_secs(1)) {
                Ok(j) => accept(core, j, metrics, open),
                Err(RecvTimeoutError::Timeout) => core.rest()?,
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
        }
        while let Ok(j) = from.try_recv() {
            accept(core, j, metrics, open);
        }
        if !core.is_idle() {
            let events = core.step()?;
            deliver(events, metrics, open);
        }
        core.take_log().iter().for_each(|l| eprintln!("{l}"));
        metrics.publish(core.snapshot()?);
    }
}

fn accept(core: &mut dyn Core, j: Job, metrics: &Metrics, open: &mut HashMap<Id, Open>) {
    let mut place = lock(&j.place);
    if matches!(*place, Place::Gone) {
        return;
    }
    let first = if core.is_full() {
        metrics.refused();
        Reply::Busy
    } else {
        match core.submit(j.request, j.constraint) {
            Ok(id) => {
                *place = Place::Running(id);
                let o = Open {
                    to: j.to.clone(),
                    start: Instant::now(),
                    last: None,
                };
                open.insert(id, o);
                Reply::Accepted
            }
            Err(e) => {
                metrics.refused();
                Reply::Refused(e)
            }
        }
    };
    let _ = j.to.send(first);
}

fn deliver(events: Vec<Event>, metrics: &Metrics, open: &mut HashMap<Id, Open>) {
    let now = Instant::now();
    let mut counts: HashMap<Id, u32> = HashMap::new();
    for e in &events {
        if let Event::Token { id, .. } = e {
            *counts.entry(*id).or_default() += 1;
        }
    }
    for (id, n) in counts {
        let Some(o) = open.get_mut(&id) else { continue };
        match o.last.replace(now) {
            None => metrics.first_token(now - o.start),
            // 投機では、1 ステップ分がまとめて届く
            Some(t) => metrics.next_tokens(now - t, n),
        }
    }
    for e in events {
        match e {
            Event::Token { id, output } => {
                if let Some(o) = open.get(&id) {
                    let _ = o.to.send(Reply::Token(output));
                }
            }
            Event::Done { id, summary } => {
                metrics.finished(&summary);
                if let Some(o) = open.remove(&id) {
                    let _ = o.to.send(Reply::Done(summary));
                }
            }
        }
    }
}

/// 終わり方の、API と計測値での名前。
pub fn stop_name(s: Stop) -> &'static str {
    match s {
        Stop::Token => "stop",
        Stop::MaxTokens | Stop::Context => "length",
        Stop::Cancelled => "cancelled",
        Stop::Constraint => "error",
    }
}

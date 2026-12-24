//! 推論の進行。複数のリクエストの相乗り、投機、KV の管理、縮退を行う。

pub mod choose;
pub mod constraint;
pub mod kv;
pub mod measure;
pub mod pressure;
pub mod runtime;
pub mod sched;
pub mod small;
pub mod spec;
pub mod timing;
pub mod tuner;
#[cfg(test)]
mod virtual_pc;

pub use constraint::Constraint;
pub use runtime::{Basis, Forecast, Options, Prepared, Runtime, Timing};
pub use sched::{
    Canceller, Config, Counters, Event, Id, Params, Request, Scheduler, Speculation, Stop, Summary,
};

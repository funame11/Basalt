//! 推論の進行。単一リクエストの生成を行う。バッチ編成、投機、縮退は Phase 2 で加える。

pub mod session;

pub use session::{Params, Session, Stop, Summary};

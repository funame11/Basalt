//! モデル設定、テンソルの種類、エラーなどの共通型。

pub mod config;
pub mod error;
pub mod lang;
pub mod meta;
pub mod tensor;

pub use config::{DraftConfig, Factors, LayerConfig, LinearConfig, ModelConfig, Structure};
pub use error::{Error, Result, Shortage};
pub use lang::pick;
pub use meta::{Meta, Value};
pub use tensor::{DraftKind, Drafter, Encoding, TensorKind, TensorRole};

//! 環境検出、ρ の計算、担当の割り当て、性能コストモデル。

pub mod calibrate;
pub mod cost;
pub mod hardware;
pub mod layout;
pub mod machine;
pub mod plan;
pub mod speed;
pub mod timeline;

pub use calibrate::{Calibration, Learned, Sample};
pub use hardware::{Fingerprint, Hardware};
pub use layout::{Ffn, Load, Shape, Sizes};
pub use machine::{Budget, Machine, Reserve};
pub use plan::{Place, Plan, Region, Request, plan};
pub use speed::Speeds;
pub use timeline::Step;

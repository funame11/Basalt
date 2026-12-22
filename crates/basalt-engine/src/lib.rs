//! 計算エンジン(C ABI の共有ライブラリ)との境界。

pub mod ffi;
pub mod mock;
pub mod native;

use basalt_core::Result;
pub use ffi::{LayerTime, Output, Stats};
pub use mock::MockBackend;
pub use native::{Native, NativeConfig};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// 0 なら最も確率の高いトークンを選ぶ。
    pub temperature: f32,
    /// 0 なら無効。
    pub top_k: u32,
    /// 1 なら無効。
    pub top_p: f32,
    /// 0 なら無効。
    pub min_p: f32,
    pub seed: u64,
}

impl Sampling {
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed: 0,
    };
}

#[derive(Debug, Clone, Copy)]
pub struct Step<'a> {
    pub tokens: &'a [u32],
    /// `tokens[0]` の位置。すでに計算した長さより手前なら、そこまで巻き戻す。
    pub position: u32,
    /// 次のトークンを選ぶ位置(`tokens` の添字、昇順)。
    pub outputs: &'a [u32],
    pub sampling: Sampling,
    /// 抽選の前に [`Backend::set_mask`] を待つ。
    pub masked: bool,
    pub logits: bool,
}

/// 投入したステップの番号。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ticket(pub(crate) u64);

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepResult {
    pub outputs: Vec<Output>,
    /// 求めた場合だけ、`outputs.len() * vocab` 個。
    pub logits: Vec<f32>,
}

/// 受け付けられる大きさ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub vocab: u32,
    pub context: u32,
    pub max_batch: u32,
    pub max_outputs: u32,
    /// ローカル層が見る範囲。0 ならローカル層がない。
    pub window: u32,
}

impl Limits {
    /// `length` トークンを計算した状態から、`position` まで戻せるか。
    ///
    /// ローカル層の KV は `window + max_batch` 個の循環バッファなので、一周したあとは
    /// `max_batch` 個より前の内容が上書きされている。先頭からのやり直しはいつでもできる。
    pub fn can_rewind(&self, length: u32, position: u32) -> bool {
        self.window == 0
            || position == 0
            || length <= self.window + self.max_batch
            || length - position <= self.max_batch
    }
}

/// 1 ステップずつ計算する装置。投入と完了待ちを分け、間に文法マスクを渡せる。
pub trait Backend {
    fn limits(&self) -> Limits;
    fn submit(&mut self, step: &Step) -> Result<Ticket>;
    /// 選んでよいトークンのビット列を渡す。長さは `vocab.div_ceil(32)`。
    fn set_mask(&mut self, ticket: Ticket, bits: &[u32]) -> Result<()>;
    fn wait(&mut self, ticket: Ticket) -> Result<StepResult>;
    fn stats(&self) -> Result<Stats>;

    fn run(&mut self, step: &Step) -> Result<StepResult> {
        let t = self.submit(step)?;
        self.wait(t)
    }
}

/// 投入できるステップかを確かめる。どの実装でも同じ条件で断る。
fn check(step: &Step, l: Limits, length: u32) -> Result<()> {
    let no = |m: String| Err(basalt_core::Error::Invalid(m));
    let n = step.tokens.len();
    if n == 0 || n > l.max_batch as usize {
        return no(format!("1 ステップのトークン数 {n}(1〜{})", l.max_batch));
    }
    if step.position > length {
        return no(format!(
            "位置 {} の前に、計算していないトークンがあります(計算済み {length})",
            step.position
        ));
    }
    if !l.can_rewind(length, step.position) {
        return no(format!(
            "位置 {} まで戻せません(計算済み {length})。先頭から計算し直してください",
            step.position
        ));
    }
    if step.position as usize + n > l.context as usize {
        return no(format!("コンテキスト長 {} を超えます", l.context));
    }
    if let Some(t) = step.tokens.iter().find(|&&t| t >= l.vocab) {
        return no(format!("トークン {t} は語彙の範囲外です"));
    }
    let ordered = step.outputs.windows(2).all(|w| w[0] < w[1]);
    let inside = step.outputs.last().is_none_or(|&o| (o as usize) < n);
    if !ordered || !inside || step.outputs.len() > l.max_outputs as usize {
        return no("ロジットを求める位置".into());
    }
    let s = &step.sampling;
    let ok = s.temperature >= 0.0
        && s.temperature.is_finite()
        && s.top_p > 0.0
        && s.top_p <= 1.0
        && (0.0..=1.0).contains(&s.min_p);
    if !ok {
        return no(format!(
            "サンプリング設定(temperature {}、top_p {}、min_p {})",
            s.temperature, s.top_p, s.min_p
        ));
    }
    Ok(())
}

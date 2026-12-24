//! 計算エンジン(C ABI の共有ライブラリ)との境界。

pub mod ffi;
pub mod mock;
pub mod native;

use densil_core::{Error, Result, pick, tr};
pub use ffi::{LayerTime, NONE, Output, Pick, Sampling, Stats, Token};
pub use mock::MockBackend;
pub use native::{Native, NativeConfig};
use std::sync::Arc;

/// KV を管理する単位(位置の数)。
pub const KV_BLOCK: u32 = 256;

/// 1 つの系列の、確定した KV。表の `i` 番目は、位置 `256 i` から始まるブロックの番号。
///
/// ローカル層の範囲から外れた位置は [`NONE`] でよい。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SeqView<'a> {
    pub global: &'a [u32],
    pub local: &'a [u32],
    /// 確定したトークン数。
    pub length: u32,
    /// 線形 Attention の状態の番号([`Limits::states`] 未満)。状態のないモデルでは使わない。
    pub state: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Step<'a> {
    pub seqs: &'a [SeqView<'a>],
    pub tokens: &'a [Token],
    pub picks: &'a [Pick],
    /// 1 以上なら、抽選の前に [`Backend::set_mask`] を待つ。
    pub masks: u32,
    pub logits: bool,
}

/// 直前のステップのうち、採用したトークン。`seq.length` の位置から順に KV へ書く。
#[derive(Debug, Clone, Copy)]
pub struct Commit<'a> {
    /// 書き込み先を含む表。`length` は書く前の長さ。
    pub seq: SeqView<'a>,
    /// トークンの添字。確定した列から続く 1 本の枝。
    pub tokens: &'a [u32],
    pub save: Option<Save>,
}

/// 採用した枝の途中の状態を、RAM に残す指示。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Save {
    /// 先頭から何個まで進めた状態か。1 以上、採用した数以下。
    pub at: u32,
    /// 状態の番号。[`Limits::states`] 以上。
    pub to: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Draft<'a> {
    pub seq: SeqView<'a>,
    /// まだ本体に渡していない、確定済みの最後のトークン。
    pub token: u32,
    /// 1 つずつ出すドラフターで、1 番目の候補が当たり続ける見込みがこれを下回ったら、先をやめる。
    pub least: f32,
}

/// 1 つの系列の、続きの候補。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Lattice {
    pub top_k: usize,
    /// 1 つずつ出したか。点数は、前の位置の 1 番目に続くものだけで、[先の位置][候補] になる。
    pub chain: bool,
    /// [先の位置][候補]
    pub ids: Vec<u32>,
    /// [先の位置][前の候補][候補]。先頭の位置では、前の候補によらない。
    pub scores: Vec<f32>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftLimits {
    /// 先読みする位置の数。
    pub depth: u32,
    pub top_k: u32,
    /// 1 つずつ出すか。先まで求めるほど時間がかかる。
    pub chain: bool,
}

/// 受け付けられる大きさ。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub vocab: u32,
    pub context: u32,
    pub max_batch: u32,
    pub max_picks: u32,
    pub max_seqs: u32,
    pub global_blocks: u32,
    pub local_blocks: u32,
    /// ローカル層(ドラフターを含む)が見る範囲。0 ならローカル層がない。
    pub window: u32,
    /// 線形 Attention の状態を、VRAM に置く数。0 なら線形 Attention がない。
    pub states: u32,
    /// RAM に置く数。番号は、VRAM の分に続く。
    pub saved_states: u32,
    pub draft: Option<DraftLimits>,
}

impl Limits {
    /// 長さ `length` の系列の次のステップで、ローカル層がまだ使うブロックの最初の番号。
    pub fn first_local(&self, length: u32) -> usize {
        // ローカル層がなくても、次に書く位置のブロックは残す
        ((length + 1).saturating_sub(self.window.max(1)) / KV_BLOCK) as usize
    }
}

/// 別のスレッドから、計算中のステップをやめさせる。
pub trait Interrupt: Send + Sync {
    /// 計算中のステップがなければ何もしない。
    fn interrupt(&self);
}

/// 1 ステップずつ計算する装置。投入と完了待ちを分け、間に文法マスクを渡せる。
///
/// 系列の管理は呼び出し側が行い、装置はブロックの中身だけを持つ。ステップは KV を変えず、
/// [`Backend::commit`] で採用したトークンだけを書く。
pub trait Backend {
    fn limits(&self) -> Limits;
    fn submit(&mut self, step: &Step) -> Result<Ticket>;
    /// 選んでよいトークンのビット列を、マスクの番号順に続けて渡す。1 つの長さは `vocab.div_ceil(32)`。
    fn set_mask(&mut self, ticket: Ticket, bits: &[u32]) -> Result<()>;
    /// 途中でやめた場合は [`Error::Cancelled`]。
    fn wait(&mut self, ticket: Ticket) -> Result<StepResult>;
    /// 1 ステップに 1 度だけ、次の投入の前に呼ぶ。
    fn commit(&mut self, ticket: Ticket, commits: &[Commit]) -> Result<()>;
    fn draft(&mut self, drafts: &[Draft]) -> Result<Vec<Lattice>>;
    /// (元, 先) のブロックを写す。
    fn copy_blocks(&mut self, global: &[[u32; 2]], local: &[[u32; 2]]) -> Result<()>;
    /// (元, 先) の順に、線形 Attention の状態を写す。元が [`NONE`] なら、先を系列の初めの状態にする。
    fn copy_states(&mut self, pairs: &[[u32; 2]]) -> Result<()>;
    /// FFN の担当を変える。値は `densil_plan::Place` と同じ。
    fn set_places(&mut self, places: &[u32]) -> Result<()>;
    fn interrupter(&self) -> Arc<dyn Interrupt>;
    fn stats(&self) -> Result<Stats>;

    fn run(&mut self, step: &Step) -> Result<StepResult> {
        let t = self.submit(step)?;
        self.wait(t)
    }
}

/// 長さ `length` までの表がそろっているかを確かめる。
fn check_seq(s: &SeqView, length: u32, l: Limits) -> Result<()> {
    let no = |m: &str| Err(Error::invalid(tr!("sequence: {m}", "系列の{m}")));
    let n = length.div_ceil(KV_BLOCK) as usize;
    if length > l.context {
        return no(&tr!(
            "length {length} (limit {})",
            "長さ {length}(上限 {})",
            l.context
        ));
    }
    if s.global.len() < n || s.local.len() != s.global.len() {
        return no(pick(
            "the block table is too short",
            "ブロックの表が短すぎます",
        ));
    }
    let first = l.first_local(s.length);
    let global = s.global[..n].iter().all(|&b| b < l.global_blocks);
    let local = s.local[..n]
        .iter()
        .enumerate()
        .all(|(i, &b)| b < l.local_blocks || (b == NONE && i < first));
    if !global || !local {
        return no(pick("block number", "ブロックの番号"));
    }
    if l.states > 0 && s.state >= l.states {
        return no(&tr!("state number {}", "状態の番号 {}", s.state));
    }
    Ok(())
}

/// 記録できる内容かを確かめる。採用したトークンが 1 本の枝かは、実装が確かめる。
fn check_commit(c: &Commit, l: Limits) -> Result<()> {
    let n = c.tokens.len() as u32;
    check_seq(&c.seq, c.seq.length + n, l)?;
    let saved = l.states..l.states + l.saved_states;
    let ok = |s: Save| (1..=n).contains(&s.at) && saved.contains(&s.to);
    match c.save {
        Some(s) if l.states == 0 || !ok(s) => Err(Error::invalid(tr!(
            "state to copy to: {s:?}",
            "状態の写し先 {s:?}"
        ))),
        _ => Ok(()),
    }
}

/// 状態の番号の組を確かめる。
fn check_states(pairs: &[[u32; 2]], l: Limits) -> Result<()> {
    let all = if l.states > 0 {
        l.states + l.saved_states
    } else {
        0
    };
    let ok = |&[from, to]: &[u32; 2]| (from < all || from == NONE) && to < all;
    match pairs.iter().all(ok) {
        true => Ok(()),
        false => Err(Error::invalid(pick(
            "number of the state to copy",
            "写す状態の番号",
        ))),
    }
}

/// 投入できるステップかを確かめる。どの実装でも同じ条件で断る。
fn check(step: &Step, l: Limits) -> Result<()> {
    let no = |m: String| Err(Error::Invalid(m));
    let n = step.tokens.len();
    if n == 0 || n > l.max_batch as usize {
        return no(tr!(
            "{n} tokens in one step (must be 1 to {})",
            "1 ステップのトークン数 {n}(1〜{})",
            l.max_batch
        ));
    }
    if step.seqs.is_empty() || step.seqs.len() > l.max_seqs as usize {
        return no(tr!(
            "{} sequences (must be 1 to {})",
            "系列の数 {}(1〜{})",
            step.seqs.len(),
            l.max_seqs
        ));
    }
    for s in step.seqs {
        check_seq(s, s.length, l)?;
    }
    let mut position = Vec::with_capacity(n);
    for (i, t) in step.tokens.iter().enumerate() {
        if t.id >= l.vocab {
            return no(tr!(
                "token {} is outside the vocabulary",
                "トークン {} は語彙の範囲外です",
                t.id
            ));
        }
        let Some(s) = step.seqs.get(t.seq as usize) else {
            return no(tr!("sequence number {}", "系列の番号 {}", t.seq));
        };
        let p = match t.parent {
            NONE => s.length,
            p if (p as usize) < i && step.tokens[p as usize].seq == t.seq => {
                position[p as usize] + 1
            }
            p => return no(tr!("token {i} has parent {p}", "トークン {i} の親 {p}")),
        };
        if p >= l.context {
            return no(tr!(
                "longer than the context of {} tokens",
                "コンテキスト長 {} を超えます",
                l.context
            ));
        }
        position.push(p);
    }
    let ordered = step.picks.windows(2).all(|w| w[0].token < w[1].token);
    let inside = step.picks.last().is_none_or(|p| (p.token as usize) < n);
    if !ordered || !inside || step.picks.len() > l.max_picks as usize {
        return no(pick(
            "positions for choosing the next token",
            "次のトークンを選ぶ位置",
        )
        .into());
    }
    if step.masks as usize > step.picks.len() {
        return no(pick("number of masks", "マスクの数").into());
    }
    for p in step.picks {
        let s = &p.sampling;
        let ok = s.temperature >= 0.0
            && s.temperature.is_finite()
            && s.top_p > 0.0
            && s.top_p <= 1.0
            && (0.0..=1.0).contains(&s.min_p);
        if !ok {
            return no(tr!(
                "sampling settings (temperature {}, top_p {}, min_p {})",
                "サンプリング設定(temperature {}、top_p {}、min_p {})",
                s.temperature,
                s.top_p,
                s.min_p
            ));
        }
        if p.mask != NONE && p.mask >= step.masks {
            return no(tr!("mask number {}", "マスクの番号 {}", p.mask));
        }
    }
    Ok(())
}

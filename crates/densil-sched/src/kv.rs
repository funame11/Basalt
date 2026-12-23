//! KV のブロックの割り当て、共有、解放。
//!
//! いっぱいになったブロックは複数の系列で共有し、書きかけのブロックは 1 つの系列だけが持つ。
//! 終わった系列は、空きが足りなくなるまで残しておき、同じ書き出しの入力に使い回す。
//!
//! 線形 Attention のあるモデルでは、系列ごとに大きさの決まった状態も持つ。状態は途中の長さに戻せないので、
//! 使い回せるのは、残しておいた状態の長さちょうどまでになる。次に使われやすい長さを選んで RAM に残す。

use densil_core::{Error, Result, pick};
use densil_engine::{Backend, KV_BLOCK, Limits, NONE, Save, SeqView};

#[derive(Debug)]
struct Pool {
    refs: Vec<u32>,
    free: Vec<u32>,
}

impl Pool {
    fn new(n: u32) -> Self {
        Self {
            refs: vec![0; n as usize],
            free: (0..n).rev().collect(),
        }
    }
    fn alloc(&mut self) -> Option<u32> {
        let b = self.free.pop()?;
        self.refs[b as usize] = 1;
        Some(b)
    }
    fn retain(&mut self, b: u32) {
        if b != NONE {
            self.refs[b as usize] += 1;
        }
    }
    fn release(&mut self, b: u32) {
        if b != NONE {
            let r = &mut self.refs[b as usize];
            *r = r.checked_sub(1).expect("block already freed");
            if *r == 0 {
                self.free.push(b);
            }
        }
    }
}

/// 1 つの系列の、確定したトークンとブロックの表。
#[derive(Debug)]
pub struct Track {
    tokens: Vec<u32>,
    global: Vec<u32>,
    local: Vec<u32>,
    /// 状態の番号。進行中の系列は VRAM、残してある系列は RAM のもの。なければ [`NONE`]。
    state: u32,
    /// 通るときに状態を残す長さ。昇順。
    marks: Vec<usize>,
    /// 次の記録で残す、状態の長さと番号。
    saving: Option<(usize, u32)>,
}

impl Default for Track {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            global: Vec::new(),
            local: Vec::new(),
            state: NONE,
            marks: Vec::new(),
            saving: None,
        }
    }
}

impl Track {
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
    pub fn view(&self) -> SeqView<'_> {
        SeqView {
            global: &self.global,
            local: &self.local,
            length: self.tokens.len() as u32,
            state: self.state,
        }
    }
}

struct Cached {
    track: Track,
    used: u64,
}

pub struct Kv {
    global: Pool,
    local: Pool,
    /// 状態を置く、VRAM と RAM の領域。
    states: Pool,
    saved: Pool,
    limits: Limits,
    cached: Vec<Cached>,
    clock: u64,
}

/// 先頭から一致するトークンの数。
pub fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

const BLOCK: usize = KV_BLOCK as usize;
/// 状態を残す価値がある、計算し直さずに済む長さ。
const WORTH: usize = 32;
/// 入力の最後のこの数より前で、状態を残す。会話の続きでは、応答の始まりの印と思考の部分が書き換わるため。
const TAIL: usize = 8;

impl Kv {
    pub fn new(limits: Limits) -> Self {
        Self {
            global: Pool::new(limits.global_blocks),
            local: Pool::new(limits.local_blocks),
            states: Pool::new(limits.states),
            saved: Pool::new(limits.saved_states),
            limits,
            cached: Vec::new(),
            clock: 0,
        }
    }

    /// 長さ `n` まで進める系列が、最も多いときに使うブロックの数(グローバル、ローカル)。
    pub fn need(&self, n: usize) -> (u32, u32) {
        let g = n.div_ceil(BLOCK) as u32;
        (g, g.min(self.limits.window / KV_BLOCK + 2))
    }

    /// ブロックの総数(グローバル、ローカル)。
    pub fn capacity(&self) -> (u32, u32) {
        (self.limits.global_blocks, self.limits.local_blocks)
    }

    /// 線形 Attention の状態を扱うか。
    fn linear(&self) -> bool {
        self.limits.states > 0
    }

    /// 途中の長さから続けられるか。
    pub fn resumable(&self) -> bool {
        !self.linear() || self.limits.saved_states > 0
    }

    fn reusable(&self, t: &Track, n: usize) -> bool {
        if self.linear() && n != t.len() {
            return false;
        }
        let first = self.limits.first_local(n as u32);
        (first..n.div_ceil(BLOCK)).all(|i| t.local[i] != NONE)
    }

    /// 入力 `prompt` の先頭のうち、`t` から使い回せる長さ。最後の 1 トークンは必ず計算する。
    fn shared(&self, t: &Track, prompt: &[u32]) -> usize {
        let n = common(&t.tokens, &prompt[..prompt.len().saturating_sub(1)]);
        if self.reusable(t, n) { n } else { 0 }
    }

    /// 使い回せる最も長い先頭部分の長さ。
    pub fn lookup<'a>(&'a self, prompt: &[u32], active: impl Iterator<Item = &'a Track>) -> usize {
        let cached = self.cached.iter().map(|c| &c.track);
        cached
            .chain(active)
            .map(|t| self.shared(t, prompt))
            .max()
            .unwrap_or(0)
    }

    /// 新しい系列を始める。残っている系列や進行中の系列と同じ書き出しは、計算せずに引き継ぐ。
    pub fn open<'a>(
        &mut self,
        prompt: &[u32],
        active: impl Iterator<Item = &'a Track>,
        b: &mut dyn Backend,
    ) -> Result<Track> {
        self.clock += 1;
        let cached = self.cached.iter().enumerate();
        let all = cached.map(|(i, c)| (&c.track, Some(i)));
        let all = all.chain(active.map(|t| (t, None)));
        let all: Vec<_> = all.map(|(t, at)| (self.shared(t, prompt), t, at)).collect();
        // ほかの入力と分かれる長さは、今後も使われやすい
        let split = all.iter().map(|x| common(&x.1.tokens, prompt)).max();
        let marks = [split.unwrap_or(0), prompt.len().saturating_sub(TAIL)];
        let found = all.into_iter().max_by_key(|x| x.0).filter(|x| x.0 > 0);
        let from = found.map_or(NONE, |f| f.1.state);
        let found = found.map(|(n, from, at)| {
            let full = n / BLOCK;
            let t = Track {
                tokens: prompt[..n].to_vec(),
                global: from.global[..full].to_vec(),
                local: from.local[..full].to_vec(),
                ..Track::default()
            };
            // 書きかけのブロックは共有できないので、写す
            let part = (n % BLOCK > 0).then(|| (from.global[full], from.local[full]));
            (t, part, from.len() == n, at)
        });
        let mut t = match found {
            Some((t, part, whole, at)) => {
                if let Some(i) = at {
                    self.cached[i].used = self.clock;
                }
                self.share(t, part, whole, b)?
            }
            None => Track::default(),
        };
        if self.linear() {
            let state = self.states.alloc();
            t.state = state.unwrap_or(NONE);
            let ready = match state {
                Some(s) => b.copy_states(&[[from, s]]),
                None => Err(Error::Engine(
                    pick("not enough room for states", "状態の領域が足りません").into(),
                )),
            };
            if let Err(e) = ready {
                self.release(t);
                return Err(e);
            }
            for m in marks {
                if m >= t.len() + WORTH && m < prompt.len() {
                    self.mark(&mut t, m);
                }
            }
        }
        Ok(t)
    }

    /// ほかの系列のブロックを並べた `t` を、使えるようにする。`part` は書きかけのブロック、`whole` は、
    /// 元の系列の全体を引き継ぐか。
    fn share(
        &mut self,
        mut t: Track,
        part: Option<(u32, u32)>,
        whole: bool,
        b: &mut dyn Backend,
    ) -> Result<Track> {
        let (n, full) = (t.len(), t.global.len());
        t.global.iter().for_each(|&b| self.global.retain(b));
        t.local.iter().for_each(|&b| self.local.retain(b));
        if let Some((g, l)) = part {
            // 場所を空ける間に、元のブロックが消えないようにする
            self.global.retain(g);
            self.local.retain(l);
            let got = self.grow(&mut t, n);
            let copied =
                got.and_then(|()| b.copy_blocks(&[[g, t.global[full]]], &[[l, t.local[full]]]));
            self.global.release(g);
            self.local.release(l);
            if let Err(e) = copied {
                self.release(t);
                return Err(e);
            }
        }
        self.trim(&mut t);
        if !whole {
            self.pin(&t);
        }
        Ok(t)
    }

    /// 2 つの入力が途中で分かれたら、共通部分は今後も使われやすい。片方が先へ進んでローカル層の
    /// ブロックを返しても残るよう、分かれ目までを別に持っておく。
    fn pin(&mut self, t: &Track) {
        let n = t.len() / BLOCK * BLOCK;
        let known = |c: &Cached| c.track.len() == n && c.track.tokens == t.tokens[..n];
        if n == 0 || self.linear() || !self.reusable(t, n) || self.cached.iter().any(known) {
            return;
        }
        let mut p = Track {
            tokens: t.tokens[..n].to_vec(),
            global: t.global[..n / BLOCK].to_vec(),
            local: t.local[..n / BLOCK].to_vec(),
            ..Track::default()
        };
        p.global.iter().for_each(|&b| self.global.retain(b));
        p.local.iter().for_each(|&b| self.local.retain(b));
        self.trim(&mut p);
        self.cached.push(Cached {
            track: p,
            used: self.clock,
        });
    }

    /// 長さ `n` まで書けるよう、ブロックを割り当てる。足りなければ、過去の系列を古い順に捨てる。
    pub fn grow(&mut self, t: &mut Track, n: usize) -> Result<()> {
        while t.global.len() < n.div_ceil(BLOCK) {
            while self.global.free.is_empty() || self.local.free.is_empty() {
                if !self.evict() {
                    return Err(Error::Engine(
                        pick("not enough KV blocks", "KV のブロックが足りません").into(),
                    ));
                }
            }
            t.global.extend(self.global.alloc());
            t.local.extend(self.local.alloc());
        }
        Ok(())
    }

    /// 最も長く使っていない、過去の系列を捨てる。
    fn evict(&mut self) -> bool {
        let oldest = (0..self.cached.len()).min_by_key(|&i| self.cached[i].used);
        let Some(i) = oldest else { return false };
        let c = self.cached.swap_remove(i);
        self.release(c.track);
        true
    }

    /// 状態を残す RAM の領域を得る。空きがなければ、過去の系列を捨てる。
    fn slot(&mut self) -> Option<u32> {
        if self.limits.saved_states == 0 {
            return None;
        }
        loop {
            if let Some(s) = self.saved.alloc() {
                return Some(self.limits.states + s);
            }
            if !self.evict() {
                return None;
            }
        }
    }

    fn free_state(&mut self, s: u32) {
        match s.checked_sub(self.limits.states) {
            _ if s == NONE => {}
            Some(k) => self.saved.release(k),
            None => self.states.release(s),
        }
    }

    /// 長さ `n` を通るときに、状態を残すようにする。状態のないモデルでは何もしない。
    pub fn mark(&self, t: &mut Track, n: usize) {
        if self.linear()
            && self.limits.saved_states > 0
            && n > t.len()
            && let Err(i) = t.marks.binary_search(&n)
        {
            t.marks.insert(i, n);
        }
    }

    /// 入力の続きを計算する長さ `n` を、状態を残す長さが 1 つだけ入るところまでに縮める。
    pub fn span(&self, t: &Track, n: usize) -> usize {
        match t.marks.get(1) {
            Some(&m) => n.min(m - 1 - t.len()),
            None => n,
        }
    }

    /// 続く `n` トークンを記録するときに、残しておく状態。記録した後に [`Kv::advance`] を呼ぶ。
    pub fn save(&mut self, t: &mut Track, n: usize) -> Option<Save> {
        if let Some((_, s)) = t.saving.take() {
            self.free_state(s);
        }
        let passed = t.marks.partition_point(|&m| m <= t.len() + n);
        let at = t.marks.drain(..passed).next_back()?;
        let to = self.slot()?;
        t.saving = Some((at, to));
        Some(Save {
            at: (at - t.len()) as u32,
            to,
        })
    }

    /// KV に書いたトークンを加え、範囲から外れたローカル層のブロックを返す。
    pub fn advance(&mut self, t: &mut Track, tokens: impl IntoIterator<Item = u32>) {
        t.tokens.extend(tokens);
        debug_assert!(t.len() <= t.global.len() * BLOCK);
        if let Some((n, state)) = t.saving.take() {
            // 書きかけのブロックも共有する。元の系列が書くのは、残した長さより後だけ
            let blocks = n.div_ceil(BLOCK);
            let mut p = Track {
                tokens: t.tokens[..n].to_vec(),
                global: t.global[..blocks].to_vec(),
                local: t.local[..blocks].to_vec(),
                state,
                ..Track::default()
            };
            p.global.iter().for_each(|&b| self.global.retain(b));
            p.local.iter().for_each(|&b| self.local.retain(b));
            self.trim(&mut p);
            self.clock += 1;
            self.cached.push(Cached {
                track: p,
                used: self.clock,
            });
        }
        self.trim(t);
    }

    fn trim(&mut self, t: &mut Track) {
        let first = self.limits.first_local(t.len() as u32).min(t.local.len());
        for b in t.local[..first].iter_mut().rev() {
            if *b == NONE {
                break;
            }
            self.local.release(*b);
            *b = NONE;
        }
    }

    /// 系列を終える。`keep` なら、次の入力のために残す。
    pub fn close(&mut self, mut t: Track, keep: bool, b: &mut dyn Backend) -> Result<()> {
        self.clock += 1;
        if self.linear() {
            let same = |c: &&mut Cached| c.track.tokens == t.tokens;
            if let Some(c) = self.cached.iter_mut().find(same) {
                c.used = self.clock;
            } else if keep
                && t.len() >= WORTH
                && let Some(to) = self.slot()
            {
                let copied = b.copy_states(&[[t.state, to]]);
                self.free_state(std::mem::replace(&mut t.state, to));
                if copied.is_ok() {
                    t.marks.clear();
                    self.cached.push(Cached {
                        track: t,
                        used: self.clock,
                    });
                    return Ok(());
                }
                self.release(t);
                return copied;
            }
            self.release(t);
        } else if keep && !t.is_empty() {
            // 新しい系列に含まれる古い系列は、持っていても役に立たない
            let cached = std::mem::take(&mut self.cached);
            let (drop, stay): (Vec<_>, Vec<_>) = cached.into_iter().partition(|c| {
                let old = &c.track;
                t.tokens.starts_with(&old.tokens) && self.reusable(&t, old.len())
            });
            self.cached = stay;
            drop.into_iter().for_each(|c| self.release(c.track));
            self.cached.push(Cached {
                track: t,
                used: self.clock,
            });
        } else {
            self.release(t);
        }
        Ok(())
    }

    fn release(&mut self, t: Track) {
        self.free_state(t.state);
        self.free_state(t.saving.map_or(NONE, |s| s.1));
        t.global.into_iter().for_each(|b| self.global.release(b));
        t.local.into_iter().for_each(|b| self.local.release(b));
    }

    /// 残してある過去の系列をすべて捨てる。
    pub fn clear(&mut self) {
        for c in std::mem::take(&mut self.cached) {
            self.release(c.track);
        }
    }

    /// 使用中のブロックの数(グローバル、ローカル)。過去の系列の分も含む。
    pub fn used(&self) -> (usize, usize) {
        let used = |p: &Pool| p.refs.len() - p.free.len();
        (used(&self.global), used(&self.local))
    }

    /// 参照の数が、実際に持っている系列と合うかを確かめる。
    #[cfg(test)]
    pub fn audit(&self, active: &[&Track]) {
        let all = || {
            self.cached
                .iter()
                .map(|c| &c.track)
                .chain(active.iter().copied())
        };
        let states = |t: &Track| [t.state, t.saving.map_or(NONE, |s| s.1)];
        let mut held: Vec<u32> = all().flat_map(states).filter(|&s| s != NONE).collect();
        held.sort_unstable();
        let used = |p: &Pool, base: u32| {
            let ids = (0..p.refs.len()).filter(|&i| p.refs[i] > 0);
            ids.map(|i| i as u32 + base).collect::<Vec<_>>()
        };
        let mut want = used(&self.states, 0);
        want.extend(used(&self.saved, self.limits.states));
        assert_eq!(held, want, "state slots");
        for (pool, of) in [
            (&self.global, (|t| &t.global) as fn(&Track) -> &Vec<u32>),
            (&self.local, |t| &t.local),
        ] {
            let mut want = vec![0; pool.refs.len()];
            all().for_each(|t| {
                let held = of(t).iter().filter(|&&b| b != NONE);
                held.for_each(|&b| want[b as usize] += 1);
            });
            assert_eq!(want, pool.refs, "reference counts");
            let mut free = pool.free.clone();
            free.sort_unstable();
            free.dedup();
            assert_eq!(free.len(), pool.free.len(), "freed twice");
            assert!(free.iter().all(|&b| pool.refs[b as usize] == 0));
            let zero = pool.refs.iter().filter(|&&r| r == 0).count();
            assert_eq!(zero, free.len(), "leak");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use densil_engine::{Commit, MockBackend, Step, Token};
    use proptest::prelude::*;
    use std::time::Duration;

    fn limits(blocks: u32, window: u32) -> Limits {
        Limits {
            vocab: 1000,
            context: 4096,
            max_batch: 64,
            max_picks: 16,
            max_seqs: 8,
            global_blocks: blocks,
            local_blocks: blocks,
            window,
            states: 0,
            saved_states: 0,
            draft: None,
        }
    }

    fn linear(blocks: u32, saved_states: u32) -> Limits {
        Limits {
            states: 4,
            saved_states,
            ..limits(blocks, 0)
        }
    }

    fn mock(l: Limits) -> MockBackend {
        MockBackend::new(
            l,
            Box::new(|h| h.len() as u32),
            Box::new(|_| Duration::ZERO),
        )
    }

    /// `prompt` の残りを計算する。壊れた KV を読むと、模擬実装がエラーを返す。
    fn fill(kv: &mut Kv, b: &mut MockBackend, t: &mut Track, prompt: &[u32]) {
        while t.len() < prompt.len() {
            let n = kv.span(t, 64.min(prompt.len() - t.len()));
            let chunk = &prompt[t.len()..t.len() + n];
            let tokens: Vec<_> = (0..chunk.len() as u32)
                .map(|i| Token {
                    id: chunk[i as usize],
                    seq: 0,
                    parent: i.checked_sub(1).unwrap_or(NONE),
                })
                .collect();
            let s = Step {
                seqs: &[t.view()],
                tokens: &tokens,
                picks: &[],
                masks: 0,
                logits: false,
            };
            let k = b.submit(&s).unwrap();
            b.wait(k).unwrap();
            kv.grow(t, t.len() + chunk.len()).unwrap();
            let all: Vec<u32> = (0..chunk.len() as u32).collect();
            let save = kv.save(t, chunk.len());
            let c = Commit {
                seq: t.view(),
                tokens: &all,
                save,
            };
            b.commit(k, &[c]).unwrap();
            kv.advance(t, chunk.iter().copied());
        }
    }

    #[test]
    fn shares_full_blocks_and_copies_the_partial_one() {
        let l = limits(12, 600);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let a: Vec<u32> = (0..700).collect();
        let mut x = kv.open(&a, [].into_iter(), &mut b).unwrap();
        assert!(x.is_empty());
        fill(&mut kv, &mut b, &mut x, &a);
        assert_eq!(kv.used(), (3, 3));
        // 進行中の系列とも共有する。300 = 1 ブロック + 44
        let mut p = a[..300].to_vec();
        p.extend([999; 100]);
        let mut y = kv.open(&p, [&x].into_iter(), &mut b).unwrap();
        assert_eq!((y.len(), kv.used()), (300, (4, 4)));
        fill(&mut kv, &mut b, &mut y, &p);
        kv.audit(&[&x, &y]);
        // 同じ入力でも、最後の 1 トークンは計算する
        kv.close(x, true, &mut b).unwrap();
        assert_eq!(kv.lookup(&a, [&y].into_iter()), 699);
        kv.close(y, false, &mut b).unwrap();
        kv.audit(&[]);
        kv.clear();
        assert_eq!(kv.used(), (0, 0));
    }

    #[test]
    fn the_shared_part_survives_after_the_first_user_moves_on() {
        let l = limits(40, 300);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let system: Vec<u32> = (0..520).collect();
        let with = |tag: u32, n: usize| {
            let mut p = system.clone();
            p.extend(vec![tag; n]);
            p
        };
        let mut x = kv.open(&with(1, 9), [].into_iter(), &mut b).unwrap();
        fill(&mut kv, &mut b, &mut x, &with(1, 9));
        let mut y = kv.open(&with(2, 9), [&x].into_iter(), &mut b).unwrap();
        assert_eq!(y.len(), 520);
        // どちらも共通部分のローカル層を手放す
        fill(&mut kv, &mut b, &mut x, &with(1, 1000));
        fill(&mut kv, &mut b, &mut y, &with(2, 1000));
        assert_eq!(x.view().local[0], NONE);
        let mut z = kv.open(&with(3, 50), [&x, &y].into_iter(), &mut b).unwrap();
        assert_eq!(z.len(), 512, "分かれ目までのいっぱいのブロックが残る");
        fill(&mut kv, &mut b, &mut z, &with(3, 50));
        kv.audit(&[&x, &y, &z]);
    }

    /// 状態は途中の長さに戻せない。残した長さからだけ続けられる。
    #[test]
    fn states_are_saved_where_the_next_prompt_is_likely_to_split() {
        let l = linear(64, 8);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        let run = |kv: &mut Kv, b: &mut MockBackend, prompt: &[u32], reply: &[u32]| {
            let mut t = kv.open(prompt, [].into_iter(), b).unwrap();
            let reused = t.len();
            fill(kv, b, &mut t, prompt);
            fill(kv, b, &mut t, &[prompt, reply].concat());
            kv.close(t, true, b).unwrap();
            kv.audit(&[]);
            reused
        };
        let first: Vec<u32> = (0..300).collect();
        assert_eq!(run(&mut kv, &mut b, &first, &[7; 50]), 0);
        // 応答をそのまま含む続き
        let next = [&first[..], &[7; 50], &[8; 40]].concat();
        assert_eq!(run(&mut kv, &mut b, &next, &[]), 350);
        // 応答の始まりから書き換わった続き
        let next = [&first[..295], &[9; 60]].concat();
        assert_eq!(run(&mut kv, &mut b, &next, &[]), 292);
        // 初めて分かれた長さは、次から使い回せる
        let other = |tag: u32| [&first[..200], &[tag; 100][..]].concat();
        assert_eq!(run(&mut kv, &mut b, &other(500), &[]), 0);
        assert_eq!(run(&mut kv, &mut b, &other(501), &[]), 200);
        kv.clear();
        kv.audit(&[]);
        assert_eq!(kv.used(), (0, 0));
    }

    #[test]
    fn old_sequences_make_room() {
        let l = limits(4, 0);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        for i in 0..5u32 {
            let p = vec![i; 400];
            let mut t = kv.open(&p, [].into_iter(), &mut b).unwrap();
            fill(&mut kv, &mut b, &mut t, &p);
            kv.close(t, true, &mut b).unwrap();
            kv.audit(&[]);
        }
        assert_eq!(kv.lookup(&[4; 400], [].into_iter()), 399);
        assert_eq!(kv.lookup(&[2; 400], [].into_iter()), 0);
        let mut t = Track::default();
        assert!(kv.grow(&mut t, 5 * BLOCK).is_err(), "全部捨てても足りない");
        kv.close(t, false, &mut b).unwrap();
        assert_eq!(kv.used(), (0, 0));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        /// 開始、進行、終了をどの順に繰り返しても、漏れ、二重使用、内容の取り違えがない。
        #[test]
        fn random_use_never_leaks(
            window in prop::sample::select(vec![0u32, 100, 700]),
            saved in prop::sample::select(vec![None, Some(0u32), Some(1), Some(3)]),
            ops in prop::collection::vec((0u8..4, 0u32..3, 1usize..700, 0usize..4), 1..40),
        ) {
            let l = Limits { window, ..saved.map_or(limits(24, 0), |s| linear(24, s)) };
            let (mut kv, mut b) = (Kv::new(l), mock(l));
            let mut live: Vec<Track> = Vec::new();
            for (op, family, n, at) in ops {
                let reserved: u32 = live.iter().map(|t| kv.need(t.len() + 700).0).sum();
                match op {
                    0 | 1 if live.len() < 4 && reserved + kv.need(1400).0 <= 24 => {
                        // 同じ family の入力は、書き出しを共有する
                        let mut p: Vec<u32> = (0..n as u32).map(|i| family * 300 + i % 300).collect();
                        p.extend([op.into(), at as u32]);
                        let mut t = kv.open(&p, live.iter(), &mut b).unwrap();
                        fill(&mut kv, &mut b, &mut t, &p);
                        live.push(t);
                    }
                    2 if !live.is_empty() => {
                        let i = at % live.len();
                        let mut t = live.swap_remove(i);
                        let mut p = t.tokens().to_vec();
                        p.extend(vec![family; n % 300]);
                        if p.len() <= 1400 {
                            fill(&mut kv, &mut b, &mut t, &p);
                        }
                        live.push(t);
                    }
                    3 if !live.is_empty() => {
                        let t = live.swap_remove(at % live.len());
                        kv.close(t, n % 2 == 0, &mut b).unwrap();
                    }
                    _ => {}
                }
                kv.audit(&live.iter().collect::<Vec<_>>());
            }
            live.into_iter().for_each(|t| kv.close(t, false, &mut b).unwrap());
            kv.clear();
            prop_assert_eq!(kv.used(), (0, 0));
        }
    }
}

//! KV のブロックの割り当て、共有、解放。
//!
//! いっぱいになったブロックは複数の系列で共有し、書きかけのブロックは 1 つの系列だけが持つ。
//! 終わった系列は、空きが足りなくなるまで残しておき、同じ書き出しの入力に使い回す。

use basalt_core::{Error, Result};
use basalt_engine::{Backend, KV_BLOCK, Limits, NONE, SeqView};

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
            *r = r.checked_sub(1).expect("解放済みのブロック");
            if *r == 0 {
                self.free.push(b);
            }
        }
    }
}

/// 1 つの系列の、確定したトークンとブロックの表。
#[derive(Debug, Default)]
pub struct Track {
    tokens: Vec<u32>,
    global: Vec<u32>,
    local: Vec<u32>,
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
    limits: Limits,
    cached: Vec<Cached>,
    clock: u64,
}

/// 先頭から一致するトークンの数。
pub fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

const BLOCK: usize = KV_BLOCK as usize;

impl Kv {
    pub fn new(limits: Limits) -> Self {
        Self {
            global: Pool::new(limits.global_blocks),
            local: Pool::new(limits.local_blocks),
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

    fn reusable(&self, t: &Track, n: usize) -> bool {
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
        let cached = cached.map(|(i, c)| (self.shared(&c.track, prompt), &c.track, Some(i)));
        let active = active.map(|t| (self.shared(t, prompt), t, None));
        let Some((n, from, at)) = cached.chain(active).max_by_key(|x| x.0).filter(|x| x.0 > 0)
        else {
            return Ok(Track::default());
        };
        let full = n / BLOCK;
        // 書きかけのブロックは共有できないので、写す
        let part = (n % BLOCK > 0).then(|| (from.global[full], from.local[full]));
        let mut t = Track {
            tokens: prompt[..n].to_vec(),
            global: from.global[..full].to_vec(),
            local: from.local[..full].to_vec(),
        };
        let whole = from.len() == n;
        t.global.iter().for_each(|&b| self.global.retain(b));
        t.local.iter().for_each(|&b| self.local.retain(b));
        if let Some(i) = at {
            self.cached[i].used = self.clock;
        }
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
        if n == 0 || !self.reusable(t, n) || self.cached.iter().any(known) {
            return;
        }
        let mut p = Track {
            tokens: t.tokens[..n].to_vec(),
            global: t.global[..n / BLOCK].to_vec(),
            local: t.local[..n / BLOCK].to_vec(),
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
                let oldest = (0..self.cached.len()).min_by_key(|&i| self.cached[i].used);
                let Some(i) = oldest else {
                    return Err(Error::Engine("KV のブロックが足りません".into()));
                };
                let c = self.cached.swap_remove(i);
                self.release(c.track);
            }
            t.global.extend(self.global.alloc());
            t.local.extend(self.local.alloc());
        }
        Ok(())
    }

    /// KV に書いたトークンを加え、範囲から外れたローカル層のブロックを返す。
    pub fn advance(&mut self, t: &mut Track, tokens: impl IntoIterator<Item = u32>) {
        t.tokens.extend(tokens);
        debug_assert!(t.len() <= t.global.len() * BLOCK);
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
    pub fn close(&mut self, t: Track, keep: bool) {
        self.clock += 1;
        if keep && !t.is_empty() {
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
    }

    fn release(&mut self, t: Track) {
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
        for (pool, of) in [
            (&self.global, (|t| &t.global) as fn(&Track) -> &Vec<u32>),
            (&self.local, |t| &t.local),
        ] {
            let mut want = vec![0; pool.refs.len()];
            all().for_each(|t| {
                let held = of(t).iter().filter(|&&b| b != NONE);
                held.for_each(|&b| want[b as usize] += 1);
            });
            assert_eq!(want, pool.refs, "参照の数");
            let mut free = pool.free.clone();
            free.sort_unstable();
            free.dedup();
            assert_eq!(free.len(), pool.free.len(), "二重の解放");
            assert!(free.iter().all(|&b| pool.refs[b as usize] == 0));
            let zero = pool.refs.iter().filter(|&&r| r == 0).count();
            assert_eq!(zero, free.len(), "漏れ");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use basalt_engine::{Commit, MockBackend, Step, Token};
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
            draft: None,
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
            let chunk = &prompt[t.len()..(t.len() + 64).min(prompt.len())];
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
            let c = Commit {
                seq: t.view(),
                tokens: &all,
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
        kv.close(x, true);
        assert_eq!(kv.lookup(&a, [&y].into_iter()), 699);
        kv.close(y, false);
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

    #[test]
    fn old_sequences_make_room() {
        let l = limits(4, 0);
        let (mut kv, mut b) = (Kv::new(l), mock(l));
        for i in 0..5u32 {
            let p = vec![i; 400];
            let mut t = kv.open(&p, [].into_iter(), &mut b).unwrap();
            fill(&mut kv, &mut b, &mut t, &p);
            kv.close(t, true);
            kv.audit(&[]);
        }
        assert_eq!(kv.lookup(&[4; 400], [].into_iter()), 399);
        assert_eq!(kv.lookup(&[2; 400], [].into_iter()), 0);
        let mut t = Track::default();
        assert!(kv.grow(&mut t, 5 * BLOCK).is_err(), "全部捨てても足りない");
        kv.close(t, false);
        assert_eq!(kv.used(), (0, 0));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        /// 開始、進行、終了をどの順に繰り返しても、漏れ、二重使用、内容の取り違えがない。
        #[test]
        fn random_use_never_leaks(
            window in prop::sample::select(vec![0u32, 100, 700]),
            ops in prop::collection::vec((0u8..4, 0u32..3, 1usize..700, 0usize..4), 1..40),
        ) {
            let l = limits(24, window);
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
                        kv.close(t, n % 2 == 0);
                    }
                    _ => {}
                }
                kv.audit(&live.iter().collect::<Vec<_>>());
            }
            live.into_iter().for_each(|t| kv.close(t, false));
            kv.clear();
            prop_assert_eq!(kv.used(), (0, 0));
        }
    }
}

//! 小型モデルによる投機。同じ語彙の小さなモデルで、続きの候補を作る。
//!
//! 小型モデルは、専用の計算エンジンと KV を持つ。KV に書くのは確定したトークンだけで、候補は毎回
//! まとめて計算し直す。1〜16 トークンの時間はほとんど同じなので、書いて巻き戻すより簡単で、遅くもない。
//! 同じ理由で、1 回に複数の枝の先を求める。

use crate::kv::{Kv, Track};
use crate::sched::Id;
use crate::spec::{Branches, Next, chances};
use densil_core::Result;
use densil_engine::{
    Backend, Commit, Limits, NONE, Pick, Sampling, SeqView, Step, StepResult, Ticket, Token,
};
use std::time::Instant;

/// 1 つの枝に続く候補の数。
const TOP: usize = 8;
/// 1 回に先を求める枝の数の上限。
const WIDE: usize = 3;
/// 先を求める回数の上限。
const ROUNDS: usize = 8;
/// 当たる見込みがこれを下回る枝の先は、求めない。
const FLOOR: f64 = 0.05;
/// 遅れがこれより大きい系列は、先に追いつかせる。
const LAG: usize = 16;
/// 本体の 1 ステップの間に、追いつくために計算する回数の上限。
const CATCH_UP: usize = 4;

/// 候補を求める系列。
pub struct Ask<'a> {
    pub id: Id,
    /// 確定したトークンの列。
    pub tokens: &'a [u32],
    /// 候補の深さの上限。
    pub depth: usize,
    /// 自信の補正。
    pub temperature: f64,
}

/// 求めた木と、かかった時間。
pub struct Drafted {
    pub trees: Vec<Branches>,
    /// 計算した回数。
    pub rounds: usize,
    pub seconds: f64,
}

/// 木の中の、先を求めた枝。
struct Row {
    /// 1 つ手前の行と、そこから進んだトークン。根では `None`。
    from: Option<(usize, u32)>,
    depth: usize,
    /// 根からここまでがすべて当たる見込み。
    p: f64,
}

/// これから先を求める候補。
#[derive(Clone, Copy)]
struct Tip {
    p: f64,
    row: usize,
    at: usize,
}

pub struct Small {
    b: Box<dyn Backend + Send>,
    limits: Limits,
    kv: Kv,
    tracks: Vec<(Id, Track)>,
    spent_ns: u64,
}

impl Small {
    pub fn new(b: Box<dyn Backend + Send>) -> Self {
        let limits = b.limits();
        Self {
            b,
            limits,
            kv: Kv::new(limits),
            tracks: Vec::new(),
            spent_ns: 0,
        }
    }

    /// これまでに使った時間(ナノ秒)。
    pub fn spent_ns(&self) -> u64 {
        self.spent_ns
    }

    fn track(&self, id: Id) -> Option<usize> {
        self.tracks.iter().position(|t| t.0 == id)
    }

    /// 系列を終える。`keep` なら、次の入力のために残す。
    pub fn close(&mut self, id: Id, keep: bool) -> Result<()> {
        match self.track(id) {
            Some(i) => {
                let t = self.tracks.swap_remove(i).1;
                self.kv.close(t, keep, &mut *self.b)
            }
            None => Ok(()),
        }
    }

    /// 残してある過去の系列を捨てる。
    pub fn clear(&mut self) {
        self.kv.clear();
    }

    /// 新しい系列を始め、大きく遅れている系列を進める。まだ本体が計算していない入力も先に進めておく。
    pub fn follow(&mut self, jobs: &[(Id, &[u32])]) -> Result<()> {
        let start = Instant::now();
        let context = self.limits.context as usize;
        for &(id, tokens) in jobs {
            if self.track(id).is_none() && tokens.len() <= context {
                let active = self.tracks.iter().map(|t| &t.1);
                let t = self.kv.open(tokens, active, &mut *self.b)?;
                self.tracks.push((id, t));
            }
        }
        for _ in 0..CATCH_UP {
            let mut room = self.limits.max_batch as usize;
            let mut parts: Vec<(usize, &[u32])> = Vec::new();
            for &(id, tokens) in jobs {
                let Some(i) = self.track(id).filter(|_| tokens.len() <= context) else {
                    continue;
                };
                let left = &tokens[self.tracks[i].1.len()..];
                // 最後の 1 つは、候補を求めるときに計算する
                let n = (left.len() - 1).min(room);
                if left.len() > LAG && n > 0 {
                    parts.push((i, &left[..n]));
                    room -= n;
                }
            }
            if parts.is_empty() {
                break;
            }
            self.advance(&parts, false)?;
        }
        self.spent_ns += start.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// 確定したトークンを計算して KV に書く。`picks` なら、それぞれの最後のロジットを返す。
    fn advance(&mut self, parts: &[(usize, &[u32])], picks: bool) -> Result<StepResult> {
        let (mut tokens, mut ends, mut taken) = (Vec::new(), Vec::new(), Vec::new());
        for (seq, &(_, new)) in parts.iter().enumerate() {
            let first = tokens.len() as u32;
            tokens.extend((first..).zip(new).map(|(i, &id)| Token {
                id,
                seq: seq as u32,
                parent: if i == first { NONE } else { i - 1 },
            }));
            taken.push((first..tokens.len() as u32).collect::<Vec<_>>());
            ends.extend(picks.then_some(tokens.len() as u32 - 1));
        }
        let at: Vec<usize> = parts.iter().map(|p| p.0).collect();
        let (ticket, r) = self.run(&at, &tokens, &ends)?;
        for &(i, new) in parts {
            let t = &mut self.tracks[i].1;
            self.kv.grow(t, t.len() + new.len())?;
        }
        let commits: Vec<_> = at
            .iter()
            .zip(&taken)
            .map(|(&i, tokens)| Commit {
                seq: self.tracks[i].1.view(),
                tokens,
                save: None,
            })
            .collect();
        self.b.commit(ticket, &commits)?;
        for &(i, new) in parts {
            self.kv.advance(&mut self.tracks[i].1, new.iter().copied());
        }
        Ok(r)
    }

    /// 系列 `at` の続きを計算し、位置 `ends` のロジットを返す。
    fn run(
        &mut self,
        at: &[usize],
        tokens: &[Token],
        ends: &[u32],
    ) -> Result<(Ticket, StepResult)> {
        let seqs: Vec<SeqView> = at.iter().map(|&i| self.tracks[i].1.view()).collect();
        let picks: Vec<_> = ends
            .iter()
            .map(|&token| Pick {
                token,
                mask: NONE,
                sampling: Sampling::GREEDY,
            })
            .collect();
        let ticket = self.b.submit(&Step {
            seqs: &seqs,
            tokens,
            picks: &picks,
            masks: 0,
            logits: !picks.is_empty(),
        })?;
        Ok((ticket, self.b.wait(ticket)?))
    }

    /// 続きの候補の木を求める。先を求める価値のある枝の見込みが、すべて `least` を下回ったらやめる。
    pub fn draft(&mut self, asks: &[Ask], least: f64) -> Result<Drafted> {
        let start = Instant::now();
        let mut trees = vec![Branches::default(); asks.len()];
        let mut rows: Vec<Vec<Row>> = asks.iter().map(|_| Vec::new()).collect();
        let vocab = self.limits.vocab as usize;
        // 系列ごとの、`asks` と `tracks` の添字
        let mut live: Vec<(usize, usize)> = Vec::new();
        let mut parts = Vec::new();
        let mut room = self.limits.max_batch as usize;
        for (k, a) in asks.iter().enumerate() {
            let Some(i) = self.track(a.id).filter(|_| a.depth > 0) else {
                continue;
            };
            let left = &a.tokens[self.tracks[i].1.len()..];
            let fits = a.tokens.len() <= self.limits.context as usize;
            if fits && left.len() <= room.min(LAG) && live.len() < self.limits.max_picks as usize {
                room -= left.len();
                live.push((k, i));
                parts.push((i, left));
            }
        }
        let mut rounds = 0;
        if !live.is_empty() {
            let r = self.advance(&parts, true)?;
            for (&(k, _), logits) in live.iter().zip(r.logits.chunks(vocab)) {
                rows[k].push(Row {
                    from: None,
                    depth: 0,
                    p: 1.0,
                });
                trees[k].rows.push(best(logits, asks[k].temperature));
            }
            rounds = 1;
        }
        while rounds < ROUNDS && !live.is_empty() {
            let wide = (self.limits.max_picks as usize / live.len()).clamp(1, WIDE);
            // 先を求める候補を、系列ごとに見込みの高い順に選ぶ
            let mut tips = Vec::new();
            for (seq, &(k, i)) in live.iter().enumerate() {
                let deepest = self.limits.context as usize - self.tracks[i].1.len();
                let deepest = deepest.min(asks[k].depth);
                let mut v = open(&trees[k], &rows[k], deepest);
                v.truncate(wide);
                tips.extend(v.into_iter().map(|t| (seq, t)));
            }
            if tips.iter().all(|(_, t)| t.p < least) {
                break;
            }
            // 候補までの枝も、まとめて計算する
            let (mut tokens, mut ends, mut kept) = (Vec::new(), Vec::new(), Vec::new());
            let mut placed: Vec<Vec<Option<u32>>> = live
                .iter()
                .map(|&(k, _)| vec![None; rows[k].len()])
                .collect();
            for (seq, t) in tips {
                let k = live[seq].0;
                let mut way = Vec::new();
                let mut row = t.row;
                while let Some((up, token)) = rows[k][row].from {
                    if placed[seq][row].is_some() {
                        break;
                    }
                    way.push((row, token));
                    row = up;
                }
                if tokens.len() + way.len() + 1 > self.limits.max_batch as usize {
                    continue;
                }
                let mut parent = placed[seq][row].unwrap_or(NONE);
                let mut add = |id, parent| {
                    let seq = seq as u32;
                    tokens.push(Token { id, seq, parent });
                    tokens.len() as u32 - 1
                };
                for (row, token) in way.into_iter().rev() {
                    parent = add(token, parent);
                    placed[seq][row] = Some(parent);
                }
                ends.push(add(trees[k].rows[t.row][t.at].token, parent));
                kept.push((k, t));
            }
            let at: Vec<usize> = live.iter().map(|l| l.1).collect();
            let (_, r) = self.run(&at, &tokens, &ends)?;
            for (&(k, t), logits) in kept.iter().zip(r.logits.chunks(vocab)) {
                let to = trees[k].rows.len();
                let next = &mut trees[k].rows[t.row][t.at];
                next.to = Some(to);
                let row = Row {
                    from: Some((t.row, next.token)),
                    depth: rows[k][t.row].depth + 1,
                    p: t.p,
                };
                rows[k].push(row);
                trees[k].rows.push(best(logits, asks[k].temperature));
            }
            rounds += 1;
        }
        let spent = start.elapsed();
        self.spent_ns += spent.as_nanos() as u64;
        Ok(Drafted {
            trees,
            rounds,
            seconds: spent.as_secs_f64(),
        })
    }

    #[cfg(test)]
    pub(crate) fn audit(&self) {
        let t: Vec<_> = self.tracks.iter().map(|t| &t.1).collect();
        self.kv.audit(&t);
    }
}

/// まだ先を求めていない候補を、見込みの高い順に並べる。
fn open(tree: &Branches, rows: &[Row], depth: usize) -> Vec<Tip> {
    let mut v = Vec::new();
    for (row, (r, next)) in rows.iter().zip(&tree.rows).enumerate() {
        if r.depth + 1 >= depth {
            continue;
        }
        let tips = next.iter().enumerate().filter(|(_, n)| n.to.is_none());
        v.extend(tips.map(|(at, n)| Tip {
            p: r.p * n.given,
            row,
            at,
        }));
    }
    v.retain(|t| t.p >= FLOOR);
    v.sort_by(|a, b| b.p.total_cmp(&a.p).then((a.row, a.at).cmp(&(b.row, b.at))));
    v
}

/// ロジットの大きい順に [`TOP`] 個を選ぶ。
fn best(logits: &[f32], temperature: f64) -> Vec<Next> {
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(TOP + 1);
    let mut low = f32::NEG_INFINITY;
    for (&s, i) in logits.iter().zip(0..) {
        // 同じ点数なら、番号の小さいほうを残す
        if s > low || top.len() < TOP {
            let at = top.partition_point(|t| t.0 >= s);
            top.insert(at, (s, i));
            top.truncate(TOP);
            if top.len() == TOP {
                low = top[TOP - 1].0;
            }
        }
    }
    let scores: Vec<f32> = top.iter().map(|t| t.0).collect();
    chances(&scores, temperature)
        .zip(&top)
        .map(|(given, t)| Next {
            token: t.1,
            given,
            to: None,
        })
        .collect()
}

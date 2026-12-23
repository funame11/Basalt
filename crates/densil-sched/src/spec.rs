//! 投機。続きの候補から、当たりやすい順に枝を伸ばした木を作る。

use crate::constraint::Rule;
use densil_engine::Lattice;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// 木の節。根は確定済みの最後のトークンで、節には含めない。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Node {
    pub token: u32,
    /// 親の節の番号。`None` なら根。
    pub parent: Option<usize>,
    /// 根からここまでがすべて当たる見込み。
    pub p: f64,
    /// 親まで当たったとき、この節も当たる見込み。
    pub given: f64,
}

struct Candidate {
    node: Node,
    depth: usize,
    /// 候補の表での番号。n-gram だけの候補にはない。
    k: Option<usize>,
    /// n-gram の列の上にあるか。
    repeated: bool,
}

impl PartialEq for Candidate {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Candidate {
    /// 見込みの高い順。同じなら浅いほう、番号の小さいほうを先にして、結果を決定的にする。
    fn cmp(&self, o: &Self) -> Ordering {
        (self.node.p.total_cmp(&o.node.p))
            .then(o.depth.cmp(&self.depth))
            .then(o.node.token.cmp(&self.node.token))
    }
}

/// 1 つの系列の木を、見込みの高い節から順に取り出す。
pub struct Grower<'a> {
    lattice: Option<&'a Lattice>,
    temperature: f64,
    repeat: Option<(&'a [u32], f64)>,
    max_depth: usize,
    /// 候補にもかける制約。根まで進めた状態で受け取り、同じ状態で返す。
    rule: Rule,
    heap: BinaryHeap<Candidate>,
    pub nodes: Vec<Node>,
}

/// 制約で候補が減ったとき、残りの候補の外に正解がある見込み。
const OUTSIDE: f64 = 0.05;

impl<'a> Grower<'a> {
    /// `repeat` は、過去の文から見つけた続きと、それが 1 つずつ当たる見込み。
    pub fn new(
        lattice: Option<&'a Lattice>,
        temperature: f64,
        repeat: Option<(&'a [u32], f64)>,
        max_depth: usize,
        rule: Rule,
    ) -> Self {
        let mut g = Self {
            lattice,
            temperature,
            repeat,
            max_depth,
            rule,
            heap: BinaryHeap::new(),
            nodes: Vec::new(),
        };
        g.expand(None, 1.0, 0, lattice.map(|_| 0), true);
        g
    }

    /// 取り出した節と、預かった制約。
    pub fn finish(self) -> (Vec<Node>, Rule) {
        (self.nodes, self.rule)
    }

    /// 根から節 `at` までのトークン。
    fn path(&self, at: Option<usize>) -> Vec<u32> {
        path(&self.nodes, at)
    }

    /// 次に見込みの高い節の見込み。
    pub fn peek(&self) -> Option<f64> {
        self.heap.peek().map(|c| c.node.p)
    }

    pub fn pop(&mut self) {
        if let Some(c) = self.heap.pop() {
            let at = self.nodes.len();
            self.nodes.push(c.node);
            self.expand(Some(at), c.node.p, c.depth + 1, c.k, c.repeated);
        }
    }

    /// 深さ `depth` の子を候補に加える。
    fn expand(
        &mut self,
        parent: Option<usize>,
        p: f64,
        depth: usize,
        k: Option<usize>,
        repeated: bool,
    ) {
        if depth >= self.max_depth {
            return;
        }
        let mut next: Vec<(u32, f64, Option<usize>, bool)> = Vec::new();
        if let (Some(l), Some(k)) = (self.lattice, k) {
            let n = l.top_k;
            let ids = l.ids.chunks(n).nth(depth).unwrap_or(&[]);
            let row = (depth * n + k) * n;
            let row = l.scores.get(row..row + n).unwrap_or(&[]);
            let top = row.iter().copied().fold(f32::MIN, f32::max);
            let w = |s: &f32| (f64::from(s - top) / self.temperature).exp();
            let z: f64 = row.iter().map(w).sum();
            for (i, (&id, s)) in ids.iter().zip(row).enumerate() {
                next.push((id, w(s) / z, Some(i), false));
            }
        }
        if let Some((tokens, q)) = self.repeat
            && repeated
            && let Some(&id) = tokens.get(depth)
        {
            match next.iter_mut().find(|n| n.0 == id) {
                Some(n) => (n.1, n.3) = (n.1.max(q), true),
                None => next.push((id, q, None, true)),
            }
        }
        if self.rule.is_some() && !next.is_empty() {
            let path = self.path(parent);
            let tokens: Vec<u32> = next.iter().map(|n| n.0).collect();
            let mut allowed = self.rule.allowed(&path, &tokens).into_iter();
            next.retain(|_| allowed.next() == Some(true));
            // 本体の確率も、許されたトークンの間で分け直される
            let left: f64 = next.iter().map(|n| n.1).sum();
            let scale = 1.0 / (left + OUTSIDE).min(1.0);
            next.iter_mut().for_each(|n| n.1 *= scale);
        }
        for (token, given, k, repeated) in next {
            self.heap.push(Candidate {
                node: Node {
                    token,
                    parent,
                    p: p * given,
                    given,
                },
                depth,
                k,
                repeated,
            });
        }
    }
}

/// 根から節 `at` までのトークン。
pub(crate) fn path(nodes: &[Node], mut at: Option<usize>) -> Vec<u32> {
    let mut v = Vec::new();
    while let Some(n) = at {
        v.push(nodes[n].token);
        at = nodes[n].parent;
    }
    v.reverse();
    v
}

/// ドラフターの自信の補正。実際に当たった割合に合わせて、温度を少しずつ直す。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Confidence(f64);

impl Default for Confidence {
    /// 6 種類の文章で求めた値(docs/DESIGN.md 3.3)。
    fn default() -> Self {
        Self(1.7)
    }
}

impl Confidence {
    pub fn temperature(self) -> f64 {
        self.0
    }
    /// ある節の子のどれかが当たる見込み `p` と、その結果。
    pub fn learn(&mut self, p: f64, hit: bool) {
        let miss = p - f64::from(u8::from(hit));
        self.0 = (self.0 * (0.04 * miss).exp()).clamp(1.0, 4.0);
    }
}

/// 過去に出た同じ並びを探し、その続きを候補にする。
#[derive(Debug, Default)]
pub struct Ngram {
    /// 直前の `N` トークンから、その次の位置を引く。
    last: HashMap<[u32; N], usize>,
    seen: usize,
    /// 1 つずつ当たる見込み。短い一致と、長い一致に分ける。
    rate: Option<[f64; 2]>,
}

const N: usize = 3;
/// これ以上続けて一致していれば「長い」とみなす。
const LONG: usize = 8;

/// 見つけた続き。
#[derive(Debug, Clone, PartialEq)]
pub struct Repeat {
    pub tokens: Vec<u32>,
    pub p: f64,
    long: bool,
}

impl Ngram {
    /// `tokens` の最後の並びと同じ所を探す。前回からの続きだけを索引に加える。
    pub fn find(&mut self, tokens: &[u32], most: usize) -> Option<Repeat> {
        let n = tokens.len();
        // 最後の並び自身は、探し終えるまで索引に入れない
        for end in self.seen.max(N)..n {
            self.last.insert(key(&tokens[..end]), end);
        }
        self.seen = n;
        if n < N || most == 0 {
            return None;
        }
        let at = *self.last.get(&key(tokens))?;
        let back = tokens[..at].iter().rev().zip(tokens.iter().rev());
        let long = back.take(LONG).take_while(|(a, b)| a == b).count() >= LONG;
        // 続きが足りなければ、同じ周期で繰り返すとみなす
        Some(Repeat {
            tokens: (0..most).map(|i| tokens[at + i % (n - at)]).collect(),
            p: self.rate.unwrap_or([0.4, 0.8])[usize::from(long)],
            long,
        })
    }

    /// 候補のうち `tried` 個を確かめ、`hits` 個が続けて当たった。
    pub fn learn(&mut self, r: &Repeat, tried: usize, hits: usize) {
        let rate = &mut self.rate.get_or_insert([0.4, 0.8])[usize::from(r.long)];
        // 外れた後ろの候補は、当たり外れが分からない
        for i in 0..tried.min(hits + 1) {
            let hit = f64::from(u8::from(i < hits));
            *rate = (*rate + 0.1 * (hit - *rate)).clamp(0.02, 0.98);
        }
    }
}

fn key(t: &[u32]) -> [u32; N] {
    t[t.len() - N..].try_into().expect("there are N")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 候補は位置 d で 10d + k。点数は前の候補によらない。
    fn lattice(depth: usize, scores: [f32; 2]) -> Lattice {
        Lattice {
            top_k: 2,
            ids: (0..depth as u32)
                .flat_map(|d| [10 * d, 10 * d + 1])
                .collect(),
            scores: scores.repeat(2 * depth),
        }
    }

    fn grow(g: &mut Grower, n: usize) {
        (0..n).for_each(|_| g.pop());
    }

    #[test]
    fn takes_the_most_likely_nodes_first() {
        // 1 番目の候補が 0.8、2 番目が 0.2
        let l = lattice(3, [4f32.ln(), 0.0]);
        let mut g = Grower::new(Some(&l), 1.0, None, 3, Rule::default());
        grow(&mut g, 5);
        let got: Vec<_> = g.nodes.iter().map(|n| (n.token, n.parent)).collect();
        let first = [(0, None), (10, Some(0)), (20, Some(1)), (1, None)];
        assert_eq!(got[..4], first);
        assert!((g.nodes[2].p - 0.512).abs() < 1e-6);
        assert!(g.nodes.windows(2).all(|w| w[0].p >= w[1].p));
        // 親は必ず先に出る。全部で 2 + 4 + 8 個
        grow(&mut g, 100);
        assert_eq!(g.nodes.len(), 14);
        assert!(
            g.nodes
                .iter()
                .enumerate()
                .all(|(i, n)| n.parent.is_none_or(|p| p < i))
        );
        // 温度を上げると、自信が下がる
        let flat = Grower::new(Some(&l), 4.0, None, 3, Rule::default());
        assert!(flat.peek().unwrap() < 0.7);
    }

    #[test]
    fn repeats_join_the_same_tree() {
        let l = lattice(2, [4f32.ln(), 0.0]);
        // 1 つ目は候補と重なり、2 つ目は重ならず、3 つ目は候補より深い
        let mut g = Grower::new(Some(&l), 1.0, Some((&[1, 77, 78], 0.9)), 5, Rule::default());
        grow(&mut g, 4);
        let got: Vec<_> = g.nodes.iter().map(|n| (n.token, n.parent)).collect();
        assert_eq!(got, [(1, None), (77, Some(0)), (0, None), (78, Some(1))]);
        grow(&mut g, 100);
        let mut same: Vec<_> = g.nodes.iter().map(|n| (n.parent, n.token)).collect();
        same.sort_unstable();
        same.dedup();
        assert_eq!(same.len(), g.nodes.len(), "同じ親に同じ子は 1 つだけ");
        // n-gram だけでも木になる
        let mut g = Grower::new(None, 1.0, Some((&[5, 6], 0.5)), 1, Rule::default());
        grow(&mut g, 9);
        assert_eq!(g.nodes.len(), 1, "深さの上限");
    }

    #[test]
    fn finds_repeated_text() {
        let mut n = Ngram::default();
        assert_eq!(n.find(&[1, 2], 4), None);
        assert_eq!(n.find(&[1, 2, 3, 4, 5, 9], 4), None);
        let t = [1, 2, 3, 4, 5, 9, 1, 2, 3];
        let r = n.find(&t, 4).unwrap();
        assert_eq!((r.tokens.as_slice(), r.long), (&[4, 5, 9, 1][..], false));
        let before = r.p;
        n.learn(&r, 4, 1);
        let again = n.find(&[&t[..], &[4]].concat(), 2).unwrap();
        assert_eq!(again.tokens, [5, 9]);
        assert!(again.p != before);
        // 同じ文字の繰り返しも、自分自身を続きにする
        let mut n = Ngram::default();
        let r = n.find(&[7; 20], 3).unwrap();
        assert_eq!((r.tokens.as_slice(), r.long), (&[7, 7, 7][..], true));
    }

    #[test]
    fn confidence_follows_the_results() {
        let mut c = Confidence::default();
        (0..50).for_each(|_| c.learn(0.8, false));
        let low = c.temperature();
        assert!(low > 1.7);
        (0..50).for_each(|_| c.learn(0.8, true));
        assert!(c.temperature() < low);
    }
}

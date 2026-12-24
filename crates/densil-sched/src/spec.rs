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

/// 候補を出す部品。どれも、いまの節に続くトークンと、それが当たる見込みを答える。
///
/// 本体が選ぶトークンは、候補によらない。見込みが外れても、遅くなるだけで出力は変わらない。
pub trait Guess {
    /// 深さ `depth` の候補を `out` に加える。`from` は、親の節を出したときに返した印。根では 0。
    fn after(&self, depth: usize, from: usize, out: &mut Vec<Next>);
}

/// 次のトークンの候補。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Next {
    pub token: u32,
    /// 親まで当たったとき、このトークンも当たる見込み。
    pub given: f64,
    /// この先をさらに尋ねるときに渡す印。`None` なら、先はない。
    pub to: Option<usize>,
}

/// 点数の並びを、補正した自信で確率に直す。
pub(crate) fn chances(scores: &[f32], temperature: f64) -> impl Iterator<Item = f64> + '_ {
    let top = scores.iter().copied().fold(f32::MIN, f32::max);
    let w = move |s: &f32| (f64::from(s - top) / temperature).exp();
    let z: f64 = scores.iter().map(w).sum();
    scores.iter().map(move |s| w(s) / z)
}

/// ドラフターが返した表を、補正した自信で読む。
pub struct Scored<'a> {
    pub lattice: &'a Lattice,
    pub temperature: f64,
}

impl Guess for Scored<'_> {
    fn after(&self, depth: usize, from: usize, out: &mut Vec<Next>) {
        let (l, n) = (self.lattice, self.lattice.top_k);
        let ids = l.ids.chunks(n).nth(depth).unwrap_or(&[]);
        let row = match l.chain {
            true => depth * n,
            false => (depth * n + from) * n,
        };
        let row = l.scores.get(row..row + n).unwrap_or(&[]);
        out.extend(
            ids.iter()
                .zip(chances(row, self.temperature))
                .enumerate()
                .map(|(i, (&token, given))| Next {
                    token,
                    given,
                    // 1 つずつ出すドラフターは、1 番目の候補の続きだけを知っている
                    to: (!l.chain || i == 0).then_some(i),
                }),
        );
    }
}

/// 小型モデルが、選んだ枝の先だけを求めた木。
#[derive(Debug, Clone, Default)]
pub struct Branches {
    /// 0 番目は根に続く候補。ほかは、いずれかの候補の先。
    pub rows: Vec<Vec<Next>>,
}

impl Guess for &Branches {
    fn after(&self, _: usize, from: usize, out: &mut Vec<Next>) {
        out.extend(self.rows.get(from).into_iter().flatten());
    }
}

/// 候補を出す部品の数の上限。
const SOURCES: usize = 2;

struct Candidate {
    node: Node,
    depth: usize,
    /// 部品ごとの、この先を尋ねるときの印。
    to: [Option<usize>; SOURCES],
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
    sources: [Option<&'a dyn Guess>; SOURCES],
    max_depth: usize,
    /// 候補にもかける制約。根まで進めた状態で受け取り、同じ状態で返す。
    rule: Rule,
    heap: BinaryHeap<Candidate>,
    pub nodes: Vec<Node>,
}

/// 制約で候補が減ったとき、残りの候補の外に正解がある見込み。
const OUTSIDE: f64 = 0.05;

impl<'a> Grower<'a> {
    /// 同じトークンを 2 つ以上の部品が出したら、高いほうの見込みを使う。
    pub fn new(sources: [Option<&'a dyn Guess>; SOURCES], max_depth: usize, rule: Rule) -> Self {
        let mut g = Self {
            sources,
            max_depth,
            rule,
            heap: BinaryHeap::new(),
            nodes: Vec::new(),
        };
        g.expand(None, 1.0, 0, sources.map(|s| s.map(|_| 0)));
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
            self.expand(Some(at), c.node.p, c.depth + 1, c.to);
        }
    }

    /// 深さ `depth` の子を候補に加える。
    fn expand(
        &mut self,
        parent: Option<usize>,
        p: f64,
        depth: usize,
        from: [Option<usize>; SOURCES],
    ) {
        if depth >= self.max_depth {
            return;
        }
        let mut next: Vec<(u32, f64, [Option<usize>; SOURCES])> = Vec::new();
        let mut found = Vec::new();
        for (i, (source, from)) in self.sources.iter().zip(from).enumerate() {
            let (Some(source), Some(from)) = (source, from) else {
                continue;
            };
            source.after(depth, from, &mut found);
            for f in found.drain(..) {
                let at = next.iter().position(|n| n.0 == f.token);
                let at = at.unwrap_or_else(|| {
                    next.push((f.token, 0.0, [None; SOURCES]));
                    next.len() - 1
                });
                next[at].1 = next[at].1.max(f.given);
                next[at].2[i] = f.to;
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
        for (token, given, to) in next {
            self.heap.push(Candidate {
                node: Node {
                    token,
                    parent,
                    p: p * given,
                    given,
                },
                depth,
                to,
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

impl Guess for Repeat {
    fn after(&self, depth: usize, _: usize, out: &mut Vec<Next>) {
        out.extend(self.tokens.get(depth).map(|&token| Next {
            token,
            given: self.p,
            to: Some(0),
        }));
    }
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
            chain: false,
            ids: (0..depth as u32)
                .flat_map(|d| [10 * d, 10 * d + 1])
                .collect(),
            scores: scores.repeat(2 * depth),
        }
    }

    fn scored(lattice: &Lattice, temperature: f64) -> Scored<'_> {
        Scored {
            lattice,
            temperature,
        }
    }

    fn repeat(tokens: &[u32], p: f64) -> Repeat {
        Repeat {
            tokens: tokens.to_vec(),
            p,
            long: false,
        }
    }

    fn grow(g: &mut Grower, n: usize) {
        (0..n).for_each(|_| g.pop());
    }

    #[test]
    fn takes_the_most_likely_nodes_first() {
        // 1 番目の候補が 0.8、2 番目が 0.2
        let l = lattice(3, [4f32.ln(), 0.0]);
        let sharp = scored(&l, 1.0);
        let mut g = Grower::new([Some(&sharp), None], 3, Rule::default());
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
        let flat = scored(&l, 4.0);
        let flat = Grower::new([Some(&flat), None], 3, Rule::default());
        assert!(flat.peek().unwrap() < 0.7);
    }

    #[test]
    fn chains_branch_only_from_the_first_candidate() {
        let mut l = lattice(3, [4f32.ln(), 0.0]);
        (l.chain, l.scores) = (true, [4f32.ln(), 0.0].repeat(3));
        let table = scored(&l, 1.0);
        let mut g = Grower::new([Some(&table), None], 5, Rule::default());
        grow(&mut g, 100);
        let got: Vec<_> = g.nodes.iter().map(|n| (n.token, n.parent)).collect();
        let want = [
            (0, None),
            (10, Some(0)),
            (20, Some(1)),
            (1, None),
            (11, Some(0)),
            (21, Some(1)),
        ];
        assert_eq!(got, want);
    }

    #[test]
    fn repeats_join_the_same_tree() {
        let l = lattice(2, [4f32.ln(), 0.0]);
        // 1 つ目は候補と重なり、2 つ目は重ならず、3 つ目は候補より深い
        let (table, again) = (scored(&l, 1.0), repeat(&[1, 77, 78], 0.9));
        let mut g = Grower::new([Some(&table), Some(&again)], 5, Rule::default());
        grow(&mut g, 4);
        let got: Vec<_> = g.nodes.iter().map(|n| (n.token, n.parent)).collect();
        assert_eq!(got, [(1, None), (77, Some(0)), (0, None), (78, Some(1))]);
        grow(&mut g, 100);
        let mut same: Vec<_> = g.nodes.iter().map(|n| (n.parent, n.token)).collect();
        same.sort_unstable();
        same.dedup();
        assert_eq!(same.len(), g.nodes.len(), "同じ親に同じ子は 1 つだけ");
        // n-gram だけでも木になる
        let again = repeat(&[5, 6], 0.5);
        let mut g = Grower::new([None, Some(&again)], 1, Rule::default());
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

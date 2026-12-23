//! 重みの置き場所を決める。
//!
//! | 段 | 内容 |
//! |---|---|
//! | Tier 0 | KV キャッシュ、作業領域、転送用リングバッファ |
//! | Tier 1 | ドラフター |
//! | Tier 2 | Attention と出力ヘッド |
//! | Tier 3 | VRAM に常駐させる FFN |

use crate::calibrate::Calibration;
use crate::cost::Prediction;
use crate::layout::{RING_SLOTS, Sizes};
use crate::machine::Budget;
use densil_core::{Error, Result, Shortage, pick, tr};
use serde::Serialize;

/// FFN 1 層の担当。値は C ABI と共有する。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[repr(u32)]
pub enum Place {
    /// VRAM に置き、GPU が計算する。
    Resident = 0,
    /// 固定メモリに置き、PCIe で送って GPU が計算する。
    Streamed = 1,
    /// 通常の RAM に置き、CPU と内蔵 GPU が計算する。
    Ram = 2,
}

/// 仕様 §5 の 3 つの領域。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Region {
    /// ρ ≥ 1。毎ステップ読む重みがすべて VRAM に載る。
    AllInVram,
    /// ρ_tier2 ≤ ρ < 1。FFN の一部が RAM にある。
    Offload,
    /// ρ < ρ_tier2。Attention の一部も RAM に置き、使うたびに GPU へ送る。
    LowVram,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request {
    /// 速度を最適にするトークン数。
    pub tokens: f64,
    /// 生成 1 ステップあたりの、入力処理のステップの数。
    pub prefill: f64,
    pub draft: bool,
    /// 転送する層数。`None` ならコストモデルで選び、実行中も調整する。
    pub streamed: Option<u32>,
    /// CUDA 用に固定してよい RAM の上限。
    pub pinned_limit: u64,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            tokens: 1.0,
            prefill: 1.0 / PREFILL,
            draft: false,
            streamed: None,
            // 2.6 GB まで固定しても速度が落ちないことを実測した(docs/DESIGN.md 3.1)。3.4 GB も動作を確認済み
            pinned_limit: 3_500_000_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Plan {
    pub region: Region,
    /// VRAM に置ける重み ÷ 毎ステップ読む重み。
    pub rho: f64,
    /// Attention と出力ヘッド ÷ 毎ステップ読む重み。
    pub rho_tier2: f64,
    pub layers: Vec<Place>,
    /// Attention の重みを RAM に置き、使うたびに送る層(LowVram のときだけ)。
    pub attn_streamed: Vec<bool>,
    /// 実行中に、転送と RAM 側のどちらにもできる層。重みを両方の並びで置く。
    pub movable: Vec<bool>,
    /// VRAM に常駐する層の重みを、RAM にも置くか。置いてあれば、実行中に VRAM を減らせる。
    pub backed: bool,
    /// 固定メモリに置く FFN。いま転送していない写しも含む。
    pub pinned_pool: u64,
    /// 書き出しを使い回すために、RAM に残す線形 Attention の状態の数。
    pub saved_states: u32,
    pub draft: bool,
    pub vram: VramUse,
    pub ram: RamUse,
    pub budget: Budget,
    #[serde(skip)]
    pub predicted: Prediction,
    /// 利用者に伝えること(ドラフターを外したなど)。
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct VramUse {
    pub kv_and_work: u64,
    pub ring: u64,
    pub draft: u64,
    pub tier2: u64,
    pub tier3: u64,
}

impl VramUse {
    pub fn total(&self) -> u64 {
        self.kv_and_work + self.ring + self.draft + self.tier2 + self.tier3
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct RamUse {
    pub embedding: u64,
    pub pinned: u64,
    pub shared: u64,
    /// GPU へ送る Attention。
    pub attn: u64,
    /// 担当を変えるための写し。
    pub spare: u64,
    /// 線形 Attention の、残しておく状態。
    pub states: u64,
}

impl RamUse {
    pub fn total(&self) -> u64 {
        self.embedding + self.pinned + self.shared + self.attn + self.spare + self.states
    }
}

impl Plan {
    pub fn count(&self, p: Place) -> u32 {
        self.layers.iter().filter(|&&x| x == p).count() as u32
    }

    pub fn attn_in_ram(&self) -> u32 {
        self.attn_streamed.iter().filter(|&&x| x).count() as u32
    }

    /// 転送する層を `streamed` 層にしたときの担当。`movable` の層だけを、間隔をそろえて使う。
    pub fn rebalanced(&self, streamed: u32) -> Vec<Place> {
        let mut v = self.layers.clone();
        let pool: Vec<usize> = (0..v.len()).filter(|&l| self.movable[l]).collect();
        let n = (streamed as usize).min(pool.len());
        pool.iter().for_each(|&l| v[l] = Place::Ram);
        for i in 0..n {
            v[pool[(2 * i + 1) * pool.len() / (2 * n)]] = Place::Streamed;
        }
        v
    }

    /// 層ごとに、重みを置いておく場所。1 << 担当 のビットで表す。
    pub fn copies(&self) -> Vec<u32> {
        let bit = |p: Place| 1 << p as u32;
        let both = bit(Place::Streamed) | bit(Place::Ram);
        let of = |(l, &p): (usize, &Place)| match p {
            _ if self.movable[l] => both,
            Place::Resident if self.backed => bit(p) | bit(Place::Ram),
            _ => bit(p),
        };
        self.layers.iter().enumerate().map(of).collect()
    }
}

/// 入力処理のステップのトークン数。
const PREFILL: f64 = 64.0;

/// 実行中に増やせる、転送する層の数。
const SPARE_STREAMS: u32 = 12;
/// RAM に残す、線形 Attention の状態の数の上限。会話ごとに 2 つほど使う。
const SAVED_STATES: u64 = 8;

/// 計画を立てる。ドラフターが入らなければ外して計算し直す。
pub fn plan(s: &Sizes, b: Budget, r: Request, cal: &Calibration) -> Result<Plan> {
    if let Some(ffn) = s.fixed {
        return all_resident(s, ffn, b, r, cal);
    }
    let first = solve(s, b, r, cal);
    if !r.draft || matches!(&first, Ok(p) if p.region != Region::LowVram) {
        return first;
    }
    let mut p = solve(s, b, Request { draft: false, ..r }, cal)?;
    p.notes.push(tr!(
        "There is not enough VRAM, so the plan leaves out the drafter ({} MiB)",
        "VRAM が足りないため、ドラフター({} MiB)を使わずに計画しました",
        s.draft >> 20
    ));
    Ok(p)
}

/// 重みを VRAM の外で計算できないモデルの計画。
fn all_resident(s: &Sizes, ffn: u64, b: Budget, r: Request, cal: &Calibration) -> Result<Plan> {
    if r.streamed.is_some_and(|k| k > 0) {
        return Err(Error::invalid(pick(
            "Q4_K and Q6_K weights must all be in VRAM, so they cannot be streamed",
            "Q4_K と Q6_K の重みは、すべて VRAM に置く必要があるため、転送できません",
        )));
    }
    let n = s.n_layer;
    let vram = VramUse {
        kv_and_work: s.kv + s.work,
        tier2: s.tier2(),
        tier3: ffn,
        ..VramUse::default()
    };
    let short = |what, required, available| {
        Err(Error::Shortage(vec![Shortage {
            what,
            required,
            available,
        }]))
    };
    if vram.total() > b.vram {
        return short(
            pick(
                "VRAM (Q4_K and Q6_K weights must all be in VRAM)",
                "VRAM(Q4_K と Q6_K の重みは、すべて VRAM に置く必要があります)",
            ),
            vram.total(),
            b.vram,
        );
    }
    if s.embedding > b.ram {
        return short(
            pick("RAM (input embeddings)", "RAM(入力埋め込み)"),
            s.embedding,
            b.ram,
        );
    }
    let weights = s.weights() as f64;
    Ok(Plan {
        region: Region::AllInVram,
        rho: (b.vram - vram.kv_and_work) as f64 / weights,
        rho_tier2: s.tier2() as f64 / weights,
        layers: vec![Place::Resident; n as usize],
        attn_streamed: vec![false; n as usize],
        movable: vec![false; n as usize],
        backed: false,
        pinned_pool: 0,
        saved_states: 0,
        draft: false,
        vram,
        ram: RamUse {
            embedding: s.embedding,
            ..RamUse::default()
        },
        budget: b,
        predicted: cal.predict(0, 0, n, r.tokens)?,
        notes: Vec::new(),
    })
}

fn solve(s: &Sizes, b: Budget, r: Request, cal: &Calibration) -> Result<Plan> {
    let n = s.n_layer;
    let kv_and_work = s.kv + s.work;
    let draft = if r.draft { s.draft } else { 0 };
    let base = kv_and_work + draft + s.head;
    let ring = |streamed: u32, attn: u32| {
        let slot = match (streamed, attn) {
            (0, 0) => 0,
            (0, _) => s.attn_layer,
            _ => s.ffn_layer,
        };
        RING_SLOTS * slot
    };

    // 出力ヘッドと KV は必ず VRAM に置く
    if base > b.vram {
        return Err(Error::Shortage(vec![Shortage {
            what: pick(
                "VRAM (the minimum for the KV cache, working memory and output head)",
                "VRAM(KV キャッシュ、作業領域、出力ヘッドの最小の枠)",
            ),
            required: base,
            available: b.vram,
        }]));
    }
    // 載りきらないときは、どの層を外しても足りるよう、最大の層で数える
    let fit = |free: u64| {
        if free >= s.attn_total {
            return n;
        }
        u32::try_from(free / s.attn_layer.max(1)).map_or(n, |f| f.min(n))
    };
    let resident_attn = |k: u32| {
        if k == n {
            s.attn_total
        } else {
            u64::from(k) * s.attn_layer
        }
    };
    let mut attn_fit = fit(b.vram - base);
    if attn_fit < n {
        // 送り先の分だけ、常駐できる Attention が減る
        let need = base + ring(0, 1);
        if need > b.vram {
            return Err(Error::Shortage(vec![Shortage {
                what: pick(
                    "VRAM (the minimum for the KV cache, working memory, output head and transfers)",
                    "VRAM(KV キャッシュ、作業領域、出力ヘッド、転送用の最小の枠)",
                ),
                required: need,
                available: b.vram,
            }]));
        }
        attn_fit = fit(b.vram - need);
    }
    let attn_in_ram = n - attn_fit;
    let tier2 = s.head + resident_attn(attn_fit);
    let free = b.vram - base - resident_attn(attn_fit);

    let candidate = |streamed: u32| -> Option<Plan> {
        // Attention も載りきらないときは、リングバッファより Attention を優先する
        if streamed > 0 && attn_in_ram > 0 {
            return None;
        }
        let ring = ring(streamed, attn_in_ram);
        let left = free.checked_sub(ring)?;
        let fit = if attn_in_ram > 0 {
            0
        } else {
            left / s.ffn_layer.max(1)
        };
        let resident = u32::try_from(fit).map_or(n, |f| f.min(n - streamed));
        let in_ram = n - streamed - resident;
        let pinned = u64::from(streamed) * s.ffn_layer;
        let attn = u64::from(attn_in_ram) * s.attn_layer;
        if pinned + attn > r.pinned_limit {
            return None;
        }
        let ram = RamUse {
            embedding: s.embedding,
            pinned,
            shared: u64::from(in_ram) * s.ffn_layer,
            attn,
            spare: 0,
            states: 0,
        };
        let predicted = cal
            .predict(ram.shared, pinned + attn, resident + streamed, r.tokens)
            .ok()?;
        let weights = s.weights() as f64;
        let region = match (attn_in_ram, streamed + in_ram) {
            (0, 0) => Region::AllInVram,
            (0, _) => Region::Offload,
            _ => Region::LowVram,
        };
        Some(Plan {
            region,
            rho: (b.vram - kv_and_work - draft - ring) as f64 / weights,
            rho_tier2: s.tier2() as f64 / weights,
            layers: spread(n, resident, streamed),
            attn_streamed: spaced(n, attn_in_ram),
            movable: vec![false; n as usize],
            backed: false,
            pinned_pool: pinned,
            saved_states: 0,
            draft: r.draft,
            vram: VramUse {
                kv_and_work,
                ring,
                draft,
                tier2,
                tier3: u64::from(resident) * s.ffn_layer,
            },
            ram,
            budget: b,
            predicted,
            notes: Vec::new(),
        })
    };
    let none = candidate(0).ok_or_else(|| {
        Error::invalid(pick("the pinned memory limit, or the cost model's coefficients (attention cannot go in RAM)", "固定メモリの上限か、コストモデルの係数(Attention を RAM に置けません)"))
    })?;
    let mut best = match r.streamed {
        Some(k) => candidate(k.min(n)).ok_or_else(|| {
            Error::invalid(tr!(
                "streaming {k} layers (exceeds the VRAM or pinned memory limit)",
                "{k} 層の転送(VRAM か固定メモリの上限を超えます)"
            ))
        })?,
        // RAM に置く層がなければ、送る必要もない
        None if none.region == Region::AllInVram => none,
        None => {
            // 入力処理では、転送する層を増やせる。転送用の枠があるときの、最も速い分担で見込む
            let score = |p: &Plan| {
                let (all, resident) = (n - p.count(Place::Resident), p.count(Place::Resident));
                let time = |k: u32| {
                    let ram = u64::from(all - k) * s.ffn_layer;
                    let sent = u64::from(k) * s.ffn_layer + p.ram.attn;
                    let t = cal.predict(ram, sent, resident + k, PREFILL);
                    t.map_or(f64::MAX, |t| t.step_s)
                };
                let most = if p.vram.ring > 0 { all } else { 0 };
                let fill = (0..=most).map(time).fold(f64::MAX, f64::min);
                p.predicted.step_s + r.prefill * fill
            };
            (1..=n).map_while(candidate).fold(
                none,
                |a, b| {
                    if score(&b) < score(&a) { b } else { a }
                },
            )
        }
    };
    if best.ram.total() > b.ram {
        return Err(Error::Shortage(vec![Shortage {
            what: pick(
                "RAM (weights that do not fit in VRAM, and input embeddings)",
                "RAM(VRAM に載らない重みと入力埋め込み)",
            ),
            required: best.ram.total(),
            available: b.ram,
        }]));
    }
    // 転送のための写しにも、半分は残す
    let left = (b.ram - best.ram.total()) / 2;
    if let Some(n) = left.checked_div(s.state) {
        let n = n.min(SAVED_STATES);
        best.saved_states = n as u32;
        best.ram.states = n * s.state;
    }
    if r.streamed.is_none() {
        spare(&mut best, s, b, r);
    }
    Ok(best)
}

/// RAM の余りに、担当を変えるための写しを置く。
fn spare(p: &mut Plan, s: &Sizes, b: Budget, r: Request) {
    let (streamed, resident) = (p.count(Place::Streamed), p.count(Place::Resident));
    let left = |p: &Plan| (b.ram - p.ram.total()) / s.ffn_layer.max(1);
    // 転送を 1 層増やすごとに、固定メモリの写しが 1 つ増える。転送の層には、RAM 側の写しも要る
    let pinned = r.pinned_limit.saturating_sub(p.ram.pinned + p.ram.attn) / s.ffn_layer.max(1);
    let more = left(p).saturating_sub(streamed.into()).min(pinned);
    let more = (more as u32).min(SPARE_STREAMS).min(p.count(Place::Ram));
    if streamed > 0 && more > 0 {
        let pool = streamed + more;
        p.layers = spread(s.n_layer, resident, pool);
        p.movable = p.layers.iter().map(|&x| x == Place::Streamed).collect();
        p.layers = p.rebalanced(streamed);
        p.ram.spare += u64::from(pool) * s.ffn_layer;
        // 増やしうる分も、固定メモリとして確保する
        p.pinned_pool = u64::from(pool) * s.ffn_layer;
    }
    if resident > 0 && u64::from(resident) <= left(p) {
        p.backed = true;
        p.ram.spare += u64::from(resident) * s.ffn_layer;
    }
}

/// n 層のうち、等間隔に選んだ k 層。
fn spaced(n: u32, k: u32) -> Vec<bool> {
    let mut v = vec![false; n as usize];
    (0..k).for_each(|i| v[((2 * i + 1) * n / (2 * k)) as usize] = true);
    v
}

/// 3 種類の担当を等間隔に混ぜる。RAM 側の計算中に、次の転送を進められる。
fn spread(n: u32, resident: u32, streamed: u32) -> Vec<Place> {
    let mut v = vec![Place::Ram; n as usize];
    let mut put = |count: u32, p: Place, phase: f64| {
        for i in 0..count {
            let at = (f64::from(i) + phase) * f64::from(n) / f64::from(count);
            let mut l = at as usize % v.len();
            while v[l] != Place::Ram {
                l = (l + 1) % v.len();
            }
            v[l] = p;
        }
    };
    put(streamed, Place::Streamed, 0.5);
    put(resident, Place::Resident, 0.25);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const GB: u64 = 1_000_000_000;

    /// Muse Glimmer 1.5 30B とほぼ同じ大きさ。
    fn muse() -> Sizes {
        Sizes {
            n_layer: 52,
            ffn_layer: 207_200_000,
            attn_layer: 44_400_000,
            attn_total: 52 * 44_400_000,
            head: 698_700_000,
            embedding: 698_700_000,
            draft: 1_761_100_000,
            kv: 200_000_000,
            work: 60_000_000,
            state: 0,
            fixed: None,
        }
    }

    fn budget(vram: u64, ram: u64) -> Budget {
        Budget { vram, ram }
    }

    fn run(b: Budget, r: Request) -> Result<Plan> {
        plan(&muse(), b, r, &Calibration::default())
    }

    #[test]
    fn three_regions() {
        let r = Request {
            tokens: 16.0,
            ..Request::default()
        };
        let p = run(budget(7 * GB, 20 * GB), r).unwrap();
        assert_eq!(p.region, Region::Offload);
        assert!(p.rho > p.rho_tier2 && p.rho < 1.0, "{p:?}");
        assert!(p.count(Place::Streamed) > 0);
        // 転送する層は実行中に増減でき、常駐する層にも写しがある
        assert!(p.backed);
        let most = p.movable.iter().filter(|&&m| m).count() as u32;
        for k in 0..=most + 2 {
            let v = p.rebalanced(k);
            let count = |p| v.iter().filter(|&&x| x == p).count() as u32;
            assert_eq!(count(Place::Streamed), k.min(most));
            assert_eq!(count(Place::Resident), p.count(Place::Resident));
            for (l, c) in p.copies().into_iter().enumerate() {
                assert!(c >> v[l] as u32 & 1 == 1, "層 {l} の写しがない");
            }
        }
        assert_eq!(p.rebalanced(p.count(Place::Streamed)), p.layers);

        let p = run(budget(20 * GB, 20 * GB), r).unwrap();
        assert_eq!(
            (p.region, p.count(Place::Resident)),
            (Region::AllInVram, 52)
        );
        assert!(p.rho >= 1.0 && p.vram.ring == 0);

        let p = run(budget(2 * GB, 20 * GB), r).unwrap();
        assert_eq!(p.region, Region::LowVram);
        assert!(p.rho < p.rho_tier2 && p.attn_in_ram() > 0);
        assert_eq!(p.vram.ring, 2 * muse().attn_layer);
    }

    #[test]
    fn drops_the_drafter_when_it_does_not_fit() {
        let r = Request {
            draft: true,
            ..Request::default()
        };
        let p = run(budget(7 * GB, 20 * GB), r).unwrap();
        assert!(p.draft && p.notes.is_empty());
        let p = run(budget(4 * GB, 20 * GB), r).unwrap();
        assert!(!p.draft && p.notes[0].contains("drafter"));
        assert_eq!(p.region, Region::Offload);
    }

    #[test]
    fn reports_what_is_missing() {
        for (b, what) in [
            (budget(GB / 2, 20 * GB), "VRAM"),
            (budget(7 * GB, 3 * GB), "RAM"),
        ] {
            match run(b, Request::default()) {
                Err(Error::Shortage(s)) => {
                    assert!(s[0].what.starts_with(what), "{s:?}");
                    assert!(s[0].missing() > 0);
                }
                r => panic!("{r:?}"),
            }
        }
    }

    #[test]
    fn weights_that_cannot_move_are_all_resident() {
        let s = Sizes {
            attn_total: GB,
            fixed: Some(3 * GB),
            draft: 0,
            ..muse()
        };
        let need = 4 * GB + s.head + s.kv + s.work;
        let go = |vram, r| plan(&s, budget(vram, 20 * GB), r, &Calibration::default());
        let p = go(need, Request::default()).unwrap();
        assert_eq!((p.region, p.vram.total()), (Region::AllInVram, need));
        assert!(p.copies().iter().all(|&c| c == 1) && p.ram.total() == s.embedding);
        assert_eq!(p.rebalanced(3), p.layers);
        match go(need - 1, Request::default()) {
            Err(Error::Shortage(x)) => assert_eq!(x[0].missing(), 1),
            r => panic!("{r:?}"),
        }
        let r = Request {
            streamed: Some(2),
            ..Request::default()
        };
        assert!(matches!(go(need, r), Err(Error::Invalid(_))));
    }

    #[test]
    fn roles_are_interleaved() {
        let v = spread(52, 10, 12);
        let gaps = |p| {
            let at: Vec<_> = (0..52).filter(|&l| v[l] == p).collect();
            at.windows(2).map(|w| w[1] - w[0]).max().unwrap()
        };
        assert!(
            gaps(Place::Streamed) <= 5 && gaps(Place::Resident) <= 7,
            "{v:?}"
        );
    }

    proptest! {
        #[test]
        fn never_exceeds_the_budget(
            vram in 0u64..24_000, ram in 0u64..32_000, n in 1u32..80, ffn in 1u64..400, attn in 1u64..100,
            head in 0u64..900, draft in 0u64..2000, kv in 0u64..2000, state in 0u64..400, uneven in 0u64..20, use_draft: bool, streamed in prop::option::of(0u32..80), tokens in 1f64..64.0,
        ) {
            const M: u64 = 1 << 20;
            // 最大の層より小さい層があるモデル
            let less = (u64::from(n) - 1) * (attn * M / 100 * uneven);
            let s = Sizes { n_layer: n, ffn_layer: ffn * M, attn_layer: attn * M, attn_total: u64::from(n) * attn * M - less, head: head * M, embedding: head * M, draft: draft * M, kv: kv * M, work: 60 * M, state: state * M, fixed: None };
            let b = budget(vram * M, ram * M);
            let r = Request { tokens, draft: use_draft, streamed, ..Request::default() };
            let cal = Calibration::default();
            match plan(&s, b, r, &cal) {
                Ok(p) => {
                    prop_assert!(p.vram.total() <= b.vram);
                    prop_assert!(p.ram.total() <= b.ram);
                    prop_assert!(p.pinned_pool + p.ram.attn <= r.pinned_limit);
                    let copies: u32 = p.copies().iter().map(|c| c.count_ones()).sum();
                    prop_assert_eq!(p.vram.tier3 + p.ram.pinned + p.ram.shared + p.ram.spare, u64::from(copies) * s.ffn_layer);
                    let pinned = p.copies().iter().filter(|&&c| c >> Place::Streamed as u32 & 1 == 1).count();
                    prop_assert_eq!(p.pinned_pool, pinned as u64 * s.ffn_layer);
                    prop_assert_eq!(p.layers.len(), n as usize);
                    prop_assert_eq!(p.vram.tier3, u64::from(p.count(Place::Resident)) * s.ffn_layer);
                    let ffn = p.vram.tier3 + p.ram.pinned + p.ram.shared;
                    prop_assert_eq!(ffn, u64::from(n) * s.ffn_layer);
                    prop_assert_eq!(p.ram.states, u64::from(p.saved_states) * s.state);
                    if p.attn_in_ram() == 0 || uneven == 0 {
                        prop_assert_eq!(p.vram.tier2 + p.ram.attn, s.tier2());
                    } else {
                        prop_assert!(p.vram.tier2 + p.ram.attn >= s.tier2());
                    }
                }
                Err(Error::Shortage(list)) => {
                    prop_assert!(list.iter().all(|x| x.missing() > 0));
                    // 不足していると答えた量を足せば、同じ理由では断らない
                    let x = &list[0];
                    let b = if x.what.starts_with("VRAM") { budget(b.vram + x.missing(), b.ram) } else { budget(b.vram, b.ram + x.missing()) };
                    let again = plan(&s, b, r, &cal);
                    prop_assert!(!matches!(&again, Err(Error::Shortage(l)) if l[0].what == x.what), "{:?}", again);
                }
                // Attention だけで固定メモリの上限を超える場合もある
                Err(Error::Invalid(_)) => prop_assert!(streamed.is_some() || u64::from(n) * s.attn_layer > r.pinned_limit),
                Err(e) => prop_assert!(false, "{}", e),
            }
        }
    }
}

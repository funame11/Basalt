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
use basalt_core::{Error, Result, Shortage};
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
    /// ρ < ρ_tier2。Attention の一部も RAM に置く。実行は Phase 2 で対応する。
    LowVram,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request {
    /// 速度を最適にするトークン数。
    pub tokens: f64,
    pub draft: bool,
    /// 転送する層数。`None` ならコストモデルで選ぶ。
    pub streamed: Option<u32>,
    /// CUDA 用に固定してよい RAM の上限。
    pub pinned_limit: u64,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            tokens: 1.0,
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
    /// RAM に置く Attention の層数(LowVram のときだけ 0 より大きい)。
    pub attn_in_ram: u32,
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
    pub attn: u64,
}

impl RamUse {
    pub fn total(&self) -> u64 {
        self.embedding + self.pinned + self.shared + self.attn
    }
}

impl Plan {
    pub fn count(&self, p: Place) -> u32 {
        self.layers.iter().filter(|&&x| x == p).count() as u32
    }

    /// 今の計算エンジンで動かせる計画かを確かめる。
    pub fn check_runnable(&self) -> Result<()> {
        if self.region == Region::LowVram {
            let need = self.vram.total() - self.vram.tier3 + self.ram.attn;
            return Err(Error::Shortage(vec![Shortage {
                what: "VRAM(Attention と出力ヘッドを置く最小の枠)",
                required: need,
                available: self.budget.vram,
            }]));
        }
        Ok(())
    }
}

/// 計画を立てる。ドラフターが入らなければ外して計算し直す。
pub fn plan(s: &Sizes, b: Budget, r: Request, cal: &Calibration) -> Result<Plan> {
    let first = solve(s, b, r, cal);
    if !r.draft || matches!(&first, Ok(p) if p.region != Region::LowVram) {
        return first;
    }
    let mut p = solve(s, b, Request { draft: false, ..r }, cal)?;
    p.notes.push(format!(
        "VRAM が足りないため、ドラフター({} MiB)を使わずに計画しました",
        s.draft >> 20
    ));
    Ok(p)
}

fn solve(s: &Sizes, b: Budget, r: Request, cal: &Calibration) -> Result<Plan> {
    let n = s.n_layer;
    let kv_and_work = s.kv + s.work;
    let draft = if r.draft { s.draft } else { 0 };
    let base = kv_and_work + draft + s.head;
    let ring = |streamed: u32| {
        if streamed > 0 {
            RING_SLOTS * s.ffn_layer
        } else {
            0
        }
    };

    // 出力ヘッドと KV は必ず VRAM に置く
    if base > b.vram {
        return Err(Error::Shortage(vec![Shortage {
            what: "VRAM(KV キャッシュ、作業領域、出力ヘッドの最小の枠)",
            required: base,
            available: b.vram,
        }]));
    }
    let attn_fit = u32::try_from((b.vram - base) / s.attn_layer.max(1)).map_or(n, |f| f.min(n));
    let attn_in_ram = n - attn_fit;
    let tier2 = s.head + u64::from(attn_fit) * s.attn_layer;
    let free = b.vram - base - u64::from(attn_fit) * s.attn_layer;

    let candidate = |streamed: u32| -> Option<Plan> {
        // Attention も載りきらないときは、リングバッファより Attention を優先する
        if streamed > 0 && attn_in_ram > 0 {
            return None;
        }
        let left = free.checked_sub(ring(streamed))?;
        let fit = if attn_in_ram > 0 {
            0
        } else {
            left / s.ffn_layer.max(1)
        };
        let resident = u32::try_from(fit).map_or(n, |f| f.min(n - streamed));
        let in_ram = n - streamed - resident;
        let pinned = u64::from(streamed) * s.ffn_layer;
        if pinned > r.pinned_limit {
            return None;
        }
        let ram = RamUse {
            embedding: s.embedding,
            pinned,
            shared: u64::from(in_ram) * s.ffn_layer,
            attn: u64::from(attn_in_ram) * s.attn_layer,
        };
        let predicted = cal
            .predict(ram.shared + ram.attn, pinned, resident + streamed, r.tokens)
            .ok()?;
        let weights = s.weights() as f64;
        let region = match (attn_in_ram, streamed + in_ram) {
            (0, 0) => Region::AllInVram,
            (0, _) => Region::Offload,
            _ => Region::LowVram,
        };
        Some(Plan {
            region,
            rho: (b.vram - kv_and_work - draft - ring(streamed)) as f64 / weights,
            rho_tier2: s.tier2() as f64 / weights,
            layers: spread(n, resident, streamed),
            attn_in_ram,
            draft: r.draft,
            vram: VramUse {
                kv_and_work,
                ring: ring(streamed),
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
    let none = candidate(0).ok_or_else(|| Error::invalid("コストモデルの係数"))?;
    let best = match r.streamed {
        Some(k) => candidate(k.min(n)).ok_or_else(|| {
            Error::invalid(format!("{k} 層の転送(VRAM か固定メモリの上限を超えます)"))
        })?,
        // RAM に置く層がなければ、送る必要もない
        None if none.region == Region::AllInVram => none,
        None => (1..=n).map_while(candidate).fold(none, |a, b| {
            if b.predicted.step_s < a.predicted.step_s {
                b
            } else {
                a
            }
        }),
    };
    if best.ram.total() > b.ram {
        return Err(Error::Shortage(vec![Shortage {
            what: "RAM(VRAM に載らない重みと入力埋め込み)",
            required: best.ram.total(),
            available: b.ram,
        }]));
    }
    Ok(best)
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
            head: 698_700_000,
            embedding: 698_700_000,
            draft: 1_761_100_000,
            kv: 200_000_000,
            work: 60_000_000,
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
        let r = Request::default();
        let p = run(budget(7 * GB, 20 * GB), r).unwrap();
        assert_eq!(p.region, Region::Offload);
        assert!(p.rho > p.rho_tier2 && p.rho < 1.0, "{p:?}");
        assert!(p.count(Place::Streamed) > 0);
        p.check_runnable().unwrap();

        let p = run(budget(20 * GB, 20 * GB), r).unwrap();
        assert_eq!(
            (p.region, p.count(Place::Resident)),
            (Region::AllInVram, 52)
        );
        assert!(p.rho >= 1.0 && p.vram.ring == 0);

        let p = run(budget(2 * GB, 20 * GB), r).unwrap();
        assert_eq!(p.region, Region::LowVram);
        assert!(p.rho < p.rho_tier2 && p.attn_in_ram > 0);
        assert!(matches!(p.check_runnable(), Err(Error::Shortage(s)) if s[0].missing() > 0));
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
        assert!(!p.draft && p.notes[0].contains("ドラフター"));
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
            head in 0u64..900, draft in 0u64..2000, kv in 0u64..2000, use_draft: bool, streamed in prop::option::of(0u32..80), tokens in 1f64..64.0,
        ) {
            const M: u64 = 1 << 20;
            let s = Sizes { n_layer: n, ffn_layer: ffn * M, attn_layer: attn * M, head: head * M, embedding: head * M, draft: draft * M, kv: kv * M, work: 60 * M };
            let b = budget(vram * M, ram * M);
            let r = Request { tokens, draft: use_draft, streamed, ..Request::default() };
            let cal = Calibration::default();
            match plan(&s, b, r, &cal) {
                Ok(p) => {
                    prop_assert!(p.vram.total() <= b.vram);
                    prop_assert!(p.ram.total() <= b.ram);
                    prop_assert!(p.ram.pinned <= r.pinned_limit);
                    prop_assert_eq!(p.layers.len(), n as usize);
                    prop_assert_eq!(p.vram.tier3, u64::from(p.count(Place::Resident)) * s.ffn_layer);
                    let ffn = p.vram.tier3 + p.ram.pinned + p.ram.shared;
                    prop_assert_eq!(ffn, u64::from(n) * s.ffn_layer);
                    prop_assert_eq!(p.vram.tier2 + p.ram.attn, s.tier2());
                }
                Err(Error::Shortage(list)) => {
                    prop_assert!(list.iter().all(|x| x.missing() > 0));
                    // 不足していると答えた量を足せば、同じ理由では断らない
                    let x = &list[0];
                    let b = if x.what.starts_with("VRAM") { budget(b.vram + x.missing(), b.ram) } else { budget(b.vram, b.ram + x.missing()) };
                    let again = plan(&s, b, r, &cal);
                    prop_assert!(!matches!(&again, Err(Error::Shortage(l)) if l[0].what == x.what), "{:?}", again);
                }
                Err(Error::Invalid(_)) => prop_assert!(streamed.is_some()),
                Err(e) => prop_assert!(false, "{}", e),
            }
        }
    }
}

//! FFN の担当の調整。
//!
//! 最もよい分担は、1 ステップのトークン数 T と、発熱で変わる帯域で決まる。ステップごとの実測で
//! 係数を直し続け、次のステップの T に合う層の数を選ぶ。

use densil_core::Result;
use densil_engine::Stats;
use densil_plan::calibrate::gpu_ffn_s;
use densil_plan::{Calibration, Place, Plan, Sizes};

/// 担当を変えると、先読みした重みを捨てて送り直す。そのために失う秒数。
const SWITCH_S: f64 = 0.04;
/// 1 回の実測を係数に反映する割合。
const RATE: f64 = 0.15;

pub struct Tuner {
    /// 実測で更新する係数。
    live: Calibration,
    plan: Plan,
    /// 1 層の重み。送るときと、RAM 側で計算するとき。
    ffn: f64,
    ffn_ram: f64,
    /// 毎ステップ必ず送る量(Attention)。
    always: f64,
    /// 固定する場合の、転送する層の数。
    fixed: Option<u32>,
    streamed: u32,
    /// VRAM から外している層の数。
    evicted: u32,
    /// いまの担当を続けたために失った秒数。
    regret: f64,
    /// 担当を変えた回数。
    pub changes: u64,
}

impl Tuner {
    pub fn new(c: &Calibration, plan: &Plan, s: &Sizes, fixed: Option<u32>) -> Self {
        Self {
            live: c.clone(),
            plan: plan.clone(),
            ffn: s.ffn_layer as f64,
            ffn_ram: s.ffn_ram as f64,
            always: plan.ram.attn as f64,
            fixed,
            streamed: plan.count(Place::Streamed),
            evicted: 0,
            regret: 0.0,
            changes: 0,
        }
    }

    pub fn streamed(&self) -> u32 {
        self.streamed
    }
    pub fn evicted(&self) -> u32 {
        self.evicted
    }

    /// いまの担当。
    pub fn places(&self) -> Vec<Place> {
        let mut v = self.plan.rebalanced(self.streamed);
        let resident = (0..v.len()).filter(|&l| self.plan.layers[l] == Place::Resident);
        let out: Vec<_> = resident.take(self.evicted as usize).collect();
        out.into_iter().for_each(|l| v[l] = Place::Ram);
        v
    }

    /// VRAM から外す層の数を決める。
    pub fn evict(&mut self, layers: u32) {
        self.evicted = layers;
    }

    fn most(&self) -> u32 {
        self.plan.movable.iter().filter(|&&m| m).count() as u32
    }

    /// GPU が FFN を計算する層の数。
    fn gpu_layers(&self, streamed: u32) -> u32 {
        self.plan.count(Place::Resident) - self.evicted + streamed
    }

    /// (RAM 側の計算が終わるまでの秒数、転送が終わるまでの秒数)
    fn parts(&self, streamed: u32, t: f64) -> (f64, f64) {
        let p = self.live.at(t);
        let layers = self.plan.layers.len() as u32;
        let gpu = self.gpu_layers(streamed);
        let sent = f64::from(streamed) * self.ffn + self.always;
        let ram = f64::from(layers - gpu) * self.ffn_ram;
        let ram = match layers - gpu {
            0 => 0.0,
            _ => (ram + p.drag * sent) / (p.ram_side * 1e9),
        };
        (
            ram + p.serial_s + f64::from(gpu) * gpu_ffn_s(t),
            sent / (p.pcie * 1e9),
        )
    }

    fn time(&self, streamed: u32, t: f64) -> f64 {
        let (compute, copy) = self.parts(streamed, t);
        compute.max(copy)
    }

    /// T トークンのステップで最も速い、転送する層の数。
    fn best(&self, t: f64) -> u32 {
        if let Some(n) = self.fixed {
            return n.min(self.most());
        }
        (0..=self.most())
            .min_by(|&a, &b| self.time(a, t).total_cmp(&self.time(b, t)))
            .unwrap_or(0)
    }

    /// T = 1 から順の、最もよい担当で動かしたときの予測。
    pub fn predict(&self, most: u32) -> Vec<f64> {
        (1..=most)
            .map(|t| self.time(self.best(t.into()), t.into()))
            .collect()
    }

    /// 次のステップの担当を変えるべきなら、新しい担当を返す。
    ///
    /// 変えなかったために失った時間の合計が、変える手間を超えたときにだけ変える。
    pub fn choose(&mut self, tokens: usize) -> Option<Vec<Place>> {
        let t = tokens as f64;
        let best = self.best(t);
        if best == self.streamed {
            self.regret = 0.0;
            return None;
        }
        self.regret += self.time(self.streamed, t) - self.time(best, t);
        if self.regret < SWITCH_S {
            return None;
        }
        self.streamed = best;
        self.regret = 0.0;
        self.changes += 1;
        Some(self.places())
    }

    /// 1 ステップの実測から、係数を直す。
    pub fn observe(&mut self, tokens: usize, s: &Stats) -> Result<()> {
        let t = tokens as f64;
        let sec = |ns: u64| ns as f64 / 1e9;
        let step = sec(s.step_ns);
        if step <= 0.0 {
            return Ok(());
        }
        let p = self.live.at(t);
        let gb = |b: u64, ns: u64| b as f64 / ns.max(1) as f64;
        let (compute, copy) = self.parts(self.streamed, t);
        let bound = copy > compute;
        // 他のアプリなどによる一時的な遅れに引きずられないよう、1 回の影響を抑える
        let ratio = |new: f64, old: f64| (new / old).clamp(0.5, 2.0);
        let sent = f64::from(self.streamed) * self.ffn + self.always;
        let ram = match s.ram_bytes {
            0 => 1.0,
            b => ratio(gb(b + (p.drag * sent) as u64, s.ram_ns), p.ram_side),
        };
        // 転送が律速なら、すき間も含めた実効の帯域が分かる
        let pcie = if sent == 0.0 {
            1.0
        } else if bound {
            ratio(sent / step / 1e9, p.pcie)
        } else {
            // 律速でなければ、少なくともこれだけは出ている
            ratio(sent / step / 1e9, p.pcie).max(1.0)
        };
        let gpu = self.gpu_layers(self.streamed);
        let rest = (step - sec(s.ram_ns) - f64::from(gpu) * gpu_ffn_s(t)).max(1e-3);
        // 転送待ちが混ざっていれば、直列時間はこれより短いことしか分からない
        let serial = match ratio(rest, p.serial_s) {
            r if bound => r.min(1.0),
            r => r,
        };
        for q in &mut self.live.points {
            let near = RATE * (-(q.tokens / t).log2().abs()).exp();
            q.ram_side *= ram.powf(near);
            q.pcie *= pcie.powf(near);
            q.serial_s *= serial.powf(near);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use densil_plan::{Budget, Request, Sizes, plan};

    const FFN: u64 = 207_000_000;

    fn setup(c: &Calibration) -> (Plan, Sizes) {
        let s = Sizes {
            n_layer: 52,
            ffn_layer: FFN,
            ffn_ram: FFN,
            ffn_backed: FFN,
            ffn_total: 52 * FFN,
            attn_layer: 44_000_000,
            attn_total: 52 * 44_000_000,
            head: 699_000_000,
            embedding: 699_000_000,
            draft: 1_600_000_000,
            kv: 200_000_000,
            work: 60_000_000,
            state: 0,
        };
        let b = Budget {
            vram: 7_300_000_000,
            ram: 20_000_000_000,
        };
        let r = Request {
            tokens: 8.0,
            draft: true,
            ..Request::default()
        };
        (plan(&s, b, r, c).unwrap(), s)
    }

    /// 真の係数で動く機械の、1 ステップ分の実測。
    fn run(truth: &Tuner, t: usize) -> Stats {
        let (compute, copy) = truth.parts(truth.streamed, t as f64);
        let p = truth.live.at(t as f64);
        let ram = truth.places().iter().filter(|&&p| p == Place::Ram).count() as u64 * FFN;
        Stats {
            steps: 1,
            step_ns: (compute.max(copy) * 1e9) as u64,
            ram_ns: ((ram as f64 + p.drag * f64::from(truth.streamed) * FFN as f64) / p.ram_side)
                as u64,
            ram_bytes: ram,
            ..Stats::default()
        }
    }

    #[test]
    fn follows_the_machine_as_it_heats_up() {
        let guess = Calibration::default();
        let (p, s) = setup(&guess);
        let mut tuner = Tuner::new(&guess, &p, &s, None);
        // 実際の機械は RAM 側が速く、直列時間も違う。400 ステップ後に、発熱で RAM 側が 3 割遅くなる
        let mut truth = Tuner::new(&guess, &p, &s, None);
        for q in &mut truth.live.points {
            (q.ram_side, q.pcie, q.serial_s) = (q.ram_side * 1.2, q.pcie * 1.1, q.serial_s * 0.7);
        }
        for hot in [false, true] {
            if hot {
                truth.live.points.iter_mut().for_each(|q| q.ram_side *= 0.7);
            }
            let mut last = Vec::new();
            for i in 0..400 {
                // 64 の入力処理のあと、9 前後の生成が続く
                let t = if i % 40 < 3 { 64 } else { 8 + i % 4 };
                tuner.choose(t);
                truth.streamed = tuner.streamed;
                let r = run(&truth, t);
                if i >= 300 && t < 64 {
                    let best = truth.time(truth.best(t as f64), t as f64);
                    last.push(best / (r.step_ns as f64 / 1e9));
                }
                tuner.observe(t, &r).unwrap();
            }
            let mean = last.iter().sum::<f64>() / last.len() as f64;
            assert!(mean > 0.95, "発熱後 {hot}: 最良の {mean:.3}");
        }
        assert!(tuner.changes < 80, "切り替えが多すぎる: {}", tuner.changes);
    }

    #[test]
    fn small_differences_do_not_cause_switching() {
        let c = Calibration::default();
        let (p, s) = setup(&c);
        let mut tuner = Tuner::new(&c, &p, &s, None);
        tuner.choose(64);
        let before = tuner.changes;
        tuner.choose(8);
        assert!(tuner.changes - before <= 1);
        let fixed = Tuner::new(&c, &p, &s, Some(3));
        assert_eq!((fixed.best(1.0), fixed.best(64.0)), (3, 3));
    }

    #[test]
    fn evicted_layers_move_to_ram() {
        let c = Calibration::default();
        let (p, s) = setup(&c);
        let mut tuner = Tuner::new(&c, &p, &s, None);
        let before = tuner.predict(8)[7];
        tuner.evict(4);
        let gone = |x| tuner.places().iter().filter(|&&p| p == x).count() as u32;
        assert_eq!(gone(Place::Resident), p.count(Place::Resident) - 4);
        assert!(tuner.predict(8)[7] > before);
    }
}

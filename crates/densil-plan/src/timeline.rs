//! 1 ステップの時間を、層の順に追って見積もる。
//!
//! 送り先は 2 つしかないので、転送する層が続くと、合計では間に合っていても途中で待つ。
//! 層の大きさがそろっていないモデルでは担当が偏りやすく、この待ちを無視できない。

use crate::calibrate::Point;
use crate::layout::{RING_SLOTS, Sizes};
use crate::plan::Place;

/// 1 ステップの時間の内訳(秒)。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Step {
    pub step_s: f64,
    /// 転送を待つ時間。`step_s` に含む。
    pub wait_s: f64,
    /// 転送にかかる正味の時間。計算と重なる。
    pub copy_s: f64,
}

/// 続けて計算するステップの数。前のステップから先読みするので、落ち着いてからの平均を使う。
const ROUNDS: usize = 4;

/// 転送の順番と時刻。
struct Copies {
    /// 1 ステップに送る順の、それぞれの秒数。
    items: Vec<f64>,
    /// 送り始めと送り終わり。
    sent: Vec<(f64, f64)>,
    used: usize,
}

impl Copies {
    fn send(&mut self, at: f64) {
        let begin = self.sent.last().map_or(at, |x| x.1.max(at));
        let next = self.items[self.sent.len() % self.items.len()];
        self.sent.push((begin, begin + next));
    }

    /// `now` に次の重みが要るとき、使い始められる時刻。
    fn ready(&self, now: f64) -> f64 {
        now.max(self.sent[self.used].1)
    }

    /// 使い終えた送り先に、次の重みを送る。
    fn release(&mut self, now: f64) {
        self.used += 1;
        self.send(now);
    }
}

/// 担当が `places` のときの 1 ステップ。`attn` は、Attention も送る層。
pub fn step(p: &Point, s: &Sizes, places: &[Place], attn: &[bool]) -> Step {
    let gpu = p.gpu_ffn_s;
    let serial = p.serial_s / places.len().max(1) as f64;
    let copy = |bytes: u64| bytes as f64 / (p.pcie * 1e9);
    let mut c = Copies {
        items: Vec::new(),
        sent: Vec::new(),
        used: 0,
    };
    for ((x, f), &a) in places.iter().zip(&s.ffn).zip(attn) {
        c.items.extend(a.then(|| copy(s.attn_layer)));
        c.items
            .extend((*x == Place::Streamed).then(|| copy(f.native)));
    }
    if !c.items.is_empty() {
        (0..RING_SLOTS).for_each(|_| c.send(0.0));
    }
    // 転送と RAM の帯域を取り合う分だけ、RAM 側の計算は延びる(較正と同じ式)
    let load = s.load(places);
    let attn_sent = attn.iter().filter(|&&a| a).count() as u64 * s.attn_layer;
    let drag = p.drag * (load.sent + attn_sent) as f64 / load.ram.max(1) as f64;
    let ram_s = |bytes: u64| bytes as f64 * (1.0 + drag) / (p.ram_side * 1e9);
    let lag = if c.items.is_empty() { 0.0 } else { p.lag_s };
    let (mut now, mut wait, mut half) = (0.0f64, 0.0, (0.0, 0.0));
    for round in 0..ROUNDS {
        if round == ROUNDS / 2 {
            half = (now, wait);
        }
        for ((x, f), &a) in places.iter().zip(&s.ffn).zip(attn) {
            if a {
                let t = c.ready(now);
                wait += t - now;
                now = t + serial;
                c.release(now);
            } else {
                now += serial;
            }
            match x {
                Place::Resident => now += gpu,
                Place::Streamed => {
                    let t = c.ready(now);
                    wait += t - now;
                    now = t + gpu;
                    c.release(now);
                }
                Place::Ram => now += ram_s(f.ram) + lag,
            }
        }
    }
    let rounds = (ROUNDS - ROUNDS / 2) as f64;
    Step {
        step_s: (now - half.0) / rounds,
        wait_s: (wait - half.1) / rounds,
        copy_s: c.items.iter().sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Calibration;
    use crate::layout::Ffn;

    fn sizes(n: usize) -> Sizes {
        let one = Ffn {
            native: 100_000_000,
            ram: 100_000_000,
            same: true,
        };
        Sizes {
            ffn: vec![one; n],
            attn_layer: 50_000_000,
            attn_total: 50_000_000 * n as u64,
            head: 0,
            embedding: 0,
            draft: 0,
            kv: 0,
            work: 0,
            state: 0,
        }
    }

    #[test]
    fn clumped_transfers_wait_and_spread_ones_do_not() {
        let s = sizes(32);
        let p = Calibration::example().at(8.0);
        let none = [false; 32];
        let run = |streamed: &dyn Fn(usize) -> bool| {
            let of = |l| match streamed(l) {
                true => Place::Streamed,
                false => Place::Ram,
            };
            let places: Vec<Place> = (0..32).map(of).collect();
            step(&p, &s, &places, &none)
        };
        let (even, clumped) = (run(&|l| l % 8 == 4), run(&|l| l >= 28));
        assert!(even.wait_s < 1e-9, "{even:?}");
        assert!(clumped.wait_s > 0.0 && clumped.step_s > even.step_s);
        assert_eq!(even.copy_s, clumped.copy_s);
        // すべて送ると、転送が律速になる
        let all = run(&|_| true);
        assert!((all.step_s / all.copy_s - 1.0).abs() < 1e-6, "{all:?}");
    }

    /// GPU の遅れは、転送する層があるときにだけ、RAM 側の層の数だけ加わる。
    #[test]
    fn the_gpu_lags_only_while_streaming() {
        let s = sizes(4);
        let p = Calibration::example().at(64.0);
        let late = Point { lag_s: 0.004, ..p };
        let more = |places: &[Place]| {
            let run = |p| step(p, &s, places, &[false; 4]).step_s;
            run(&late) - run(&p)
        };
        use Place::*;
        assert_eq!(more(&[Ram, Resident, Ram, Ram]), 0.0);
        assert!((more(&[Ram, Streamed, Ram, Ram]) - 0.012).abs() < 1e-9);
    }

    #[test]
    fn attention_can_be_sent_too() {
        let s = sizes(4);
        let p = Calibration::example().at(1.0);
        let places = [Place::Ram; 4];
        let r = step(&p, &s, &places, &[true, false, true, false]);
        assert!((r.copy_s - 0.1 / p.pcie).abs() < 1e-9);
        let without = step(&p, &s, &places, &[false; 4]);
        assert!(r.step_s >= without.step_s && without.wait_s == 0.0);
    }
}

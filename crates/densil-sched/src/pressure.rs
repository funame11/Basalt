//! メモリの逼迫に応じた縮退の段階。
//!
//! 逼迫が続けば 1 段ずつ上げ、十分な余裕が続いてから 1 段ずつ戻す。上げる条件と戻す条件の間に幅を
//! 持たせ、戻すほうを遅くすることで、短い間隔で行き来しないようにする。

use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Level {
    #[default]
    Normal,
    /// 新しいリクエストを始めない。
    HoldNew,
    /// 同時に進める数を半分にする。
    FewerActive,
    /// 投機の幅を狭める。
    NarrowSpeculation,
    /// VRAM に常駐する層を減らす(RAM に写しがある場合だけ)。
    ShrinkVram,
}

const LEVELS: [Level; 5] = [
    Level::Normal,
    Level::HoldNew,
    Level::FewerActive,
    Level::NarrowSpeculation,
    Level::ShrinkVram,
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Memory {
    /// 余裕枠を使い込んでいる。
    Tight,
    /// 余裕枠の範囲。
    Fair,
    /// 戻しても足りる。
    Ample,
}

#[derive(Debug)]
pub struct Pressure {
    level: usize,
    /// いまの状態が始まった時刻と、最後に段階を変えた時刻。
    since: Option<(Memory, Duration)>,
    changed: Duration,
}

/// 上げるまでに、逼迫が続く時間。
const RAISE: Duration = Duration::from_secs(1);
/// 戻すまでに、余裕が続く時間。
const LOWER: Duration = Duration::from_secs(15);

impl Default for Pressure {
    fn default() -> Self {
        Self {
            level: 0,
            since: None,
            changed: Duration::ZERO,
        }
    }
}

impl Pressure {
    pub fn level(&self) -> Level {
        LEVELS[self.level]
    }

    /// 起動からの時刻 `now` での状態を伝える。段階が変わったときだけ、新しい段階を返す。
    pub fn update(&mut self, now: Duration, m: Memory) -> Option<Level> {
        let since = match self.since {
            Some((old, t)) if old == m => t,
            _ => now,
        };
        self.since = Some((m, since));
        let held = now.saturating_sub(since.max(self.changed));
        let next = match m {
            Memory::Tight if held >= RAISE => (self.level + 1).min(LEVELS.len() - 1),
            Memory::Ample if held >= LOWER => self.level.saturating_sub(1),
            _ => self.level,
        };
        if next == self.level {
            return None;
        }
        self.level = next;
        self.changed = now;
        Some(self.level())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(p: &mut Pressure, t: &mut u64, m: Memory, seconds: u64) -> Vec<Level> {
        let mut v = Vec::new();
        for _ in 0..seconds * 4 {
            *t += 250;
            v.extend(p.update(Duration::from_millis(*t), m));
        }
        v
    }

    #[test]
    fn steps_up_in_order_and_recovers_slowly() {
        let (mut p, mut t) = (Pressure::default(), 0);
        assert_eq!(run(&mut p, &mut t, Memory::Tight, 6), LEVELS[1..]);
        assert_eq!(run(&mut p, &mut t, Memory::Fair, 100), []);
        assert_eq!(run(&mut p, &mut t, Memory::Ample, 14), []);
        let mut down = LEVELS[..4].to_vec();
        down.reverse();
        assert_eq!(run(&mut p, &mut t, Memory::Ample, 62), down);
        assert_eq!(p.level(), Level::Normal);
    }

    #[test]
    fn does_not_flap() {
        let (mut p, mut t) = (Pressure::default(), 0);
        let mut changes = 0;
        // 0.75 秒の逼迫と 5 秒の余裕を繰り返しても、段階は変わらない
        for _ in 0..50 {
            for (m, n) in [(Memory::Tight, 3), (Memory::Ample, 20)] {
                for _ in 0..n {
                    t += 250;
                    changes += p.update(Duration::from_millis(t), m).iter().count();
                }
            }
        }
        assert_eq!(changes, 0);
        // 2 秒の逼迫と 10 秒の余裕では、上がったまま戻らない。行き来はしない
        for _ in 0..50 {
            changes += run(&mut p, &mut t, Memory::Tight, 2).len();
            changes += run(&mut p, &mut t, Memory::Ample, 10).len();
        }
        assert!(changes <= 4, "{changes}");
    }
}

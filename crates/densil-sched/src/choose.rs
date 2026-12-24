//! ドラフターと、1 ステップに計算するトークン数を、見込みの速さで選ぶ。
//!
//! 選ぶのは、出力に影響しないものだけにする(docs/plan/PHASE4.md 6.4)。

use crate::sched::Config;
use densil_core::Drafter;

/// 候補の作り方。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    None,
    Of(Drafter),
    Small,
}

impl Method {
    /// 1 件あたり `checked` トークン(確定済みの 1 個を含む)を検証したとき、1 件が平均して進む数。
    fn progress(self, checked: f64, sequences: u32) -> f64 {
        // DFlash-2 の木を、6 種類の文章で測った値(docs/DESIGN.md 3.3)
        const TREE: [(f64, f64); 8] = [
            (1.0, 1.0),
            // 1 つ目の候補は当たりやすい。8 件を同時に進めた実測では、候補の 8 割近くが当たった
            (2.0, 1.7),
            (4.0, 2.52),
            (8.0, 3.31),
            (12.0, 3.73),
            (16.0, 3.96),
            (24.0, 4.22),
            (32.0, 4.41),
        ];
        // DFlash-2 との比は、同じ質問で測った値(docs/BASELINE.md)
        let ratio = match self {
            Self::None => return 1.0,
            Self::Of(Drafter::Dflash2) => 1.0,
            Self::Of(Drafter::Mtp) => 0.88,
            Self::Of(Drafter::Assistant) => 1.2,
            Self::Small => 0.75,
        };
        let i = TREE.partition_point(|p| p.0 < checked).clamp(1, 7);
        let ((a, x), (b, y)) = (TREE[i - 1], TREE[i]);
        let w = ((checked - a) / (b - a)).clamp(0.0, 1.0);
        // 何件かあるときは、当たりやすい候補から選ぶので、均等に分けるより多く進む(docs/BASELINE.md)
        let shared = if sequences > 1 { 1.15 } else { 1.0 };
        1.0 + shared * ratio * (x + w * (y - x) - 1.0)
    }

    /// `sequences` 件の候補を作る時間。`each` は 1 回の時間。
    fn draft_s(self, each: f64, sequences: f64, checked: f64) -> f64 {
        match self {
            Self::None => 0.0,
            // 1 件ずつ、まとめて候補を出す
            Self::Of(Drafter::Dflash2) => sequences * each,
            // 全件を一緒に、1 つ先ずつ求める
            _ => (checked - 1.0).clamp(1.0, 5.0) * each,
        }
    }
}

/// 見込みの速さ。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pace {
    /// 1 ステップに計算するトークン数。
    pub tokens: u32,
    /// すべてのリクエストを合わせた、1 秒あたりのトークン数。
    pub speed: f64,
}

/// `sequences` 件を同時に進めるとき、最も速くなるトークン数。`steps` は T = 1 からの 1 ステップの時間。
///
/// `input` は、出力 1 トークンあたりの入力のトークン数。入力は、できるだけまとめて計算する。
pub fn pace(steps: &[f64], method: Method, draft_s: f64, sequences: u32, input: f64) -> Pace {
    let n = f64::from(sequences);
    let most = match method {
        Method::None => sequences as usize,
        _ => steps.len(),
    };
    let limit = Config::default().itl_limit_s;
    let reading = input * steps.last().map_or(0.0, |s| s / steps.len() as f64);
    let mut best = Pace {
        tokens: sequences,
        speed: 0.0,
    };
    for t in sequences as usize..=most.min(steps.len()) {
        let each = t as f64 / n;
        let time = steps[t - 1] + method.draft_s(draft_s, n, each);
        if time > limit && best.speed > 0.0 {
            break;
        }
        let speed = 1.0 / (time / (n * method.progress(each, sequences)) + reading);
        if speed > best.speed {
            best = Pace {
                tokens: t as u32,
                speed,
            };
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    const DFLASH: Method = Method::Of(Drafter::Dflash2);

    #[test]
    fn progress_grows_slowly() {
        let of = Method::Of;
        for m in [
            DFLASH,
            of(Drafter::Mtp),
            of(Drafter::Assistant),
            Method::Small,
        ] {
            assert_eq!(m.progress(1.0, 4), 1.0);
            let v: Vec<f64> = (1..=64).map(|t| m.progress(f64::from(t), 1)).collect();
            assert!(v.windows(2).all(|w| w[0] <= w[1]), "{v:?}");
        }
        assert_eq!(DFLASH.progress(8.0, 1), 3.31);
        assert_eq!(Method::None.progress(8.0, 8), 1.0);
    }

    /// 1 件ではドラフターが得で、件数が増えると、VRAM を使わないほうが速くなる。
    #[test]
    fn many_requests_prefer_no_drafter() {
        // ドラフターの分だけ VRAM が減り、1 ステップが遅くなる
        let steps = |slow: f64| -> Vec<f64> {
            let one = |t: u32| slow * (0.15 + 0.012 * f64::from(t));
            (1..=64).map(one).collect()
        };
        let (with, without) = (steps(1.3), steps(1.0));
        let faster = |n| {
            let a = pace(&with, DFLASH, 0.011, n, 0.0);
            let b = pace(&without, Method::None, 0.0, n, 0.0);
            assert_eq!(b.tokens, n);
            assert!(a.tokens >= n);
            a.speed / b.speed
        };
        assert!(faster(1) > 1.5, "{}", faster(1));
        assert!(faster(1) > faster(4) && faster(4) > faster(8));
    }

    /// 入力が長いほど、入力を速く読めるほうが得になる。
    #[test]
    fn long_inputs_count() {
        let steps = [0.2; 64];
        let speed = |input| pace(&steps, DFLASH, 0.01, 1, input).speed;
        assert!((1.0 / speed(2.0) - 1.0 / speed(0.0) - 2.0 * 0.2 / 64.0).abs() < 1e-12);
    }

    /// 1 ステップが長くなりすぎる候補の数は選ばない。
    #[test]
    fn steps_stay_short() {
        let steps: Vec<f64> = (1..=64).map(|t| 0.55 + 0.001 * f64::from(t)).collect();
        assert!(pace(&steps, DFLASH, 0.0, 1, 0.0).tokens <= 50);
        // 1 つも収まらなくても、必ず進める
        assert_eq!(pace(&[1.0; 64], DFLASH, 0.0, 4, 0.0).tokens, 4);
    }
}

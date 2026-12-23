//! 1 ステップの時間を予測するコストモデル。
//!
//! RAM に置いた重みは、毎ステップ 1 回ずつ読む。その一部は PCIe で GPU へ送り(転送)、
//! 残りは CPU と内蔵 GPU が RAM から直接読んで計算する(RAM 側)。転送はステップ全体と
//! 重なって進み、RAM 側の計算は GPU だけが働く時間(直列時間)とは重ならない。
//!
//! ```text
//! 1 ステップ = max(転送量 / PCIe 帯域, RAM 側の量 / RAM 側の帯域 + 直列時間)
//! ```

use densil_core::pick;
/// ある T(1 回にまとめて計算するトークン数)で測った帯域。単位は GB/s。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rates {
    pub tokens: f64,
    /// CPU と内蔵 GPU が重みを読みながら計算する速さの合計。
    pub ram_side: f64,
    /// 同時に動かしたときの PCIe 転送の速さ。
    pub pcie: f64,
}

/// T ごとの帯域の表。発熱の前後など、状態ごとに 1 つ作る。
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    points: Vec<Rates>,
}

/// 予測の対象。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Workload {
    /// 1 ステップで RAM から読む重みの量(GB)。
    pub ram_gb: f64,
    /// RAM 側の計算と重ならない時間(秒)。ドラフト、Attention、常駐層、出力ヘッドなど。
    pub serial_s: f64,
    /// RAM 側の帯域のうち、実際に使える割合(0〜1)。
    pub efficiency: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    pub step_s: f64,
    pub streamed_gb: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CostError {
    /// 測定点がない、T が昇順でない、または値が正でない。
    InvalidProfile,
    /// 量や時間が負、または効率が 0〜1 の範囲にない。
    InvalidWorkload,
}

impl std::fmt::Display for CostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidProfile => pick("invalid bandwidth measurements (needs at least one, in ascending order of T, all positive)", "帯域の測定点が不正です(1 点以上、T の昇順、正の値が必要)"),
            Self::InvalidWorkload => {
                pick("invalid conditions for the prediction (amounts and times must be 0 or more, efficiency above 0 and at most 1)", "予測の条件が不正です(量と時間は 0 以上、効率は 0 より大きく 1 以下)")
            }
        })
    }
}

impl std::error::Error for CostError {}

impl Profile {
    pub fn new(points: Vec<Rates>) -> Result<Self, CostError> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let ok = !points.is_empty()
            && points
                .iter()
                .all(|p| positive(p.tokens) && positive(p.ram_side) && positive(p.pcie))
            && points.windows(2).all(|w| w[0].tokens < w[1].tokens);
        ok.then_some(Self { points })
            .ok_or(CostError::InvalidProfile)
    }

    /// 測定点の間は直線で補間し、範囲の外では端の値を使う。
    pub fn at(&self, tokens: f64) -> Rates {
        let last = self.points[self.points.len() - 1];
        if tokens <= self.points[0].tokens {
            return Rates {
                tokens,
                ..self.points[0]
            };
        }
        for w in self.points.windows(2) {
            if tokens <= w[1].tokens {
                let f = (tokens - w[0].tokens) / (w[1].tokens - w[0].tokens);
                let mix = |a: f64, b: f64| a + (b - a) * f;
                return Rates {
                    tokens,
                    ram_side: mix(w[0].ram_side, w[1].ram_side),
                    pcie: mix(w[0].pcie, w[1].pcie),
                };
            }
        }
        Rates { tokens, ..last }
    }
}

impl Workload {
    fn check(&self) -> Result<(), CostError> {
        let ok = self.ram_gb >= 0.0
            && self.ram_gb.is_finite()
            && self.serial_s >= 0.0
            && self.serial_s.is_finite()
            && self.efficiency > 0.0
            && self.efficiency <= 1.0;
        ok.then_some(()).ok_or(CostError::InvalidWorkload)
    }

    /// 転送量を指定したときの 1 ステップの時間。
    pub fn with_streamed(&self, rates: Rates, streamed_gb: f64) -> Result<Prediction, CostError> {
        self.check()?;
        if !(0.0..=self.ram_gb).contains(&streamed_gb) {
            return Err(CostError::InvalidWorkload);
        }
        let ram_side = (self.ram_gb - streamed_gb) / (rates.ram_side * self.efficiency);
        Ok(Prediction {
            step_s: (streamed_gb / rates.pcie).max(ram_side + self.serial_s),
            streamed_gb,
        })
    }

    /// 転送と RAM 側が同時に終わる、最も速い配分での予測。
    pub fn balanced(&self, rates: Rates) -> Result<Prediction, CostError> {
        self.check()?;
        let ram_side = rates.ram_side * self.efficiency;
        let step = (self.ram_gb + ram_side * self.serial_s) / (ram_side + rates.pcie);
        // 直列時間だけで全量を転送できるなら、RAM 側の仕事は残らない
        self.with_streamed(rates, (step * rates.pcie).min(self.ram_gb))
    }

    /// 層数の比率を選ぶ。返り値は (転送する層数, 予測)。
    pub fn best_layers(
        &self,
        rates: Rates,
        layers: u32,
        layer_gb: f64,
    ) -> Result<(u32, Prediction), CostError> {
        let work = Workload {
            ram_gb: f64::from(layers) * layer_gb,
            ..*self
        };
        let mut best = (0, work.with_streamed(rates, 0.0)?);
        for n in 1..=layers {
            let p = work.with_streamed(rates, (f64::from(n) * layer_gb).min(work.ram_gb))?;
            if p.step_s < best.1.step_s {
                best = (n, p);
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rates(tokens: f64, ram_side: f64, pcie: f64) -> Rates {
        Rates {
            tokens,
            ram_side,
            pcie,
        }
    }

    /// 2026-12-22 に発熱後の状態で測った、計算単体の帯域(docs/DESIGN.md 3.1)。
    fn hot() -> Profile {
        Profile::new(vec![rates(8.0, 46.9, 10.5), rates(16.0, 37.6, 11.0)]).unwrap()
    }

    fn work(serial_s: f64, efficiency: f64) -> Workload {
        Workload {
            ram_gb: 8.48,
            serial_s,
            efficiency,
        }
    }

    fn ms(p: Prediction) -> f64 {
        (p.step_s * 1e3).round()
    }

    #[test]
    fn reproduces_design_estimates() {
        // 試作の前に立てた試算「約 190〜240 ms」の元になった値
        let p = hot();
        for (tokens, serial, eff, want) in [
            (8.0, 0.037, 0.9, 191.0),
            (8.0, 0.037, 0.8, 206.0),
            (16.0, 0.040, 0.9, 219.0),
            (16.0, 0.040, 0.8, 236.0),
            (16.0, 0.045, 0.8, 239.0),
        ] {
            assert_eq!(
                ms(work(serial, eff).balanced(p.at(tokens)).unwrap()),
                want,
                "T={tokens} eff={eff}"
            );
        }
    }

    #[test]
    fn agrees_with_the_prototype() {
        // docs/DESIGN.md 3.5。帯域と直列時間も同じ試作で測ったため、確かめているのは式の構造だけ
        for (ram_side, pcie, ram_layers, streamed, serial, measured) in [
            (46.2, 11.6, 30.0, 12.0, 0.080, 0.217),
            (40.5, 10.8, 30.0, 12.0, 0.078, 0.232),
            (23.3, 9.9, 26.0, 16.0, 0.106, 0.342),
        ] {
            let layer = 0.2117;
            let w = Workload {
                ram_gb: (ram_layers + streamed) * layer,
                serial_s: serial,
                efficiency: 1.0,
            };
            let p = w
                .with_streamed(rates(8.0, ram_side, pcie), streamed * layer)
                .unwrap();
            let error = (p.step_s / measured - 1.0).abs();
            assert!(error < 0.04, "{} vs {measured}", p.step_s);
        }
    }

    #[test]
    fn balanced_split_is_never_beaten() {
        let (w, r) = (work(0.037, 0.85), hot().at(8.0));
        let best = w.balanced(r).unwrap();
        for i in 0..=100 {
            let p = w.with_streamed(r, w.ram_gb * f64::from(i) / 100.0).unwrap();
            assert!(p.step_s >= best.step_s - 1e-12);
        }
    }

    #[test]
    fn whole_layers_are_close_to_the_ideal_split() {
        let (w, r) = (work(0.037, 0.85), hot().at(8.0));
        let layer = w.ram_gb / 41.0;
        let (n, p) = w.best_layers(r, 41, layer).unwrap();
        assert!((9..=11).contains(&n), "{n}");
        assert!(p.step_s < w.balanced(r).unwrap().step_s * 1.03);
    }

    #[test]
    fn pcie_only_is_far_slower() {
        let (w, r) = (work(0.037, 0.9), hot().at(8.0));
        let all = w.with_streamed(r, w.ram_gb).unwrap();
        assert!(all.step_s > 4.0 * w.balanced(r).unwrap().step_s);
    }

    #[test]
    fn everything_in_vram_costs_only_serial_time() {
        let w = Workload {
            ram_gb: 0.0,
            serial_s: 0.03,
            efficiency: 0.9,
        };
        assert!((w.balanced(hot().at(8.0)).unwrap().step_s - 0.03).abs() < 1e-12);
    }

    #[test]
    fn interpolates_and_clamps() {
        let p = hot();
        assert_eq!(p.at(12.0), rates(12.0, 42.25, 10.75));
        assert_eq!(p.at(1.0).ram_side, 46.9);
        assert_eq!(p.at(64.0).ram_side, 37.6);
    }

    #[test]
    fn rejects_bad_input() {
        assert_eq!(Profile::new(vec![]), Err(CostError::InvalidProfile));
        let reversed = vec![rates(16.0, 1.0, 1.0), rates(8.0, 1.0, 1.0)];
        assert_eq!(Profile::new(reversed), Err(CostError::InvalidProfile));
        assert!(Profile::new(vec![rates(8.0, f64::NAN, 1.0)]).is_err());
        let r = hot().at(8.0);
        assert!(work(0.0, 0.0).balanced(r).is_err());
        assert!(work(-1.0, 0.9).balanced(r).is_err());
        assert!(work(0.0, 0.9).with_streamed(r, 9.0).is_err());
    }
}

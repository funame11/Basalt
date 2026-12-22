//! 実測値によるコストモデルの補正と、その保存。

use crate::cost::{CostError, Prediction, Profile, Rates, Workload};
use basalt_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// 計算エンジンが報告する、1 ステップ以上をまとめた実測値。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Sample {
    pub steps: u64,
    pub step_s: f64,
    /// RAM 側の層の計算にかかった時間と、その重みの量。
    pub ram_s: f64,
    pub ram_bytes: u64,
    /// 転送にかかった正味の時間と、送った量。
    pub copy_s: f64,
    pub copy_bytes: u64,
    /// GPU で計算した FFN の層数(1 ステップあたり)。
    pub gpu_ffn: u32,
}

/// ある T での係数。帯域は GB/s。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub tokens: f64,
    pub ram_side: f64,
    pub pcie: f64,
    /// RAM 側の計算と重ならない時間(秒)。FFN を GPU で計算する時間は含まない。
    pub serial_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    /// 測った条件(GPU 名、スレッド数など)。違う条件の値は使わない。
    pub key: String,
    pub points: Vec<Point>,
}

/// GPU が FFN 1 層を計算する時間(秒)。T に比例する分と固定分に分ける。
fn gpu_ffn_s(tokens: f64) -> f64 {
    0.0009 + 0.00004 * tokens
}

impl Default for Calibration {
    /// 補正の前に使う値。docs/DESIGN.md 3.5 の試作の実測から求めた。
    fn default() -> Self {
        let p = |tokens, ram_side, pcie, serial_s| Point {
            tokens,
            ram_side,
            pcie,
            serial_s,
        };
        Self {
            key: String::new(),
            points: vec![
                p(1.0, 46.0, 11.0, 0.040),
                p(8.0, 40.5, 10.8, 0.050),
                p(16.0, 23.3, 9.9, 0.070),
                p(64.0, 7.0, 9.9, 0.180),
            ],
        }
    }
}

fn wrap(e: CostError) -> Error {
    Error::invalid(e.to_string())
}

impl Calibration {
    /// `ram_bytes` を RAM 側で計算し、`streamed_bytes` を送るときの 1 ステップの時間。
    pub fn predict(
        &self,
        ram_bytes: u64,
        streamed_bytes: u64,
        gpu_ffn: u32,
        tokens: f64,
    ) -> Result<Prediction> {
        const GB: f64 = 1e9;
        let rates = self.points.iter().map(|p| Rates {
            tokens: p.tokens,
            ram_side: p.ram_side,
            pcie: p.pcie,
        });
        // 直列時間も、帯域と同じ方法で補間する
        let serial = self.points.iter().map(|p| Rates {
            tokens: p.tokens,
            ram_side: p.serial_s,
            pcie: 1.0,
        });
        let rates = Profile::new(rates.collect()).map_err(wrap)?.at(tokens);
        let serial = Profile::new(serial.collect()).map_err(wrap)?.at(tokens);
        let streamed = streamed_bytes as f64 / GB;
        Workload {
            ram_gb: (ram_bytes + streamed_bytes) as f64 / GB,
            serial_s: serial.ram_side + f64::from(gpu_ffn) * gpu_ffn_s(tokens),
            efficiency: 1.0,
        }
        .with_streamed(rates, streamed)
        .map_err(wrap)
    }

    /// 実測から係数を求める。RAM 側や転送の実測がない T では、元の値を残す。
    ///
    /// 転送が律速の測定では、転送待ちが直列時間に混ざる。転送する層を少なめにして測ること。
    pub fn measured(key: String, samples: &[(f64, Sample)], base: &Self) -> Result<Self> {
        let mut points = Vec::new();
        for (tokens, s) in samples {
            if s.steps == 0 {
                continue;
            }
            let old = base.nearest(*tokens);
            let rate = |b: u64, t: f64, old: f64| {
                if b > 0 && t > 0.0 {
                    b as f64 / 1e9 / t
                } else {
                    old
                }
            };
            let serial =
                (s.step_s - s.ram_s) / s.steps as f64 - f64::from(s.gpu_ffn) * gpu_ffn_s(*tokens);
            points.push(Point {
                tokens: *tokens,
                ram_side: rate(s.ram_bytes, s.ram_s, old.ram_side),
                pcie: rate(s.copy_bytes, s.copy_s, old.pcie),
                serial_s: serial.max(1e-4),
            });
        }
        points.sort_by(|a, b| a.tokens.total_cmp(&b.tokens));
        let c = Self { key, points };
        c.predict(0, 0, 0, 1.0)?;
        Ok(c)
    }

    fn nearest(&self, tokens: f64) -> Point {
        let far = |p: &Point| (p.tokens - tokens).abs();
        *self
            .points
            .iter()
            .min_by(|a, b| far(a).total_cmp(&far(b)))
            .expect("測定点は 1 つ以上ある")
    }

    /// 保存先。`BASALT_CACHE` で変えられる。
    pub fn path() -> Option<PathBuf> {
        let dir = |k| std::env::var_os(k).map(PathBuf::from);
        let base = dir("BASALT_CACHE")
            .or_else(|| Some(dir("LOCALAPPDATA")?.join("basalt")))
            .or_else(|| Some(dir("XDG_CACHE_HOME")?.join("basalt")))
            .or_else(|| Some(dir("HOME")?.join(".cache").join("basalt")))?;
        Some(base.join("calibration.json"))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| Error::io(d.display(), e))?;
        }
        let s = serde_json::to_vec_pretty(self).map_err(|e| Error::invalid(e.to_string()))?;
        std::fs::write(path, s).map_err(|e| Error::io(path.display(), e))
    }

    /// 同じ条件で測った値があれば読む。壊れている場合や条件が違う場合は `None`。
    pub fn load(path: &Path, key: &str) -> Option<Self> {
        let c: Self = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        (c.key == key && c.predict(0, 0, 0, 1.0).is_ok()).then_some(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYER: u64 = 207_200_000;

    /// 真の係数から作った実測値を与えると、別の配置の時間も当てられる。
    #[test]
    fn calibration_recovers_the_machine() {
        let truth = Calibration {
            key: String::new(),
            points: vec![
                Point {
                    tokens: 1.0,
                    ram_side: 52.0,
                    pcie: 12.0,
                    serial_s: 0.030,
                },
                Point {
                    tokens: 8.0,
                    ram_side: 44.0,
                    pcie: 11.0,
                    serial_s: 0.045,
                },
            ],
        };
        let sample = |t: f64, i: usize| {
            let (ram, copy, gpu) = (30 * LAYER, 6 * LAYER, 22);
            let p = &truth.points[i];
            let step = truth.predict(ram, copy, gpu, t).unwrap().step_s;
            let s = Sample {
                steps: 4,
                step_s: 4.0 * step,
                ram_s: 4.0 * ram as f64 / 1e9 / p.ram_side,
                ram_bytes: 4 * ram,
                copy_s: 4.0 * copy as f64 / 1e9 / p.pcie,
                copy_bytes: 4 * copy,
                gpu_ffn: gpu,
            };
            (t, s)
        };
        let samples = [sample(8.0, 1), sample(1.0, 0)];
        let got = Calibration::measured("k".into(), &samples, &Calibration::default()).unwrap();
        for (ram, copy, gpu, t) in [(41, 0, 11, 1.0), (25, 15, 27, 8.0), (30, 8, 22, 4.0)] {
            let f = |c: &Calibration| c.predict(ram * LAYER, copy * LAYER, gpu, t).unwrap().step_s;
            assert!((f(&got) / f(&truth) - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn missing_measurements_keep_the_default() {
        let s = Sample {
            steps: 1,
            step_s: 0.05,
            ..Sample::default()
        };
        let c = Calibration::measured("k".into(), &[(8.0, s)], &Calibration::default()).unwrap();
        assert_eq!((c.points[0].ram_side, c.points[0].pcie), (40.5, 10.8));
        assert!(Calibration::measured("k".into(), &[], &Calibration::default()).is_err());
    }

    #[test]
    fn saves_and_ignores_other_machines() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a").join("c.json");
        let c = Calibration {
            key: "gpu".into(),
            ..Calibration::default()
        };
        c.save(&p).unwrap();
        assert_eq!(Calibration::load(&p, "gpu"), Some(c));
        assert_eq!(Calibration::load(&p, "other"), None);
        std::fs::write(&p, "{").unwrap();
        assert_eq!(Calibration::load(&p, "gpu"), None);
    }
}

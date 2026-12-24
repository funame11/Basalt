//! 実測値によるコストモデルの補正と、その保存。

use crate::cost::{CostError, Prediction, Profile, Rates, Workload};
use densil_core::{Error, Result};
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
    /// 転送による遅れ。1 GB を送る間に、RAM 側の計算が何 GB 分遅れるか。
    ///
    /// T が小さいと RAM の帯域を取り合うので 1 に近づき、計算が律速になると 0 に近づく。
    #[serde(default)]
    pub drag: f64,
    /// RAM 側の計算と重ならない時間(秒)。FFN を GPU で計算する時間は含まない。
    pub serial_s: f64,
    /// GPU が FFN 1 層を計算する時間(秒)。RAM 側に渡さずに済む分を引くので、小さな層では負になる。
    pub gpu_ffn_s: f64,
    /// 転送する層があるときに、RAM 側の 1 層ごとに GPU が遅れる時間(秒)。
    ///
    /// RAM 側を待つ間に GPU の動作周波数が下がり、続く計算が遅くなる。
    #[serde(default)]
    pub lag_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    /// 測った条件(GPU 名、スレッド数など)。違う条件の値は使わない。
    pub key: String,
    pub points: Vec<Point>,
}

impl Calibration {
    /// 試験に使う値。実際の見込みには使わない。
    #[doc(hidden)]
    pub fn example() -> Self {
        let p = |tokens, ram_side, pcie, drag, serial_s| Point {
            tokens,
            ram_side,
            pcie,
            drag,
            serial_s,
            gpu_ffn_s: 0.0009 + 0.00004 * tokens,
            lag_s: 0.0,
        };
        Self {
            key: String::new(),
            points: vec![
                p(1.0, 52.0, 11.0, 0.8, 0.030),
                p(8.0, 48.0, 10.8, 0.6, 0.040),
                p(16.0, 24.0, 9.9, 0.1, 0.060),
                p(64.0, 7.0, 9.9, 0.0, 0.180),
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
        let p = self.at(tokens);
        let rates = Rates {
            tokens,
            ram_side: p.ram_side,
            pcie: p.pcie,
        };
        let streamed = streamed_bytes as f64 / GB;
        Workload {
            ram_gb: ram_bytes as f64 / GB + streamed * (1.0 + p.drag),
            serial_s: p.serial_s + f64::from(gpu_ffn) * p.gpu_ffn_s,
            efficiency: 1.0,
        }
        .with_streamed(rates, streamed)
        .map_err(wrap)
    }

    /// 点が 1 つ以上あり、T の順に並び、値がすべて正であることを確かめる。
    fn check(&self) -> Result<()> {
        let of = |f: fn(&Point) -> f64| {
            let v = self.points.iter().map(|p| Rates {
                tokens: p.tokens,
                ram_side: f(p),
                pcie: p.pcie,
            });
            Profile::new(v.collect()).map_err(wrap)
        };
        // drag は 0 でもよいので、ずらして確かめる
        of(|p| p.ram_side)
            .and(of(|p| p.serial_s))
            .and(of(|p| p.drag + 1e-9))
            .map(|_| ())
    }

    /// T トークンでの係数。測った点の間は、1 トークンあたりの時間を直線で補間する。
    pub fn at(&self, tokens: f64) -> Point {
        let v = &self.points;
        let i = v
            .partition_point(|p| p.tokens < tokens)
            .clamp(1, v.len().max(2) - 1);
        let (a, b) = match (v.get(i - 1), v.get(i)) {
            (Some(a), Some(b)) => (a, b),
            _ => return Point { tokens, ..v[0] },
        };
        let w = ((tokens - a.tokens) / (b.tokens - a.tokens)).clamp(0.0, 1.0);
        // 帯域は、同じ量を処理する時間(逆数)で補間する
        let time = |f: fn(&Point) -> f64| 1.0 / ((1.0 - w) / f(a) + w / f(b));
        Point {
            tokens,
            ram_side: time(|p| p.ram_side),
            pcie: time(|p| p.pcie),
            drag: a.drag + w * (b.drag - a.drag),
            serial_s: a.serial_s + w * (b.serial_s - a.serial_s),
            gpu_ffn_s: a.gpu_ffn_s + w * (b.gpu_ffn_s - a.gpu_ffn_s),
            lag_s: a.lag_s + w * (b.lag_s - a.lag_s),
        }
    }

    /// 転送が少ない配置と多い配置の実測から、係数を求める。実測がない分は、元の値を残す。
    ///
    /// 転送待ちは、直列時間に混ざる。多いほうでも、転送が律速にならない範囲で測ること。
    pub fn measured(key: String, samples: &[(f64, [Sample; 2])], base: &Self) -> Result<Self> {
        let mut points = Vec::new();
        for (tokens, both) in samples {
            if both.iter().any(|s| s.steps == 0) {
                continue;
            }
            let old = base.at(*tokens);
            let each = |s: &Sample, x: f64| x / s.steps as f64;
            let gb = |s: &Sample, b: u64| each(s, b as f64 / 1e9);
            let [a, b] = both;
            let (ram, sent) = (
                [gb(a, a.ram_bytes), gb(b, b.ram_bytes)],
                [gb(a, a.copy_bytes), gb(b, b.copy_bytes)],
            );
            let time = [each(a, a.ram_s), each(b, b.ram_s)];
            // time = (ram + drag * sent) / ram_side を 2 点で解く
            let q = time[0] / time[1].max(1e-9);
            let slope = sent[0] - q * sent[1];
            let drag = match (q * ram[1] - ram[0]) / slope {
                d if time[1] > 0.0 && slope.abs() > 1e-3 => d.clamp(0.0, 1.5),
                _ => old.drag,
            };
            let total = time[0] + time[1];
            let copy_s = a.copy_s + b.copy_s;
            let serial =
                both.map(|s| each(&s, s.step_s - s.ram_s) - f64::from(s.gpu_ffn) * old.gpu_ffn_s);
            points.push(Point {
                tokens: *tokens,
                ram_side: match total {
                    0.0 => old.ram_side,
                    t => (ram[0] + ram[1] + drag * (sent[0] + sent[1])) / t,
                },
                pcie: match copy_s {
                    0.0 => old.pcie,
                    t => (a.copy_bytes + b.copy_bytes) as f64 / 1e9 / t,
                },
                drag,
                // 転送待ちは時間を延ばすだけなので、短いほうが実際に近い
                serial_s: serial[0].min(serial[1]).max(1e-4),
                gpu_ffn_s: old.gpu_ffn_s,
                // 直列時間に含まれている
                lag_s: 0.0,
            });
        }
        points.sort_by(|a, b| a.tokens.total_cmp(&b.tokens));
        let c = Self { key, points };
        c.check()?;
        Ok(c)
    }

    /// 測った値を置くファイル。モデルごとに分ける。
    pub fn path(model: &str) -> Option<PathBuf> {
        Some(folder()?.join(format!("calibration-{model}.json")))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        write(path, self)
    }

    /// 同じ条件で測った値があれば読む。壊れている場合や条件が違う場合は `None`。
    pub fn load(path: &Path, key: &str) -> Option<Self> {
        let c: Self = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        (c.key == key && c.check().is_ok()).then_some(c)
    }
}

fn write(path: &Path, value: &impl Serialize) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| Error::io(d.display(), e))?;
    }
    let s = serde_json::to_vec_pretty(value).map_err(|e| Error::invalid(e.to_string()))?;
    std::fs::write(path, s).map_err(|e| Error::io(path.display(), e))
}

/// 動かしながら直した係数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Learned {
    /// 直し始めたときの係数。測り直して変わったら、学んだ値は使わない。
    pub base: Calibration,
    pub now: Calibration,
}

impl Learned {
    pub fn path(model: &str) -> Option<PathBuf> {
        Some(folder()?.join(format!("learned-{model}.json")))
    }

    /// もとの係数からかけ離れた値は、ほかのアプリなどの影響と見なして保存しない。保存したら `true`。
    pub fn save(&self, path: &Path) -> Result<bool> {
        let near = |a: f64, b: f64| (0.4..=2.5).contains(&(a / b));
        let same = |(a, b): (&Point, &Point)| {
            near(a.ram_side, b.ram_side) && near(a.pcie, b.pcie) && near(a.serial_s, b.serial_s)
        };
        let good = self.now.points.iter().zip(&self.base.points).all(same);
        if good {
            write(path, self)?;
        }
        Ok(good)
    }

    /// `base` から直した値があれば読む。
    pub fn load(path: &Path, base: &Calibration) -> Option<Calibration> {
        let l: Self = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        (l.base == *base && l.now.check().is_ok()).then_some(l.now)
    }
}

/// 測った値と設定の保存先。`DENSIL_CACHE` で変えられる。
pub fn folder() -> Option<PathBuf> {
    let dir = |k| std::env::var_os(k).map(PathBuf::from);
    dir("DENSIL_CACHE")
        .or_else(|| Some(dir("LOCALAPPDATA")?.join("densil")))
        .or_else(|| Some(dir("XDG_CACHE_HOME")?.join("densil")))
        .or_else(|| Some(dir("HOME")?.join(".cache").join("densil")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYER: u64 = 207_200_000;

    /// 真の係数から作った実測値を与えると、別の配置の時間も当てられる。
    #[test]
    fn calibration_recovers_the_machine() {
        let p = |tokens, ram_side, pcie, drag, serial_s| Point {
            tokens,
            ram_side,
            pcie,
            drag,
            serial_s,
            gpu_ffn_s: Calibration::example().at(tokens).gpu_ffn_s,
            lag_s: 0.0,
        };
        let truth = Calibration {
            key: String::new(),
            points: vec![
                p(1.0, 52.0, 12.0, 0.8, 0.030),
                p(8.0, 44.0, 11.0, 0.3, 0.045),
            ],
        };
        let sample = |t: f64, i: usize, streamed: u64| {
            let (ram, copy, gpu) = (
                (42 - streamed) * LAYER,
                streamed * LAYER,
                10 + streamed as u32,
            );
            let p = &truth.points[i];
            let step = truth.predict(ram, copy, gpu, t).unwrap().step_s;
            Sample {
                steps: 4,
                step_s: 4.0 * step,
                ram_s: 4.0 * (ram as f64 + p.drag * copy as f64) / 1e9 / p.ram_side,
                ram_bytes: 4 * ram,
                copy_s: 4.0 * copy as f64 / 1e9 / p.pcie,
                copy_bytes: 4 * copy,
                gpu_ffn: gpu,
            }
        };
        let samples = [(8.0, 1), (1.0, 0)].map(|(t, i)| (t, [sample(t, i, 1), sample(t, i, 7)]));
        let got = Calibration::measured("k".into(), &samples, &Calibration::example()).unwrap();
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
        let c = Calibration::measured("k".into(), &[(8.0, [s; 2])], &Calibration::example());
        let (p, old) = (c.unwrap().points[0], Calibration::example().points[1]);
        assert_eq!(
            (p.ram_side, p.pcie, p.drag),
            (old.ram_side, old.pcie, old.drag)
        );
        assert!(Calibration::measured("k".into(), &[], &Calibration::example()).is_err());
    }

    /// もとの係数が同じときにだけ、学んだ値を使う。
    #[test]
    fn learned_values_belong_to_their_base() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("l.json");
        let base = Calibration::example();
        let slower = |by: f64| {
            let mut now = base.clone();
            now.points.iter_mut().for_each(|q| q.ram_side /= by);
            let base = base.clone();
            Learned { base, now }
        };
        let l = slower(1.3);
        assert!(l.save(&p).unwrap());
        assert_eq!(Learned::load(&p, &base), Some(l.now.clone()));
        assert_eq!(Learned::load(&p, &l.now), None);
        // かけ離れた値では、前の値を上書きしない
        assert!(!slower(4.0).save(&p).unwrap());
        assert_eq!(Learned::load(&p, &base), Some(l.now));
    }

    #[test]
    fn saves_and_ignores_other_machines() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a").join("c.json");
        let c = Calibration {
            key: "gpu".into(),
            ..Calibration::example()
        };
        c.save(&p).unwrap();
        assert_eq!(Calibration::load(&p, "gpu"), Some(c));
        assert_eq!(Calibration::load(&p, "other"), None);
        std::fs::write(&p, "{").unwrap();
        assert_eq!(Calibration::load(&p, "gpu"), None);
    }
}

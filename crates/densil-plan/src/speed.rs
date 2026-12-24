//! PC の速さと、それを使った 1 ステップの時間の見込み。
//!
//! GPU の時間は「層ごとの固定分 + 幅に比例する分 + 重みの数に比例する分」、RAM 側の時間は「重みの数に
//! 比例する分」で表す。係数は合成モデルで測る(`densil_sched::measure`)。モデルごとの違いは、形と
//! 量子化の形式だけから求める。

use crate::calibrate::{Calibration, Point, folder};
use crate::hardware::Fingerprint;
use densil_core::{
    DraftKind, Drafter, Encoding, Error, ModelConfig, Result, TensorKind, TensorRole,
};
use densil_format::dnst::{Draft, Entry, Index};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// 測る T。CPU は 8 トークン、GPU は 16 トークンずつ計算するので、その前後で時間が段になる。
pub const TOKENS: [u32; 10] = [1, 8, 9, 16, 17, 24, 25, 32, 33, 64];

/// 速さを測る、行列の形式。
pub const MEASURED: [Encoding; 19] = {
    use Encoding::*;
    [
        Q4K, Int4Group, Q6K, Q5K, Q80, Q2K, Q3K, Iq4Xs, Iq3S, Iq3Xxs, Iq2S, Iq2Xs, Iq2Xxs, Iq1M,
        Iq1S, Iq4Nl, Q20, Bf16, F16,
    ]
};

/// 1 回に T トークンを計算するときの速さ。時間は秒。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Speed {
    pub tokens: f64,
    /// すべてを GPU で計算する層の、固定分。
    pub layer_s: f64,
    /// RAM 側が FFN を計算する層の、受け渡しを含む固定分。
    pub handoff_s: f64,
    /// 正規化や活性化関数など、1 要素あたり。
    pub element_s: f64,
    /// 線形 Attention の固定分と、1 ヘッドあたり。
    pub linear_s: [f64; 2],
    /// GPU の行列積の、重み 1 個あたり。
    pub gpu: Vec<(Encoding, f64)>,
    /// RAM 側の計算の、層ごとの固定分。
    pub side_s: f64,
    /// RAM 側の行列積の、重み 1 個あたり。CPU と内蔵 GPU を合わせた値。
    pub ram: Vec<(Encoding, f64)>,
    /// 内蔵 GPU を使わないときの、RAM 側の時間の倍率。
    pub cpu_only: f64,
    /// PCIe の転送(GB/s)と、転送による遅れ([`Point::drag`]、[`Point::lag_s`])。
    pub pcie: f64,
    pub drag: f64,
    pub lag_s: f64,
}

/// T の順に並べた、PC の速さ。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Speeds {
    pub points: Vec<Speed>,
    /// 層の数によらず、1 ステップごとにかかる時間(秒)。
    pub step_s: f64,
}

/// 保存する内容。
#[derive(Serialize, Deserialize)]
struct Saved {
    fingerprint: Fingerprint,
    speeds: Speeds,
}

/// RAM 側で同じ計算になる形式の代表。並びが同じでも、番号を値に直す式が違えば、速さも違う。
pub fn ram_form(e: Encoding) -> Encoding {
    use Encoding::*;
    match e {
        Iq2Xxs | Iq2Xs | Iq2S => Iq2S,
        Iq1S | Iq1M => Iq1M,
        F32 | F16 | Bf16 | Q80 | Q50 | Q51 => Q80,
        Q40 | Q41 | Mxfp4 | Nvfp4 => Iq4Nl,
        same => same,
    }
}

/// GPU で速さがほぼ同じ形式の代表。古い形式と 4 ビットの小数は、測る時間を延ばさないよう、似た形式の値を使う。
fn gpu_form(e: Encoding) -> Encoding {
    use Encoding::*;
    match e {
        Q40 | Q41 | Mxfp4 | Nvfp4 => Iq4Nl,
        Q50 | Q51 => Q5K,
        same => same,
    }
}

/// GPU が処理する、重みと要素の数。
#[derive(Debug, Clone, Default)]
pub struct Work {
    pub weights: Vec<(Encoding, f64)>,
    pub elements: f64,
}

impl Work {
    fn add<'a>(&mut self, all: impl Iterator<Item = &'a Entry>) {
        let matrix = |t: &&Entry| t.rows > 1 && t.encoding != Encoding::F32;
        let count = |t: &Entry| (t.encoding, f64::from(t.rows) * f64::from(t.cols));
        self.weights.extend(all.filter(matrix).map(count));
    }

    /// 層 `l` の Attention。
    pub fn attention(i: &Index, l: u32) -> Self {
        let m = &i.model;
        let linear = m.linear.filter(|_| m.layers[l as usize].linear);
        let (q, kv) = m.widths(Some(l));
        let inner = linear.map_or(3 * q + 2 * kv, |c| 3 * c.width());
        let mut w = Self {
            weights: Vec::new(),
            elements: f64::from(3 * m.d_model + inner),
        };
        w.add(layer(i, l, false));
        w
    }

    /// 層 `l` の FFN。
    pub fn ffn(i: &Index, l: u32) -> Self {
        let mut w = Self {
            weights: Vec::new(),
            elements: f64::from(3 * i.model.d_ff),
        };
        w.add(layer(i, l, true));
        w
    }

    pub fn head(i: &Index) -> Self {
        let mut w = Self::default();
        w.add(i.pieces(TensorKind::Output, None));
        w
    }

    pub fn total(&self) -> f64 {
        self.weights.iter().map(|w| w.1).sum()
    }
}

fn layer(i: &Index, l: u32, ffn: bool) -> impl Iterator<Item = &Entry> {
    let is = move |k: &TensorKind| k.per_layer() && k.is_ffn_weight() == ffn;
    let names = TensorKind::ALL.into_iter().filter(is).map(move |kind| {
        let layer = Some(l);
        TensorRole { kind, layer }.name()
    });
    let names: Vec<String> = names.collect();
    i.tensors.iter().filter(move |t| names.contains(&t.name))
}

impl Speed {
    fn of(list: &[(Encoding, f64)], e: Encoding) -> f64 {
        let known = list.iter().find(|x| x.0 == e);
        // 一覧にない形式は、最も遅いものと同じと見なす
        known.map_or_else(|| list.iter().map(|x| x.1).fold(0.0, f64::max), |x| x.1)
    }

    /// GPU で `w` を計算する時間。
    pub fn gpu_s(&self, w: &Work) -> f64 {
        let each = |&(e, n): &(Encoding, f64)| n * Self::of(&self.gpu, gpu_form(e));
        w.weights.iter().map(each).sum::<f64>() + w.elements * self.element_s
    }

    /// RAM 側で、FFN 1 層の `w` を計算する時間。
    pub fn ram_s(&self, w: &Work, igpu: bool) -> f64 {
        let each = |&(e, n): &(Encoding, f64)| n * Self::of(&self.ram, ram_form(e));
        let all: f64 = w.weights.iter().map(each).sum();
        (self.side_s + all) * if igpu { 1.0 } else { self.cpu_only }
    }

    fn linear_layer_s(&self, m: &ModelConfig, l: usize) -> f64 {
        let c = m.linear.filter(|_| m.layers[l].linear);
        c.map_or(0.0, |c| {
            self.linear_s[0] + self.linear_s[1] * f64::from(c.heads)
        })
    }
}

impl Speeds {
    /// T トークンでの値。測った T の間では、多いほうを使う。
    fn at(&self, tokens: u32) -> &Speed {
        let t = f64::from(tokens);
        let i = self.points.partition_point(|p| p.tokens < t);
        &self.points[i.min(self.points.len() - 1)]
    }

    /// ドラフターが 1 回に候補を求める時間。DFlash-2 はブロック全体、MTP は 1 つ先まで。
    pub fn draft_s(&self, i: &Index, d: &Draft) -> f64 {
        let c = &d.config;
        let (t, out) = match c.kind {
            Drafter::Dflash2 => (c.block, c.block - 1),
            Drafter::Mtp | Drafter::Assistant => (1, 1),
        };
        let mut w = Work {
            elements: f64::from(c.n_layer * 3 * (2 * c.d_model + c.d_ff)),
            ..Work::default()
        };
        let table = |t: &&Entry| DraftKind::parse(&t.name).is_some_and(|k| k.0.in_ram());
        w.add(d.tensors.iter().filter(|t| !table(t)));
        let p = self.at(t);
        let layers = f64::from(c.n_layer) * p.layer_s;
        // 自分の出力ヘッドを持つものは、重みの中にもう入っている
        let head = match c.kind {
            Drafter::Assistant => 0.0,
            _ => self.at(out).gpu_s(&Work::head(i)),
        };
        self.step_s + p.gpu_s(&w) + layers + head
    }

    /// このモデルの、T ごとの係数。`ram` は、RAM 側で計算するときの FFN の全層の大きさ。
    pub fn calibration(&self, i: &Index, ram: u64, igpu: bool) -> Calibration {
        let m = &i.model;
        let n = m.n_layer();
        let ffn: Vec<Work> = (0..n).map(|l| Work::ffn(i, l)).collect();
        let attn: Vec<Work> = (0..n).map(|l| Work::attention(i, l)).collect();
        // 次のトークンを選ぶのは、1 か所として見込む
        let head = self.points[0].gpu_s(&Work::head(i));
        let layers = f64::from(n);
        let point = |p: &Speed| {
            let each = |(l, w): (usize, &Work)| p.gpu_s(w) + p.linear_layer_s(m, l);
            let attn: f64 = attn.iter().enumerate().map(each).sum();
            let gpu: f64 = ffn.iter().map(|w| p.gpu_s(w)).sum();
            let side: f64 = ffn.iter().map(|w| p.ram_s(w, igpu)).sum();
            Point {
                tokens: p.tokens,
                ram_side: ram as f64 / 1e9 / side.max(1e-9),
                pcie: p.pcie,
                drag: p.drag,
                serial_s: self.step_s + head + attn + layers * p.handoff_s,
                gpu_ffn_s: gpu / layers + p.layer_s - p.handoff_s,
                lag_s: p.lag_s,
            }
        };
        Calibration {
            key: String::new(),
            points: self.points.iter().map(point).collect(),
        }
    }
}

/// 測った PC の構成と一緒に保存した速さ。
pub enum Known {
    /// 使える。
    Same(Speeds),
    /// 構成が変わったので、測り直す。中身は変わったもの。
    Changed(Vec<&'static str>),
    None,
}

impl Speeds {
    /// 測る前と、測れなかったときに使う値。ふつうの PC を想定した、丸めた数から求める。
    pub fn standard(link: Option<(u32, u32)>) -> Self {
        // RAM と VRAM を読む速さ(1 秒あたりのバイト数)
        const RAM: f64 = 40e9;
        const VRAM: f64 = 200e9;
        let (generation, lanes) = link.unwrap_or((4, 8));
        // 1 レーンあたり、第 3 世代で約 1 GB/s。世代ごとに倍になる。実際に出るのは 8 割ほど
        let pcie = 0.8 * 2f64.powi(generation as i32 - 3) * f64::from(lanes);
        let point = |&t: &u32| {
            // CPU は 8、GPU は 16 トークンずつ計算する
            let (cpu, gpu) = (f64::from(t.div_ceil(8)), f64::from(t.div_ceil(16)));
            let bytes = |e: Encoding, ram: bool| {
                let n = match ram {
                    true => e.ram_bytes(1, 256),
                    false => e.bytes(1, 256),
                };
                n.unwrap_or(1024) as f64 / 256.0
            };
            let list = |ram: bool, time: &dyn Fn(f64) -> f64| {
                let all = MEASURED.iter().filter(|&&e| !ram || ram_form(e) == e);
                all.map(|&e| (e, time(bytes(e, ram)))).collect()
            };
            Speed {
                tokens: t.into(),
                layer_s: 1e-4 * gpu,
                handoff_s: 3e-4 * gpu,
                element_s: 5e-9 * gpu,
                linear_s: [0.0, 1e-5 * gpu],
                side_s: 0.0,
                gpu: list(false, &|b| (b / VRAM).max(2e-12 * gpu)),
                ram: list(true, &|b| (b / RAM).max(1.5e-11 * cpu)),
                cpu_only: 1.2,
                pcie,
                drag: if t <= 8 { 0.4 } else { 0.0 },
                lag_s: 0.0,
            }
        };
        Self {
            points: TOKENS.iter().map(point).collect(),
            step_s: 3e-4,
        }
    }

    fn check(&self) -> bool {
        let good = |x: f64| x.is_finite() && x >= 0.0;
        let ordered = self.points.windows(2).all(|w| w[0].tokens < w[1].tokens);
        let point = |p: &Speed| {
            let lists = p.gpu.iter().chain(&p.ram).map(|x| x.1);
            let rest = [
                p.side_s,
                p.layer_s,
                p.handoff_s,
                p.element_s,
                p.cpu_only,
                p.drag,
                p.lag_s,
            ];
            let all = lists.chain(rest).chain(p.linear_s);
            let full = !p.gpu.is_empty() && !p.ram.is_empty();
            full && p.pcie > 0.0 && p.pcie.is_finite() && all.into_iter().all(good)
        };
        !self.points.is_empty() && ordered && good(self.step_s) && self.points.iter().all(point)
    }

    /// `threads` は、利用者が指定した計算のスレッド数。CPU の速さが変わるので、分けて保存する。
    pub fn path(threads: u32) -> Option<PathBuf> {
        Some(folder()?.join(match threads {
            0 => "speed.json".into(),
            n => format!("speed-{n}-threads.json"),
        }))
    }

    pub fn save(&self, path: &Path, fingerprint: Fingerprint) -> Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d).map_err(|e| Error::io(d.display(), e))?;
        }
        let saved = Saved {
            fingerprint,
            speeds: self.clone(),
        };
        let s = serde_json::to_vec(&saved).map_err(|e| Error::invalid(e.to_string()))?;
        std::fs::write(path, s).map_err(|e| Error::io(path.display(), e))
    }

    pub fn load(path: &Path, now: &Fingerprint) -> Known {
        let read = || serde_json::from_slice::<Saved>(&std::fs::read(path).ok()?).ok();
        match read() {
            Some(s) if s.speeds.check() => match now.changes(&s.fingerprint) {
                c if c.is_empty() => Known::Same(s.speeds),
                c => Known::Changed(c),
            },
            _ => Known::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::tests::pc;

    fn folder() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    /// 同じ PC では、保存した速さをそのまま使う。構成が変わったら、理由を付けて測り直す。
    #[test]
    fn saved_speeds_belong_to_one_pc() {
        let dir = folder();
        let path = dir.path().join("cache").join("speed.json");
        let speeds = Speeds::standard(Some((4, 8)));
        let now = pc().fingerprint();
        assert!(matches!(Speeds::load(&path, &now), Known::None));
        speeds.save(&path, now.clone()).unwrap();
        let Known::Same(s) = Speeds::load(&path, &now) else {
            panic!("not loaded");
        };
        assert_eq!(s, speeds);
        let mut other = pc();
        other.cpu.name = "CPU B".into();
        let Known::Changed(what) = Speeds::load(&path, &other.fingerprint()) else {
            panic!("the change was missed");
        };
        assert_eq!(what, ["the CPU"]);
    }

    /// 壊れたファイルや、ありえない値は使わない。
    #[test]
    fn broken_speeds_are_measured_again() {
        let dir = folder();
        let path = dir.path().join("speed.json");
        let now = pc().fingerprint();
        let none = || matches!(Speeds::load(&path, &now), Known::None);
        std::fs::write(&path, b"{").unwrap();
        assert!(none());
        let bad: [fn(&mut Speeds); 5] = [
            |s| s.points.clear(),
            |s| s.points.swap(0, 1),
            |s| s.points[3].pcie = 0.0,
            |s| s.points[2].ram[0].1 = -1.0,
            |s| s.points[0].gpu.clear(),
        ];
        for change in bad {
            let mut s = Speeds::standard(None);
            change(&mut s);
            s.save(&path, now.clone()).unwrap();
            assert!(none());
        }
    }

    /// 標準の値でも、すべての形式の速さが決まる。大きい形式ほど遅い。
    #[test]
    fn standard_speeds_cover_every_format() {
        for link in [None, Some((3, 4)), Some((4, 8)), Some((5, 16))] {
            let s = Speeds::standard(link);
            assert!(s.check());
            for p in &s.points {
                for e in MEASURED {
                    assert!(p.gpu.iter().any(|x| x.0 == e));
                    assert!(p.ram.iter().any(|x| x.0 == ram_form(e)));
                }
            }
            let one = &s.points[0];
            let gpu = |e| Speed::of(&one.gpu, e);
            assert!(gpu(Encoding::Q80) > gpu(Encoding::Q4K));
        }
        let pcie = |l| Speeds::standard(Some(l)).points[0].pcie;
        assert!((pcie((4, 8)) / pcie((3, 8)) - 2.0).abs() < 1e-9);
    }
}

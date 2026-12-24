//! 手元にない PC で、自動の選び方が総当たりの最良に近いことを確かめる。
//!
//! 速さは見込みなので、本物の PC での速さを示すものではない。

use crate::measure::{Layer, synthetic};
use crate::runtime::{Basis, Forecast, Options, Source, View};
use densil_core::{DraftConfig, DraftKind, Drafter, Encoding};
use densil_format::dnst::{Blob, Draft, Entry, Index};
use densil_plan::machine::Gpu;
use densil_plan::{Machine, Place, Speeds};

struct Pc {
    name: &'static str,
    /// GiB
    vram: u64,
    ram: u64,
    /// PCIe の世代とレーン数。
    link: (u32, u32),
    /// RAM と VRAM の帯域(GB/s)。
    ram_speed: f64,
    vram_speed: f64,
    /// 内蔵 GPU を使わないときの、RAM 側の時間の倍率。
    cpu_only: f64,
}

const fn pc(
    name: &'static str,
    (vram, ram): (u64, u64),
    link: (u32, u32),
    (ram_speed, vram_speed): (f64, f64),
    cpu_only: f64,
) -> Pc {
    Pc {
        name,
        vram,
        ram,
        link,
        ram_speed,
        vram_speed,
        cpu_only,
    }
}

const PCS: [Pc; 12] = [
    pc("6 GB, DDR4", (6, 32), (4, 8), (35.0, 330.0), 1.1),
    pc("8 GB, DDR5", (8, 32), (4, 8), (60.0, 250.0), 1.25),
    pc("8 GB, RAM 16 GB", (8, 16), (3, 16), (35.0, 400.0), 1.0),
    pc("8 GB, slow iGPU", (8, 32), (4, 8), (60.0, 250.0), 0.8),
    pc("8 GB, PCIe 3 x4", (8, 64), (3, 4), (45.0, 400.0), 1.0),
    pc("10 GB, DDR4", (10, 32), (4, 16), (40.0, 700.0), 1.0),
    pc("12 GB, DDR4", (12, 32), (4, 16), (40.0, 350.0), 1.0),
    pc("12 GB, DDR5", (12, 64), (4, 16), (75.0, 480.0), 1.05),
    pc("16 GB, DDR5", (16, 32), (4, 8), (65.0, 280.0), 1.1),
    pc("16 GB, PCIe 5", (16, 64), (5, 16), (80.0, 900.0), 1.05),
    pc("24 GB, DDR4", (24, 64), (4, 16), (45.0, 900.0), 1.0),
    pc("24 GB, DDR5", (24, 64), (4, 16), (80.0, 950.0), 1.0),
];

impl Pc {
    fn machine(&self) -> Machine {
        Machine {
            gpu: Some(Gpu {
                name: format!("virtual {}", self.name),
                uuid: String::new(),
                driver: String::new(),
                link: Some(self.link),
                vram_total: self.vram << 30,
                vram_available: (self.vram << 30) - (300 << 20),
            }),
            ram_total: self.ram << 30,
            ram_available: (self.ram - 6) << 30,
        }
    }

    fn speeds(&self) -> Speeds {
        let mut s = Speeds::standard(Some(self.link));
        for p in &mut s.points {
            // 標準の値は、RAM が 40 GB/s、VRAM が 200 GB/s
            p.ram.iter_mut().for_each(|x| x.1 *= 40.0 / self.ram_speed);
            let gpu = 200.0 / self.vram_speed;
            p.gpu.iter_mut().for_each(|x| x.1 *= gpu);
            (p.layer_s, p.element_s) = (p.layer_s * gpu, p.element_s * gpu);
            p.cpu_only = self.cpu_only;
        }
        s
    }
}

fn draft(i: &Index, config: DraftConfig) -> Draft {
    let own = DraftKind::ALL.into_iter();
    let own = own.filter(|k| k.0.is_in(config.kind));
    let mut tensors = Vec::new();
    for (k, stem) in own {
        let layers = if k.per_layer() { config.n_layer } else { 1 };
        for l in 0..layers {
            let (rows, cols) = config.shape(k, Some(l), i.model.d_model);
            let encoding = match k.is_matrix() {
                true => Encoding::Q4K,
                false => Encoding::F32,
            };
            let len = encoding.bytes(rows as usize, cols as usize).unwrap() as u64;
            tensors.push(Entry {
                name: match k.per_layer() {
                    true => format!("blk.{l}.{stem}"),
                    false => stem.into(),
                },
                encoding,
                first_row: 0,
                rows,
                cols,
                blob: Blob {
                    offset: 0,
                    len,
                    blake3: String::new(),
                },
                factor: None,
                from: Vec::new(),
            });
        }
    }
    let d = Draft { config, tensors };
    d.check(&i.model).unwrap();
    d
}

/// 線形 Attention を含み、ドラフターを 2 種類持つモデル。
fn model(d: u32, ff: u32, layers: u32, formats: &[Encoding]) -> Index {
    let all: Vec<Layer> = (0..layers as usize)
        .map(|l| Layer {
            place: Place::Ram,
            ffn: formats[l % formats.len()],
            linear: l % 4 != 3,
        })
        .collect();
    let mut i = synthetic(d, ff, &all);
    i.model.context = 32768;
    i.mtp = Some(draft(&i, DraftConfig::mtp(&i.model)));
    let config = DraftConfig {
        kind: Drafter::Dflash2,
        n_layer: 5,
        d_model: d,
        d_ff: ff,
        n_head: d / 128,
        n_kv_head: d / 512,
        head_dim: 128,
        vocab: i.model.vocab,
        block: 16,
        top_k: 16,
        rank: 256,
        conv_kernel: 3,
        conv_group: 16,
        window: 2048,
        mask_token: 0,
        rope_theta: 1e6,
        norm_eps: 1e-6,
        target_layers: vec![layers / 4, layers / 2, layers - 2],
        ..DraftConfig::default()
    };
    i.draft = Some(draft(&i, config));
    i
}

/// 自動の見込みと、手で選べる組み合わせの最良。載らなければ `None`。
fn compare(p: &Pc, i: &Index, parallel: u32, every: usize) -> Option<(f64, f64)> {
    let (machine, speeds) = (p.machine(), p.speeds());
    let view = |aim| View {
        machine: &machine,
        speeds: &speeds,
        basis: Basis::Standard,
        aim,
    };
    let o = Options {
        parallel,
        context: 4096,
        ..Options::default()
    };
    let auto = Forecast::choose(&view(None), i, None, &o);
    let mut sources = vec![Source::None];
    sources.extend(i.drafters().map(Source::Drafter));
    let counts = (0..=i.model.n_layer()).step_by(every).map(Some);
    let mut best: Option<f64> = None;
    for source in sources {
        for no_igpu in [false, true] {
            for streamed in counts.clone().chain([None]) {
                for aim in [1.0, 8.0, 16.0] {
                    let o = Options {
                        no_igpu,
                        streamed,
                        ..o.clone()
                    };
                    // 載らない組み合わせは飛ばす
                    if let Ok(Some(f)) = Forecast::with(&view(Some(aim)), i, source, &o) {
                        best = Some(best.map_or(f.worth(), |b| b.max(f.worth())));
                    }
                }
            }
        }
    }
    let Ok(auto) = auto else {
        assert!(best.is_none(), "{}: 動く設定があるのに選べない", p.name);
        return None;
    };
    Some((auto.worth(), best.expect("自動で選べた")))
}

#[test]
fn choices_are_close_to_the_best_on_virtual_pcs() {
    let q4 = model(5120, 17920, 64, &[Encoding::Q4K]);
    let small = model(4096, 12288, 40, &[Encoding::Q5K]);
    let run = |p: &'static Pc| {
        let mut ran = 0;
        for (name, i) in [("27B", &q4), ("14B", &small)] {
            for parallel in [1, 4, 8] {
                let Some((auto, best)) = compare(p, i, parallel, 8) else {
                    continue;
                };
                println!("{} {name} x{parallel}: {auto:.1} / {best:.1}", p.name);
                let r = auto / best;
                assert!(r > 0.95, "{} {name} {parallel} 件: {r:.3}", p.name);
                ran += 1;
            }
        }
        assert!(ran >= 3, "{}: 動くモデルがない", p.name);
    };
    std::thread::scope(|s| PCS.iter().for_each(|p| drop(s.spawn(|| run(p)))));
}

/// 層ごとに形式が違うモデルは、配置を探すのに時間がかかるので、少ない組で確かめる。
#[test]
fn mixed_formats_are_close_to_the_best_too() {
    use Encoding::*;
    let i = model(5120, 17920, 64, &[Iq3S, Iq2S, Iq3S, Q2K, Iq4Xs]);
    let run = |p: &'static Pc| {
        let (auto, best) = compare(p, &i, 1, 16).unwrap();
        println!("{}: {auto:.1} / {best:.1}", p.name);
        assert!(auto / best > 0.95, "{}: {auto:.2} / {best:.2}", p.name);
    };
    let some = [&PCS[1], &PCS[6]];
    std::thread::scope(|s| some.iter().for_each(|p| drop(s.spawn(|| run(p)))));
}

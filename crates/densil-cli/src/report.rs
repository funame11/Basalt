//! 利用者が自分の意思で共有するための、測定結果のファイル。
//!
//! 名前、ファイルの場所、機器の固有の番号は書かない。送ることもしない。

use densil_core::{Error, Result};
use densil_plan::hardware::Hardware;
use densil_plan::speed::Known;
use densil_plan::{Machine, Place, Speeds};
use densil_sched::Forecast;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

fn pc(h: &Hardware) -> Value {
    let gib = |b: u64| (b as f64 / f64::from(1 << 30)).round();
    json!({
        "os": std::env::consts::OS,
        "gpu": h.gpu.as_ref().map(|g| json!({
            "name": g.name,
            "vram_gib": gib(g.vram_total),
            "driver": g.driver,
            "pcie": g.link.map(|(generation, lanes)| json!({"generation": generation, "lanes": lanes})),
        })),
        "cpu": {"name": h.cpu.name, "cores": h.cpu.cores, "threads": h.cpu.threads},
        "ram_gib": gib(h.ram_total),
        "integrated_gpu": h.igpu,
        "power": format!("{:?}", h.power).to_lowercase(),
    })
}

/// モデルの形と、配置の見込み。モデルの名前は書かない。
fn model(f: &Forecast) -> Value {
    let (p, s) = (&f.plan, &f.sizes);
    let mut sizes = BTreeMap::new();
    for l in &s.ffn {
        *sizes.entry(l.native >> 20).or_insert(0u32) += 1;
    }
    json!({
        "layers": p.layers.len(),
        "ffn_mib_per_layer": sizes.iter().map(|(mib, n)| json!([mib, n])).collect::<Vec<_>>(),
        "requests": f.shape.sequences,
        "drafter": f.drafter.map(|d| format!("{d:?}").to_lowercase()),
        "in_vram": p.count(Place::Resident),
        "streamed": p.count(Place::Streamed),
        "in_ram": p.count(Place::Ram),
        "basis": format!("{:?}", f.basis).to_lowercase(),
        "step_tokens": f.tokens,
        "step_ms": p.predicted.step_s * 1e3,
        "tokens_per_s_one_request": f.speed(),
    })
}

fn build(h: &Hardware, speeds: Option<&Speeds>, f: Option<&Forecast>) -> Value {
    json!({
        "densil": env!("CARGO_PKG_VERSION"),
        "pc": pc(h),
        "speeds": speeds,
        "model": f.map(model),
    })
}

pub fn write(m: &Machine, threads: u32, f: Option<&Forecast>, path: &Path) -> Result<()> {
    let h = m.hardware()?;
    let known = Speeds::path(threads).map(|p| Speeds::load(&p, &h.fingerprint()));
    let speeds = match &known {
        Some(Known::Same(s)) => Some(s),
        _ => None,
    };
    let v = serde_json::to_vec_pretty(&build(&h, speeds, f));
    let v = v.map_err(|e| Error::invalid(e.to_string()))?;
    std::fs::write(path, v).map_err(|e| Error::io(path.display(), e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use densil_plan::hardware::{Cpu, Power};
    use densil_plan::machine::Gpu;

    /// 固有の番号は書かない。
    #[test]
    fn reports_hold_nothing_personal() {
        let h = Hardware {
            gpu: Some(Gpu {
                name: "GPU A".into(),
                uuid: "GPU-1234-secret".into(),
                driver: "600.1".into(),
                link: Some((4, 8)),
                vram_total: 8 << 30,
                vram_available: 7 << 30,
            }),
            cpu: Cpu {
                name: "CPU A".into(),
                cores: 8,
                threads: 16,
            },
            ram_total: (32 << 30) - 12345,
            igpu: None,
            power: Power::Plugged,
        };
        let v = build(&h, Some(&Speeds::standard(None)), None);
        let text = v.to_string();
        assert!(!text.contains("secret"), "{text}");
        assert_eq!(v["pc"]["ram_gib"], 32.0);
        assert_eq!(v["pc"]["gpu"]["pcie"]["lanes"], 8);
        assert!(v["speeds"]["points"].as_array().unwrap().len() > 1);
    }
}

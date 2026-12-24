//! 環境と配置計画の表示。

use crate::open::{Settings, start};
use crate::{measure, report};
use densil_core::{Result, pick, say, tr};
use densil_plan::hardware::{Hardware, Power};
use densil_plan::{Machine, Place, Region, Reserve, machine};
use densil_sched::{Basis, Config, Prepared, Timing};
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct Doctor {
    /// Load the .dnst file too, and show where it will be placed
    model: Option<PathBuf>,
    #[command(flatten)]
    settings: Settings,
    /// Requests to run at once
    #[arg(short, long, default_value_t = 1)]
    parallel: u32,
    /// Measure this PC's speed again and save the result. No model is needed
    #[arg(long)]
    measure: bool,
    /// Write this PC's hardware and measured speeds to a JSON file you can share. It holds no names, paths or serial numbers
    #[arg(long, value_name = "FILE")]
    report: Option<PathBuf>,
    /// Load the model, measure its speed on this PC and save the result
    #[arg(long, requires = "model")]
    calibrate: bool,
}

fn mib(b: u64) -> String {
    format!("{} MiB", b >> 20)
}

pub fn doctor(a: Doctor) -> Result<()> {
    let options = a.settings.options(a.parallel);
    let machine = Machine::detect(options.gpu.as_deref())?;
    hardware(&machine)?;
    say!(
        "RAM       {} ({} available now)",
        "RAM       {}(いま使えるのは {})",
        mib(machine.ram_total),
        mib(machine.ram_available)
    );
    let r = Reserve::default();
    say!(
        "Headroom  VRAM {}, RAM {}",
        "余裕枠    VRAM {}、RAM {}",
        mib(r.vram),
        mib(r.ram)
    );
    if a.measure {
        measure::run(&machine, options.threads, true)?;
    }
    let p = match &a.model {
        Some(model) => Some(Prepared::on(machine.clone(), model, &options)?),
        None => None,
    };
    p.iter().for_each(show);
    if let Some(path) = &a.report {
        report::write(&machine, options.threads, p.as_deref(), path)?;
        say!(
            "Report    written to {}. Nothing was sent anywhere",
            "報告      {} に書きました。どこへも送っていません",
            path.display()
        );
    }
    let Some(p) = p else {
        return Ok(());
    };
    if a.calibrate {
        let mut r = start(p, Config::default())?;
        let i = r.engine.info()?;
        say!(
            "\nCPU {} threads ({}), integrated GPU {}, PCIe {}",
            "\nCPU {} スレッド({})、内蔵 GPU {}、PCIe {}",
            i.threads,
            if i.avx_vnni { "AVX-VNNI" } else { "AVX2" },
            if i.igpu.is_empty() {
                tr!("none ({})", "なし({})", i.note)
            } else {
                i.igpu
            },
            // 送る重みがなければ、エンジンは測らない
            if i.pcie_peak > 0.0 {
                format!("{:.1} GB/s", i.pcie_peak / 1e9)
            } else {
                pick("not used", "使わない").into()
            }
        );
        say!(
            "VRAM allocated: {} (planned {})",
            "VRAM の確保 {}(計画 {})",
            mib(i.vram_used),
            mib(r.prepared.plan.vram.total())
        );
        say!(
            "Prediction from the saved values:",
            "保存済みの係数による予測:"
        );
        timings(&r.verify(&[1, 8, 64])?);
        say!(
            "Prediction from the new measurements:",
            "測り直した係数による予測:"
        );
        timings(&r.calibrate()?);
        say!(
            "From the next start, the layers are placed using the new measurements",
            "次の起動から、測った係数で配置を決めます"
        );
    }
    Ok(())
}

fn hardware(m: &Machine) -> Result<()> {
    let h = Hardware::detect(m.gpu.as_ref(), m.ram_total)?;
    match &m.gpu {
        Some(g) => {
            say!(
                "GPU       {}, VRAM {} ({} available now)",
                "GPU       {}、VRAM {}(いま使えるのは {})",
                g.name,
                mib(g.vram_total),
                mib(g.vram_available)
            );
            let unknown = pick("unknown", "不明");
            let driver = match g.driver.as_str() {
                "" => unknown,
                d => d,
            };
            let link = g.link.map_or(unknown.into(), |(gen_, lanes)| {
                tr!("PCIe {gen_}.0 x{lanes}", "PCIe {gen_}.0 x{lanes}")
            });
            say!(
                "          driver {driver}, {link}",
                "          ドライバ {driver}、{link}"
            );
        }
        None => say!(
            "GPU       no NVIDIA GPU found",
            "GPU       NVIDIA の GPU が見つかりません"
        ),
    }
    let all = machine::gpus()?;
    if all.len() > 1 {
        for (i, g) in all.iter().enumerate() {
            let used = m.gpu.as_ref().is_some_and(|u| u.is(g));
            let mark = if used { "*" } else { " " };
            println!(
                "        {mark} {}: {}, {}",
                i + 1,
                g.name,
                mib(g.vram_total)
            );
        }
    }
    say!(
        "CPU       {} ({} cores, {} threads)",
        "CPU       {}({} コア、{} スレッド)",
        h.cpu.name,
        h.cpu.cores,
        h.cpu.threads
    );
    say!(
        "iGPU      {}",
        "内蔵 GPU  {}",
        h.igpu
            .as_deref()
            .unwrap_or(pick("no Intel GPU found", "Intel の GPU が見つかりません"))
    );
    say!(
        "Power     {}",
        "電源      {}",
        match h.power {
            Power::Plugged => pick("plugged in", "接続中"),
            Power::Battery => pick("on battery (slower)", "電池で動作中(遅くなります)"),
            Power::Unknown => pick("unknown", "不明"),
        }
    );
    Ok(())
}

fn timings(v: &[Timing]) {
    say!(
        "  T    Predicted  Measured (min-max)     Error",
        "  T    予測      実測(最小〜最大)       誤差"
    );
    for t in v {
        let [m, lo, hi] = t.measured_s.map(|s| s * 1e3);
        let p = t.predicted_s * 1e3;
        say!(
            "  {:<3} {p:6.0} ms {m:6.0} ms ({lo:.0}-{hi:.0})  {:+6.1}%",
            "  {:<3} {p:6.0} ms {m:6.0} ms({lo:.0}〜{hi:.0})  {:+6.1}%",
            t.tokens,
            (p / m - 1.0) * 100.0
        );
    }
}

fn show(p: &Prepared) {
    let (plan, m) = (&p.plan, &p.file.index.model);
    say!(
        "\nModel     {} ({} layers, context of {} tokens)",
        "\nモデル    {}({} 層、コンテキスト {} トークン)",
        p.file.index.name,
        m.n_layer(),
        p.shape.context
    );
    let region = match plan.region {
        Region::AllInVram => pick("everything stays in VRAM", "すべて VRAM に常駐"),
        Region::Offload => pick("part of the FFN is in RAM", "FFN の一部を RAM に置く"),
        Region::LowVram => pick(
            "part of attention is in RAM too",
            "Attention の一部も RAM に置く",
        ),
    };
    say!(
        "Placement {region} (ρ = {:.2}, ρ_tier2 = {:.2})",
        "配置      {region}(ρ = {:.2}、ρ_tier2 = {:.2})",
        plan.rho,
        plan.rho_tier2
    );
    let v = &plan.vram;
    println!("VRAM      {} / {}", mib(v.total()), mib(plan.budget.vram));
    say!(
        "  Tier 0  KV cache and working memory {}, transfers {}",
        "  Tier 0  KV と作業領域 {}、転送用 {}",
        mib(v.kv_and_work),
        mib(v.ring)
    );
    say!(
        "  Tier 1  drafter {}",
        "  Tier 1  ドラフター {}",
        mib(v.draft)
    );
    say!(
        "  Tier 2  attention and output head {}",
        "  Tier 2  Attention と出力ヘッド {}",
        mib(v.tier2)
    );
    say!(
        "  Tier 3  FFN layers that stay in VRAM: {} ({})",
        "  Tier 3  常駐する FFN {} 層 {}",
        plan.count(Place::Resident),
        mib(v.tier3)
    );
    let ram = &plan.ram;
    println!("RAM       {} / {}", mib(ram.total()), mib(plan.budget.ram));
    say!(
        "  FFN layers to stream: {} ({}, pinned memory)",
        "  転送する FFN {} 層 {}(固定メモリ)",
        plan.count(Place::Streamed),
        mib(ram.pinned)
    );
    say!(
        "  FFN layers for the CPU and integrated GPU: {} ({})",
        "  CPU と内蔵 GPU の FFN {} 層 {}",
        plan.count(Place::Ram),
        mib(ram.shared)
    );
    if ram.attn > 0 {
        say!(
            "  attention layers to stream: {} ({}, pinned memory)",
            "  転送する Attention {} 層 {}(固定メモリ)",
            plan.attn_in_ram(),
            mib(ram.attn)
        );
    }
    if ram.states > 0 {
        say!(
            "  saved linear attention states: {} ({})",
            "  使い回す線形 Attention の状態 {} 個 {}",
            plan.saved_states,
            mib(ram.states)
        );
    }
    say!(
        "  input embeddings and candidate table {}",
        "  入力の埋め込みと候補選択表 {}",
        mib(ram.embedding)
    );
    let s = &p.shape;
    say!(
        "KV        requests at once: {}, up to {} tokens in total ({} global and {} local blocks)",
        "KV        同時 {} 件、合計 {} トークンまで(グローバル {}、ローカル {} ブロック)",
        s.sequences,
        s.global_blocks * 256,
        s.global_blocks,
        s.local_blocks
    );
    say!(
        "Estimate  {:.0} ms for a step of {} tokens ({})",
        "予測      {1} トークンのステップ {0:.0} ms({2})",
        plan.predicted.step_s * 1e3,
        p.tokens,
        match p.basis {
            Basis::Learned => pick(
                "corrected while running before",
                "前に動かしたときに直した係数",
            ),
            Basis::Calibrated => pick("measured with this model", "このモデルで測った係数"),
            Basis::Measured => pick("measured on this PC", "この PC で測った係数"),
            Basis::Standard => pick(
                "standard values. Measure with densil doctor --measure",
                "標準の係数。densil doctor --measure で測れます",
            ),
        }
    );
    if s.sequences == 1 {
        say!(
            "          about {:.0} tok/s",
            "          約 {:.0} tok/s",
            p.speed()
        );
    }
    for n in &plan.notes {
        say!("Note      {n}", "注意      {n}");
    }
}

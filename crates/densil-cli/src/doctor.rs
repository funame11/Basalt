//! 環境と配置計画の表示。

use crate::open::{Open, start};
use densil_core::{Result, pick, say, tr};
use densil_plan::{Place, Region, Reserve};
use densil_sched::{Config, Prepared, Timing};

#[derive(clap::Args)]
pub struct Doctor {
    #[command(flatten)]
    open: Open,
    /// Requests to run at once
    #[arg(short, long, default_value_t = 1)]
    parallel: u32,
    /// Load the model, measure this PC's speed and save the result
    #[arg(long)]
    calibrate: bool,
}

fn mib(b: u64) -> String {
    format!("{} MiB", b >> 20)
}

pub fn doctor(a: Doctor) -> Result<()> {
    let machine = densil_plan::Machine::detect()?;
    match &machine.gpu {
        Some(g) => say!(
            "GPU       {}, VRAM {} ({} available now)",
            "GPU       {}、VRAM {}(いま使えるのは {})",
            g.name,
            mib(g.vram_total),
            mib(g.vram_available)
        ),
        None => say!(
            "GPU       no NVIDIA GPU found",
            "GPU       NVIDIA の GPU が見つかりません"
        ),
    }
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
    let p = Prepared::on(machine, &a.open.model, &a.open.options(a.parallel))?;
    show(&p);
    if a.calibrate {
        let mut r = start(p, Config::default())?;
        let i = r.engine.info()?;
        say!(
            "\nCPU {} threads ({}), integrated GPU {}, PCIe {:.1} GB/s",
            "\nCPU {} スレッド({})、内蔵 GPU {}、PCIe {:.1} GB/s",
            i.threads,
            if i.avx_vnni { "AVX-VNNI" } else { "AVX2" },
            if i.igpu.is_empty() {
                tr!("none ({})", "なし({})", i.note)
            } else {
                i.igpu
            },
            i.pcie_peak / 1e9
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
        "予測      {1} トークンのステップ {0:.0} ms({2}係数)",
        plan.predicted.step_s * 1e3,
        p.tokens,
        if p.calibrated {
            pick("measured on this PC", "この PC で測った")
        } else {
            pick("standard values, not measured yet", "未較正の")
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

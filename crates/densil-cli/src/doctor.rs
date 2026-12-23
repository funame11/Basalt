//! 環境と配置計画の表示。

use crate::open::{Open, start};
use densil_core::Result;
use densil_plan::{Place, Region, Reserve};
use densil_sched::{Config, Prepared, Timing};

#[derive(clap::Args)]
pub struct Doctor {
    #[command(flatten)]
    open: Open,
    /// 同時に進めるリクエストの数
    #[arg(short, long, default_value_t = 1)]
    parallel: u32,
    /// 実際に読み込んで時間を測り、この PC の係数を保存する
    #[arg(long)]
    calibrate: bool,
}

fn mib(b: u64) -> String {
    format!("{} MiB", b >> 20)
}

pub fn doctor(a: Doctor) -> Result<()> {
    let machine = densil_plan::Machine::detect()?;
    match &machine.gpu {
        Some(g) => println!(
            "GPU       {}、VRAM {}(いま使えるのは {})",
            g.name,
            mib(g.vram_total),
            mib(g.vram_available)
        ),
        None => println!("GPU       NVIDIA の GPU が見つかりません"),
    }
    println!(
        "RAM       {}(いま使えるのは {})",
        mib(machine.ram_total),
        mib(machine.ram_available)
    );
    let r = Reserve::default();
    println!("余裕枠    VRAM {}、RAM {}", mib(r.vram), mib(r.ram));
    let p = Prepared::on(machine, &a.open.model, &a.open.options(a.parallel))?;
    show(&p);
    if a.calibrate {
        let mut r = start(p, Config::default())?;
        let i = r.engine.info()?;
        println!(
            "\nCPU {} スレッド({})、内蔵 GPU {}、PCIe {:.1} GB/s",
            i.threads,
            if i.avx_vnni { "AVX-VNNI" } else { "AVX2" },
            if i.igpu.is_empty() {
                format!("なし({})", i.note)
            } else {
                i.igpu
            },
            i.pcie_peak / 1e9
        );
        println!(
            "VRAM の確保 {}(計画 {})",
            mib(i.vram_used),
            mib(r.prepared.plan.vram.total())
        );
        println!("保存済みの係数による予測:");
        timings(&r.verify(&[1, 8, 64])?);
        println!("測り直した係数による予測:");
        timings(&r.calibrate()?);
        println!("次の起動から、測った係数で配置を決めます");
    }
    Ok(())
}

fn timings(v: &[Timing]) {
    println!("  T    予測      実測(最小〜最大)       誤差");
    for t in v {
        let [m, lo, hi] = t.measured_s.map(|s| s * 1e3);
        let p = t.predicted_s * 1e3;
        println!(
            "  {:<3} {p:6.0} ms {m:6.0} ms({lo:.0}〜{hi:.0})  {:+6.1}%",
            t.tokens,
            (p / m - 1.0) * 100.0
        );
    }
}

fn show(p: &Prepared) {
    let (plan, m) = (&p.plan, &p.file.index.model);
    println!(
        "\nモデル    {}({} 層、コンテキスト {} トークン)",
        p.file.index.name,
        m.n_layer(),
        p.shape.context
    );
    let region = match plan.region {
        Region::AllInVram => "すべて VRAM に常駐",
        Region::Offload => "FFN の一部を RAM に置く",
        Region::LowVram => "Attention の一部も RAM に置く",
    };
    println!(
        "配置      {region}(ρ = {:.2}、ρ_tier2 = {:.2})",
        plan.rho, plan.rho_tier2
    );
    let v = &plan.vram;
    println!("VRAM      {} / {}", mib(v.total()), mib(plan.budget.vram));
    println!(
        "  Tier 0  KV と作業領域 {}、転送用 {}",
        mib(v.kv_and_work),
        mib(v.ring)
    );
    println!("  Tier 1  ドラフター {}", mib(v.draft));
    println!("  Tier 2  Attention と出力ヘッド {}", mib(v.tier2));
    println!(
        "  Tier 3  常駐する FFN {} 層 {}",
        plan.count(Place::Resident),
        mib(v.tier3)
    );
    let ram = &plan.ram;
    println!("RAM       {} / {}", mib(ram.total()), mib(plan.budget.ram));
    println!(
        "  転送する FFN {} 層 {}(固定メモリ)",
        plan.count(Place::Streamed),
        mib(ram.pinned)
    );
    println!(
        "  CPU と内蔵 GPU の FFN {} 層 {}",
        plan.count(Place::Ram),
        mib(ram.shared)
    );
    if ram.attn > 0 {
        println!(
            "  転送する Attention {} 層 {}(固定メモリ)",
            plan.attn_in_ram(),
            mib(ram.attn)
        );
    }
    if ram.states > 0 {
        println!(
            "  使い回す線形 Attention の状態 {} 個 {}",
            plan.saved_states,
            mib(ram.states)
        );
    }
    println!("  入力の埋め込みと候補選択表 {}", mib(ram.embedding));
    let s = &p.shape;
    println!(
        "KV        同時 {} 件、合計 {} トークンまで(グローバル {}、ローカル {} ブロック)",
        s.sequences,
        s.global_blocks * 256,
        s.global_blocks,
        s.local_blocks
    );
    println!(
        "予測      1 トークンのステップ {:.0} ms({}係数)",
        plan.predicted.step_s * 1e3,
        if p.calibrated {
            "この PC で測った"
        } else {
            "未較正の"
        }
    );
    for n in &plan.notes {
        println!("注意      {n}");
    }
}

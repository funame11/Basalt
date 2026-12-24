//! この PC の速さの測定。初めて使うときと、構成が変わったときに行う。

use densil_core::{Error, Result, pick, tr};
use densil_plan::hardware::Power;
use densil_plan::speed::Known;
use densil_plan::{Machine, Speeds};
use densil_sched::measure::measure;
use std::io::{IsTerminal, Write};

/// 保存した速さが使えなければ、測って保存する。測れなくても、標準の値で続ける。
pub fn if_needed(m: &Machine, threads: u32) {
    if m.gpu.is_none() {
        return;
    }
    if let Err(e) = run(m, threads, false) {
        eprintln!(
            "{}",
            tr!(
                "Could not measure this PC, so the standard values are used ({e})",
                "この PC の速さを測れなかったので、標準の値を使います({e})"
            )
        );
    }
}

/// `force` なら、保存した速さがあっても測り直す。
pub fn run(m: &Machine, threads: u32, force: bool) -> Result<()> {
    let h = m.hardware()?;
    let (now, path) = (h.fingerprint(), Speeds::path(threads));
    let path = path.ok_or_else(|| {
        Error::invalid(pick(
            "cannot tell where to save the measurements. Set DENSIL_CACHE",
            "測定を保存する場所が分かりません。環境変数 DENSIL_CACHE で指定してください",
        ))
    })?;
    let why = match Speeds::load(&path, &now) {
        _ if force => String::new(),
        Known::Same(_) => return Ok(()),
        Known::Changed(what) => tr!(
            "This PC has changed ({}). ",
            "この PC の構成が変わりました({})。",
            what.join(pick(", ", "、"))
        ),
        Known::None => String::new(),
    };
    if h.power == Power::Battery {
        eprintln!(
            "{}",
            tr!(
                "Running on battery, so this PC's speed is not measured. The standard values are used",
                "電池で動いているため、この PC の速さは測りません。標準の値を使います"
            )
        );
        return Ok(());
    }
    eprintln!(
        "{why}{}",
        tr!(
            "Measuring this PC's speed. This takes about 30 seconds, and only once (skip it with --no-measure)",
            "この PC の速さを測ります。30 秒ほどかかりますが、1 度だけです(--no-measure で飛ばせます)"
        )
    );
    let live = std::io::stderr().is_terminal();
    let speeds = measure(m, threads, &mut |done| {
        if live {
            eprint!(
                "{}",
                tr!("\rMeasuring {:3.0}%", "\r測定中 {:3.0}%", done * 100.0)
            );
            let _ = std::io::stderr().flush();
        }
    });
    if live {
        eprintln!();
    }
    speeds?.save(&path, now)
}

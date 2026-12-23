//! `densil top`。サーバーの `/metrics` を読んで表示する。別のプロセスなので、推論を邪魔しない。

use densil_core::{Error, Result};
use std::collections::HashMap;
use std::io::{IsTerminal, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

#[derive(clap::Args)]
pub struct Top {
    /// サーバーのアドレス
    #[arg(long, default_value = "127.0.0.1:8080")]
    address: SocketAddr,
    /// 更新の間隔(秒)
    #[arg(long, default_value_t = 1.0)]
    interval: f64,
    /// 1 回だけ表示して終わる
    #[arg(long)]
    once: bool,
}

type Values = HashMap<String, f64>;

fn fetch(a: SocketAddr) -> Result<Values> {
    let io = |e| Error::io(format!("{a} への接続"), e);
    let wait = Duration::from_secs(5);
    let mut s = TcpStream::connect_timeout(&a, wait).map_err(io)?;
    s.set_read_timeout(Some(wait)).map_err(io)?;
    // HTTP/1.0 なら、応答は分割されず、接続の終わりまで続く
    s.write_all(b"GET /metrics HTTP/1.0\r\n\r\n").map_err(io)?;
    let mut t = String::new();
    s.read_to_string(&mut t).map_err(io)?;
    match t.split_once("\r\n\r\n") {
        Some((head, body)) if head.contains(" 200 ") => Ok(parse(body)),
        _ => Err(Error::invalid(format!(
            "{a} は densil serve ではありません"
        ))),
    }
}

fn parse(body: &str) -> Values {
    let lines = body.lines().filter(|l| !l.starts_with('#'));
    lines
        .filter_map(|l| l.rsplit_once(' '))
        .filter_map(|(k, v)| Some((k.to_owned(), v.parse().ok()?)))
        .collect()
}

fn bar(v: f64) -> String {
    let n = (v.clamp(0.0, 1.0) * 20.0).round() as usize;
    format!("{}{} {:3.0}%", "█".repeat(n), "░".repeat(20 - n), v * 100.0)
}

/// 分布の平均と、9 割が収まる値。
fn spread(v: &Values, name: &str) -> String {
    let n = v.get(&format!("{name}_count")).copied().unwrap_or(0.0);
    if n == 0.0 {
        return "まだありません".into();
    }
    let mean = v.get(&format!("{name}_sum")).copied().unwrap_or(0.0) / n;
    let head = format!("{name}_bucket{{le=\"");
    let most = v
        .iter()
        .filter(|(_, c)| **c >= n * 0.9)
        .filter_map(|(k, _)| k.strip_prefix(&head)?.strip_suffix("\"}")?.parse().ok())
        .fold(f64::INFINITY, f64::min);
    let most = match most.is_finite() {
        true => format!("{most} 秒以下"),
        false => "範囲外".into(),
    };
    format!("平均 {mean:.2} 秒、9 割が {most}({n:.0} 回)")
}

fn show(v: &Values, a: SocketAddr) -> String {
    let get = |k: &str| v.get(&format!("densil_{k}")).copied().unwrap_or(0.0);
    let level = [
        "なし",
        "新規を保留",
        "同時数を半減",
        "投機を縮小",
        "常駐を縮小",
    ];
    let level = level.get(get("pressure_level") as usize).unwrap_or(&"不明");
    let tier = |n: u32| get(&format!("tier_bytes{{tier=\"{n}\"}}")) / f64::from(1 << 20);
    let place = |p: &str| get(&format!("ffn_layers{{place=\"{p}\"}}"));
    let kv = |k: &str| {
        let (used, all) = (
            get(&format!("kv_blocks_used{{kind=\"{k}\"}}")),
            get(&format!("kv_blocks{{kind=\"{k}\"}}")),
        );
        format!("{} ({used:.0} / {all:.0})", bar(used / all.max(1.0)))
    };
    let done = |o: &str| get(&format!("requests_total{{outcome=\"{o}\"}}"));
    [
        format!(
            "Densil  {a}   進行中 {:.0}   待ち {:.0}   縮退 {level}",
            get("requests_active"),
            get("requests_waiting")
        ),
        String::new(),
        format!(
            "生成速度    {:.1} tok/s(直近 10 秒の合計)",
            get("tokens_per_second")
        ),
        format!(
            "ステップ    {:.0} ms、受理長 {:.2} トークン",
            get("step_seconds") * 1e3,
            get("accepted_length")
        ),
        format!("TTFT        {}", spread(v, "densil_ttft_seconds")),
        format!("ITL         {}", spread(v, "densil_itl_seconds")),
        String::new(),
        format!("PCIe        {}", bar(get("pcie_utilization_ratio"))),
        format!("GPU         {}", bar(get("gpu_utilization_ratio"))),
        format!("稼働        {}", bar(get("busy_ratio"))),
        format!("KV 全体     {}", kv("global")),
        format!("KV 局所     {}", kv("local")),
        String::new(),
        format!(
            "ρ           {:.3}、Tier 3 ヒット率 {:.0}%",
            get("rho"),
            get("tier3_hit_ratio") * 100.0
        ),
        format!(
            "VRAM        Tier 0 {:.0}、1 {:.0}、2 {:.0}、3 {:.0} MiB",
            tier(0),
            tier(1),
            tier(2),
            tier(3)
        ),
        format!(
            "FFN の層    常駐 {:.0}、転送 {:.0}、RAM 側 {:.0}",
            place("resident"),
            place("streamed"),
            place("ram")
        ),
        String::new(),
        format!(
            "トークン    生成 {:.0}、入力 {:.0}(使い回し {:.0})",
            get("generated_tokens_total"),
            get("prompt_tokens_total"),
            get("reused_tokens_total")
        ),
        format!(
            "リクエスト  完了 {:.0}、長さの上限 {:.0}、取り消し {:.0}、失敗 {:.0}、受付拒否 {:.0}",
            done("stop"),
            done("length"),
            done("cancelled"),
            done("error"),
            get("refused_total")
        ),
    ]
    .join("\n")
}

pub fn top(a: Top) -> Result<()> {
    let live = std::io::stdout().is_terminal() && !a.once;
    loop {
        // 起動していなければ、最初の 1 回で終わる
        let text = show(&fetch(a.address)?, a.address);
        if !live {
            println!("{text}");
            return Ok(());
        }
        // 左上に戻り、行ごとに残りを消しながら書く。全体を消すとちらつく
        println!("\x1b[H{}\x1b[K\n\x1b[J", text.replace('\n', "\x1b[K\n"));
        std::thread::sleep(Duration::from_secs_f64(a.interval.clamp(0.1, 60.0)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shows_every_item() {
        let v = parse(
            "# HELP x\ndensil_tokens_per_second 12.5\ndensil_pcie_utilization_ratio 0.5\n\
             densil_kv_blocks_used{kind=\"global\"} 8\ndensil_kv_blocks{kind=\"global\"} 32\n\
             densil_ttft_seconds_bucket{le=\"1\"} 8\ndensil_ttft_seconds_bucket{le=\"2\"} 9\n\
             densil_ttft_seconds_bucket{le=\"4\"} 10\ndensil_ttft_seconds_bucket{le=\"+Inf\"} 10\n\
             densil_ttft_seconds_sum 9\ndensil_ttft_seconds_count 10\n",
        );
        let s = show(&v, "127.0.0.1:1".parse().unwrap());
        assert!(s.contains("12.5 tok/s"), "{s}");
        assert!(s.contains("██████████░░░░░░░░░░  50%"));
        assert!(s.contains("(8 / 32)"));
        assert!(s.contains("平均 0.90 秒、9 割が 2 秒以下(10 回)"));
        assert!(s.contains("ITL         まだありません"));
    }
}

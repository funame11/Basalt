//! モデルファイルの変換と表示。

use densil_core::{Drafter, Encoding, LayerConfig, Result, pick, say, tr};
use densil_format::convert::{Progress, Quant, convert as run_convert, link as run_link};
use densil_format::dnst::{Dnst, Entry};
use densil_format::quant::parse_target;
use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(clap::Args)]
pub struct Convert {
    /// GGUF file of the main model, or a folder with SafeTensors files and config.json
    model: PathBuf,
    /// .dnst file to create
    #[arg(short, long)]
    out: PathBuf,
    /// GGUF file of a DFlash-2 drafter to include
    #[arg(long)]
    draft: Option<PathBuf>,
    /// Precision of SafeTensors matrices (q4_k or q6_k). Quantized GGUF matrices keep theirs
    #[arg(long, value_name = "PRECISION")]
    quant: Option<String>,
    /// Reduce the output head to this precision (q4_k or q6_k)
    #[arg(long, value_name = "PRECISION")]
    quant_output: Option<String>,
    /// Reduce the attention matrices to this precision (q4_k or q6_k)
    #[arg(long, value_name = "PRECISION")]
    quant_attention: Option<String>,
}

const GB: f64 = 1e9;

pub fn convert(a: Convert) -> Result<()> {
    if a.quant.is_some() && !a.model.is_dir() {
        return Err(densil_core::Error::invalid(pick(
            "--quant only works when converting from SafeTensors",
            "--quant は SafeTensors からの変換でだけ使えます",
        )));
    }
    let mut q = Quant::default();
    if let Some(s) = &a.quant {
        q.matrix = parse_target(s)?;
    }
    let parse = |s: &Option<String>| s.as_deref().map(parse_target).transpose();
    q.output = parse(&a.quant_output)?;
    q.attention = parse(&a.quant_attention)?;
    run(&a.model, a.draft.as_deref(), &a.out, q)
}

/// 進み具合を表示しながら変換する。
pub fn run(model: &Path, draft: Option<&Path>, out: &Path, q: Quant) -> Result<()> {
    let (bytes, s) = show(|p| run_convert(model, draft, out, q, p))?;
    say!(
        "Created {} ({:.2} GB in {s:.0} s)",
        "{} を作成しました({:.2} GB、{s:.0} 秒)",
        out.display(),
        bytes as f64 / GB
    );
    Ok(())
}

/// 進み具合を表示しながら、元の GGUF を指すファイルを作る。
pub fn link(model: &Path, draft: Option<&Path>, out: &Path) -> Result<()> {
    let (bytes, s) = show(|p| run_link(model, draft, out, p))?;
    say!(
        "Checked {:.2} GB in {s:.0} s",
        "{:.2} GB を {s:.0} 秒で確かめました",
        bytes as f64 / GB
    );
    Ok(())
}

/// 処理したバイト数と、かかった秒数を返す。
fn show(work: impl FnOnce(Progress) -> Result<()>) -> Result<(u64, f64)> {
    let (t0, mut done, live) = (Instant::now(), 0u64, std::io::stderr().is_terminal());
    work(&mut |n, name| {
        done += n;
        if live {
            eprint!("\r{:6.2} GB  {name:<40}", done as f64 / GB);
            let _ = std::io::stderr().flush();
        }
    })?;
    if live {
        eprintln!();
    }
    Ok((done, t0.elapsed().as_secs_f64()))
}

#[derive(clap::Args)]
pub struct Inspect {
    /// .dnst file
    file: PathBuf,
    /// Also check the checksums of all the data
    #[arg(long)]
    verify: bool,
}

/// テンソルをまとめた 1 行。
fn line(label: &str, tensors: &[&Entry]) {
    let bytes: u64 = tensors.iter().map(|t| t.blob.len).sum();
    let weights: f64 = tensors
        .iter()
        .map(|t| f64::from(t.rows) * f64::from(t.cols))
        .sum();
    let mut enc: Vec<_> = tensors
        .iter()
        .filter(|t| t.encoding != Encoding::F32)
        .map(|t| t.encoding.name())
        .collect();
    enc.sort_unstable();
    enc.dedup();
    if enc.is_empty() {
        enc.push("F32");
    }
    say!(
        "  {label:<16} {:>9.1} MB  {:>6.3} bits/weight  {}",
        "  {label:<16} {:>9.1} MB  {:>6.3} bit/重み  {}",
        bytes as f64 / 1e6,
        bytes as f64 * 8.0 / weights,
        enc.join(" + ")
    );
}

pub fn inspect(a: Inspect) -> Result<()> {
    let d = Dnst::open(&a.file)?;
    let (i, c) = (&d.index, &d.index.model);
    println!("{} ({})", i.name, c.arch);
    say!(
        "  {} layers, embedding {}, FFN {}, heads {} / KV {}, vocabulary {}, up to {} tokens",
        "  {} 層、埋め込み {}、FFN {}、ヘッド {} / KV {}、語彙 {}、最大 {} トークン",
        c.n_layer(),
        c.d_model,
        c.d_ff,
        c.n_head,
        c.n_kv_head,
        c.vocab,
        c.context
    );
    let window = |l: &LayerConfig| l.window.filter(|&w| w < LayerConfig::WHOLE);
    let local = c.layers.iter().filter(|l| window(l).is_some()).count();
    let window = c.layers.iter().find_map(window).unwrap_or(0);
    let linear = c.layers.iter().filter(|l| l.linear).count();
    let mut kinds = Vec::new();
    if local > 0 {
        kinds.push(tr!(
            "{local} local layers (last {window} tokens)",
            "ローカル {local} 層(直近 {window} トークン)"
        ));
    }
    if linear > 0 {
        kinds.push(tr!(
            "{linear} linear attention layers",
            "線形 Attention {linear} 層"
        ));
    }
    kinds.push(tr!(
        "{} global layers",
        "グローバル {} 層",
        c.layers.len() - local - linear
    ));
    println!("  {}", kinds.join(pick(", ", "、")));
    say!("Main model", "本体");
    let mut groups: BTreeMap<Option<u32>, Vec<&Entry>> = BTreeMap::new();
    for t in &i.tensors {
        let layer = densil_core::TensorRole::parse(&t.name).and_then(|r| r.layer);
        groups.entry(layer).or_default().push(t);
    }
    for (layer, tensors) in &groups {
        match layer {
            None => tensors
                .iter()
                .for_each(|t| line(t.name.trim_end_matches(".weight"), &[t])),
            Some(l) => line(&tr!("layer {l}", "層 {l}"), tensors),
        }
    }
    line(pick("total", "合計"), &i.tensors.iter().collect::<Vec<_>>());
    for dr in i.drafters() {
        match dr.config.kind {
            Drafter::Dflash2 => say!(
                "Drafter (DFlash-2, {} layers, block length {})",
                "ドラフター(DFlash-2、{} 層、ブロック長 {})",
                dr.config.n_layer,
                dr.config.block
            ),
            Drafter::Mtp => say!(
                "Drafter (MTP, comes with the model)",
                "ドラフター(MTP、本体に付属)"
            ),
            Drafter::Assistant => say!(
                "Drafter (Gemma 4 MTP, {} layers that read the model's KV)",
                "ドラフター(Gemma 4 の MTP、本体の KV を読む {} 層)",
                dr.config.n_layer
            ),
        }
        line(
            pick("total", "合計"),
            &dr.tensors.iter().collect::<Vec<_>>(),
        );
        if let Err(e) = dr.check(c) {
            say!(
                "  This drafter cannot be used ({e})",
                "  このドラフターは使えません({e})"
            );
        }
    }
    if a.verify {
        let draft = i.drafters().flat_map(|d| &d.tensors);
        for t in i.tensors.iter().chain(draft) {
            d.read(t)?;
        }
        d.tokenizer()?;
        say!("All checksums match", "すべてのチェックサムが一致しました");
    }
    Ok(())
}

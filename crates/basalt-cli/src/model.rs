//! モデルファイルの変換と表示。

use basalt_core::{Encoding, Result};
use basalt_format::convert::{Quant, convert as run_convert};
use basalt_format::dnst::{Dnst, Entry};
use basalt_format::quant::parse_target;
use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(clap::Args)]
pub struct Convert {
    /// 本体の GGUF ファイル、または SafeTensors と config.json のあるフォルダ
    model: PathBuf,
    /// 出力する .dnst ファイル
    #[arg(short, long)]
    out: PathBuf,
    /// 一緒に入れる DFlash-2 ドラフターの GGUF ファイル
    #[arg(long)]
    draft: Option<PathBuf>,
    /// SafeTensors の行列の精度(q4_k か q6_k)。4 bit と 6 bit の GGUF は元の精度を保つ
    #[arg(long, value_name = "精度")]
    quant: Option<String>,
    /// SafeTensors の出力ヘッドの精度(q4_k か q6_k)
    #[arg(long, value_name = "精度")]
    quant_output: Option<String>,
}

const GB: f64 = 1e9;

pub fn convert(a: Convert) -> Result<()> {
    if (a.quant.is_some() || a.quant_output.is_some()) && !a.model.is_dir() {
        return Err(basalt_core::Error::invalid(
            "--quant は SafeTensors からの変換でだけ使えます",
        ));
    }
    let mut q = Quant::default();
    if let Some(s) = &a.quant {
        q.matrix = parse_target(s)?;
    }
    if let Some(s) = &a.quant_output {
        q.output = parse_target(s)?;
    }
    run(&a.model, a.draft.as_deref(), &a.out, q)
}

/// 進み具合を表示しながら変換する。
pub fn run(model: &Path, draft: Option<&Path>, out: &Path, q: Quant) -> Result<()> {
    let (t0, mut done, live) = (Instant::now(), 0u64, std::io::stderr().is_terminal());
    run_convert(model, draft, out, q, &mut |n, name| {
        done += n;
        if live {
            eprint!("\r{:6.2} GB  {name:<40}", done as f64 / GB);
            let _ = std::io::stderr().flush();
        }
    })?;
    if live {
        eprintln!();
    }
    println!(
        "{} を作成しました({:.2} GB、{:.0} 秒)",
        out.display(),
        done as f64 / GB,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[derive(clap::Args)]
pub struct Inspect {
    /// .dnst ファイル
    file: PathBuf,
    /// 全データのチェックサムも確かめる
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
    println!(
        "  {label:<16} {:>9.1} MB  {:>6.3} bit/重み  {}",
        bytes as f64 / 1e6,
        bytes as f64 * 8.0 / weights,
        enc.join(" + ")
    );
}

pub fn inspect(a: Inspect) -> Result<()> {
    let d = Dnst::open(&a.file)?;
    let (i, c) = (&d.index, &d.index.model);
    println!("{}({})", i.name, c.arch);
    println!(
        "  {} 層、埋め込み {}、FFN {}、ヘッド {} / KV {}、語彙 {}、最大 {} トークン",
        c.n_layer(),
        c.d_model,
        c.d_ff,
        c.n_head,
        c.n_kv_head,
        c.vocab,
        c.context
    );
    let local = c.layers.iter().filter(|l| l.window.is_some()).count();
    let window = c.layers.iter().find_map(|l| l.window).unwrap_or(0);
    let linear = c.layers.iter().filter(|l| l.linear).count();
    let mut kinds = Vec::new();
    if local > 0 {
        kinds.push(format!("ローカル {local} 層(直近 {window} トークン)"));
    }
    if linear > 0 {
        kinds.push(format!("線形 Attention {linear} 層"));
    }
    kinds.push(format!("グローバル {} 層", c.layers.len() - local - linear));
    println!("  {}", kinds.join("、"));
    println!("本体");
    let mut groups: BTreeMap<Option<u32>, Vec<&Entry>> = BTreeMap::new();
    for t in &i.tensors {
        let layer = basalt_core::TensorRole::parse(&t.name).and_then(|r| r.layer);
        groups.entry(layer).or_default().push(t);
    }
    for (layer, tensors) in &groups {
        match layer {
            None => tensors
                .iter()
                .for_each(|t| line(t.name.trim_end_matches(".weight"), &[t])),
            Some(l) => line(&format!("層 {l}"), tensors),
        }
    }
    line("合計", &i.tensors.iter().collect::<Vec<_>>());
    if let Some(dr) = &i.draft {
        println!(
            "ドラフター(DFlash-2、{} 層、ブロック長 {})",
            dr.config.n_layer, dr.config.block
        );
        line("合計", &dr.tensors.iter().collect::<Vec<_>>());
        if let Err(e) = dr.check(c) {
            println!("  このドラフターは使えません({e})");
        }
    }
    if a.verify {
        let draft = i.draft.iter().flat_map(|d| &d.tensors);
        for t in i.tensors.iter().chain(draft) {
            d.read(&t.name, &t.blob)?;
        }
        d.tokenizer()?;
        println!("すべてのチェックサムが一致しました");
    }
    Ok(())
}

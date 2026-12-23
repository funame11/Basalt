//! `densil launch`。モデルの取得、変換、起動までを、案内しながら行う。

use crate::model;
use densil_core::{Error, Result, pick, say, tr};
use densil_format::convert::{Quant, outline};
use densil_format::dnst::{Dnst, Index};
use densil_format::gguf::Gguf;
use densil_format::tokenizer::TokenizerSpec;
use densil_plan::Place;
use densil_plan::machine::{Machine, free_space};
use densil_sched::{Forecast, Options};
use densil_text::{ChatTemplate, Tokenizer};
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(clap::Args)]
pub struct Launch {
    /// Model name (muse or qwen3.8), or a .gguf or .dnst file. If left out, choose from a list
    model: Option<String>,
    /// GGUF file of a DFlash-2 drafter to use with a .gguf model
    #[arg(long, value_name = "GGUF")]
    draft: Option<PathBuf>,
    /// Folder for models. Defaults to DENSIL_MODELS, or a standard per-user folder
    #[arg(short, long)]
    dir: Option<PathBuf>,
    /// Start without asking anything, including before the download
    #[arg(short, long)]
    yes: bool,
    /// Start chatting right away
    #[arg(long, conflicts_with = "serve")]
    chat: bool,
    /// Start the API server right away
    #[arg(long)]
    serve: bool,
    /// Port for the API server
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Only download and convert; don't start
    #[arg(long)]
    prepare: bool,
    /// Keep the downloaded GGUF after converting it
    #[arg(long)]
    keep: bool,
}

/// 取得するファイル。中身が後から変わらないよう、版と SHA-256 まで決めておく。
struct Source {
    repo: &'static str,
    revision: &'static str,
    file: &'static str,
    size: u64,
    sha256: &'static str,
}

impl Source {
    fn url(&self) -> String {
        let Self {
            repo,
            revision,
            file,
            ..
        } = self;
        format!("https://huggingface.co/{repo}/resolve/{revision}/{file}")
    }
}

struct Item {
    id: &'static str,
    name: &'static str,
    /// 英語と日本語。
    about: [&'static str; 2],
    /// 本体とドラフター。
    main: Source,
    draft: Source,
    /// 変換後のおおよその大きさ。
    size: u64,
}

const QWEN: &str = "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF";
const QWEN_REVISION: &str = "b00a77081c17303af762b6166ebfe0f07d0bfc90";
const QWEN_DRAFT: &str = "ggml-org/Qwen3.8-27B-GGUF";
const QWEN_DRAFT_REVISION: &str = "04022f64f79dd60cc01a1916a0021683f6bf5a06";
const MUSE: &str = "meta-models/Muse-Glimmer-1.5-30B-GGUF";
const MUSE_REVISION: &str = "916bf4e6737f6e99751310a7d4c569f21da516aa";

static CATALOG: [Item; 2] = [
    Item {
        id: "qwen3.8",
        name: "Qwen3.8 27B",
        about: [
            "adjustable reasoning, or none at all",
            "推論の強さを選べる。推論なしも可",
        ],
        main: Source {
            repo: QWEN,
            revision: QWEN_REVISION,
            file: "Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf",
            size: 11_771_546_784,
            sha256: "64b53b64c7aa39f20a7e54bd80582fe595b1d745624ee8a72e92508c0326d810",
        },
        draft: Source {
            repo: QWEN_DRAFT,
            revision: QWEN_DRAFT_REVISION,
            file: "dflash-Qwen3.8-27B-Q8_0.gguf",
            size: 2_056_414_752,
            sha256: "36217a655ca56629c8e7aa594ade5e9806bd379c9fbd8fdc63aa49d7d3d28ee0",
        },
        size: 13_130_000_000,
    },
    Item {
        id: "muse",
        name: "Muse Glimmer 1.5 30B",
        about: ["the faster of the two", "速さを優先するならこちら"],
        main: Source {
            repo: MUSE,
            revision: MUSE_REVISION,
            file: "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            size: 15_686_273_440,
            sha256: "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
        },
        draft: Source {
            repo: MUSE,
            revision: MUSE_REVISION,
            file: "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            size: 1_883_980_192,
            sha256: "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
        },
        size: 16_250_000_000,
    },
];

fn gb(n: u64) -> String {
    format!("{:.1} GB", n as f64 / 1e9)
}

fn folder(a: &Launch) -> Result<PathBuf> {
    let var = |k| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = || {
        var("LOCALAPPDATA")
            .or_else(|| var("XDG_DATA_HOME"))
            .or_else(|| Some(var("HOME")?.join(".local").join("share")))
    };
    a.dir
        .clone()
        .or_else(|| var("DENSIL_MODELS"))
        .or_else(|| Some(base()?.join("densil").join("models")))
        .ok_or_else(|| {
            Error::invalid(pick(
                "cannot tell where to put models. Use --dir to choose a folder",
                "モデルを置く場所が分かりません。--dir で指定してください",
            ))
        })
}

/// 1 行読む。対話できない場合と、入力が終わった場合は、取りやめる。
fn ask(question: &str) -> Result<String> {
    if !std::io::stdin().is_terminal() {
        return Err(Error::invalid(pick(
            "cannot ask you to choose here. Give a model name and --yes",
            "対話できないため、選べません。モデルの名前と --yes を付けてください",
        )));
    }
    print!("{question}");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    let n = std::io::stdin()
        .read_line(&mut line)
        .map_err(|e| Error::io(pick("standard input", "標準入力"), e))?;
    if n == 0 {
        return Err(Error::Cancelled);
    }
    Ok(line.trim().to_owned())
}

/// 1 から始まる番号で選ばせる。空なら 1。
fn choose(title: &str, choices: &[String]) -> Result<usize> {
    println!("\n{title}");
    for (i, c) in choices.iter().enumerate() {
        println!("  {}. {c}", i + 1);
    }
    loop {
        if let Some(i) = picked(&ask(pick("Number [1]: ", "番号 [1]: "))?, choices.len()) {
            return Ok(i);
        }
        say!(
            "Enter a number from 1 to {}",
            "1〜{} の番号を入力してください",
            choices.len()
        );
    }
}

fn picked(line: &str, n: usize) -> Option<usize> {
    match line {
        "" => Some(0),
        s => s
            .parse()
            .ok()
            .filter(|i| (1..=n).contains(i))
            .map(|i| i - 1),
    }
}

fn partial(to: &Path) -> PathBuf {
    let mut name = OsString::from(to);
    name.push(".partial");
    name.into()
}

fn size(p: &Path) -> u64 {
    fs::metadata(p).map_or(0, |m| m.len())
}

fn sha256(p: &Path) -> Result<String> {
    let io = |e| Error::io(p.display(), e);
    let (mut f, mut h) = (File::open(p).map_err(io)?, Sha256::new());
    let mut b = vec![0; 8 << 20];
    loop {
        match f.read(&mut b).map_err(io)? {
            0 => break,
            n => h.update(&b[..n]),
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// 途中から続けて取得し、中身を確かめる。確かめ終わるまでは `.partial` の名前で置く。
fn fetch(url: &str, s: &Source, to: &Path) -> Result<()> {
    if size(to) == s.size {
        return Ok(());
    }
    let part = partial(to);
    if size(&part) > s.size {
        fs::remove_file(&part).map_err(|e| Error::io(part.display(), e))?;
    }
    if size(&part) < s.size {
        say!(
            "\nDownloading {} ({})",
            "\n{}({})を取得しています",
            s.file,
            gb(s.size)
        );
        let status = Command::new("curl")
            .args([
                "-fL",
                "--progress-bar",
                "--retry",
                "10",
                "--retry-delay",
                "3",
            ])
            .args([
                "--retry-all-errors",
                "--connect-timeout",
                "30",
                "-C",
                "-",
                "-o",
            ])
            .arg(&part)
            .arg(url)
            .status()
            .map_err(|e| Error::io("curl", e))?;
        if !status.success() {
            return Err(Error::io(
                s.file,
                std::io::Error::other(tr!(
                    "could not finish the download ({status}). Run this again to continue where it stopped",
                    "取得できませんでした({status})。もう一度実行すると、途中から続けます"
                )),
            ));
        }
    }
    say!("Checking {}", "{} の中身を確かめています", s.file);
    if size(&part) != s.size || sha256(&part)? != s.sha256 {
        // 残しておくと、次も同じところで失敗する
        fs::remove_file(&part).map_err(|e| Error::io(part.display(), e))?;
        return Err(Error::format(tr!(
            "{} was damaged during the download, so it was deleted. Run this again",
            "取得した {} が壊れていたため、消しました。もう一度実行してください",
            s.file
        )));
    }
    fs::rename(&part, to).map_err(|e| Error::io(to.display(), e))
}

/// 目次を含む、ファイルの先頭。`size` はファイル全体の大きさ。
///
/// 目次の長さは読むまで分からない。ほとんどは 30 MB に収まる。
fn head(size: u64, read: impl Fn(u64) -> Result<Vec<u8>>) -> Result<Gguf<Vec<u8>>> {
    let small = Gguf::head(read(32 << 20)?, size as usize);
    match small {
        Err(Error::Format(_)) if size > 32 << 20 => Gguf::head(read(160 << 20)?, size as usize),
        r => r,
    }
}

fn head_of_file(p: &Path, size: u64) -> Result<Gguf<Vec<u8>>> {
    head(size, |n| {
        let io = |e| Error::io(p.display(), e);
        let mut b = Vec::new();
        let f = File::open(p).map_err(io)?;
        f.take(n).read_to_end(&mut b).map_err(io)?;
        Ok(b)
    })
}

fn head_of_url(url: &str, size: u64) -> Result<Gguf<Vec<u8>>> {
    head(size, |n| {
        let range = format!("0-{}", n.min(size) - 1);
        let args = ["-fsSL", "--retry", "3", "--connect-timeout", "30", "-r"];
        let out = Command::new("curl").args(args).args([&range, url]).output();
        let out = out.map_err(|e| Error::io("curl", e))?;
        match out.status.success() {
            true => Ok(out.stdout),
            false => {
                let why = String::from_utf8_lossy(&out.stderr).trim().to_owned();
                Err(Error::io(url, std::io::Error::other(why)))
            }
        }
    })
}

/// 文字と会話の扱いに対応しているか。重みを読む前に確かめる。
fn check_text<B: AsRef<[u8]>>(g: &Gguf<B>) -> Result<()> {
    let spec = TokenizerSpec::from_meta(&g.meta)?;
    let t = Tokenizer::new(&spec)?;
    if let Some(c) = &spec.chat_template {
        ChatTemplate::new(c, t.bos_text())?;
    }
    Ok(())
}

/// 起動の前に、動くか、重みをどこに置くか、どのくらいの速さかを示す。
fn outlook(m: &Machine, i: &Index) -> Result<()> {
    let f = Forecast::new(m.clone(), i, &Options::default())?;
    let p = &f.plan;
    let main: u64 = i.tensors.iter().map(|t| t.blob.len).sum();
    say!(
        "\n{} ({} layers, {})",
        "\n{}({} 層、{})",
        i.name,
        i.model.n_layer(),
        gb(main)
    );
    say!(
        "  FFN layers: {} in VRAM, {} sent to the GPU every step, {} on the CPU side",
        "  FFN の層: VRAM に {}、毎回 GPU へ送る {}、CPU 側で計算 {}",
        p.count(Place::Resident),
        p.count(Place::Streamed),
        p.count(Place::Ram)
    );
    say!(
        "  Memory: VRAM {} of {}, RAM {} of {}",
        "  メモリ: VRAM {} / {}、RAM {} / {}",
        gb(p.vram.total()),
        gb(p.budget.vram),
        gb(p.ram.total()),
        gb(p.budget.ram)
    );
    say!(
        "  Speed: about {:.0} tok/s for one request ({})",
        "  速さ: 1 件なら約 {:.0} tok/s({})",
        f.speed(),
        match (f.calibrated, p.draft) {
            (true, true) => pick("measured on this PC", "この PC で測った値から"),
            (true, false) => pick(
                "measured on this PC, without a drafter",
                "この PC で測った値から。ドラフターなし"
            ),
            (false, true) => pick("a rough estimate", "おおよその見込み"),
            (false, false) => pick(
                "a rough estimate, without a drafter",
                "おおよその見込み。ドラフターなし"
            ),
        }
    );
    Ok(())
}

/// いまの空きでは動かないとき、用意だけなら知らせて続ける。
fn judge(m: &Machine, i: &Index, a: &Launch) -> Result<()> {
    match outlook(m, i) {
        Err(Error::Shortage(s)) if a.prepare => {
            say!(
                "Note: this PC cannot run it right now ({})",
                "注意: いまの空きでは動きません({})",
                Error::Shortage(s)
            );
            Ok(())
        }
        Err(e @ Error::Shortage(_)) => {
            say!(
                "This PC does not have enough free memory for it. Closing other programs may help. To set it up anyway, add --prepare",
                "いまの空きメモリでは動きません。ほかのアプリを閉じると動くことがあります。用意だけするなら --prepare を付けてください"
            );
            Err(e)
        }
        r => r,
    }
}

/// 手元の GGUF から、それを指すだけの `.dnst` を作る。重みは写さない。
fn link(m: &Machine, model: &Path, dir: &Path, a: &Launch) -> Result<PathBuf> {
    let full = |p: &Path| std::path::absolute(p).map_err(|e| Error::io(p.display(), e));
    let when = |p: &Path| {
        let t = fs::metadata(p).and_then(|m| m.modified());
        t.map_err(|e| Error::io(p.display(), e))
    };
    let model = full(model)?;
    let draft = a.draft.as_deref().map(full).transpose()?;
    let mut newest = when(&model)?;
    let mut key = Sha256::new();
    key.update(model.as_os_str().as_encoded_bytes());
    if let Some(d) = &draft {
        newest = newest.max(when(d)?);
        key.update([0]);
        key.update(d.as_os_str().as_encoded_bytes());
    }
    let id: String = key.finalize()[..4]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let stem = model.file_stem().unwrap_or_default().to_string_lossy();
    let dir = dir.join("links");
    let out = dir.join(format!("{stem}-{id}.dnst"));
    if out.exists() {
        // 元のファイルより後に作ったものだけを使い回す。中身は読み込むときにも確かめる
        match Dnst::open(&out) {
            Ok(d) if when(&out)? > newest => {
                judge(m, &d.index, a)?;
                return Ok(out);
            }
            _ => say!(
                "The GGUF has changed, so it will be set up again",
                "GGUF が変わったので、準備し直します"
            ),
        }
    }
    let g = head_of_file(&model, size(&model))?;
    check_text(&g)?;
    let d = draft.as_deref().map(|p| head_of_file(p, size(p)));
    let index = outline(&g, d.transpose()?.as_ref())?;
    judge(m, &index, a)?;
    fs::create_dir_all(&dir).map_err(|e| Error::io(dir.display(), e))?;
    let all = index
        .tensors
        .iter()
        .chain(index.draft.iter().flat_map(|d| &d.tensors));
    // ドラフターはいつも写す
    let main = index.tensors.len();
    let written = all
        .enumerate()
        .filter(|(i, t)| *i >= main || t.from.is_empty());
    let need = written.map(|(_, t)| t.blob.len).sum::<u64>() + (64 << 20);
    let free = free_space(&dir)?;
    if free < need {
        return Err(no_space(need, free));
    }
    say!(
        "\nReading {} once to record its checksums. The weights stay in that file, so keep it where it is",
        "\n{} を 1 度読み、チェックサムを記録します。重みは写さないので、このファイルは動かさないでください",
        model.display()
    );
    if out.exists() {
        fs::remove_file(&out).map_err(|e| Error::io(out.display(), e))?;
    }
    model::link(&model, draft.as_deref(), &out)?;
    Ok(out)
}

fn no_space(required: u64, available: u64) -> Error {
    Error::Shortage(vec![densil_core::Shortage {
        what: pick(
            "disk space (use --dir to choose another drive)",
            "ディスクの空き(--dir で、別のドライブも選べます)",
        ),
        required,
        available,
    }])
}

/// `.dnst` を用意する。
fn prepare(m: &Machine, i: &Item, dir: &Path, a: &Launch) -> Result<PathBuf> {
    let out = dir.join(format!("{}.dnst", i.id));
    if out.exists() {
        judge(m, &Dnst::open(&out)?.index, a)?;
        return Ok(out);
    }
    let sources = [&i.main, &i.draft];
    let peek = |s: &Source| match dir.join(s.file) {
        p if size(&p) == s.size => head_of_file(&p, s.size),
        _ => head_of_url(&s.url(), s.size),
    };
    judge(m, &outline(&peek(&i.main)?, Some(&peek(&i.draft)?))?, a)?;
    let have = |s: &Source| size(&dir.join(s.file)).max(size(&partial(&dir.join(s.file))));
    let left: u64 = sources.iter().map(|s| s.size.saturating_sub(have(s))).sum();
    let need = left + i.size + (1 << 30);
    fs::create_dir_all(dir).map_err(|e| Error::io(dir.display(), e))?;
    let free = free_space(dir)?;
    say!(
        "\n{} will be set up in {}",
        "\n{} を {} に用意します",
        i.name,
        dir.display()
    );
    say!(
        "Download {}, {} after conversion (needs {} free along the way; {} free now)",
        "取得 {}、変換後 {}(途中で必要な空き {}、今の空き {})",
        gb(left),
        gb(i.size),
        gb(need),
        gb(free)
    );
    for s in sources {
        println!(
            "  https://huggingface.co/{}/blob/{}/{}",
            s.repo, s.revision, s.file
        );
    }
    if free < need {
        return Err(no_space(need, free));
    }
    if !a.yes
        && !matches!(
            ask(pick("Start? [Y/n]: ", "始めますか? [Y/n]: "))?.as_str(),
            "" | "y" | "Y" | "yes"
        )
    {
        return Err(Error::Cancelled);
    }
    for s in sources {
        fetch(&s.url(), s, &dir.join(s.file))?;
    }
    say!("\nConverting", "\n変換しています");
    let [main, draft] = sources.map(|s| dir.join(s.file));
    model::run(&main, Some(&draft), &out, Quant::default())?;
    if !a.keep {
        for p in [main, draft] {
            fs::remove_file(&p).map_err(|e| Error::io(p.display(), e))?;
        }
    }
    Ok(out)
}

/// 起動するコマンドの引数を返す。準備だけなら `None`。
pub fn launch(a: Launch) -> Result<Option<Vec<OsString>>> {
    let m = Machine::detect()?;
    let Some(g) = &m.gpu else {
        return Err(Error::unsupported(pick(
            "no NVIDIA GPU was found. Check that its driver is installed",
            "NVIDIA の GPU が見つかりません。ドライバが入っているかを確かめてください",
        )));
    };
    say!(
        "{} (VRAM {}), RAM {}",
        "{}(VRAM {})、RAM {}",
        g.name,
        gb(g.vram_total),
        gb(m.ram_total)
    );
    let dir = folder(&a)?;
    let is = |s: &str, ext| {
        let e = Path::new(s).extension();
        e.is_some_and(|e| e.eq_ignore_ascii_case(ext))
    };
    if a.draft.is_some() && !a.model.as_ref().is_some_and(|s| is(s, "gguf")) {
        return Err(Error::invalid(pick(
            "--draft only works with a .gguf model",
            "--draft は .gguf のモデルでだけ使えます",
        )));
    }
    let path = match &a.model {
        Some(s) if is(s, "dnst") => {
            let path = PathBuf::from(s);
            judge(&m, &Dnst::open(&path)?.index, &a)?;
            path
        }
        Some(s) if is(s, "gguf") => link(&m, Path::new(s), &dir, &a)?,
        given => {
            let i = match given {
                Some(s) => CATALOG.iter().position(|i| i.id == s).ok_or_else(|| {
                    let all = CATALOG.each_ref().map(|i| i.id).join(pick(", ", "、"));
                    Error::invalid(tr!(
                        "model {s} is not in the list (choose from {all})",
                        "モデル {s} は一覧にありません(選べるのは {all})"
                    ))
                })?,
                None => {
                    let line = |i: &Item| {
                        let ready = dir.join(format!("{}.dnst", i.id)).exists();
                        let state = match ready {
                            true => pick("ready", "用意済み").into(),
                            false => tr!("download {}", "取得 {}", gb(i.main.size + i.draft.size)),
                        };
                        format!("{} ({state}): {}", i.name, pick(i.about[0], i.about[1]))
                    };
                    choose(
                        pick("Choose a model", "モデルを選んでください"),
                        &CATALOG.each_ref().map(line),
                    )?
                }
            };
            prepare(&m, &CATALOG[i], &dir, &a)?
        }
    };
    say!("\nModel {}", "\nモデル {}", path.display());
    if a.prepare {
        return Ok(None);
    }
    let serve = match (a.chat, a.serve) {
        (true, _) => false,
        (_, true) => true,
        _ if a.yes => true,
        _ => {
            let c = [
                pick("Chat in this terminal", "このターミナルで対話する"),
                pick("Start the API server", "API サーバーを動かす"),
            ]
            .map(String::from);
            choose(pick("How do you want to use it?", "どう使いますか?"), &c)? == 1
        }
    };
    let mut v: Vec<OsString> = vec!["densil".into()];
    if serve {
        say!(
            "\nOpenAI-compatible API: http://127.0.0.1:{}/v1",
            "\nOpenAI 互換の API: http://127.0.0.1:{}/v1",
            a.port
        );
        v.extend([
            "serve".into(),
            path.into(),
            "--port".into(),
            a.port.to_string().into(),
        ]);
    } else {
        v.extend(["run".into(), path.into()]);
    }
    Ok(Some(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalog_is_well_formed() {
        for i in &CATALOG {
            for s in [&i.main, &i.draft] {
                assert!(s.sha256.len() == 64 && s.revision.len() == 40 && s.size > 1 << 30);
            }
        }
        assert_ne!(CATALOG[0].id, CATALOG[1].id);
    }

    #[test]
    fn numbers_start_from_one() {
        assert_eq!(picked("", 2), Some(0));
        assert_eq!(picked("2", 2), Some(1));
        assert!(["0", "3", "x", "-1"].iter().all(|s| picked(s, 2).is_none()));
    }

    /// 目次が最初に読む分に収まらなければ、もっと読む。
    #[test]
    fn heads_are_read_from_files_and_urls() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("m.gguf");
        for long in [10, 40 << 20] {
            let mut b = b"GGUF\x03\0\0\0".to_vec();
            b.extend(0u64.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(b"k\x08\0\0\0");
            b.extend((long as u64).to_le_bytes());
            b.resize(b.len() + long, b'x');
            b.resize(b.len().next_multiple_of(32), 0);
            fs::write(&file, &b).unwrap();
            let slash = file.to_str().unwrap().replace('\\', "/");
            let url = format!("file:///{}", slash.trim_start_matches('/'));
            let n = b.len() as u64;
            for g in [head_of_file(&file, n), head_of_url(&url, n)] {
                assert_eq!(g.unwrap().meta.str("k").unwrap().len(), long);
            }
            fs::write(&file, &b[..b.len() / 2]).unwrap();
            assert!(head_of_file(&file, n / 2).is_err());
        }
        assert!(head_of_url("file:///no/such/file", 100).is_err());
    }

    /// 途中で切れた取得は続きから行い、壊れたファイルは残さない。
    #[test]
    fn downloads_resume_and_are_verified() {
        let dir = tempfile::tempdir().unwrap();
        let (from, to) = (dir.path().join("src"), dir.path().join("m.gguf"));
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect();
        fs::write(&from, &data).unwrap();
        let digest = sha256(&from).unwrap();
        let slash = from.to_str().unwrap().replace('\\', "/");
        let url = format!("file:///{}", slash.trim_start_matches('/'));
        let s = |sha256: &str| Source {
            repo: "",
            revision: "",
            file: "m.gguf",
            size: 300_000,
            sha256: sha256.to_owned().leak(),
        };
        fs::write(partial(&to), &data[..123_456]).unwrap();
        fetch(&url, &s(&digest), &to).unwrap();
        assert_eq!(fs::read(&to).unwrap(), data);
        fs::remove_file(&to).unwrap();
        fs::write(partial(&to), vec![0; 1000]).unwrap();
        assert!(matches!(
            fetch(&url, &s(&digest), &to),
            Err(Error::Format(_))
        ));
        assert!(!to.exists() && !partial(&to).exists());
        fetch(&url, &s(&digest), &to).unwrap();
        assert!(to.exists());
    }
}

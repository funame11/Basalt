//! `densil launch`。モデルの取得、変換、起動までを、案内しながら行う。

use crate::model;
use densil_core::{Error, Result, pick, say, tr};
use densil_format::convert::Quant;
use densil_format::dnst::Dnst;
use densil_plan::machine::{Machine, free_space};
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(clap::Args)]
pub struct Launch {
    /// Model name (muse or qwen3.8) or a .dnst file. If left out, choose from a list
    model: Option<String>,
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

const QWEN: &str = "ggml-org/Qwen3.8-27B-GGUF";
const QWEN_REVISION: &str = "04022f64f79dd60cc01a1916a0021683f6bf5a06";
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
            file: "Qwen3.8-27B-Q4_K_M.gguf",
            size: 19_403_678_976,
            sha256: "53c76c79094c8f908c185c12a7b341454be014f18bf43f140c4589890657c8cb",
        },
        draft: Source {
            repo: QWEN,
            revision: QWEN_REVISION,
            file: "dflash-Qwen3.8-27B-Q8_0.gguf",
            size: 2_056_414_752,
            sha256: "36217a655ca56629c8e7aa594ade5e9806bd379c9fbd8fdc63aa49d7d3d28ee0",
        },
        size: 16_850_000_000,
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

/// 動作を確かめた構成。表示される容量は、公称より少し小さい。
const VRAM: u64 = 7_500 << 20;
const RAM: u64 = 30_000 << 20;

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

/// `.dnst` を用意する。
fn prepare(i: &Item, dir: &Path, a: &Launch) -> Result<PathBuf> {
    let out = dir.join(format!("{}.dnst", i.id));
    if out.exists() {
        Dnst::open(&out)?;
        return Ok(out);
    }
    let sources = [&i.main, &i.draft];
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
        return Err(Error::Shortage(vec![densil_core::Shortage {
            what: pick(
                "disk space (use --dir to choose another drive)",
                "ディスクの空き(--dir で、別のドライブも選べます)",
            ),
            required: need,
            available: free,
        }]));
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
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            s.repo, s.revision, s.file
        );
        fetch(&url, s, &dir.join(s.file))?;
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
    if g.vram_total < VRAM || m.ram_total < RAM {
        say!(
            "Note: Densil has been tested with 8 GB of VRAM and 32 GB of RAM. It may not start with less",
            "注意: 動作を確かめたのは、VRAM 8 GB と RAM 32 GB の PC です。足りずに起動できないことがあります"
        );
    }
    let dir = folder(&a)?;
    let path = match &a.model {
        Some(s) if s.ends_with(".dnst") => PathBuf::from(s),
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
            prepare(&CATALOG[i], &dir, &a)?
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

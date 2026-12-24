//! `densil launch`。モデルの取得、変換、起動までを、案内しながら行う。

use crate::hub::{self, Address, Source, fetch, head_of_file, left};
use crate::measure;
use crate::model;
use densil_core::{Error, ModelConfig, Result, pick, say, tr};
use densil_format::convert::{Quant, outline};
use densil_format::dnst::{Dnst, Draft, Index};
use densil_format::gguf::Gguf;
use densil_format::tokenizer::TokenizerSpec;
use densil_plan::Place;
use densil_plan::machine::{Machine, free_space};
use densil_sched::{Basis, Forecast, Options};
use densil_text::{ChatTemplate, Tokenizer};
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::fs;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(clap::Args)]
pub struct Launch {
    /// Model name (muse or qwen3.8), a .gguf or .dnst file, or hf:owner/name on Hugging Face. If left out, choose from a list
    model: Option<String>,
    /// Drafter for a .gguf or hf: model: a DFlash-2 drafter, Gemma 4's MTP file, or a small model from the same family. A GGUF file, or hf:owner/name
    #[arg(long, value_name = "GGUF")]
    draft: Option<PathBuf>,
    /// Folder for models. Defaults to DENSIL_MODELS, or a standard per-user folder
    #[arg(short, long)]
    dir: Option<PathBuf>,
    /// NVIDIA GPU to use: its number in `densil doctor`, or part of its name. Defaults to the one with the most VRAM
    #[arg(long, value_name = "GPU")]
    gpu: Option<String>,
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
    /// Don't measure this PC's speed on the first start; use standard values
    #[arg(long)]
    no_measure: bool,
    /// Keep the downloaded GGUF after converting it
    #[arg(long)]
    keep: bool,
    /// `--draft` が小型モデルのときの、用意したファイル。
    #[arg(skip)]
    small: Option<Box<Small>>,
}

struct Small {
    path: PathBuf,
    index: Index,
}

struct Item {
    id: &'static str,
    name: &'static str,
    /// 英語と日本語。
    about: [&'static str; 2],
    /// 本体とドラフター。
    main: Source<'static>,
    draft: Source<'static>,
    /// 変換後のおおよその大きさ。
    size: u64,
}

const QWEN: &str = "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF";
const QWEN_REVISION: &str = "b00a77081c17303af762b6166ebfe0f07d0bfc90";
const QWEN_DRAFT: &str = "ggml-org/Qwen3.8-27B-GGUF";
const QWEN_DRAFT_REVISION: &str = "04022f64f79dd60cc01a1916a0021683f6bf5a06";
/// Qwen3 の候補を作る小型モデル。
const SMALL_QWEN3: &str = "bartowski/Qwen_Qwen3-0.6B-GGUF";
const MUSE: &str = "meta-models/Muse-Glimmer-1.5-30B-GGUF";
const MUSE_REVISION: &str = "916bf4e6737f6e99751310a7d4c569f21da516aa";

static CATALOG: [Item; 2] = [
    Item {
        id: "qwen3.8",
        name: "Qwen3.8 27B",
        about: [
            "the faster of the two, with adjustable reasoning or none",
            "速さを優先するならこちら。推論なしも可",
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
        about: [
            "4-bit weights from its own publisher",
            "配布元が作った 4 bit の重みを使う",
        ],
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

pub fn gb(n: u64) -> String {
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

fn confirm(a: &Launch) -> Result<()> {
    let ok = a.yes || {
        let s = ask(pick("Start? [Y/n]: ", "始めますか? [Y/n]: "))?;
        matches!(s.as_str(), "" | "y" | "Y" | "yes")
    };
    ok.then_some(()).ok_or(Error::Cancelled)
}

/// 1 から始まる番号で選ばせる。空なら 1。
fn choose(title: &str, choices: &[String]) -> Result<usize> {
    println!("\n{title}");
    let width = choices.len().to_string().len();
    for (i, c) in choices.iter().enumerate() {
        println!("  {:>width$}. {c}", i + 1);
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

pub fn size(p: &Path) -> u64 {
    fs::metadata(p).map_or(0, |m| m.len())
}

/// 文字と会話の扱いに対応しているか。重みを読む前に確かめる。
fn check_text<B: AsRef<[u8]>>(g: &Gguf<B>) -> Result<()> {
    let spec = TokenizerSpec::from_meta(&g.meta)?;
    let t = Tokenizer::new(&spec)?;
    if let Some(c) = &spec.chat_template {
        ChatTemplate::new(c, t.bos_text(), t.eos_text())?;
    }
    Ok(())
}

/// 起動の前に、動くか、重みをどこに置くか、どのくらいの速さかを示す。
fn outlook(m: &Machine, i: &Index, a: &Launch) -> Result<()> {
    let small = a.small.as_ref().map(|s| &s.index);
    let f = Forecast::new(m.clone(), i, small, &Options::default())?;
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
        match (f.basis != Basis::Standard, p.draft) {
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
    // 14B で確かめた組(docs/plan/PHASE4.md 5.3)。ずっと小さいモデルでは、候補を作る時間のほうが惜しい
    let large = i.model.n_layer() > 36 && i.model.vocab == 151_936;
    if a.draft.is_none() && !p.draft && i.model.arch == "qwen3" && large {
        say!(
            "  Tip: a small model makes it faster. Add --draft hf:{SMALL_QWEN3}",
            "  ヒント: 小型モデルを付けると速くなります。--draft hf:{SMALL_QWEN3} を付けてください"
        );
    }
    Ok(())
}

/// いまの空きでは動かないとき、用意だけなら知らせて続ける。
fn judge(m: &Machine, i: &Index, a: &Launch) -> Result<()> {
    match outlook(m, i, a) {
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
///
/// `show` は、置き方と見込みを示し、動くかを確かめる。
fn link(
    model: &Path,
    draft: Option<&Path>,
    dir: &Path,
    show: impl Fn(&Index) -> Result<()>,
) -> Result<PathBuf> {
    let full = |p: &Path| std::path::absolute(p).map_err(|e| Error::io(p.display(), e));
    let when = |p: &Path| {
        let t = fs::metadata(p).and_then(|m| m.modified());
        t.map_err(|e| Error::io(p.display(), e))
    };
    let model = full(model)?;
    let draft = draft.map(full).transpose()?;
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
                show(&d.index)?;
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
    show(&index)?;
    fs::create_dir_all(&dir).map_err(|e| Error::io(dir.display(), e))?;
    let of = |d: &'_ Option<Draft>| d.iter().flat_map(|d| d.tensors.clone()).collect::<Vec<_>>();
    // 専用のドラフターはいつも写す。本体と MTP は、形式を変えるものだけ
    let (draft_copy, mtp) = (of(&index.draft), of(&index.mtp));
    let own = index.tensors.iter().chain(&mtp);
    let written = own.filter(|t| t.from.is_empty()).chain(&draft_copy);
    let need = written.map(|t| t.blob.len).sum::<u64>() + (64 << 20);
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
    let peek = |s: &Source| s.head(&dir.join(s.file));
    judge(m, &outline(&peek(&i.main)?, Some(&peek(&i.draft)?))?, a)?;
    let left: u64 = sources.iter().map(|s| left(s, &dir.join(s.file))).sum();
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
        println!("  {}", s.page());
    }
    if free < need {
        return Err(no_space(need, free));
    }
    confirm(a)?;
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

/// 一覧で示す、1 つのファイルの見込み。
enum Hope {
    /// 速さ、ドラフターを使えるか、4 bit に変換するか。
    Runs(f64, bool, bool),
    /// いまの空きメモリでは動かない。
    Short,
    /// 対応していない理由。
    No(String),
}

fn hope(
    m: &Machine,
    g: Result<Gguf<Vec<u8>>>,
    draft: Option<&Gguf<Vec<u8>>>,
    small: Option<&Index>,
) -> Hope {
    let run = || {
        let g = g?;
        let i = outline(&g, draft)?;
        let raw = g.tensors.iter().all(|t| !t.encoding.is_quantized());
        Ok((
            Forecast::new(m.clone(), &i, small, &Options::default())?,
            raw,
        ))
    };
    match run() {
        Ok((f, raw)) => Hope::Runs(f.speed(), f.plan.draft, raw),
        Err(Error::Shortage(_)) => Hope::Short,
        Err(e) => Hope::No(e.to_string().replace('\n', " ")),
    }
}

/// 配布物の中から 1 つを選ばせる。本体は取得せず、目次だけで見込みを示す。
fn pick_file<'a>(
    m: &Machine,
    all: &[Source<'a>],
    draft: Option<&Gguf<Vec<u8>>>,
    dir: &Path,
    a: &Launch,
) -> Result<Source<'a>> {
    let small = a.small.as_ref().map(|s| &s.index);
    say!(
        "Reading the headers of {} files. The models themselves are not downloaded yet",
        "{} 個のファイルの目次を読んでいます。本体はまだ取得しません",
        all.len()
    );
    // 語彙は量子化によらないので、1 つだけ全体を読む。両端の大きさのものは、別の用途のことがある
    let first = &all[all.len() / 2];
    let like = first.head(&first.place(dir))?;
    check_text(&like)?;
    let next = AtomicUsize::new(0);
    let work = || {
        let mut v = Vec::new();
        while let Some(s) = all.get(next.fetch_add(1, Ordering::Relaxed)) {
            v.push((s, hope(m, hub::sibling(s, &like), draft, small)));
        }
        v
    };
    let mut rows: Vec<_> = std::thread::scope(|t| {
        let all: Vec<_> = (0..8).map(|_| t.spawn(work)).collect();
        let done = all.into_iter().map(|h| h.join().expect("no panic"));
        done.flatten().collect()
    });
    rows.sort_by_key(|(s, _)| std::cmp::Reverse(s.size));
    let (mut runs, mut lines) = (Vec::new(), Vec::new());
    let width = rows.iter().map(|(s, _)| s.file.len()).max().unwrap_or(0);
    for (s, h) in rows {
        let name = format!("{:<width$}  {:>8}", s.file, gb(s.size));
        let why = match h {
            Hope::Runs(speed, draft, raw) => {
                let how = match draft {
                    true => pick("with a drafter", "ドラフターあり"),
                    false => pick("no drafter", "ドラフターなし"),
                };
                let raw = match raw {
                    true => pick(", converted to 4-bit", "、4 bit に変換"),
                    false => "",
                };
                lines.push(tr!(
                    "{name}  about {speed:>2.0} tok/s, {how}, {}{raw}",
                    "{name}  約 {speed:>2.0} tok/s、{how}、{}{raw}",
                    s.status()
                ));
                runs.push(*s);
                continue;
            }
            Hope::Short => pick("not enough free memory", "空きメモリが足りない").into(),
            Hope::No(e) => e,
        };
        println!("  -  {name}  {why}");
    }
    match runs.is_empty() {
        true => Err(Error::unsupported(pick(
            "nothing here runs on this PC right now",
            "この中に、いまこの PC で動くものはありません",
        ))),
        false => Ok(runs[choose(pick("Choose a file", "ファイルを選んでください"), &lines)?]),
    }
}

/// Hugging Face の GGUF を取得し、それを指す `.dnst` を作る。
fn from_hub(m: &Machine, at: &Address, dir: &Path, a: &Launch) -> Result<PathBuf> {
    let repo = at.look()?;
    let models = repo.models()?;
    // ドラフターは、指定があればそれを、なければ一緒に配布されているものを使う
    let named = a.draft.as_deref().and_then(Path::to_str);
    let other = named.and_then(Address::parse).transpose()?;
    let other = other.map(|d| Ok((d.look()?, d.file))).transpose()?;
    let draft = match &other {
        Some((r, Some(f))) => Some(r.file(f)?),
        Some((r, None)) => Some(r.drafter().ok_or_else(|| {
            Error::invalid(pick(
                "no DFlash-2 drafter was found there. Give the file name too",
                "そこに DFlash-2 のドラフターが見つかりません。ファイル名も付けてください",
            ))
        })?),
        None if a.draft.is_some() || a.small.is_some() => None,
        None => repo.drafter(),
    };
    let known = CATALOG.iter().find(|i| repo.is_about(i.name));
    if let (None, None, None, Some(i)) = (&draft, &a.draft, &a.small, known) {
        say!(
            "Tip: a drafter makes it faster. Add --draft hf:{}/{}",
            "ヒント: ドラフターを付けると速くなります。--draft hf:{}/{} を付けてください",
            i.draft.repo,
            i.draft.file
        );
    }
    let draft_at = match &draft {
        Some(s) => Some(s.place(dir)),
        None => a.draft.clone(),
    };
    let d = match (&draft, &draft_at) {
        (Some(s), Some(p)) => Some(s.head(p)?),
        (None, Some(p)) => Some(head_of_file(p, size(p))?),
        _ => None,
    };
    let main = match &at.file {
        Some(f) => repo.file(f)?,
        None if models.len() == 1 => models[0],
        None if a.yes => {
            return Err(Error::invalid(tr!(
                "there are several files, so add one to the address, for example hf:.../{}",
                "ファイルが複数あるので、hf:.../{} のように 1 つを指定してください",
                models[0].file
            )));
        }
        None => pick_file(m, &models, d.as_ref(), dir, a)?,
    };
    let main_at = main.place(dir);
    let g = main.head(&main_at)?;
    check_text(&g)?;
    judge(m, &outline(&g, d.as_ref())?, a)?;
    say!("  Status: {}", "  状態: {}", main.status());
    let mut all = vec![(main, main_at.clone())];
    all.extend(draft.zip(draft_at.clone()));
    // ドラフターは、変換したものをもう 1 つ置く
    download(&all, draft.map_or(0, |s| s.size), dir, a)?;
    link(&main_at, draft_at.as_deref(), dir, |_| Ok(()))
}

/// まだないファイルを、確かめてから取得する。`more` は、取得した後に使うディスクの大きさ。
fn download(all: &[(Source, PathBuf)], more: u64, dir: &Path, a: &Launch) -> Result<()> {
    let rest: u64 = all.iter().map(|(s, p)| left(s, p)).sum();
    if rest > 0 {
        let need = rest + more + (1 << 30);
        fs::create_dir_all(dir).map_err(|e| Error::io(dir.display(), e))?;
        let free = free_space(dir)?;
        say!(
            "\nDownload {} to {} ({} free now)",
            "\n{} を {} に取得します(今の空き {})",
            gb(rest),
            dir.display(),
            gb(free)
        );
        all.iter().for_each(|(s, _)| println!("  {}", s.page()));
        if free < need {
            return Err(no_space(need, free));
        }
        confirm(a)?;
    }
    for (s, p) in all {
        let folder = p.parent().expect("inside the model folder");
        fs::create_dir_all(folder).map_err(|e| Error::io(folder.display(), e))?;
        fetch(&s.url(), s, p)?;
    }
    Ok(())
}

/// `--draft` が、1 つの完結したモデルを指していれば、小型モデルとして用意する。DFlash-2 なら `None`。
fn small(a: &Launch, dir: &Path) -> Result<Option<Small>> {
    let Some(given) = &a.draft else {
        return Ok(None);
    };
    let ready = |path: PathBuf| {
        let index = Dnst::open(&path)?.index;
        Ok(Some(Small { path, index }))
    };
    let whole = |g: &Gguf<Vec<u8>>| ModelConfig::from_meta(&g.meta).is_ok();
    let make = |p: &Path| ready(link(p, None, dir, |_| Ok(()))?);
    if given.extension().is_some_and(|e| e == "dnst") {
        return ready(given.clone());
    }
    let Some(at) = given.to_str().and_then(Address::parse).transpose()? else {
        return match whole(&head_of_file(given, size(given))?) {
            true => make(given),
            false => Ok(None),
        };
    };
    let repo = at.look()?;
    let s = match &at.file {
        Some(f) => repo.file(f)?,
        None if repo.drafter().is_some() => return Ok(None),
        None => repo.small()?,
    };
    let to = s.place(dir);
    if !whole(&s.head(&to)?) {
        return Ok(None);
    }
    say!(
        "\n{} will draft for the model",
        "\n候補を作る小型モデル: {}",
        s.name()
    );
    download(&[(s, to.clone())], 0, dir, a)?;
    make(&to)
}

/// 起動するコマンドの引数を返す。準備だけなら `None`。
pub fn launch(mut a: Launch) -> Result<Option<Vec<OsString>>> {
    let m = Machine::detect(a.gpu.as_deref())?;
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
    if !a.no_measure {
        measure::if_needed(&m, 0);
    }
    let dir = folder(&a)?;
    a.small = small(&a, &dir)?.map(Box::new);
    if a.small.is_some() {
        a.draft = None;
    }
    let is = |s: &str, ext| {
        let e = Path::new(s).extension();
        e.is_some_and(|e| e.eq_ignore_ascii_case(ext))
    };
    let hub = a.model.as_deref().and_then(Address::parse).transpose()?;
    if a.draft.is_some() && hub.is_none() && !a.model.as_ref().is_some_and(|s| is(s, "gguf")) {
        return Err(Error::invalid(pick(
            "a DFlash-2 drafter only works with a .gguf or hf: model",
            "DFlash-2 のドラフターは、.gguf か hf: のモデルでだけ使えます",
        )));
    }
    let path = match &a.model {
        _ if let Some(at) = &hub => from_hub(&m, at, &dir, &a)?,
        Some(s) if is(s, "dnst") => {
            let path = PathBuf::from(s);
            judge(&m, &Dnst::open(&path)?.index, &a)?;
            path
        }
        Some(s) if is(s, "gguf") => {
            let show = |i: &Index| judge(&m, i, &a);
            link(Path::new(s), a.draft.as_deref(), &dir, show)?
        }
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
    if let Some(s) = a.small {
        v.extend(["--draft-model".into(), s.path.into()]);
    }
    if a.no_measure {
        v.push("--no-measure".into());
    }
    if let Some(g) = a.gpu {
        v.extend(["--gpu".into(), g.into()]);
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
}

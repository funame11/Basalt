//! Hugging Face にあるファイルの一覧、目次の読み込み、取得。
//!
//! 一覧とファイル名は配布元が決めたもので、信用しない。パスと URL に使える文字だけを通す。

use crate::launch::{gb, size};
use densil_core::{Error, Result, pick, say, tr};
use densil_format::gguf::Gguf;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

const SITE: &str = "https://huggingface.co";

/// 目次を最初に読む大きさ。長さは読むまで分からないが、ほとんどは収まる。
const HEAD: u64 = 32 << 20;

/// 同じ GGUF の llama.cpp と、`docs/QUALITY.md` の許容差で一致したファイルの SHA-256。
const VERIFIED: [&str; 13] = [
    // Muse-Glimmer-1.5-30B-INT4-Q4_K
    "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
    // Qwen3.8-27B-GSQ-RCO-IQ3_S
    "64b53b64c7aa39f20a7e54bd80582fe595b1d745624ee8a72e92508c0326d810",
    // Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp
    "63f29a2189a6b4cc31f81e093d3856ad293a5583114439f41ae1ed7af4093262",
    // Qwen_Qwen3-14B-Q4_K_M(bartowski)
    "915913e22399475dbe6c968ac014d9f1fbe08975e489279aede9d5c7b2c98eb6",
    // mistralai_Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M(bartowski)
    "80f5bda68f156f12650ca03a0a2dbfae06a215ac41caa773b8631a479f82415e",
    // Qwen2.5-7B-Instruct-Q4_K_M(bartowski)
    "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
    // mistralai_Ministral-3-8B-Instruct-2512-Q4_K_M(bartowski)
    "7deb50ecb3afca928f0aa6dccdb87ed4ce4ab3991797e5fc0e0dedb92754802a",
    // granite-4.1-8b-Q4_K_M(ibm-granite)
    "ed902ac9eb6adce5a90c6a08c8ea201b50e23fdc5976d1cd0362006afac5309e",
    // allenai_Olmo-3-7B-Instruct-Q4_K_M(bartowski)
    "f20a42d5d72d467c11aebd2de940389c4ad9511febf14957dbcfd3789bedf3bf",
    // THUDM_GLM-4-32B-0414-IQ2_M(bartowski)
    "8e8deaf84e54b420f5bb4ec59938d75319a8ee1c2fe1c3173eb6941e3a55bd07",
    // Qwen2.5-7B-Instruct-Q4_0(bartowski)
    "b878c7e0729b96b9cb0c9f1a8e944a8b20d5d09df811540537f09c85a065b5c2",
    // gemma-4-12b-it-Q4_K_M(unsloth)
    "0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42",
    // gemma-4-31B-it-Q4_K_M(unsloth)
    "38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84",
];

/// 取得するファイル。中身が後から変わらないよう、版と SHA-256 まで決めておく。
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub repo: &'a str,
    pub revision: &'a str,
    pub file: &'a str,
    pub size: u64,
    pub sha256: &'a str,
}

impl Source<'_> {
    fn at(&self, kind: &str) -> String {
        let Self {
            repo,
            revision,
            file,
            ..
        } = self;
        format!("{SITE}/{repo}/{kind}/{revision}/{file}").replace(' ', "%20")
    }

    pub fn url(&self) -> String {
        self.at("resolve")
    }

    /// ブラウザで開くページ。
    pub fn page(&self) -> String {
        self.at("blob")
    }

    /// 実物で確かめたファイルか。
    pub fn status(&self) -> &'static str {
        match VERIFIED.contains(&self.sha256) {
            true => pick("verified", "検証済み"),
            false => pick("not verified", "未検証"),
        }
    }

    pub fn name(&self) -> &str {
        self.file.rsplit('/').next().unwrap_or(self.file)
    }

    /// 同じ名前で中身が違うファイルを取り違えないよう、中身で分けて置く。
    pub fn place(&self, dir: &Path) -> PathBuf {
        let id = &self.sha256[..8];
        dir.join("hf").join(self.repo).join(id).join(self.name())
    }

    /// 目次。取得済みなら、手元のファイルから読む。
    pub fn head(&self, local: &Path) -> Result<Gguf<Vec<u8>>> {
        match size(local) == self.size {
            true => head_of_file(local, self.size),
            false => head(self.size, |n| range(&self.url(), 0, n)),
        }
    }
}

/// `hf:<所有者>/<名前>[@版][/<ファイル>]`。
#[derive(Debug, PartialEq)]
pub struct Address {
    repo: String,
    revision: String,
    pub file: Option<String>,
}

fn plain(s: &str) -> bool {
    let ok = |c: char| c.is_ascii_alphanumeric() || "-_.".contains(c);
    !s.is_empty() && !s.starts_with(['.', '-']) && !s.ends_with('.') && s.chars().all(ok)
}

/// フォルダを出たり、別の意味に解釈されたりしない名前か。
fn safe(path: &str) -> bool {
    let ok = |c: char| c.is_ascii_alphanumeric() || "-_.+ ()".contains(c);
    path.split('/').all(|s| {
        !s.is_empty() && !s.starts_with(['.', ' ']) && s.trim_end() == s && s.chars().all(ok)
    })
}

impl Address {
    /// `hf:` で始まらなければ `None`。
    pub fn parse(s: &str) -> Option<Result<Self>> {
        let s = s.strip_prefix("hf:")?;
        Some(Self::read(s).ok_or_else(|| {
            Error::invalid(tr!(
                "cannot read hf:{s}. Write it as hf:owner/name or hf:owner/name/file.gguf",
                "hf:{s} を読めません。hf:所有者/名前 か、hf:所有者/名前/ファイル.gguf の形で書いてください"
            ))
        }))
    }

    fn read(s: &str) -> Option<Self> {
        let mut parts = s.trim_end_matches('/').splitn(3, '/');
        let (owner, name, file) = (parts.next()?, parts.next()?, parts.next());
        let (name, revision) = name.split_once('@').unwrap_or((name, "main"));
        let ok = [owner, name, revision].into_iter().all(plain) && file.is_none_or(safe);
        ok.then(|| Self {
            repo: format!("{owner}/{name}"),
            revision: revision.into(),
            file: file.map(Into::into),
        })
    }

    /// 配布物を調べ、いまの版に固定する。
    pub fn look(&self) -> Result<Repo> {
        let api = format!("{SITE}/api/models/{}", self.repo);
        let v = json(&format!("{api}/revision/{}", self.revision))?;
        if !matches!(v["gated"], Value::Bool(false) | Value::Null) {
            return Err(Error::unsupported(tr!(
                "{} asks you to accept its terms first. Download the GGUF from {SITE}/{0} yourself, then use densil launch <file.gguf>",
                "{} は、利用条件への同意が要ります。{SITE}/{0} から GGUF を自分で取得し、densil launch <ファイル.gguf> で動かしてください",
                self.repo
            )));
        }
        let revision = v["sha"].as_str().filter(|s| plain(s)).ok_or_else(strange)?;
        let list = json(&format!("{api}/tree/{revision}?recursive=true"))?;
        Ok(Repo {
            id: self.repo.clone(),
            revision: revision.into(),
            files: files(&list)?,
        })
    }
}

fn strange() -> Error {
    Error::format(pick(
        "Hugging Face sent an answer Densil cannot read",
        "Hugging Face の応答を読めません",
    ))
}

struct Entry {
    path: String,
    size: u64,
    sha256: String,
}

/// 一覧から、SHA-256 の分かる GGUF だけを取り出す。大きい順。
fn files(list: &Value) -> Result<Vec<Entry>> {
    let hex = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
    let one = |v: &Value| {
        let path = v["path"].as_str()?;
        let sha256 = v["lfs"]["oid"].as_str()?;
        (path.to_ascii_lowercase().ends_with(".gguf") && safe(path) && hex(sha256)).then(|| Entry {
            path: path.into(),
            size: v["size"].as_u64().unwrap_or(0),
            sha256: sha256.to_ascii_lowercase(),
        })
    };
    let all = list.as_array().ok_or_else(strange)?;
    let mut v: Vec<_> = all.iter().filter_map(one).collect();
    v.sort_by_key(|e| std::cmp::Reverse(e.size));
    Ok(v)
}

pub struct Repo {
    id: String,
    revision: String,
    files: Vec<Entry>,
}

/// 名前から分かる用途。中身は、選んだあとに目次で確かめる。
#[derive(PartialEq)]
enum Role {
    Model,
    Drafter,
    /// 画像の入力、MTP だけのファイル、`imatrix`、分割されたファイル。
    Other,
}

fn role(path: &str) -> Role {
    let s = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
    let starts = |v: &[&str]| v.iter().any(|p| s.starts_with(p));
    match () {
        // Gemma 4 の MTP は、別のファイルのまま使える
        _ if starts(&["dflash", "mtp-gemma-4"]) => Role::Drafter,
        _ if starts(&["mtp-", "imatrix"]) || s.contains("mmproj") || s.contains("-of-0") => {
            Role::Other
        }
        _ => Role::Model,
    }
}

impl Repo {
    fn source<'a>(&'a self, e: &'a Entry) -> Source<'a> {
        Source {
            repo: &self.id,
            revision: &self.revision,
            file: &e.path,
            size: e.size,
            sha256: &e.sha256,
        }
    }

    /// 配布物の名前に、モデルの名前(`Qwen3.8 27B` など)が入っているか。
    pub fn is_about(&self, name: &str) -> bool {
        let low = |s: &str| s.to_ascii_lowercase().replace(' ', "-");
        low(&self.id).contains(&low(name))
    }

    pub fn models(&self) -> Result<Vec<Source<'_>>> {
        let is = |e: &&Entry| role(&e.path) == Role::Model;
        let v: Vec<_> = self
            .files
            .iter()
            .filter(is)
            .map(|e| self.source(e))
            .collect();
        match v.is_empty() {
            false => Ok(v),
            true => Err(Error::unsupported(tr!(
                "{} has no single-file GGUF model",
                "{} には、1 つのファイルになった GGUF のモデルがありません",
                self.id
            ))),
        }
    }

    pub fn file(&self, path: &str) -> Result<Source<'_>> {
        let e = self.files.iter().find(|e| e.path == path);
        e.map(|e| self.source(e)).ok_or_else(|| {
            Error::invalid(tr!(
                "{} has no file named {path}",
                "{} に {path} というファイルはありません",
                self.id
            ))
        })
    }

    /// 一緒に配布されている、DFlash-2 か Gemma 4 の MTP のドラフター。精度は 8 bit で足りる。
    pub fn drafter(&self) -> Option<Source<'_>> {
        // Gemma 4 の DFlash-2 には、まだ対応していない
        let gemma = |e: &Entry| e.path.to_ascii_lowercase().contains("gemma-4");
        let fits = |e: &&Entry| !gemma(e) || !e.path.to_ascii_lowercase().contains("dflash");
        let all = || {
            let own = self.files.iter().filter(|e| role(&e.path) == Role::Drafter);
            own.filter(fits)
        };
        let best = all().find(|e| e.path.to_ascii_uppercase().contains("Q8_0"));
        best.or_else(|| all().next_back()).map(|e| self.source(e))
    }
}

impl Repo {
    /// 候補を作る小型モデルとして使うファイル。小さいので、量子化は選ばせずに Q4_K_M にする。
    pub fn small(&self) -> Result<Source<'_>> {
        let all = self.models()?;
        let usual = |s: &&Source| s.file.to_ascii_uppercase().contains("Q4_K_M");
        match (all.iter().find(usual), &all[..]) {
            (Some(s), _) | (None, [s]) => Ok(*s),
            _ => Err(Error::invalid(tr!(
                "{} has several files. Add a file name to choose one, for example hf:{0}/{}",
                "{} にはファイルが複数あります。hf:{0}/{} のように、ファイル名も付けてください",
                self.id,
                all[0].file
            ))),
        }
    }
}

/// curl の出力。`parts` は、続けて読む範囲ごとの引数。
fn curl(url: &str, parts: &[Vec<String>], limit: u64) -> Result<Vec<u8>> {
    let mut c = Command::new("curl");
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
            c.arg("--next");
        }
        c.args(["-fsSL", "--proto-redir", "=https", "--retry", "3"]);
        c.args(["--connect-timeout", "30", "--max-filesize"]);
        c.arg(limit.to_string()).args(p).arg(url);
    }
    let out = c.output().map_err(|e| Error::io("curl", e))?;
    match out.status.success() {
        true => Ok(out.stdout),
        false => {
            let why = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            Err(Error::io(url, std::io::Error::other(why)))
        }
    }
}

fn span(from: u64, to: u64) -> Vec<String> {
    vec!["-r".into(), format!("{from}-{}", to - 1)]
}

fn range(url: &str, from: u64, to: u64) -> Result<Vec<u8>> {
    curl(url, &[span(from, to)], to - from)
}

fn json(url: &str) -> Result<Value> {
    let b = curl(url, &[Vec::new()], 64 << 20).map_err(|e| match e {
        // 401 は、非公開のものと、存在しないものの両方で返る
        Error::Io { source, .. }
            if [" 401", " 404"]
                .iter()
                .any(|c| source.to_string().contains(c)) =>
        {
            Error::invalid(tr!(
                "not found on Hugging Face, or private ({url})",
                "Hugging Face に見つからないか、非公開です({url})"
            ))
        }
        e => e,
    })?;
    serde_json::from_slice(&b).map_err(|_| strange())
}

/// 目次を含む、ファイルの先頭。`size` はファイル全体の大きさ。
fn head(size: u64, read: impl Fn(u64) -> Result<Vec<u8>>) -> Result<Gguf<Vec<u8>>> {
    match Gguf::head(read(HEAD.min(size))?, size as usize) {
        Err(Error::Format(_)) if size > HEAD => {
            Gguf::head(read((160 << 20).min(size))?, size as usize)
        }
        r => r,
    }
}

pub fn head_of_file(p: &Path, size: u64) -> Result<Gguf<Vec<u8>>> {
    head(size, |n| {
        let io = |e| Error::io(p.display(), e);
        let mut b = Vec::new();
        let f = File::open(p).map_err(io)?;
        f.take(n).read_to_end(&mut b).map_err(io)?;
        Ok(b)
    })
}

/// 同じ配布物の、別の量子化の目次。大半を占める語彙は `like` と同じとみなし、テンソルの一覧だけを読む。
///
/// 見込みを示すためだけに使う。選んだファイルは、改めて全体の目次を読んで確かめる。
pub fn sibling(s: &Source, like: &Gguf<Vec<u8>>) -> Result<Gguf<Vec<u8>>> {
    let at = like.list() as u64;
    let near = span(at.saturating_sub(64 << 10), (at + (1 << 20)).min(s.size));
    let quick = curl(&s.url(), &[span(0, 24), near], 2 << 20)?;
    match like.with_list(&quick) {
        Some(g) => Ok(g),
        None => head(s.size, |n| range(&s.url(), 0, n)),
    }
}

pub fn partial(to: &Path) -> PathBuf {
    let mut name = OsString::from(to);
    name.push(".partial");
    name.into()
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
pub fn fetch(url: &str, s: &Source, to: &Path) -> Result<()> {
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
            .args(["-fL", "--progress-bar", "--retry", "10"])
            .args(["--retry-delay", "3", "--retry-all-errors"])
            .args(["--connect-timeout", "30", "-C", "-", "-o"])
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

/// まだ取得していないバイト数。
pub fn left(s: &Source, to: &Path) -> u64 {
    s.size.saturating_sub(size(to).max(size(&partial(to))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remote(url: &str, size: u64) -> Result<Gguf<Vec<u8>>> {
        head(size, |n| range(url, 0, n))
    }

    #[test]
    fn addresses_are_read_and_checked() {
        let read = |s: &str| Address::parse(s).unwrap();
        let a = read("hf:owner/My-Model.GGUF@v1/sub/m Q4.gguf").unwrap();
        assert_eq!(a.repo, "owner/My-Model.GGUF");
        assert_eq!(a.revision, "v1");
        assert_eq!(a.file.as_deref(), Some("sub/m Q4.gguf"));
        let a = read("hf:owner/name/").unwrap();
        assert_eq!((a.revision.as_str(), a.file), ("main", None));
        for bad in [
            "hf:",
            "hf:owner",
            "hf:owner/",
            "hf:../x",
            "hf:o/n@",
            "hf:o/n?x",
            "hf:-o/n",
            "hf:o/n/../../m.gguf",
            "hf:o/n/a//b.gguf",
            "hf:o/n/C:\\m.gguf",
            "hf:o/n/m\n.gguf",
        ] {
            assert!(read(bad).is_err(), "{bad}");
        }
        assert!(Address::parse("C:/m.gguf").is_none());
    }

    /// 配布元が決めた名前のうち、フォルダを出るものや、中身を確かめられないものは一覧に入れない。
    #[test]
    fn lists_keep_only_files_that_are_safe_to_download() {
        let one = |path: &str, size: u64, oid: &str| serde_json::json!({"path": path, "size": size, "lfs": {"oid": oid}});
        let id = "ab".repeat(32);
        let list = Value::Array(vec![
            one("small.gguf", 1, &id),
            one("sub/big.GGUF", 9, &id),
            one("dflash-m-BF16.gguf", 4, &id),
            one("dflash-m-Q8_0.gguf", 3, &id),
            one("mmproj-m.gguf", 2, &id),
            one("m-00001-of-00002.gguf", 8, &id),
            one("../out.gguf", 5, &id),
            one("a\\b.gguf", 5, &id),
            one("esc\u{1b}[0m.gguf", 5, &id),
            one("nohash.gguf", 5, "xyz"),
            one("README.md", 5, &id),
        ]);
        let r = Repo {
            id: "o/n".into(),
            revision: "r".into(),
            files: files(&list).unwrap(),
        };
        let names: Vec<_> = r.models().unwrap().iter().map(|s| s.file).collect();
        assert!(!r.is_about("Qwen3.8 27B") && r.is_about("N"));
        assert_eq!(names, ["sub/big.GGUF", "small.gguf"]);
        let d = r.drafter().unwrap();
        assert_eq!(d.file, "dflash-m-Q8_0.gguf");
        assert_eq!(
            d.url(),
            "https://huggingface.co/o/n/resolve/r/dflash-m-Q8_0.gguf"
        );
        let at = r.file("sub/big.GGUF").unwrap().place(Path::new("d"));
        assert_eq!(at, Path::new("d/hf/o/n/abababab/big.GGUF"));
        assert!(r.file("../out.gguf").is_err() && files(&Value::Null).is_err());
        // Gemma 4 では、一緒に置かれた DFlash-2 ではなく MTP を選ぶ
        let mut g = r;
        g.files.retain(|e| e.path.contains("dflash"));
        for (e, name) in g.files.iter_mut().zip(["dflash-gemma-4", "mtp-gemma-4"]) {
            e.path = format!("{name}-31B-it-Q8_0.gguf");
        }
        assert_eq!(g.drafter().unwrap().file, "mtp-gemma-4-31B-it-Q8_0.gguf");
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
            for g in [head_of_file(&file, n), remote(&url, n)] {
                assert_eq!(g.unwrap().meta.str("k").unwrap().len(), long);
            }
            fs::write(&file, &b[..b.len() / 2]).unwrap();
            assert!(head_of_file(&file, n / 2).is_err());
        }
        assert!(remote("file:///no/such/file", 100).is_err());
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

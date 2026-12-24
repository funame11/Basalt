//! `.dnst` の読み書き。形式の定義は docs/FORMAT.md にある。

use crate::tokenizer::TokenizerSpec;
use densil_core::{
    DraftConfig, DraftKind, Encoding, Error, ModelConfig, Result, TensorKind, TensorRole, pick, tr,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const MAGIC: [u8; 8] = *b"DNSLDNST";
/// 書く版。1 も読める。
pub const VERSION: u32 = 4;
/// 先頭のヘッダーの大きさで、データを置く境界でもある。
pub const ALIGN: u64 = 4096;
const FIXED: usize = 72;
/// 目次の大きさの上限。壊れたファイルで巨大な領域を確保しないため。
const MAX_INDEX: u64 = 64 << 20;

/// ファイル内の 1 区画。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Blob {
    pub offset: u64,
    pub len: u64,
    /// 中身の BLAKE3(16 進)。
    pub blake3: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub encoding: Encoding,
    /// 行列のうち、この行から `rows` 行を持つ。行の途中で形式が変わる行列だけ、同じ名前でいくつかに分かれる。
    #[serde(default, skip_serializing_if = "is_zero")]
    pub first_row: u32,
    pub rows: u32,
    pub cols: u32,
    /// 行列積の結果に掛ける数。NVFP4 の配布物だけが、1 でない値を持つ。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor: Option<f32>,
    #[serde(flatten)]
    pub blob: Blob,
    /// 空でなければ、データは `Index::source` のこの範囲を順につないだもの。`blob.offset` は使わない。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub from: Vec<Span>,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// 別のファイルの中の範囲。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub offset: u64,
    pub len: u64,
}

/// 重みを写さずに読む、元の GGUF。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Source {
    pub path: PathBuf,
    pub size: u64,
}

/// モデルが推奨するサンプリング設定。
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SamplingHint {
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Draft {
    pub config: DraftConfig,
    pub tensors: Vec<Entry>,
}

impl Draft {
    /// 本体と組み合わせて計算できるかを確かめる。できなくても、本体だけなら動かせる。
    pub fn check(&self, c: &ModelConfig) -> Result<()> {
        self.config.check_target(c)?;
        let mut seen = std::collections::HashMap::new();
        for t in &self.tensors {
            let role = DraftKind::parse(&t.name)
                .filter(|(k, l)| {
                    k.is_in(self.config.kind) && l.is_none_or(|l| l < self.config.n_layer)
                })
                .ok_or_else(|| {
                    Error::unsupported(tr!("drafter tensor {}", "ドラフターのテンソル {}", t.name))
                })?;
            let (rows, cols) = self.config.shape(role.0, role.1, c.d_model);
            // 行の途中で形式が変わる行列は、続きの行を別の項目で持つ
            let next = seen.entry(role).or_insert(0);
            let fits = t.first_row == *next && t.rows <= rows - *next && t.cols == cols;
            *next += t.rows;
            if !fits {
                return Err(Error::format(tr!(
                    "drafter tensor {} has the wrong size",
                    "ドラフターのテンソル {} の寸法が不正です",
                    t.name
                )));
            }
        }
        let layers = self.config.n_layer as usize;
        let own = DraftKind::ALL.map(|k| k.0).into_iter();
        let own = own.filter(|k| k.is_in(self.config.kind));
        let need: usize = own.map(|k| if k.per_layer() { layers } else { 1 }).sum();
        let whole = |(&(k, l), &n): (&(DraftKind, Option<u32>), &u32)| {
            n == self.config.shape(k, l, c.d_model).0
        };
        if seen.len() != need || !seen.iter().all(whole) {
            return Err(Error::format(pick(
                "the drafter is missing tensors",
                "ドラフターのテンソルが足りません",
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Index {
    pub name: String,
    pub model: ModelConfig,
    #[serde(default)]
    pub sampling: SamplingHint,
    pub tensors: Vec<Entry>,
    pub tokenizer: Blob,
    pub draft: Option<Draft>,
    /// 本体に付属する MTP。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp: Option<Draft>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
}

impl Index {
    /// 行の順。ほとんどは 1 つだけ。
    pub fn pieces(&self, kind: TensorKind, layer: Option<u32>) -> impl Iterator<Item = &Entry> {
        let name = TensorRole { kind, layer }.name();
        self.tensors.iter().filter(move |t| t.name == name)
    }

    pub fn tensor(&self, kind: TensorKind, layer: Option<u32>) -> Option<&Entry> {
        self.pieces(kind, layer).next()
    }

    /// 使えるかもしれないドラフター。優先する順。
    pub fn drafters(&self) -> impl Iterator<Item = &Draft> {
        self.draft.iter().chain(&self.mtp)
    }

    fn entries(&self) -> impl Iterator<Item = &Entry> {
        let draft = self.drafters().flat_map(|d| &d.tensors);
        self.tensors.iter().chain(draft)
    }

    /// 元の GGUF から読むもの。
    fn sourced(&self) -> impl Iterator<Item = &Entry> {
        self.entries().filter(|t| !t.from.is_empty())
    }

    /// このファイルの中の区画。
    fn blobs(&self) -> impl Iterator<Item = (&str, &Blob)> {
        self.entries()
            .filter(|t| t.from.is_empty())
            .map(|t| (t.name.as_str(), &t.blob))
            .chain([("tokenizer", &self.tokenizer)])
    }

    /// 必要なテンソルがそろい、寸法が合うかを確かめる。
    fn check(&self, data_end: u64) -> Result<()> {
        self.model.validate()?;
        let n = self.model.n_layer();
        for kind in TensorKind::ALL {
            let layers = if kind.per_layer() { 0..n } else { 0..1 };
            let layers = layers.map(|l| kind.per_layer().then_some(l));
            for layer in layers.filter(|&l| self.model.has(kind, l)) {
                let name = TensorRole { kind, layer }.name();
                let (rows, cols) = self.model.shape(kind, layer);
                let mut next = 0u32;
                let fits = self.pieces(kind, layer).all(|t| {
                    let ok = t.first_row == next && t.cols == cols && t.rows <= rows - next;
                    next += if ok { t.rows } else { 0 };
                    ok
                });
                if self.tensor(kind, layer).is_none() {
                    return Err(Error::format(tr!(
                        "tensor {name} is missing",
                        "テンソル {name} がありません"
                    )));
                }
                if !fits || next != rows {
                    return Err(Error::format(tr!(
                        "tensor {name} has the wrong size",
                        "テンソル {name} の寸法が不正です"
                    )));
                }
            }
        }
        for t in self.entries() {
            let want = t.encoding.bytes(t.rows as usize, t.cols as usize);
            if want != usize::try_from(t.blob.len).ok() || want.is_none() {
                return Err(Error::format(tr!(
                    "the data of tensor {} has the wrong length",
                    "テンソル {} の大きさが不正です",
                    t.name
                )));
            }
        }
        for t in self.sourced() {
            let mut len = 0u64;
            let inside = self.source.as_ref().is_some_and(|s| {
                t.from.iter().all(|p| {
                    len = len.saturating_add(p.len);
                    p.offset.checked_add(p.len).is_some_and(|e| e <= s.size)
                })
            });
            if !inside || len != t.blob.len {
                return Err(Error::format(tr!(
                    "{} is at an invalid position",
                    "{} の位置が不正です",
                    t.name
                )));
            }
        }
        let mut spans = Vec::new();
        for (name, b) in self.blobs() {
            let end = b.offset.checked_add(b.len).filter(|&e| e <= data_end);
            match end {
                Some(e) if b.offset >= ALIGN && b.offset.is_multiple_of(ALIGN) => {
                    spans.push((b.offset, e))
                }
                _ => {
                    return Err(Error::format(tr!(
                        "{name} is at an invalid position",
                        "{name} の位置が不正です"
                    )));
                }
            }
            blake3::Hash::from_hex(&b.blake3).map_err(|_| {
                Error::format(tr!(
                    "cannot read the checksum of {name}",
                    "{name} のチェックサムが読めません"
                ))
            })?;
        }
        spans.sort_unstable();
        if spans.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(Error::format(pick(
                "sections of the file overlap",
                "データの区画が重なっています",
            )));
        }
        Ok(())
    }
}

/// 書き込みは一時ファイルに行い、完了したときだけ目的の名前に変える。
pub struct Writer {
    file: File,
    tmp: PathBuf,
    path: PathBuf,
    at: u64,
    done: bool,
}

impl Writer {
    pub fn create(path: &Path) -> Result<Self> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".partial");
        let tmp = PathBuf::from(tmp);
        let mut file = File::create(&tmp).map_err(|e| Error::io(tmp.display(), e))?;
        file.write_all(&[0; ALIGN as usize])
            .map_err(|e| Error::io(tmp.display(), e))?;
        Ok(Self {
            file,
            tmp,
            path: path.to_owned(),
            at: ALIGN,
            done: false,
        })
    }

    fn put(&mut self, b: &[u8]) -> Result<()> {
        self.file
            .write_all(b)
            .map_err(|e| Error::io(self.tmp.display(), e))?;
        self.at += b.len() as u64;
        Ok(())
    }

    /// `fill` が渡す断片を順に書き、1 つの区画にする。
    pub fn blob(
        &mut self,
        fill: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<()>) -> Result<()>,
    ) -> Result<Blob> {
        let offset = self.at;
        let mut hash = blake3::Hasher::new();
        fill(&mut |b| {
            hash.update_rayon(b);
            self.put(b)
        })?;
        let len = self.at - offset;
        let pad = self.at.next_multiple_of(ALIGN) - self.at;
        self.put(&[0; ALIGN as usize][..pad as usize])?;
        Ok(Blob {
            offset,
            len,
            blake3: hash.finalize().to_hex().to_string(),
        })
    }

    pub fn json(&mut self, v: &impl Serialize) -> Result<Blob> {
        let b = serde_json::to_vec(v).map_err(|e| Error::invalid(e.to_string()))?;
        self.blob(|put| put(&b))
    }

    pub fn finish(mut self, index: &Index) -> Result<()> {
        index.check(self.at)?;
        let at = self.json(index)?;
        let mut h = Vec::with_capacity(FIXED + 32);
        h.extend(MAGIC);
        h.extend(VERSION.to_le_bytes());
        h.extend((ALIGN as u32).to_le_bytes());
        h.extend(self.at.to_le_bytes());
        h.extend(at.offset.to_le_bytes());
        h.extend(at.len.to_le_bytes());
        h.extend(
            blake3::Hash::from_hex(&at.blake3)
                .expect("value just created")
                .as_bytes(),
        );
        debug_assert_eq!(h.len(), FIXED);
        h.extend(blake3::hash(&h).as_bytes());
        let io = |e| Error::io(self.tmp.display(), e);
        self.file.seek(SeekFrom::Start(0)).map_err(io)?;
        self.file.write_all(&h).map_err(io)?;
        self.file.sync_all().map_err(io)?;
        std::fs::rename(&self.tmp, &self.path).map_err(|e| Error::io(self.path.display(), e))?;
        self.done = true;
        Ok(())
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if !self.done {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

pub struct Dnst {
    file: File,
    source: Option<File>,
    pub index: Index,
    pub path: PathBuf,
}

fn read_at(f: &File, mut b: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !b.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(f, b, at)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(f, b, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        b = &mut b[n..];
        at += n as u64;
    }
    Ok(())
}

fn read_all(f: &File, out: &mut [u8], at: u64) -> std::io::Result<()> {
    const STEP: usize = 8 << 20;
    out.par_chunks_mut(STEP)
        .enumerate()
        .try_for_each(|(i, c)| read_at(f, c, at + (i * STEP) as u64))
}

fn check_len(name: &str, b: &Blob, out: &[u8]) -> Result<()> {
    if out.len() as u64 == b.len {
        return Ok(());
    }
    Err(Error::invalid(tr!(
        "size of the buffer for {name}",
        "{name} の読み込み先の大きさ"
    )))
}

fn matches(b: &Blob, data: &[u8]) -> bool {
    let got = blake3::Hasher::new().update_rayon(data).finalize();
    got.to_hex().as_str() == b.blake3
}

/// `at` は、元のファイルを指している `.dnst`。
fn changed(s: &Source, at: &Path) -> Error {
    Error::format(tr!(
        "{} has changed since the model was set up. Delete {} and set it up again",
        "{} が、モデルを準備したあとに変わっています。{} を消して、準備し直してください",
        s.path.display(),
        at.display()
    ))
}

fn open_source(s: &Source, at: &Path) -> Result<File> {
    let io = |e| Error::io(s.path.display(), e);
    let f = File::open(&s.path).map_err(io)?;
    match f.metadata().map_err(io)?.len() == s.size {
        true => Ok(f),
        false => Err(changed(s, at)),
    }
}

impl Dnst {
    pub fn open(path: &Path) -> Result<Self> {
        let io = |e| Error::io(path.display(), e);
        let bad = |m: &str| Error::format(format!("{}: {m}", path.display()));
        let file = File::open(path).map_err(io)?;
        let size = file.metadata().map_err(io)?.len();
        let mut h = [0u8; FIXED + 32];
        if size < ALIGN {
            return Err(bad(pick(
                "not a .dnst file, or cut off partway",
                ".dnst ではないか、途中で切れています",
            )));
        }
        read_at(&file, &mut h, 0).map_err(io)?;
        if h[..8] != MAGIC {
            return Err(bad(pick("not a .dnst file", ".dnst ではありません")));
        }
        let u32_at = |i: usize| u32::from_le_bytes(h[i..i + 4].try_into().expect("4 bytes"));
        let u64_at = |i: usize| u64::from_le_bytes(h[i..i + 8].try_into().expect("8 bytes"));
        let version = u32_at(8);
        if !(1..=VERSION).contains(&version) {
            return Err(Error::unsupported(tr!(
                ".dnst version {version} (this Densil reads up to {VERSION}). Update Densil, or create the file again with densil convert",
                ".dnst のバージョン {version}(対応しているのは {VERSION} まで)。Densil を更新するか、densil convert で作り直してください"
            )));
        }
        if blake3::hash(&h[..FIXED]).as_bytes() != &h[FIXED..] {
            return Err(bad(pick(
                "the header does not match its checksum",
                "ヘッダーのチェックサムが一致しません",
            )));
        }
        let (len, off, n) = (u64_at(16), u64_at(24), u64_at(32));
        if len != size {
            return Err(bad(pick(
                "the file size does not match the recorded size",
                "ファイルの大きさが記録と一致しません",
            )));
        }
        if n > MAX_INDEX || off.checked_add(n).is_none_or(|e| e > size) {
            return Err(bad(pick(
                "the index is at an invalid position",
                "目次の位置が不正です",
            )));
        }
        let mut b = vec![0u8; n as usize];
        read_at(&file, &mut b, off).map_err(io)?;
        if blake3::hash(&b).as_bytes()[..] != h[40..FIXED] {
            return Err(bad(pick(
                "the index does not match its checksum",
                "目次のチェックサムが一致しません",
            )));
        }
        let index: Index =
            serde_json::from_slice(&b).map_err(|e| bad(&tr!("index: {e}", "目次: {e}")))?;
        index.check(off)?;
        let source = index.source.as_ref();
        let source = source.map(|s| open_source(s, path)).transpose()?;
        Ok(Self {
            file,
            source,
            index,
            path: path.to_owned(),
        })
    }

    /// テンソルを並列に読み、チェックサムを確かめる。
    pub fn read_into(&self, t: &Entry, out: &mut [u8]) -> Result<()> {
        let Some((file, s)) = self.source.as_ref().zip(self.index.source.as_ref()) else {
            return self.read_blob(&t.name, &t.blob, out);
        };
        if t.from.is_empty() {
            return self.read_blob(&t.name, &t.blob, out);
        }
        check_len(&t.name, &t.blob, out)?;
        let mut rest = &mut *out;
        for p in &t.from {
            let (a, b) = rest.split_at_mut(p.len as usize);
            read_all(file, a, p.offset).map_err(|e| Error::io(s.path.display(), e))?;
            rest = b;
        }
        if !matches(&t.blob, out) {
            return Err(changed(s, &self.path));
        }
        Ok(())
    }

    pub fn read(&self, t: &Entry) -> Result<Vec<u8>> {
        let mut v = vec![0; t.blob.len as usize];
        self.read_into(t, &mut v)?;
        Ok(v)
    }

    fn read_blob(&self, name: &str, b: &Blob, out: &mut [u8]) -> Result<()> {
        check_len(name, b, out)?;
        read_all(&self.file, out, b.offset).map_err(|e| Error::io(self.path.display(), e))?;
        if !matches(b, out) {
            return Err(Error::format(tr!(
                "{name} does not match its checksum. The file is damaged",
                "{name} のチェックサムが一致しません。ファイルが壊れています"
            )));
        }
        Ok(())
    }

    fn json<T: DeserializeOwned>(&self, name: &str, b: &Blob) -> Result<T> {
        let mut v = vec![0; b.len as usize];
        self.read_blob(name, b, &mut v)?;
        serde_json::from_slice(&v).map_err(|e| Error::format(format!("{name}: {e}")))
    }

    pub fn tokenizer(&self) -> Result<TokenizerSpec> {
        self.json("tokenizer", &self.index.tokenizer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::tests::tiny;
    use proptest::prelude::*;

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let (path, want) = tiny(dir.path());
        let d = Dnst::open(&path).unwrap();
        assert_eq!(d.index.model.n_layer(), 2);
        for t in &d.index.tensors {
            assert_eq!(t.blob.offset % ALIGN, 0);
            let got = d.read(t).unwrap();
            assert_eq!(got.len(), want[&t.name], "{}", t.name);
        }
        assert_eq!(d.tokenizer().unwrap().tokens.len(), 32);
        assert!(!dir.path().join("m.dnst.partial").exists());
    }

    /// どの 1 バイトを変えても、開くときか読むときに気付く。
    #[test]
    fn detects_any_flipped_byte() {
        let dir = tempfile::tempdir().unwrap();
        let (path, _) = tiny(dir.path());
        let good = std::fs::read(&path).unwrap();
        let used: Vec<(u64, u64)> = {
            let d = Dnst::open(&path).unwrap();
            let mut v: Vec<_> = d.index.blobs().map(|(_, b)| (b.offset, b.len)).collect();
            let end = v.iter().map(|b| b.0 + b.1).max().unwrap();
            v.push((0, (FIXED + 32) as u64));
            let index = u64::from_le_bytes(good[24..32].try_into().unwrap());
            assert!(index >= end);
            v.push((index, u64::from_le_bytes(good[32..40].try_into().unwrap())));
            v
        };
        let broken = dir.path().join("broken.dnst");
        let all_ok = |b: &[u8]| {
            std::fs::write(&broken, b).unwrap();
            let Ok(d) = Dnst::open(&broken) else {
                return false;
            };
            d.tokenizer().is_ok() && d.index.tensors.iter().all(|t| d.read(t).is_ok())
        };
        assert!(all_ok(&good));
        for (off, len) in used {
            for at in [off, off + len / 2, off + len - 1] {
                let mut b = good.clone();
                b[at as usize] ^= 0x10;
                assert!(!all_ok(&b), "{at}");
            }
        }
        for n in [0, 100, 4096, good.len() - 1] {
            assert!(!all_ok(&good[..n]), "{n}");
        }
    }

    /// 元のファイルを指すだけの `.dnst`。元が変わったり、なくなったりすれば気付く。版 1 も読める。
    #[test]
    fn reads_from_the_source_and_from_version_1() {
        let dir = tempfile::tempdir().unwrap();
        let (path, _) = tiny(dir.path());
        let d = Dnst::open(&path).unwrap();
        let data = dir.path().join("data.bin");
        let good = std::fs::read(&path).unwrap();
        std::fs::write(&data, &good).unwrap();
        let mut index = d.index.clone();
        index.source = Some(Source {
            path: data.clone(),
            size: good.len() as u64,
        });
        for t in &mut index.tensors {
            // 2 つに分けた範囲もつなぐ
            let (offset, half) = (t.blob.offset, t.blob.len / 2);
            let rest = t.blob.len - half;
            t.from = vec![
                Span { offset, len: half },
                Span {
                    offset: offset + half,
                    len: rest,
                },
            ];
            t.blob.offset = 0;
        }
        let small = dir.path().join("small.dnst");
        let mut w = Writer::create(&small).unwrap();
        index.tokenizer = w.json(&d.tokenizer().unwrap()).unwrap();
        w.finish(&index).unwrap();
        let s = Dnst::open(&small).unwrap();
        for (a, b) in s.index.tensors.iter().zip(&d.index.tensors) {
            assert_eq!(s.read(a).unwrap(), d.read(b).unwrap(), "{}", a.name);
        }
        let t = &s.index.tensors[3];
        let mut bad = good.clone();
        bad[t.from[1].offset as usize] ^= 1;
        std::fs::write(&data, &bad).unwrap();
        assert!(matches!(s.read(t), Err(Error::Format(m)) if m.contains("changed")));
        std::fs::write(&data, &good[1..]).unwrap();
        assert!(Dnst::open(&small).is_err());
        std::fs::remove_file(&data).unwrap();
        assert!(matches!(Dnst::open(&small), Err(Error::Io { .. })));

        let mut v1 = good;
        v1[8] = 1;
        let sum = *blake3::hash(&v1[..FIXED]).as_bytes();
        v1[FIXED..FIXED + 32].copy_from_slice(&sum);
        std::fs::write(&path, &v1).unwrap();
        assert_eq!(Dnst::open(&path).unwrap().index, d.index);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn garbage_never_panics(b in prop::collection::vec(any::<u8>(), 0..6000)) {
            let dir = tempfile::tempdir().unwrap();
            let p = dir.path().join("x.dnst");
            let mut b = b;
            for (i, v) in MAGIC.iter().chain(&[1, 0, 0, 0]).enumerate().take(b.len()) { b[i] = *v; }
            std::fs::write(&p, b).unwrap();
            prop_assert!(Dnst::open(&p).is_err());
        }
    }
}

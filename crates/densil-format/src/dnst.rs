//! `.dnst` v1 の読み書き。形式の定義は docs/FORMAT.md にある。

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
pub const VERSION: u32 = 1;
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub encoding: Encoding,
    pub rows: u32,
    pub cols: u32,
    #[serde(flatten)]
    pub blob: Blob,
}

/// モデルが推奨するサンプリング設定。
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct SamplingHint {
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
}

/// どの担当でも計算できる形式にそろっていれば、その形式。
fn same<'a>(mut t: impl Iterator<Item = &'a Entry>) -> Option<Encoding> {
    let first = t.next()?.encoding;
    let movable = matches!(first, Encoding::Int4Group | Encoding::Q4K);
    (movable && t.all(|t| t.encoding == first)).then_some(first)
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
        let mut seen = std::collections::HashSet::new();
        for t in &self.tensors {
            let role = DraftKind::parse(&t.name)
                .filter(|(_, l)| l.is_none_or(|l| l < self.config.n_layer))
                .ok_or_else(|| {
                    Error::unsupported(tr!("drafter tensor {}", "ドラフターのテンソル {}", t.name))
                })?;
            if (t.rows, t.cols) != self.config.shape(role.0) {
                return Err(Error::format(tr!(
                    "drafter tensor {} has the wrong size",
                    "ドラフターのテンソル {} の寸法が不正です",
                    t.name
                )));
            }
            seen.insert(role);
        }
        let layers = self.config.n_layer as usize;
        let each = DraftKind::ALL.iter().filter(|k| k.0.per_layer()).count();
        if seen.len() != DraftKind::ALL.len() - each + layers * each {
            return Err(Error::format(pick(
                "the drafter is missing tensors",
                "ドラフターのテンソルが足りません",
            )));
        }
        if self.encoding().is_none() {
            return Err(Error::unsupported(pick(
                "a drafter whose matrices have different formats (make them all INT4_G256 or Q4_K)",
                "行列の形式がそろっていないドラフター(INT4_G256 か Q4_K にそろえてください)",
            )));
        }
        Ok(())
    }

    /// 行列の形式。すべての行列でそろっていなければ `None`。
    pub fn encoding(&self) -> Option<Encoding> {
        let matrix = |t: &&Entry| DraftKind::parse(&t.name).is_some_and(|k| k.0.is_matrix());
        same(self.tensors.iter().filter(matrix))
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
}

impl Index {
    pub fn tensor(&self, kind: TensorKind, layer: Option<u32>) -> Option<&Entry> {
        let name = TensorRole { kind, layer }.name();
        self.tensors.iter().find(|t| t.name == name)
    }

    /// (層の行列, 出力ヘッド)の形式。層の行列がそろっていなければ `None` で、NVIDIA GPU だけが
    /// 計算できるため、すべて VRAM に置く。
    pub fn encodings(&self) -> Option<(Encoding, Encoding)> {
        let matrix = |t: &&Entry| TensorRole::parse(&t.name).is_some_and(|r| r.kind.is_matrix());
        let layers = same(self.tensors.iter().filter(matrix))?;
        Some((layers, self.tensor(TensorKind::Output, None)?.encoding))
    }

    fn blobs(&self) -> impl Iterator<Item = (&str, &Blob)> {
        let draft = self.draft.iter().flat_map(|d| &d.tensors);
        self.tensors
            .iter()
            .chain(draft)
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
                let t = self.tensor(kind, layer).ok_or_else(|| {
                    Error::format(tr!(
                        "tensor {name} is missing",
                        "テンソル {name} がありません"
                    ))
                })?;
                if (t.rows, t.cols) != self.model.shape(kind) {
                    return Err(Error::format(tr!(
                        "tensor {name} has the wrong size",
                        "テンソル {name} の寸法が不正です"
                    )));
                }
            }
        }
        if self.model.linear.is_some() && self.encodings().is_none() {
            return Err(Error::unsupported(pick(
                "a model with linear attention whose matrices have different formats (make them all INT4_G256 or Q4_K)",
                "線形 Attention のあるモデルで、行列の形式がそろっていないもの(INT4_G256 か Q4_K にそろえてください)",
            )));
        }
        for t in self
            .tensors
            .iter()
            .chain(self.draft.iter().flat_map(|d| &d.tensors))
        {
            let want = t.encoding.bytes(t.rows as usize, t.cols as usize);
            if want != usize::try_from(t.blob.len).ok() || want.is_none() {
                return Err(Error::format(tr!(
                    "the data of tensor {} has the wrong length",
                    "テンソル {} の大きさが不正です",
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
        if version != VERSION {
            return Err(Error::unsupported(tr!(
                ".dnst version {version} (this Densil reads {VERSION}). Create it again with densil convert",
                ".dnst のバージョン {version}(対応しているのは {VERSION})。densil convert で作り直してください"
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
        Ok(Self {
            file,
            index,
            path: path.to_owned(),
        })
    }

    /// 1 区画を並列に読み、チェックサムを確かめる。
    pub fn read_into(&self, name: &str, b: &Blob, out: &mut [u8]) -> Result<()> {
        if out.len() as u64 != b.len {
            return Err(Error::invalid(tr!(
                "size of the buffer for {name}",
                "{name} の読み込み先の大きさ"
            )));
        }
        const STEP: usize = 8 << 20;
        out.par_chunks_mut(STEP)
            .enumerate()
            .try_for_each(|(i, c)| read_at(&self.file, c, b.offset + (i * STEP) as u64))
            .map_err(|e| Error::io(self.path.display(), e))?;
        let got = blake3::Hasher::new().update_rayon(out).finalize();
        if got.to_hex().as_str() != b.blake3 {
            return Err(Error::format(tr!(
                "{name} does not match its checksum. The file is damaged",
                "{name} のチェックサムが一致しません。ファイルが壊れています"
            )));
        }
        Ok(())
    }

    pub fn read(&self, name: &str, b: &Blob) -> Result<Vec<u8>> {
        let mut v = vec![0; b.len as usize];
        self.read_into(name, b, &mut v)?;
        Ok(v)
    }

    fn json<T: DeserializeOwned>(&self, name: &str, b: &Blob) -> Result<T> {
        serde_json::from_slice(&self.read(name, b)?)
            .map_err(|e| Error::format(format!("{name}: {e}")))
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
            let got = d.read(&t.name, &t.blob).unwrap();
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
            d.index.blobs().all(|(n, b)| d.read(n, b).is_ok())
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

//! GGUF リーダー。仕様: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>

use densil_core::{Encoding, Error, Meta, Result, Value, pick, tr};
use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub encoding: Encoding,
    /// 行数。3 次元以上のテンソルは、最も内側の次元だけを列として残す。
    pub rows: usize,
    pub cols: usize,
    /// ファイルの先頭から数えた位置。
    pub(crate) range: Range<usize>,
}

pub struct Gguf<B = memmap2::Mmap> {
    data: B,
    pub meta: Meta,
    pub tensors: Vec<TensorInfo>,
    /// テンソルの一覧が始まる位置。
    list: usize,
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse(crate::map(path)?).map_err(|e| match e {
            Error::Format(m) => Error::Format(format!("{}: {m}", path.display())),
            e => e,
        })
    }
}

impl<B: AsRef<[u8]>> Gguf<B> {
    pub fn parse(data: B) -> Result<Self> {
        let size = data.as_ref().len();
        Self::head(data, size)
    }

    /// 全体が `size` バイトのファイルの、先頭だけを読む。目次がすべて入っていればよい。
    pub fn head(data: B, size: usize) -> Result<Self> {
        let (meta, tensors, list) = parse(data.as_ref(), size)?;
        Ok(Self {
            data,
            meta,
            tensors,
            list,
        })
    }

    /// テンソルの一覧が始まる位置。
    pub fn list(&self) -> usize {
        self.list
    }

    /// メタデータはこのファイルのものを使い、テンソルの一覧だけを別のファイルから読む。
    ///
    /// `other` は、別のファイルの先頭 24 バイトと、一覧を含む部分を続けたもの。一覧が見つからなければ `None`。
    /// 重みの位置は正しくないので、配置の見込みにだけ使える。
    pub fn with_list(&self, other: &[u8]) -> Option<Gguf<Vec<u8>>> {
        const START: usize = 24;
        let (start, near) = other.split_at_checked(START)?;
        let first = &self.tensors.first()?.name;
        let mut mark = (first.len() as u64).to_le_bytes().to_vec();
        mark.extend(first.as_bytes());
        let at = near.windows(mark.len()).position(|w| w == mark)?;
        let mut b = self.data.as_ref().get(..self.list)?.to_vec();
        // テンソルの数だけは、別のファイルのものにする
        b[8..16].copy_from_slice(&start[8..16]);
        b.extend(&near[at..]);
        Gguf::head(b, usize::MAX).ok()
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// 先頭だけを読んだときは、読んだ範囲にあるテンソルだけに使える。
    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        self.loaded(t).expect("the tensor is in the part read")
    }

    /// 先頭だけを読んだときに、範囲の外なら `None`。
    pub fn loaded(&self, t: &TensorInfo) -> Option<&[u8]> {
        self.data.as_ref().get(t.range.clone())
    }
}

struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

fn eof() -> Error {
    Error::format(pick("cut off partway", "途中で終わっています"))
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or_else(eof)?;
        let s = self.b.get(self.at..end).ok_or_else(eof)?;
        self.at = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("length already checked"))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn len(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| eof())
    }
    fn string(&mut self) -> Result<String> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| {
            Error::format(pick(
                "a string is not UTF-8",
                "文字列が UTF-8 ではありません",
            ))
        })
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U64(self.arr::<1>()?[0].into()),
            1 => Value::I64(i8::from_le_bytes(self.arr()?).into()),
            2 => Value::U64(u16::from_le_bytes(self.arr()?).into()),
            3 => Value::I64(i16::from_le_bytes(self.arr()?).into()),
            4 => Value::U64(self.u32()?.into()),
            5 => Value::I64(i32::from_le_bytes(self.arr()?).into()),
            6 => Value::F64(f32::from_le_bytes(self.arr()?).into()),
            7 => Value::Bool(self.arr::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let (ty, n) = (self.u32()?, self.len()?);
                if ty == 9 {
                    return Err(Error::format(pick(
                        "nested arrays cannot be read",
                        "配列の入れ子には対応していません",
                    )));
                }
                // 要素は 1 バイト以上なので、残りより多い件数は壊れている
                if n > self.b.len() - self.at {
                    return Err(eof());
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(ty)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.arr()?)),
            12 => Value::F64(f64::from_le_bytes(self.arr()?)),
            t => {
                return Err(Error::format(tr!(
                    "unknown metadata type {t}",
                    "メタデータの型 {t} は未定義です"
                )));
            }
        })
    }
}

fn encoding(ty: u32, name: &str) -> Result<Encoding> {
    Ok(match ty {
        0 => Encoding::F32,
        1 => Encoding::F16,
        2 => Encoding::Q40,
        3 => Encoding::Q41,
        6 => Encoding::Q50,
        7 => Encoding::Q51,
        8 => Encoding::Q80,
        10 => Encoding::Q2K,
        11 => Encoding::Q3K,
        12 => Encoding::Q4K,
        13 => Encoding::Q5K,
        14 => Encoding::Q6K,
        16 => Encoding::Iq2Xxs,
        17 => Encoding::Iq2Xs,
        18 => Encoding::Iq3Xxs,
        19 => Encoding::Iq1S,
        20 => Encoding::Iq4Nl,
        21 => Encoding::Iq3S,
        22 => Encoding::Iq2S,
        23 => Encoding::Iq4Xs,
        29 => Encoding::Iq1M,
        30 => Encoding::Bf16,
        39 => Encoding::Mxfp4,
        40 => Encoding::Nvfp4,
        42 => Encoding::Q20,
        t => {
            return Err(Error::unsupported(tr!(
                "quantization of {name} (ggml type {t})",
                "{name} の量子化形式(ggml の型 {t})"
            )));
        }
    })
}

/// メタデータ、テンソル、テンソルの一覧が始まる位置。
fn parse(b: &[u8], size: usize) -> Result<(Meta, Vec<TensorInfo>, usize)> {
    let mut c = Cursor { b, at: 0 };
    if c.take(4)? != b"GGUF" {
        return Err(Error::format(pick(
            "not a GGUF file",
            "GGUF ではありません",
        )));
    }
    let version = c.u32()?;
    if !(2..=3).contains(&version) {
        return Err(Error::unsupported(tr!(
            "GGUF version {version}",
            "GGUF のバージョン {version}"
        )));
    }
    let (n_tensor, n_meta) = (c.len()?, c.len()?);
    let mut meta = Meta::default();
    for _ in 0..n_meta {
        let key = c.string()?;
        let ty = c.u32()?;
        let v = c.value(ty)?;
        if meta.0.insert(key.clone(), v).is_some() {
            return Err(Error::format(tr!(
                "metadata {key} appears twice",
                "メタデータ {key} が重複しています"
            )));
        }
    }
    let align = match meta.u32_opt("general.alignment")? {
        None => 32,
        Some(a) if a.is_power_of_two() => a as usize,
        Some(a) => {
            return Err(Error::format(tr!(
                "invalid alignment {a}",
                "整列の単位 {a} が不正です"
            )));
        }
    };

    let list = c.at;
    let (mut tensors, mut names) = (Vec::new(), HashSet::new());
    let mut next = 0usize; // 手前のテンソルが終わる位置
    for _ in 0..n_tensor {
        let name = c.string()?;
        if !names.insert(name.clone()) {
            return Err(Error::format(tr!(
                "tensor {name} appears twice",
                "テンソル {name} が重複しています"
            )));
        }
        let bad = |what: &str| {
            Error::format(tr!(
                "tensor {name} has an invalid {what}",
                "テンソル {name} の{what}が不正です"
            ))
        };
        let nd = c.u32()?;
        if !(1..=4).contains(&nd) {
            return Err(bad(pick("number of dimensions", "次元数")));
        }
        let cols = c.len()?;
        let mut rows = 1usize;
        for _ in 1..nd {
            rows = rows
                .checked_mul(c.len()?)
                .ok_or_else(|| bad(pick("size", "寸法")))?;
        }
        if rows == 0 || cols == 0 {
            return Err(bad(pick("size", "寸法")));
        }
        let encoding = encoding(c.u32()?, &name)?;
        let offset = c.len()?;
        let len = encoding
            .bytes(rows, cols)
            .ok_or_else(|| bad(pick("size", "寸法")))?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| bad(pick("position", "位置")))?;
        // 同じ番号の形式を、違う大きさのブロックで書いたファイルがある。値は読めても、中身は別のもの
        if offset != next {
            return Err(Error::format(tr!(
                "tensor {name} is not where the sizes of the tensors before it put it (at {offset}, expected {next}). The file is damaged or was written in a different layout",
                "テンソル {name} の位置が、手前のテンソルの大きさと合いません({offset}、正しくは {next})。ファイルが壊れているか、違う並びで書かれています"
            )));
        }
        next = end
            .checked_next_multiple_of(align)
            .ok_or_else(|| bad(pick("position", "位置")))?;
        tensors.push(TensorInfo {
            name,
            encoding,
            rows,
            cols,
            range: offset..end,
        });
    }
    let base = c.at.checked_next_multiple_of(align).ok_or_else(eof)?;
    for t in &mut tensors {
        let end = base.checked_add(t.range.end).filter(|&e| e <= size);
        let end = end.ok_or_else(|| {
            Error::format(tr!(
                "tensor {} extends past the end of the file",
                "テンソル {} がファイルの末尾を超えています",
                t.name
            ))
        })?;
        t.range = base + t.range.start..end;
    }
    Ok((meta, tensors, list))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use proptest::prelude::*;

    fn s(o: &mut Vec<u8>, v: &str) {
        o.extend((v.len() as u64).to_le_bytes());
        o.extend(v.as_bytes());
    }

    /// (名前, 次元(内側から), ggml の型, 中身)
    pub(crate) type T<'a> = (&'a str, &'a [u64], u32, &'a [u8]);

    pub(crate) fn build(meta: &[(&str, Value)], tensors: &[T]) -> Vec<u8> {
        fn val(o: &mut Vec<u8>, v: &Value, tag: bool) {
            let ty: u32 = match v {
                Value::U64(_) => 10,
                Value::I64(_) => 11,
                Value::F64(_) => 12,
                Value::Bool(_) => 7,
                Value::Str(_) => 8,
                Value::Array(_) => 9,
            };
            if tag {
                o.extend(ty.to_le_bytes());
            }
            match v {
                Value::U64(x) => o.extend(x.to_le_bytes()),
                Value::I64(x) => o.extend(x.to_le_bytes()),
                Value::F64(x) => o.extend(x.to_le_bytes()),
                Value::Bool(x) => o.push(*x as u8),
                Value::Str(x) => s(o, x),
                Value::Array(a) => {
                    let mut first = Vec::new();
                    val(&mut first, a.first().unwrap_or(&Value::U64(0)), true);
                    o.extend(&first[..4]);
                    o.extend((a.len() as u64).to_le_bytes());
                    a.iter().for_each(|v| val(o, v, false));
                }
            }
        }
        let mut o = b"GGUF".to_vec();
        o.extend(3u32.to_le_bytes());
        o.extend((tensors.len() as u64).to_le_bytes());
        o.extend((meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            s(&mut o, k);
            val(&mut o, v, true);
        }
        let mut data = Vec::new();
        for (name, dims, ty, bytes) in tensors {
            s(&mut o, name);
            o.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| o.extend(d.to_le_bytes()));
            o.extend(ty.to_le_bytes());
            o.extend((data.len() as u64).to_le_bytes());
            data.extend(*bytes);
            data.resize(data.len().next_multiple_of(32), 0);
        }
        o.resize(o.len().next_multiple_of(32), 0);
        o.extend(data);
        o
    }

    fn sample() -> Vec<u8> {
        build(
            &[
                ("a", Value::U64(7)),
                ("b", Value::Array(vec![Value::Str("x".into()); 3])),
            ],
            &[("v", &[2], 0, &[1; 8]), ("m", &[256, 2], 12, &[9; 288])],
        )
    }

    /// 別の量子化の一覧を借りても、形式と寸法はそのファイルのものになる。
    #[test]
    fn a_list_from_another_file_replaces_its_own() {
        let meta = |s: &str| vec![("k", Value::Str(s.into()))];
        let a = build(&meta("a"), &[("w", &[256, 2], 0, &[0; 2048])]);
        let two = [
            ("w", &[256, 2][..], 8, &[0; 544][..]),
            ("x", &[32], 0, &[0; 128]),
        ];
        let b = build(&meta(&"b".repeat(99)), &two);
        let a = Gguf::parse(a).unwrap();
        let at = Gguf::parse(&b[..]).unwrap().list();
        let cut = |from: usize| [&b[..24], &b[from..]].concat();
        let g = a.with_list(&cut(at - 40)).unwrap();
        assert_eq!(g.meta.str("k").unwrap(), "a");
        let seen: Vec<_> = g
            .tensors
            .iter()
            .map(|t| (&t.name[..], t.encoding, t.rows))
            .collect();
        assert_eq!(seen, [("w", Encoding::Q80, 2), ("x", Encoding::F32, 1)]);
        // 一覧が含まれていないか、途中で切れている
        assert!(a.with_list(&cut(at + 4)).is_none());
        assert!(a.with_list(&[&b[..24], &b[at..at + 20]].concat()).is_none());
        assert!(a.with_list(&b[..10]).is_none());
    }

    #[test]
    fn reads_metadata_and_tensors() {
        let g = Gguf::parse(sample()).unwrap();
        assert_eq!(g.meta.u32("a").unwrap(), 7);
        assert_eq!(g.meta.strings("b").unwrap(), ["x", "x", "x"]);
        let m = g.tensor("m").unwrap();
        assert_eq!((m.rows, m.cols, m.encoding), (2, 256, Encoding::Q4K));
        assert_eq!(g.bytes(m), [9; 288]);
    }

    /// 目次だけの読み取りでは、データの位置を全体の大きさと比べる。
    #[test]
    fn the_head_is_enough_to_list_tensors() {
        let all = sample();
        let end = all.len() - 288;
        let g = Gguf::head(&all[..end], all.len()).unwrap();
        let (v, m) = (g.tensor("v").unwrap(), g.tensor("m").unwrap());
        assert_eq!((m.rows, m.cols), (2, 256));
        assert_eq!((g.loaded(v), g.loaded(m)), (Some(&[1; 8][..]), None));
        assert!(Gguf::head(&all[..end], end).is_err());
        assert!(Gguf::head(&all[..40], all.len()).is_err());
    }

    #[test]
    fn refuses_formats_it_cannot_compute() {
        // TQ1_0、TQ2_0、未知の番号
        for ty in [34, 35, 99] {
            let r = Gguf::parse(build(&[], &[("m", &[256], ty, &[0; 256])]));
            assert!(matches!(r, Err(Error::Unsupported(m)) if m.contains("ggml type")));
        }
    }

    /// NVFP4 のブロックを、36 バイトではなく 40 バイトで書いた配布物があった。
    #[test]
    fn refuses_tensors_that_do_not_follow_each_other() {
        let two = |bytes: &[u8]| {
            Gguf::parse(build(
                &[],
                &[("a", &[64, 8], 40, bytes), ("b", &[64, 8], 40, bytes)],
            ))
        };
        assert!(two(&[0; 8 * 36]).is_ok());
        assert!(matches!(two(&[0; 8 * 40]), Err(Error::Format(_))));
    }

    #[test]
    fn every_truncation_is_an_error() {
        let b = sample();
        let end = b.len();
        for n in 0..end {
            assert!(Gguf::parse(&b[..n]).is_err(), "{n} / {end}");
        }
    }

    proptest! {
        #[test]
        fn corrupted_files_never_panic(edits in prop::collection::vec((any::<prop::sample::Index>(), any::<u8>()), 1..12)) {
            let mut b = sample();
            for (i, v) in edits {
                let i = i.index(b.len());
                b[i] = v;
            }
            if let Ok(g) = Gguf::parse(b) {
                for t in &g.tensors { std::hint::black_box(g.bytes(t).len()); }
            }
        }
        #[test]
        fn random_bytes_never_panic(mut b in prop::collection::vec(any::<u8>(), 0..256)) {
            for (i, v) in b"GGUF\x03\0\0\0".iter().enumerate().take(b.len()) { b[i] = *v; }
            let _ = Gguf::parse(b);
        }
    }
}

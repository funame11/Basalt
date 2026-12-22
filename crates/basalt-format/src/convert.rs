//! モデルを `.dnst` に変換する。テンソルを 1 つずつ処理し、全体を RAM に載せない。

use crate::dnst::{Draft, Entry, Index, SamplingHint, Writer};
use crate::gguf::{Gguf, TensorInfo};
use crate::hf::HfModel;
use crate::tokenizer::TokenizerSpec;
use crate::{int4, quant};
use basalt_core::config::MUSE_GLIMMER;
use basalt_core::{
    DraftConfig, Encoding, Error, ModelConfig, Result, TensorKind, TensorRole, Value,
};
use std::borrow::Cow;
use std::path::Path;

/// SafeTensors から変換するときの精度。GGUF は元の精度のまま扱う。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quant {
    pub matrix: Encoding,
    /// 出力ヘッドだけに使う精度。
    pub output: Encoding,
}

impl Default for Quant {
    fn default() -> Self {
        Self {
            matrix: Encoding::Q4K,
            output: Encoding::Q6K,
        }
    }
}

/// 進み具合の通知。引数は (処理済みのバイト数, テンソル名)。
pub type Progress<'a> = &'a mut dyn FnMut(u64, &str);

pub fn convert(
    model: &Path,
    draft: Option<&Path>,
    out: &Path,
    q: Quant,
    progress: Progress,
) -> Result<()> {
    if out.exists() {
        return Err(Error::invalid(format!(
            "{} は既にあります。上書きしないので、別の名前を指定するか、先に削除してください",
            out.display()
        )));
    }
    // 組み合わせの誤りには、書き始める前に気付く
    let draft = draft.map(open_draft).transpose()?;
    if model.is_dir() {
        let m = HfModel::open(model)?;
        check_draft(&draft, &m.model)?;
        let mut w = Writer::create(out)?;
        let tensors = from_hf(&m, q, &mut w, progress)?;
        let tokenizer = w.json(&m.tokenizer)?;
        finish(
            w,
            m.name.clone(),
            m.model.clone(),
            SamplingHint::default(),
            tensors,
            tokenizer,
            draft,
            progress,
        )
    } else {
        let g = Gguf::open(model)?;
        let mut config = ModelConfig::from_meta(&g.meta)?;
        config.rope_factors = rope_factors(&g)?;
        config.validate()?;
        check_draft(&draft, &config)?;
        let spec = TokenizerSpec::from_meta(&g.meta)?;
        let mut w = Writer::create(out)?;
        let tensors = from_gguf(&g, &config, &mut w, progress)?;
        let tokenizer = w.json(&spec)?;
        let sampling = SamplingHint {
            temperature: g.meta.f32_opt("general.sampling.temp")?,
            top_k: g.meta.u32_opt("general.sampling.top_k")?,
            top_p: g.meta.f32_opt("general.sampling.top_p")?,
        };
        let name = match g.meta.get("general.name") {
            Some(Value::Str(s)) => s.clone(),
            _ => "model".into(),
        };
        finish(
            w, name, config, sampling, tensors, tokenizer, draft, progress,
        )
    }
}

fn open_draft(path: &Path) -> Result<(Gguf, DraftConfig)> {
    let g = Gguf::open(path)?;
    let c = DraftConfig::from_meta(&g.meta)?;
    Ok((g, c))
}

fn check_draft(d: &Option<(Gguf, DraftConfig)>, c: &ModelConfig) -> Result<()> {
    d.as_ref().map_or(Ok(()), |d| d.1.check_target(c))
}

#[expect(clippy::too_many_arguments)]
fn finish(
    mut w: Writer,
    name: String,
    model: ModelConfig,
    sampling: SamplingHint,
    tensors: Vec<Entry>,
    tokenizer: crate::dnst::Blob,
    draft: Option<(Gguf, DraftConfig)>,
    progress: Progress,
) -> Result<()> {
    let draft = match draft {
        None => None,
        Some((g, config)) => {
            let mut tensors = Vec::new();
            for t in &g.tensors {
                tensors.push(copy(&g, t, &mut w)?);
                progress(tensors.last().map_or(0, |t: &Entry| t.blob.len), &t.name);
            }
            let d = Draft { config, tensors };
            d.check(&model)?;
            Some(d)
        }
    };
    w.finish(&Index {
        name,
        model,
        sampling,
        tensors,
        tokenizer,
        draft,
    })
}

/// 可逆に詰め直せるなら詰め、できなければ元の形式のまま書く。
fn copy<B: AsRef<[u8]>>(g: &Gguf<B>, t: &TensorInfo, w: &mut Writer) -> Result<Entry> {
    let src = g.bytes(t);
    let packed = (t.encoding == Encoding::Q4K)
        .then(|| int4::from_q4k(src))
        .flatten();
    let (encoding, bytes) = match packed {
        Some(b) => (Encoding::Int4Group, Cow::Owned(b)),
        None => (t.encoding, Cow::Borrowed(src)),
    };
    let dim = |n: usize| {
        u32::try_from(n).map_err(|_| Error::format(format!("テンソル {} が大きすぎます", t.name)))
    };
    Ok(Entry {
        name: t.name.clone(),
        encoding,
        rows: dim(t.rows)?,
        cols: dim(t.cols)?,
        blob: w.blob(|put| put(&bytes))?,
    })
}

const ROPE_FACTORS: &str = "rope_freqs.weight";

/// RoPE の周波数を割る値(Llama 3.1 以降)。重みではなく設定として扱う。
fn rope_factors<B: AsRef<[u8]>>(g: &Gguf<B>) -> Result<Vec<f32>> {
    let Some(t) = g.tensor(ROPE_FACTORS) else {
        return Ok(Vec::new());
    };
    if t.encoding != Encoding::F32 {
        return Err(Error::unsupported(format!(
            "{ROPE_FACTORS} の形式 {}",
            t.encoding.name()
        )));
    }
    let v = g.bytes(t).as_chunks::<4>().0;
    Ok(v.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// 書く順序。1 層の FFN は続けて置き、まとめて読めるようにする。
pub fn roles(c: &ModelConfig) -> impl Iterator<Item = TensorRole> {
    let global = TensorKind::ALL.into_iter().filter(|k| !k.per_layer());
    let layers = (0..c.n_layer()).flat_map(move |l| {
        TensorKind::ALL
            .into_iter()
            .filter(move |&k| k.per_layer() && c.has(k))
            .map(move |kind| TensorRole {
                kind,
                layer: Some(l),
            })
    });
    global
        .map(|kind| TensorRole { kind, layer: None })
        .chain(layers)
}

fn from_gguf<B: AsRef<[u8]>>(
    g: &Gguf<B>,
    c: &ModelConfig,
    w: &mut Writer,
    progress: Progress,
) -> Result<Vec<Entry>> {
    // 知らないテンソルを黙って捨てると、誤った出力になりかねない
    if let Some(t) = g.tensors.iter().find(|t| {
        let known = |r: TensorRole| c.has(r.kind) && r.layer.is_none_or(|l| l < c.n_layer());
        t.name != ROPE_FACTORS && !TensorRole::parse(&t.name).is_some_and(known)
    }) {
        return Err(Error::unsupported(format!("テンソル {}", t.name)));
    }
    let mut out = Vec::new();
    for role in roles(c) {
        let name = role.name();
        // 出力ヘッドのないモデルは、入力埋め込みを出力にも使う
        let shared = (role.kind == TensorKind::Output && c.arch != MUSE_GLIMMER)
            .then_some("token_embd.weight");
        let t = g
            .tensor(&name)
            .or_else(|| g.tensor(shared?))
            .ok_or_else(|| Error::format(format!("テンソル {name} がありません")))?;
        out.push(Entry {
            name: name.clone(),
            ..copy(g, t, w)?
        });
        progress(out.last().map_or(0, |t: &Entry| t.blob.len), &name);
    }
    Ok(out)
}

fn from_hf(m: &HfModel, q: Quant, w: &mut Writer, progress: Progress) -> Result<Vec<Entry>> {
    let mut out = Vec::new();
    for role in roles(&m.model) {
        let (rows, cols) = m.model.shape(role.kind);
        let encoding = m.encoding(role, q.matrix, q.output);
        const STEP: usize = 2048;
        let blob = w.blob(|put| {
            for r in (0..rows as usize).step_by(STEP) {
                let x = m.rows(role, r..(r + STEP).min(rows as usize))?;
                if encoding == Encoding::F32 {
                    put(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
                } else {
                    put(&quant::quantize(&x, encoding)?)?;
                }
            }
            Ok(())
        })?;
        progress(blob.len, &role.name());
        out.push(Entry {
            name: role.name(),
            encoding,
            rows,
            cols,
            blob,
        });
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::dnst::Dnst;
    use crate::gguf::tests::build;
    use half::f16;
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn meta() -> Vec<(&'static str, Value)> {
        let n = |v| Value::U64(v);
        let strs = |v: Vec<String>| Value::Array(v.into_iter().map(Value::Str).collect());
        vec![
            ("general.architecture", Value::Str("muse-glimmer".into())),
            ("muse-glimmer.block_count", n(2)),
            ("muse-glimmer.embedding_length", n(512)),
            ("muse-glimmer.feed_forward_length", n(512)),
            ("muse-glimmer.attention.head_count", n(8)),
            ("muse-glimmer.attention.head_count_kv", n(1)),
            ("muse-glimmer.attention.key_length", n(128)),
            ("muse-glimmer.attention.value_length", n(128)),
            ("muse-glimmer.attention.sliding_window", n(64)),
            ("muse-glimmer.vocab_size", n(32)),
            ("muse-glimmer.context_length", n(4096)),
            ("muse-glimmer.rope.freq_base", Value::F64(1e4)),
            (
                "muse-glimmer.attention.layer_norm_rms_epsilon",
                Value::F64(1e-5),
            ),
            ("muse-glimmer.logit_scale", Value::F64(0.5)),
            (
                "muse-glimmer.attention.sliding_window_pattern",
                Value::Array(vec![Value::Bool(true), Value::Bool(false)]),
            ),
            ("tokenizer.ggml.model", Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Value::Str("inkling2".into())),
            (
                "tokenizer.ggml.tokens",
                strs((0..32).map(|i| format!("t{i}")).collect()),
            ),
            ("tokenizer.ggml.token_type", Value::Array(vec![n(1); 32])),
            ("tokenizer.ggml.merges", strs(vec!["t 1".into()])),
            ("tokenizer.ggml.eos_token_id", n(1)),
        ]
    }

    /// 係数が一様なブロックの Q4_K。`uneven` なら最後のブロックだけ崩す。
    fn matrix(n: usize, uneven: bool) -> Vec<u8> {
        let block = |lm| {
            let one = f16::from_f32(0.01);
            int4::tests::q4k(one, one, [1; 8], lm, &[0x5A; 128])
        };
        let mut v = block([7; 8]).repeat(n / 256);
        if uneven {
            let at = v.len() - 144;
            v[at..].copy_from_slice(&block([7, 7, 7, 7, 7, 7, 7, 8]));
        }
        v
    }

    fn gguf(extra: Option<&str>) -> Vec<u8> {
        let m = meta();
        let head = Gguf::parse(build(&m, &[])).unwrap();
        let c = ModelConfig::from_meta(&head.meta).unwrap();
        let mut owned = Vec::new();
        for r in roles(&c) {
            let (rows, cols) = c.shape(r.kind);
            let (dims, ty, data) = if rows == 1 {
                (vec![cols.into()], 0, vec![0u8; cols as usize * 4])
            } else {
                let n = (rows * cols) as usize;
                (
                    vec![cols.into(), rows.into()],
                    12,
                    matrix(n, r.kind == TensorKind::FfnUp),
                )
            };
            owned.push((r.name(), dims, ty, data));
        }
        if let Some(e) = extra {
            owned.push((e.into(), vec![1], 0, vec![0; 4]));
        }
        let t: Vec<_> = owned
            .iter()
            .map(|(n, d, t, b)| (n.as_str(), &d[..], *t, &b[..]))
            .collect();
        build(&m, &t)
    }

    /// 小さなモデルを変換し、(パス, テンソル名 → 期待するバイト数) を返す。
    pub(crate) fn tiny(dir: &Path) -> (PathBuf, HashMap<String, usize>) {
        let (src, out) = (dir.join("m.gguf"), dir.join("m.dnst"));
        std::fs::write(&src, gguf(None)).unwrap();
        convert(&src, None, &out, Quant::default(), &mut |_, _| {}).unwrap();
        let g = Gguf::open(&src).unwrap();
        let sizes = g.tensors.iter().map(|t| {
            let n = t.rows * t.cols;
            let bytes = match t.encoding {
                Encoding::F32 => n * 4,
                _ if t.name.contains("ffn_up") => n / 256 * 144,
                _ => n / 256 * 133,
            };
            (t.name.clone(), bytes)
        });
        let sizes = sizes.collect();
        (out, sizes)
    }

    #[test]
    fn uneven_tensors_keep_the_original_format() {
        let dir = tempfile::tempdir().unwrap();
        let d = Dnst::open(&tiny(dir.path()).0).unwrap();
        let enc = |k| d.index.tensor(k, Some(0)).unwrap().encoding;
        assert_eq!(enc(TensorKind::FfnUp), Encoding::Q4K);
        assert_eq!(enc(TensorKind::FfnGate), Encoding::Int4Group);
        let g = Gguf::open(&dir.path().join("m.gguf")).unwrap();
        let t = d.index.tensor(TensorKind::FfnUp, Some(0)).unwrap();
        let src = g.bytes(g.tensor(&t.name).unwrap());
        assert_eq!(d.read(&t.name, &t.blob).unwrap(), src);
    }

    #[test]
    fn refuses_unknown_tensors_and_existing_files() {
        let dir = tempfile::tempdir().unwrap();
        let (src, out) = (dir.path().join("m.gguf"), dir.path().join("m.dnst"));
        std::fs::write(&src, gguf(Some("blk.0.ffn_gate_exps.weight"))).unwrap();
        let run = || convert(&src, None, &out, Quant::default(), &mut |_, _| {});
        assert!(matches!(run(), Err(Error::Unsupported(m)) if m.contains("exps")));
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            1,
            "途中のファイルを残さない"
        );
        std::fs::write(&out, b"x").unwrap();
        assert!(matches!(run(), Err(Error::Invalid(_))));
    }

    #[test]
    fn quantizes_safetensors() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("hf");
        std::fs::create_dir(&src).unwrap();
        crate::hf::tests::write(&src);
        let out = dir.path().join("hf.dnst");
        convert(&src, None, &out, Quant::default(), &mut |_, _| {}).unwrap();
        let d = Dnst::open(&out).unwrap();
        let e = d.index.tensor(TensorKind::Output, None).unwrap();
        assert_eq!(e.encoding, Encoding::Q6K);
        let e = d.index.tensor(TensorKind::AttnQ, Some(1)).unwrap();
        assert_eq!(e.encoding, Encoding::Q4K);
        let m = HfModel::open(&src).unwrap();
        let role = TensorRole {
            kind: TensorKind::AttnQ,
            layer: Some(1),
        };
        let (want, got) = (
            m.rows(role, 9..10).unwrap(),
            d.read(&e.name, &e.blob).unwrap(),
        );
        let mut y = [0f32; 256];
        int4::q4k_block(&got[9 * 2 * 144..][..144], &mut y);
        assert!(want.iter().zip(&y).all(|(a, b)| (a - b).abs() < 0.3));
    }

    /// 実物のモデルで、変換後の値が元とビット単位で一致することを確かめる。
    /// `BASALT_GGUF` と `BASALT_DNST`(本体とドラフターを変換したもの)が必要。
    #[test]
    #[ignore = "実物のモデルが必要"]
    fn real_model_is_lossless() {
        use rayon::prelude::*;
        let var = |k| PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k} が必要")));
        let d = Dnst::open(&var("BASALT_DNST")).unwrap();
        let draft = &d
            .index
            .draft
            .as_ref()
            .expect("ドラフターも変換しておく")
            .tensors;
        for (path, entries) in [
            ("BASALT_GGUF", &d.index.tensors),
            ("BASALT_DRAFT_GGUF", draft),
        ] {
            let g = Gguf::open(&var(path)).unwrap();
            assert_eq!(g.tensors.len(), entries.len());
            for e in entries {
                let src = g.bytes(g.tensor(&e.name).unwrap());
                let got = d.read(&e.name, &e.blob).unwrap();
                if e.encoding != Encoding::Int4Group {
                    assert_eq!(src, got, "{}", e.name);
                    continue;
                }
                let cols = e.cols as usize;
                (0..e.rows as usize).into_par_iter().for_each_init(
                    || (vec![0f32; cols], vec![0f32; cols]),
                    |(a, b), r| {
                        int4::row(&got, cols, r, a);
                        let row = &src[r * cols / 256 * 144..][..cols / 256 * 144];
                        for (s, b) in row.chunks(144).zip(b.chunks_mut(256)) {
                            int4::q4k_block(s, b);
                        }
                        assert!(
                            a.iter().zip(&*b).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{} 行 {r}",
                            e.name
                        );
                    },
                );
            }
        }
    }
}

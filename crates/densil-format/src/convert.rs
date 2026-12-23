//! モデルを `.dnst` に変換する。テンソルを 1 つずつ処理し、全体を RAM に載せない。

use crate::dnst::{Draft, Entry, Index, SamplingHint, Writer};
use crate::gguf::{Gguf, TensorInfo};
use crate::hf::HfModel;
use crate::tokenizer::TokenizerSpec;
use crate::{int4, quant};
use densil_core::config::{MUSE_GLIMMER, QWEN35};
use densil_core::{
    DraftConfig, DraftKind, Encoding, Error, ModelConfig, Result, TensorKind, TensorRole, Value, tr,
};
use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;

/// 新しく量子化するときの形式。量子化された GGUF は、元の精度のまま扱う。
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
        return Err(Error::invalid(tr!(
            "{} already exists and will not be overwritten. Choose another name, or delete it first",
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
        let tensors = from_gguf(&g, &config, q, &mut w, progress)?;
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
                let (kind, _) = DraftKind::parse(&t.name).ok_or_else(|| {
                    Error::unsupported(tr!("drafter tensor {}", "ドラフターのテンソル {}", t.name))
                })?;
                let to = match t.encoding {
                    Encoding::Q80 | Encoding::F16 | Encoding::Bf16 if kind.is_matrix() => {
                        Encoding::Q4K
                    }
                    // 行列積に使わない重みは、BF16 か F32 で置く
                    e if !kind.is_matrix() && e != Encoding::F32 => Encoding::Bf16,
                    e => e,
                };
                let all = Rows { t, rows: 0..t.rows };
                tensors.push(copy(&g, &t.name, 0, &[all], to, &mut w)?);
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
        source: None,
    })
}

/// テンソルの一部の行。書くときは、いくつかを縦につなぐ。
struct Rows<'a> {
    t: &'a TensorInfo,
    rows: Range<usize>,
}

/// 指定した形式で書く。形式が同じなら元のまま、可逆に詰め直せる Q4_K は INT4 にする。
fn copy<B: AsRef<[u8]>>(
    g: &Gguf<B>,
    name: &str,
    first_row: usize,
    parts: &[Rows],
    to: Encoding,
    w: &mut Writer,
) -> Result<Entry> {
    let cols = parts[0].t.cols;
    let rows: usize = parts.iter().map(|p| p.rows.len()).sum();
    let dim = |n: usize| {
        u32::try_from(n).map_err(|_| {
            Error::format(tr!(
                "tensor {name} is too large",
                "テンソル {name} が大きすぎます"
            ))
        })
    };
    let bytes = |p: &Rows, r: &Range<usize>| {
        let each = p.t.encoding.bytes(1, cols).expect("size already checked");
        &g.bytes(p.t)[r.start * each..r.end * each]
    };
    let mut encoding = to;
    let blob = if parts.iter().all(|p| p.t.encoding == to) {
        let whole = parts.len() == 1 && to == Encoding::Q4K;
        let packed = whole.then(|| int4::from_q4k(bytes(&parts[0], &parts[0].rows)));
        if let Some(b) = packed.flatten() {
            encoding = Encoding::Int4Group;
            w.blob(|put| put(&b))?
        } else {
            w.blob(|put| parts.iter().try_for_each(|p| put(bytes(p, &p.rows))))?
        }
    } else {
        const STEP: usize = 1024;
        w.blob(|put| {
            // 行を集めてから変換する。ブロックは行をまたがないので、区切り方で結果は変わらない
            let mut x: Vec<f32> = Vec::with_capacity((STEP + 1) * cols);
            for p in parts {
                for at in p.rows.clone().step_by(STEP) {
                    let r = at..(at + STEP).min(p.rows.end);
                    let from = x.len();
                    x.resize(from + r.len() * cols, 0.0);
                    quant::decode(bytes(p, &r), p.t.encoding, cols, &mut x[from..])?;
                    if x.len() >= STEP * cols {
                        put(&quant::encode(&x, to)?)?;
                        x.clear();
                    }
                }
            }
            put(&quant::encode(&x, to)?)
        })?
    };
    Ok(Entry {
        name: name.to_owned(),
        encoding,
        first_row: dim(first_row)?,
        rows: dim(rows)?,
        cols: dim(cols)?,
        blob,
        from: Vec::new(),
    })
}

const ROPE_FACTORS: &str = "rope_freqs.weight";

/// RoPE の周波数を割る値(Llama 3.1 以降)。重みではなく設定として扱う。
fn rope_factors<B: AsRef<[u8]>>(g: &Gguf<B>) -> Result<Vec<f32>> {
    let Some(t) = g.tensor(ROPE_FACTORS) else {
        return Ok(Vec::new());
    };
    if t.encoding != Encoding::F32 {
        return Err(Error::unsupported(tr!(
            "{ROPE_FACTORS} in format {}",
            "{ROPE_FACTORS} の形式 {}",
            t.encoding.name()
        )));
    }
    let v = g.bytes(t).as_chunks::<4>().0;
    Ok(v.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// 書く順序。1 層の FFN は続けて置き、まとめて読めるようにする。
pub fn roles(c: &ModelConfig) -> impl Iterator<Item = TensorRole> {
    let layers = std::iter::once(None).chain((0..c.n_layer()).map(Some));
    layers.flat_map(move |layer| {
        TensorKind::ALL
            .into_iter()
            .filter(move |&k| c.has(k, layer))
            .map(move |kind| TensorRole { kind, layer })
    })
}

/// 役割ごとに、GGUF のどのテンソルのどの行を使うか。
fn sources<'a, B: AsRef<[u8]>>(
    g: &'a Gguf<B>,
    c: &ModelConfig,
    role: TensorRole,
) -> Result<Vec<Rows<'a>>> {
    use TensorKind::*;
    let find = |stem: &str| {
        let name = match role.layer {
            Some(l) => format!("blk.{l}.{stem}"),
            None => stem.to_owned(),
        };
        g.tensor(&name).ok_or_else(|| {
            Error::format(tr!(
                "tensor {name} is missing",
                "テンソル {name} がありません"
            ))
        })
    };
    let all = |t: &'a TensorInfo| Rows { t, rows: 0..t.rows };
    // 2 つに分かれていることのあるテンソル
    let either = |one: &str, two: [&str; 2]| match find(one) {
        Ok(t) => Ok(vec![all(t)]),
        Err(_) => Ok(vec![all(find(two[0])?), all(find(two[1])?)]),
    };
    let own = format!("{}.weight", role.kind.stem());
    let v = match role.kind {
        LinearIn => either(&own, ["attn_qkv.weight", "attn_gate.weight"])?,
        LinearCtl => either(&own, ["ssm_beta.weight", "ssm_alpha.weight"])?,
        LinearDecay => vec![all(find("ssm_a")?)],
        LinearBias => vec![all(find("ssm_dt.bias")?)],
        // この構造では、FFN の前の正規化に Attention の後という名前が付いている
        FfnNorm if c.arch == QWEN35 => vec![all(find("post_attention_norm.weight")?)],
        // ヘッドごとに、Q とゲートが交互に並んでいる
        AttnQ | AttnGate if c.arch == QWEN35 => {
            let t = find("attn_q.weight")?;
            let hd = c.head_dim as usize;
            let skip = if role.kind == AttnGate { hd } else { 0 };
            let heads = 0..c.n_head as usize;
            if t.rows != 2 * hd * heads.len() {
                return Err(Error::format(tr!(
                    "tensor {} has the wrong size",
                    "テンソル {} の寸法が不正です",
                    t.name
                )));
            }
            heads
                .map(|h| 2 * h * hd + skip)
                .map(|r| Rows { t, rows: r..r + hd })
                .collect()
        }
        // 出力ヘッドのないモデルは、入力埋め込みを出力にも使う
        Output if c.arch != MUSE_GLIMMER => {
            vec![all(find(&own).or_else(|_| find("token_embd.weight"))?)]
        }
        _ => vec![all(find(&own)?)],
    };
    let rows: usize = v.iter().map(|p| p.rows.len()).sum();
    let (r, cols) = c.shape(role.kind);
    if rows != r as usize || v.iter().any(|p| p.t.cols != cols as usize) {
        return Err(Error::format(tr!(
            "tensor {} has the wrong size",
            "テンソル {} の寸法が不正です",
            role.name()
        )));
    }
    Ok(v)
}

/// 書く形式。量子化された行列は、元のまま。量子化されていない行列だけを、`q` の形式にする。
fn target(c: &ModelConfig, kind: TensorKind, from: Encoding, q: Quant) -> Encoding {
    use TensorKind::*;
    match kind {
        _ if c.shape(kind).0 == 1 || kind == LinearConv => Encoding::F32,
        _ if from.is_quantized() => from,
        // 係数だけを決める小さな行列は、精度を優先する
        LinearCtl if from != Encoding::F32 => from,
        LinearCtl => Encoding::Q6K,
        Output => q.output,
        _ => q.matrix,
    }
}

fn from_gguf<B: AsRef<[u8]>>(
    g: &Gguf<B>,
    c: &ModelConfig,
    q: Quant,
    w: &mut Writer,
    progress: Progress,
) -> Result<Vec<Entry>> {
    let plan = roles(c)
        .map(|r| Ok((r, sources(g, c, r)?)))
        .collect::<Result<Vec<_>>>()?;
    // 知らないテンソルを黙って捨てると、誤った出力になりかねない
    let used: HashSet<&str> = plan
        .iter()
        .flat_map(|(_, v)| v.iter().map(|p| p.t.name.as_str()))
        .collect();
    let extra = |name: &str| {
        let layer = name.strip_prefix("blk.").and_then(|s| s.split_once('.'));
        c.arch == QWEN35 && layer.is_some_and(|l| l.0.parse().is_ok_and(|l: u32| l >= c.n_layer()))
    };
    if let Some(t) = g
        .tensors
        .iter()
        .find(|t| t.name != ROPE_FACTORS && !used.contains(t.name.as_str()) && !extra(&t.name))
    {
        return Err(Error::unsupported(tr!("tensor {}", "テンソル {}", t.name)));
    }
    let mut out = Vec::new();
    for (role, parts) in plan {
        let to = |p: &Rows| target(c, role.kind, p.t.encoding, q);
        let mut first = 0;
        for piece in parts.chunk_by(|a, b| to(a) == to(b)) {
            let e = copy(g, &role.name(), first, piece, to(&piece[0]), w)?;
            first += e.rows as usize;
            progress(e.blob.len, &e.name);
            out.push(e);
        }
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
            first_row: 0,
            rows,
            cols,
            blob,
            from: Vec::new(),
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
        assert_eq!(d.read(t).unwrap(), src);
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
        let (want, got) = (m.rows(role, 9..10).unwrap(), d.read(e).unwrap());
        let mut y = [0f32; 256];
        int4::q4k_block(&got[9 * 2 * 144..][..144], &mut y);
        assert!(want.iter().zip(&y).all(|(a, b)| (a - b).abs() < 0.3));
    }

    /// 層の種類が混ざったモデルで、並びや名前の違うテンソルを読み替える。
    #[test]
    fn rearranges_the_tensors_of_qwen35() {
        let mut m = meta();
        for (k, v) in &mut m {
            if let Some(rest) = k.strip_prefix("muse-glimmer.") {
                *k = Box::leak(format!("qwen35.{rest}").into_boxed_str());
            }
            match (*k, v) {
                ("general.architecture", v) => *v = Value::Str("qwen35".into()),
                ("qwen35.block_count", v) => *v = Value::U64(5),
                ("qwen35.embedding_length", v) => *v = Value::U64(512),
                ("qwen35.attention.head_count", v) => *v = Value::U64(2),
                ("qwen35.attention.key_length" | "qwen35.attention.value_length", v) => {
                    *v = Value::U64(256)
                }
                _ => {}
            }
        }
        for (k, v) in [
            ("qwen35.nextn_predict_layers", 1),
            ("qwen35.full_attention_interval", 4),
            ("qwen35.rope.dimension_count", 64),
            ("qwen35.ssm.conv_kernel", 4),
            ("qwen35.ssm.state_size", 128),
            ("qwen35.ssm.group_count", 16),
            ("qwen35.ssm.time_step_rank", 16),
            ("qwen35.ssm.inner_size", 2048),
        ] {
            m.push((k, Value::U64(v)));
        }
        // どの行も、行番号と同じ値にする
        let rows = |name: &str, rows: usize, cols: usize| {
            let data = (0..rows * cols).flat_map(|i| ((i / cols) as f32).to_le_bytes());
            let dims = match rows {
                1 => vec![cols as u64],
                _ => vec![cols as u64, rows as u64],
            };
            (name.to_owned(), dims, 0u32, data.collect::<Vec<u8>>())
        };
        let mut t = vec![
            rows("token_embd.weight", 32, 512),
            rows("output.weight", 32, 512),
            rows("output_norm.weight", 1, 512),
            rows("blk.4.nextn.eh_proj.weight", 2, 512),
        ];
        for l in 0..4 {
            let mut add = |n: &str, r, c| t.push(rows(&format!("blk.{l}.{n}"), r, c));
            for (n, r, c) in [
                ("ffn_gate", 512, 512),
                ("ffn_up", 512, 512),
                ("ffn_down", 512, 512),
            ] {
                add(&format!("{n}.weight"), r, c);
            }
            add("attn_norm.weight", 1, 512);
            add("post_attention_norm.weight", 1, 512);
            if l == 3 {
                add("attn_q.weight", 1024, 512);
                add("attn_k.weight", 256, 512);
                add("attn_v.weight", 256, 512);
                add("attn_output.weight", 512, 512);
                add("attn_q_norm.weight", 1, 256);
                add("attn_k_norm.weight", 1, 256);
                continue;
            }
            // 1 つにまとまっているものと、分かれているもの
            match l {
                0 => add("attn_qkv_gate.weight", 8192, 512),
                _ => {
                    add("attn_qkv.weight", 6144, 512);
                    add("attn_gate.weight", 2048, 512);
                }
            }
            match l {
                0 => add("ssm_beta_alpha.weight", 32, 512),
                _ => {
                    add("ssm_beta.weight", 16, 512);
                    add("ssm_alpha.weight", 16, 512);
                }
            }
            add("ssm_conv1d.weight", 6144, 4);
            add("ssm_a", 1, 16);
            add("ssm_dt.bias", 1, 16);
            add("ssm_norm.weight", 1, 128);
            add("ssm_out.weight", 512, 2048);
        }
        let dir = tempfile::tempdir().unwrap();
        let (src, out) = (dir.path().join("q.gguf"), dir.path().join("q.dnst"));
        // 途中から形式の変わる行列は、分けたまま、元の形式で写す
        for (name, to, ty) in [
            ("blk.2.attn_gate.weight", Encoding::Q6K, 14),
            ("blk.2.ssm_alpha.weight", Encoding::Q4K, 12),
        ] {
            let t = t.iter_mut().find(|t| t.0 == name).unwrap();
            let x =
                t.3.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b));
            let b = quant::quantize(&x.collect::<Vec<_>>(), to).unwrap();
            (t.2, t.3) = (ty, b);
        }
        let refs: Vec<_> = t
            .iter()
            .map(|(n, d, t, b)| (n.as_str(), &d[..], *t, &b[..]))
            .collect();
        std::fs::write(&src, build(&m, &refs)).unwrap();
        convert(&src, None, &out, Quant::default(), &mut |_, _| {}).unwrap();
        let d = Dnst::open(&out).unwrap();
        assert_eq!(d.index.model.n_layer(), 4);
        // 各行の元の行番号
        let first = |kind, l| -> Vec<f32> {
            let mut all = Vec::new();
            for e in d.index.pieces(kind, Some(l)) {
                let mut x = vec![0f32; (e.rows * e.cols) as usize];
                let b = d.read(e).unwrap();
                quant::decode(&b, e.encoding, e.cols as usize, &mut x).unwrap();
                all.extend(x.into_iter().step_by(e.cols as usize));
            }
            all
        };
        let near = |got: Vec<f32>, want: &mut dyn Iterator<Item = usize>| {
            let want: Vec<f32> = want.map(|r| r as f32).collect();
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 0.02 * w + 1e-3, "{g} {w}");
            }
        };
        use TensorKind::*;
        near(first(AttnQ, 3), &mut (0..256).chain(512..768));
        near(first(AttnGate, 3), &mut (256..512).chain(768..1024));
        near(first(LinearIn, 0), &mut (0..8192));
        near(first(LinearIn, 1), &mut (0..6144).chain(0..2048));
        near(first(LinearIn, 2), &mut (0..6144).chain(0..2048));
        near(first(LinearCtl, 1), &mut (0..16).chain(0..16));
        near(first(LinearCtl, 2), &mut (0..16).chain(0..16));
        let pieces = |k, l| -> Vec<_> {
            let v = d.index.pieces(k, Some(l));
            v.map(|e| (e.first_row, e.rows, e.encoding)).collect()
        };
        let (q4, q6) = (Encoding::Q4K, Encoding::Q6K);
        assert_eq!(pieces(LinearIn, 2), [(0, 6144, q4), (6144, 2048, q6)]);
        assert_eq!(pieces(LinearCtl, 2), [(0, 16, q6), (16, 16, q4)]);
        assert_eq!(pieces(LinearIn, 1).len(), 1);
        near(first(LinearConv, 2), &mut (0..6144));
        assert_eq!(
            d.index.tensor(LinearCtl, Some(0)).unwrap().encoding,
            Encoding::Q6K
        );
        assert!(d.index.tensor(FfnNorm, Some(0)).is_some());
    }

    /// 実物のモデルで、変換後の値が元とビット単位で一致することを確かめる。
    /// `DENSIL_GGUF` と `DENSIL_DNST`(本体とドラフターを変換したもの)が必要。
    #[test]
    #[ignore = "実物のモデルが必要"]
    fn real_model_is_lossless() {
        use rayon::prelude::*;
        let var = |k| PathBuf::from(std::env::var(k).unwrap_or_else(|_| panic!("{k} が必要")));
        let d = Dnst::open(&var("DENSIL_DNST")).unwrap();
        let draft = &d
            .index
            .draft
            .as_ref()
            .expect("ドラフターも変換しておく")
            .tensors;
        for (path, entries) in [
            ("DENSIL_GGUF", &d.index.tensors),
            ("DENSIL_DRAFT_GGUF", draft),
        ] {
            let g = Gguf::open(&var(path)).unwrap();
            assert_eq!(g.tensors.len(), entries.len());
            for e in entries {
                let src = g.bytes(g.tensor(&e.name).unwrap());
                let got = d.read(e).unwrap();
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

//! モデルを `.dnst` に変換する。テンソルを 1 つずつ処理し、全体を RAM に載せない。

use crate::dnst::{Blob, Draft, Entry, Index, SamplingHint, Source, Span, Writer};
use crate::gguf::{Gguf, TensorInfo};
use crate::hf::HfModel;
use crate::tokenizer::TokenizerSpec;
use crate::{int4, quant};
use densil_core::config::{GEMMA4, GLM4, MUSE_GLIMMER, QWEN35};
use densil_core::{
    DraftConfig, DraftKind, Drafter, Encoding, Error, ModelConfig, Result, TensorKind, TensorRole,
    Value, pick, tr,
};
use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;

/// 新しく量子化するときの形式。量子化された GGUF は、元の精度のまま扱う。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quant {
    /// 量子化されていない行列に使う精度。
    pub matrix: Encoding,
    /// 出力ヘッドの精度。省くと、量子化済みなら元のまま、そうでなければ Q6_K にする。
    pub output: Option<Encoding>,
    /// Attention の行列の精度。省くと、ほかの行列と同じに扱う。
    pub attention: Option<Encoding>,
}

impl Quant {
    /// 利用者が、この行列の精度を名指しで決めたか。
    fn asked(&self, kind: TensorKind) -> Option<Encoding> {
        match kind {
            TensorKind::Output => self.output,
            k if k.is_matrix() && !k.is_ffn_weight() => self.attention,
            _ => None,
        }
    }
}

impl Default for Quant {
    fn default() -> Self {
        Self {
            matrix: Encoding::Q4K,
            output: None,
            attention: None,
        }
    }
}

/// 進み具合の通知。引数は (処理済みのバイト数, テンソル名)。
pub type Progress<'a> = &'a mut dyn FnMut(u64, &str);

fn vacant(out: &Path) -> Result<()> {
    if out.exists() {
        return Err(Error::invalid(tr!(
            "{} already exists and will not be overwritten. Choose another name, or delete it first",
            "{} は既にあります。上書きしないので、別の名前を指定するか、先に削除してください",
            out.display()
        )));
    }
    Ok(())
}

pub fn convert(
    model: &Path,
    draft: Option<&Path>,
    out: &Path,
    q: Quant,
    progress: Progress,
) -> Result<()> {
    if !model.is_dir() {
        return from_file(model, draft, out, q, None, progress);
    }
    vacant(out)?;
    // 組み合わせの誤りには、書き始める前に気付く
    let draft = draft.map(open_draft).transpose()?;
    let m = HfModel::open(model)?;
    if let Some((g, d)) = &draft {
        check_draft(g, d, &m.model)?;
    }
    let mut w = Writer::create(out)?;
    let tensors = from_hf(&m, q, &mut w, progress)?;
    let tokenizer = w.json(&m.tokenizer)?;
    let index = Index {
        name: m.name.clone(),
        model: m.model.clone(),
        sampling: SamplingHint::default(),
        tensors,
        tokenizer,
        draft: None,
        mtp: None,
        source: None,
    };
    finish(w, index, draft, progress)
}

/// 重みを写さず、元の GGUF のどこを読むかだけを書く。形式を変えるテンソルとドラフターは、中身も書く。
///
/// できたファイルは `model` がないと読めない。
pub fn link(model: &Path, draft: Option<&Path>, out: &Path, progress: Progress) -> Result<()> {
    let path = std::path::absolute(model).map_err(|e| Error::io(model.display(), e))?;
    let size = std::fs::metadata(&path).map_err(|e| Error::io(path.display(), e))?;
    let size = size.len();
    let source = Some(Source { path, size });
    from_file(model, draft, out, Quant::default(), source, progress)
}

fn from_file(
    model: &Path,
    draft: Option<&Path>,
    out: &Path,
    q: Quant,
    source: Option<Source>,
    progress: Progress,
) -> Result<()> {
    vacant(out)?;
    let g = Gguf::open(model)?;
    let mut index = describe(&g)?;
    let draft = draft.map(open_draft).transpose()?;
    if let Some((g, d)) = &draft {
        check_draft(g, d, &index.model)?;
    }
    let spec = TokenizerSpec::from_meta(&g.meta)?;
    let pieces = pieces(&g, &index.model, q)?;
    let mut w = Writer::create(out)?;
    for p in &pieces {
        let e = match source.is_some() && p.kept() {
            true => p.linked(&g)?,
            false => p.copy(&g, &mut w)?,
        };
        progress(e.blob.len, &e.name);
        index.tensors.push(e);
    }
    if let Some(p) = mtp_pieces(&g, &index.model)? {
        let mut tensors = Vec::new();
        for p in &p {
            let e = match source.is_some() && p.kept() {
                true => p.linked(&g)?,
                false => p.copy(&g, &mut w)?,
            };
            progress(e.blob.len, &e.name);
            tensors.push(e);
        }
        index.mtp = Some(mtp(&index.model, tensors)?);
    }
    index.tokenizer = w.json(&spec)?;
    index.source = source;
    finish(w, index, draft, progress)
}

/// 重みを読まずに、変換した後の目次を作る。配置の計画には足りるが、位置とチェックサムは入らない。
///
/// 元のファイルから直接読めるテンソルには、`from` が入る。
pub fn outline<B: AsRef<[u8]>>(g: &Gguf<B>, draft: Option<&Gguf<B>>) -> Result<Index> {
    let mut index = describe(g)?;
    TokenizerSpec::from_meta(&g.meta)?;
    let list = |v: Vec<Piece>| v.iter().map(Piece::outline).collect::<Result<Vec<_>>>();
    index.tensors = list(pieces(g, &index.model, Quant::default())?)?;
    if let Some(p) = mtp_pieces(g, &index.model)? {
        index.mtp = Some(mtp(&index.model, list(p)?)?);
    }
    if let Some(g) = draft {
        let config = draft_config(g)?;
        check_draft(g, &config, &index.model)?;
        let tensors = list(draft_pieces(g)?)?;
        let d = Draft { config, tensors };
        d.check(&index.model)?;
        index.draft = Some(d);
    }
    Ok(index)
}

/// 名前、構造、推奨の設定。テンソルとトークナイザはまだ入っていない。
fn describe<B: AsRef<[u8]>>(g: &Gguf<B>) -> Result<Index> {
    if let Some(n) = g.meta.u32_opt("split.count")?.filter(|&n| n > 1) {
        return Err(Error::unsupported(tr!(
            "a GGUF split into {n} files. Join them first with llama-gguf-split --merge",
            "{n} 個に分かれた GGUF。先に llama-gguf-split --merge で 1 つにまとめてください"
        )));
    }
    let mut model = ModelConfig::from_meta(&g.meta)?;
    let factors = rope_factors(g)?;
    if !factors.is_empty() {
        if !model.rope_factors.is_empty() {
            return Err(Error::unsupported(pick(
                "two kinds of RoPE scaling at once",
                "2 種類の RoPE のスケーリング",
            )));
        }
        model.rope_factors = factors;
    }
    for (l, layer) in model.layers.iter_mut().enumerate() {
        layer.scale = match g.tensor(&format!("blk.{l}.{LAYER_SCALE}")) {
            Some(t) if model.arch == GEMMA4 => number(g, t)?.unwrap_or(1.0),
            _ => 1.0,
        };
    }
    model.structure.qkv_bias |= g.tensor("blk.0.attn_q.bias").is_some();
    model.validate()?;
    let sampling = SamplingHint {
        temperature: g.meta.f32_opt("general.sampling.temp")?,
        top_k: g.meta.u32_opt("general.sampling.top_k")?,
        top_p: g.meta.f32_opt("general.sampling.top_p")?,
    };
    let name = match g.meta.get("general.name") {
        Some(Value::Str(s)) => s.clone(),
        _ => "model".into(),
    };
    Ok(Index {
        name,
        model,
        sampling,
        tensors: Vec::new(),
        tokenizer: nowhere(0),
        draft: None,
        mtp: None,
        source: None,
    })
}

/// このファイルの中にはない区画。
fn nowhere(len: u64) -> Blob {
    Blob {
        offset: 0,
        len,
        blake3: String::new(),
    }
}

fn open_draft(path: &Path) -> Result<(Gguf, DraftConfig)> {
    let g = Gguf::open(path)?;
    let c = draft_config(&g)?;
    Ok((g, c))
}

/// ドラフターの設定。層ごとの倍率は、テンソルから読む。
fn draft_config<B: AsRef<[u8]>>(g: &Gguf<B>) -> Result<DraftConfig> {
    let mut c = DraftConfig::from_meta(&g.meta)?;
    for (l, layer) in c.layers.iter_mut().enumerate() {
        if let Some(t) = g.tensor(&format!("blk.{l}.{LAYER_SCALE}")) {
            layer.scale = number(g, t)?.unwrap_or(1.0);
        }
    }
    Ok(c)
}

fn check_draft<B: AsRef<[u8]>>(g: &Gguf<B>, d: &DraftConfig, c: &ModelConfig) -> Result<()> {
    d.check_target(c)?;
    // RoPE の補正は、本体の値を使う。目次だけを読んだときは、値を比べられない
    let own = rope_factors(g)?;
    let known = g
        .tensor(ROPE_FACTORS)
        .is_some_and(|t| g.loaded(t).is_some());
    if d.kind == Drafter::Assistant && known && own != c.rope_factors {
        return Err(Error::unsupported(pick(
            "a drafter whose RoPE scaling differs from the model's",
            "RoPE のスケーリングが本体と異なるドラフター",
        )));
    }
    Ok(())
}

fn finish(
    mut w: Writer,
    mut index: Index,
    draft: Option<(Gguf, DraftConfig)>,
    progress: Progress,
) -> Result<()> {
    if let Some((g, config)) = draft {
        let mut tensors = Vec::new();
        for p in draft_pieces(&g)? {
            let e = p.copy(&g, &mut w)?;
            progress(e.blob.len, &e.name);
            tensors.push(e);
        }
        let d = Draft { config, tensors };
        d.check(&index.model)?;
        index.draft = Some(d);
    }
    w.finish(&index)
}

fn mtp(c: &ModelConfig, tensors: Vec<Entry>) -> Result<Draft> {
    let config = DraftConfig::mtp(c);
    let d = Draft { config, tensors };
    d.check(c)?;
    Ok(d)
}

/// 本体の後ろに付いている MTP の層。なければ `None`。
///
/// 使わなくても本体は動くので、対応していない作りのものは、ないものとして扱う。
fn mtp_pieces<'a, B: AsRef<[u8]>>(
    g: &'a Gguf<B>,
    c: &ModelConfig,
) -> Result<Option<Vec<Piece<'a>>>> {
    let n = c.n_layer();
    let find = |s: &str| {
        let name = format!("blk.{n}.{s}");
        g.tensors.iter().find(|t| t.name == name)
    };
    let own = |s: &str| find(&format!("nextn.{s}.weight"));
    let one = g
        .meta
        .u32_opt(&format!("{}.nextn_predict_layers", c.arch))?
        == Some(1);
    // 専用の埋め込みや出力ヘッドを持つものは、本体のものを使えない
    let extra = own("embed_tokens").or(own("shared_head_head")).is_some();
    if c.arch != QWEN35 || !one || extra || own("eh_proj").is_none() {
        return Ok(None);
    }
    let keep = g.tensors.iter().any(|t| t.encoding.is_quantized());
    let mut out: Vec<Piece> = Vec::new();
    for (kind, stem) in DraftKind::ALL
        .into_iter()
        .filter(|k| k.0.is_in(Drafter::Mtp))
    {
        let all = |t: Option<&'a TensorInfo>| t.map(|t| vec![Rows { t, rows: 0..t.rows }]);
        let main = TensorKind::ALL
            .into_iter()
            .find(|k| *k as u32 == kind as u32);
        let parts = match kind {
            DraftKind::OutputNorm => all(own("shared_head_norm")
                .or_else(|| g.tensors.iter().find(|t| t.name == "output_norm.weight"))),
            _ if !kind.per_layer() => all(find(stem)),
            _ => match main {
                Some(kind) => Some(sources(
                    g,
                    c,
                    TensorRole {
                        kind,
                        layer: Some(n),
                    },
                )?),
                None => None,
            },
        };
        let Some(parts) = parts else { return Ok(None) };
        let mut first_row = 0;
        for p in parts {
            let from = p.t.encoding;
            let to = match main {
                Some(k) => target(c, k, from, Quant::default(), keep),
                None if !kind.is_matrix() => Encoding::F32,
                None if from == Encoding::F32 || !keep => Encoding::Q4K,
                None => from,
            };
            let (rows, factor) = (p.rows.len(), factor(g, p.t)?);
            match out.last_mut() {
                Some(o) if first_row > 0 && o.to == to && o.factor == factor => o.parts.push(p),
                _ => out.push(Piece {
                    name: match kind.per_layer() {
                        true => format!("blk.0.{stem}"),
                        false => stem.into(),
                    },
                    first_row,
                    parts: vec![p],
                    to,
                    factor,
                }),
            }
            first_row += rows;
        }
    }
    Ok(Some(out))
}

fn draft_pieces<B: AsRef<[u8]>>(g: &Gguf<B>) -> Result<Vec<Piece<'_>>> {
    let mut out = Vec::new();
    // Gemma 4 の MTP。設定として読むものは除き、ほかのドラフターと同じ役割には同じ名前を使う
    let apart = g.tensor(PRE_PROJECTION).is_some();
    let setting = |n: &str| apart && (n == ROPE_FACTORS || n.ends_with(LAYER_SCALE));
    for t in g.tensors.iter().filter(|t| !setting(&t.name)) {
        let name = match &t.name[..] {
            PRE_PROJECTION => "nextn.eh_proj.weight",
            "token_embd.weight" if apart => "output.weight",
            name => name,
        };
        let (kind, _) = DraftKind::parse(name).ok_or_else(|| {
            Error::unsupported(tr!("drafter tensor {name}", "ドラフターのテンソル {name}"))
        })?;
        let to = match t.encoding {
            // 配布元が選んだ精度のまま使う
            e if apart && kind.is_matrix() && e.is_quantized() => e,
            Encoding::Q80 | Encoding::F16 | Encoding::Bf16 if kind.is_matrix() => Encoding::Q4K,
            // 行列積に使わない重みは、BF16 か F32 で置く
            e if !kind.is_matrix() && e != Encoding::F32 => Encoding::Bf16,
            e => e,
        };
        out.push(Piece {
            name: name.into(),
            first_row: 0,
            parts: vec![Rows { t, rows: 0..t.rows }],
            to,
            factor: None,
        });
    }
    Ok(out)
}

/// テンソルの一部の行。書くときは、いくつかを縦につなぐ。
struct Rows<'a> {
    t: &'a TensorInfo,
    rows: Range<usize>,
}

impl Rows<'_> {
    /// 自分の行のうち `r` の、テンソルの先頭からの位置。
    fn within(&self, r: &Range<usize>) -> Range<usize> {
        let each = self.t.encoding.bytes(1, self.t.cols);
        let each = each.expect("size already checked");
        r.start * each..r.end * each
    }
}

/// 変換後の 1 項目。
struct Piece<'a> {
    name: String,
    first_row: usize,
    parts: Vec<Rows<'a>>,
    to: Encoding,
    factor: Option<f32>,
}

impl Piece<'_> {
    /// 元の形式のまま使うか。
    fn kept(&self) -> bool {
        self.parts.iter().all(|p| p.t.encoding == self.to)
    }

    fn rows(&self) -> usize {
        self.parts.iter().map(|p| p.rows.len()).sum()
    }

    fn too_large(&self) -> Error {
        Error::format(tr!(
            "tensor {} is too large",
            "テンソル {} が大きすぎます",
            self.name
        ))
    }

    fn entry(&self, encoding: Encoding, blob: Blob) -> Result<Entry> {
        let dim = |n: usize| u32::try_from(n).map_err(|_| self.too_large());
        Ok(Entry {
            name: self.name.clone(),
            encoding,
            first_row: dim(self.first_row)?,
            rows: dim(self.rows())?,
            cols: dim(self.parts[0].t.cols)?,
            factor: self.factor,
            blob,
            from: Vec::new(),
        })
    }

    fn outline(&self) -> Result<Entry> {
        let len = self.to.bytes(self.rows(), self.parts[0].t.cols);
        let len = len.ok_or_else(|| self.too_large())?;
        let mut e = self.entry(self.to, nowhere(len as u64))?;
        if self.kept() {
            e.from = self.spans();
        }
        Ok(e)
    }

    /// 元のファイルの中の範囲。隣り合うものは 1 つにまとめる。
    fn spans(&self) -> Vec<Span> {
        let mut v: Vec<Span> = Vec::new();
        for p in &self.parts {
            let r = p.within(&p.rows);
            let (offset, len) = ((p.t.range.start + r.start) as u64, r.len() as u64);
            match v.last_mut() {
                Some(s) if s.offset + s.len == offset => s.len += len,
                _ => v.push(Span { offset, len }),
            }
        }
        v
    }

    /// 元のファイルを指す。中身が変わったことに気付けるよう、チェックサムは取る。
    fn linked<B: AsRef<[u8]>>(&self, g: &Gguf<B>) -> Result<Entry> {
        let mut hash = blake3::Hasher::new();
        let mut len = 0;
        for p in &self.parts {
            let b = &g.bytes(p.t)[p.within(&p.rows)];
            hash.update_rayon(b);
            len += b.len() as u64;
        }
        let blob = Blob {
            blake3: hash.finalize().to_hex().to_string(),
            ..nowhere(len)
        };
        let mut e = self.entry(self.to, blob)?;
        e.from = self.spans();
        Ok(e)
    }

    /// 指定した形式で書く。形式が同じなら元のまま、可逆に詰め直せる Q4_K は INT4 にする。
    fn copy<B: AsRef<[u8]>>(&self, g: &Gguf<B>, w: &mut Writer) -> Result<Entry> {
        let (parts, to, cols) = (&self.parts, self.to, self.parts[0].t.cols);
        let bytes = |p: &Rows, r: &Range<usize>| &g.bytes(p.t)[p.within(r)];
        let mut encoding = to;
        let blob = if self.kept() {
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
        self.entry(encoding, blob)
    }
}

const ROPE_FACTORS: &str = "rope_freqs.weight";
/// 層の最後に掛ける値。これも設定として扱う。
const LAYER_SCALE: &str = "layer_output_scale.weight";
const PRE_PROJECTION: &str = "nextn.pre_projection.weight";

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
    // 目次だけを読んだときは中身がない。配置の計画には使わないので、割らないことにする
    let Some(b) = g.loaded(t) else {
        return Ok(vec![1.0; t.rows * t.cols]);
    };
    let v = b.as_chunks::<4>().0;
    Ok(v.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// 行列 `t` に付いている、結果に掛ける数。
fn factor<B: AsRef<[u8]>>(g: &Gguf<B>, t: &TensorInfo) -> Result<Option<f32>> {
    let name = t.name.strip_suffix(".weight").map(|s| format!("{s}.scale"));
    let Some(s) = name.and_then(|n| g.tensor(&n)) else {
        // NVFP4 の係数は 0.002 ほどより細かく表せないので、行列全体に掛ける数と組で使う。
        // 欠けたファイルは、値の大きさか精度のどちらかが失われている。llama.cpp も断る
        return match t.encoding {
            Encoding::Nvfp4 => Err(Error::unsupported(tr!(
                "tensor {} in format NVFP4 without its weight scale (.scale). The file was made by an old converter; use one that has the scales",
                "倍率(.scale)のない NVFP4 のテンソル {}。古い変換ツールで作られたファイルなので、倍率のあるものを使ってください",
                t.name
            ))),
            _ => Ok(None),
        };
    };
    Ok(number(g, s)?.filter(|&v| v != 1.0))
}

/// 1 つの数だけのテンソル。目次だけを読んだときは中身がないので、`None` を返す(配置の計画には使わない)。
fn number<B: AsRef<[u8]>>(g: &Gguf<B>, s: &TensorInfo) -> Result<Option<f32>> {
    if s.encoding != Encoding::F32 || s.rows * s.cols != 1 {
        return Err(Error::unsupported(tr!(
            "tensor {} holding more than one number",
            "2 つ以上の値を持つテンソル {}",
            s.name
        )));
    }
    let Some(b) = g.loaded(s) else {
        return Ok(None);
    };
    let v = f32::from_le_bytes(b.try_into().expect("one F32"));
    match v.is_finite() && v != 0.0 {
        true => Ok(Some(v)),
        false => Err(Error::format(tr!(
            "tensor {} is {v}",
            "テンソル {} の値が {v} です",
            s.name
        ))),
    }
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
    let own = format!("{}.{}", role.kind.stem(), role.kind.suffix());
    let v = match role.kind {
        LinearIn => either(&own, ["attn_qkv.weight", "attn_gate.weight"])?,
        LinearCtl => either(&own, ["ssm_beta.weight", "ssm_alpha.weight"])?,
        LinearDecay => vec![all(find("ssm_a")?)],
        LinearBias => vec![all(find("ssm_dt.bias")?)],
        // この構造では、FFN の前の正規化に Attention の後という名前が付いている
        FfnNorm if [QWEN35, "seed_oss"].contains(&c.arch.as_str()) => {
            vec![all(find("post_attention_norm.weight")?)]
        }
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
        // gate と up が、縦につながっている
        FfnGate | FfnUp if c.arch == GLM4 => {
            let t = find("ffn_up.weight")?;
            let ff = c.d_ff as usize;
            if t.rows != 2 * ff {
                return Err(Error::format(tr!(
                    "tensor {} has the wrong size",
                    "テンソル {} の寸法が不正です",
                    t.name
                )));
            }
            let from = if role.kind == FfnUp { ff } else { 0 };
            vec![Rows {
                t,
                rows: from..from + ff,
            }]
        }
        // Gemma 4 のグローバル層は、K と V を同じ行列で求める(正規化だけが違う)
        AttnV if c.arch == GEMMA4 && c.global_layer(role.layer) => {
            vec![all(find(&own).or_else(|_| find("attn_k.weight"))?)]
        }
        // 出力ヘッドのないモデルは、入力埋め込みを出力にも使う
        Output if c.arch != MUSE_GLIMMER => {
            vec![all(find(&own).or_else(|_| find("token_embd.weight"))?)]
        }
        _ => vec![all(find(&own)?)],
    };
    let rows: usize = v.iter().map(|p| p.rows.len()).sum();
    let (r, cols) = c.shape(role.kind, role.layer);
    if rows != r as usize || v.iter().any(|p| p.t.cols != cols as usize) {
        return Err(Error::format(tr!(
            "tensor {} has the wrong size",
            "テンソル {} の寸法が不正です",
            role.name()
        )));
    }
    Ok(v)
}

/// 書く形式。`keep` なら、16 bit の行列も元のままにする。
fn target(c: &ModelConfig, kind: TensorKind, from: Encoding, q: Quant, keep: bool) -> Encoding {
    use TensorKind::*;
    let half = matches!(from, Encoding::F16 | Encoding::Bf16);
    let size = |e: Encoding| e.bytes(1, 256);
    match kind {
        _ if c.shape(kind, None).0 == 1 || kind == LinearConv => Encoding::F32,
        // 名指しされた行列だけは落とす。すでに小さい形式は、値を失うだけなので変えない
        _ if let Some(e) = q.asked(kind)
            && size(e) < size(from) =>
        {
            e
        }
        _ if from.is_quantized() || (keep && half) => from,
        // 係数だけを決める小さな行列は、精度を優先する
        LinearCtl if half => from,
        LinearCtl => Encoding::Q6K,
        Output => q.output.unwrap_or(Encoding::Q6K),
        _ => q.matrix,
    }
}

/// GGUF から作る項目を、書く順に並べる。
fn pieces<'a, B: AsRef<[u8]>>(g: &'a Gguf<B>, c: &ModelConfig, q: Quant) -> Result<Vec<Piece<'a>>> {
    let plan = roles(c)
        .map(|r| Ok((r, sources(g, c, r)?)))
        .collect::<Result<Vec<_>>>()?;
    // 知らないテンソルを黙って捨てると、誤った出力になりかねない
    let used: HashSet<&str> = plan
        .iter()
        .flat_map(|(_, v)| v.iter().map(|p| p.t.name.as_str()))
        .collect();
    let ahead = format!("{}.nextn_predict_layers", c.arch);
    let ahead = g.meta.u32_opt(&ahead)?.is_some_and(|n| n > 0);
    let extra = |name: &str| {
        let layer = name.strip_prefix("blk.").and_then(|s| s.split_once('.'));
        ahead && layer.is_some_and(|l| l.0.parse().is_ok_and(|l: u32| l >= c.n_layer()))
    };
    // 使っている行列の倍率。活性値の倍率は量子化のためのもので、Densil は活性値から決める
    let scale = |name: &str| {
        let stem = [".input_scale", ".scale"];
        let stem = stem.iter().find_map(|s| name.strip_suffix(s));
        stem.is_some_and(|s| used.contains(format!("{s}.weight").as_str()))
    };
    let setting = |name: &str| c.arch == GEMMA4 && name.ends_with(LAYER_SCALE);
    if let Some(t) = g
        .tensors
        .iter()
        .filter(|t| t.name != ROPE_FACTORS && !setting(&t.name) && !used.contains(t.name.as_str()))
        .find(|t| !extra(&t.name) && !scale(&t.name))
    {
        return Err(Error::unsupported(tr!("tensor {}", "テンソル {}", t.name)));
    }
    // 量子化済みのファイルに残る 16 bit の行列は、配布元が精度を選んだもの
    let keep = g.tensors.iter().any(|t| t.encoding.is_quantized());
    let mut out = Vec::new();
    for (role, parts) in plan {
        let mut first_row = 0;
        for p in parts {
            let (rows, to) = (p.rows.len(), target(c, role.kind, p.t.encoding, q, keep));
            let factor = factor(g, p.t)?;
            match out.last_mut() {
                // 同じ形式で続く行は、1 つの項目にまとめる
                Some(o @ Piece { .. }) if first_row > 0 && o.to == to && o.factor == factor => {
                    o.parts.push(p);
                }
                _ => out.push(Piece {
                    name: role.name(),
                    first_row,
                    parts: vec![p],
                    to,
                    factor,
                }),
            }
            first_row += rows;
        }
    }
    Ok(out)
}

fn from_hf(m: &HfModel, q: Quant, w: &mut Writer, progress: Progress) -> Result<Vec<Entry>> {
    let mut out = Vec::new();
    for role in roles(&m.model) {
        let (rows, cols) = m.model.shape(role.kind, role.layer);
        let encoding = m.encoding(role, q.asked(role.kind), q.matrix);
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
            factor: None,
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

    /// `half` に当てはまる行列は BF16、残りは Q4_K にする。
    fn gguf(extra: Option<&str>, half: fn(TensorKind) -> bool) -> Vec<u8> {
        let m = meta();
        let head = Gguf::parse(build(&m, &[])).unwrap();
        let c = ModelConfig::from_meta(&head.meta).unwrap();
        let mut owned = Vec::new();
        for r in roles(&c) {
            let (rows, cols) = c.shape(r.kind, r.layer);
            let (dims, ty, data) = if rows == 1 {
                (vec![cols.into()], 0, vec![0u8; cols as usize * 4])
            } else if half(r.kind) {
                let data = half::bf16::from_f32(0.3).to_le_bytes();
                let n = (rows * cols) as usize;
                (vec![cols.into(), rows.into()], 30, data.repeat(n))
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
        std::fs::write(&src, gguf(None, |_| false)).unwrap();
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
    fn keeps_16_bit_matrices_of_quantized_files() {
        let dir = tempfile::tempdir().unwrap();
        let run = |name: &str, half| {
            let src = dir.path().join(format!("{name}.gguf"));
            let out = dir.path().join(format!("{name}.dnst"));
            std::fs::write(&src, gguf(None, half)).unwrap();
            convert(&src, None, &out, Quant::default(), &mut |_, _| {}).unwrap();
            let d = Dnst::open(&out).unwrap();
            [TensorKind::TokenEmbd, TensorKind::Output]
                .map(|k| d.index.tensor(k, None).unwrap().encoding)
        };
        let mixed = run("mixed", |k| k == TensorKind::TokenEmbd);
        assert_eq!(mixed, [Encoding::Bf16, Encoding::Int4Group]);
        // すべてが 16 bit なら、指定の精度にする
        assert_eq!(run("half", |_| true), [Encoding::Q4K, Encoding::Q6K]);
    }

    /// 元の GGUF を指すファイルは、写したものと同じ値を読み、元の変更に気付く。
    #[test]
    fn links_to_the_original_without_copying() {
        let dir = tempfile::tempdir().unwrap();
        let at = |n: &str| dir.path().join(n);
        let mut all = gguf(None, |k| k == TensorKind::TokenEmbd);
        std::fs::write(at("m.gguf"), &all).unwrap();
        link(&at("m.gguf"), None, &at("link.dnst"), &mut |_, _| {}).unwrap();
        let g = Gguf::parse(&all[..]).unwrap();
        let d = Dnst::open(&at("link.dnst")).unwrap();
        let plan = outline(&g, None).unwrap();
        assert_eq!(d.index.model, plan.model);
        for (t, p) in d.index.tensors.iter().zip(&plan.tensors) {
            let src = g.tensor(&t.name).unwrap();
            assert_eq!(d.read(t).unwrap(), g.bytes(src), "{}", t.name);
            assert_eq!(
                (&t.name, t.encoding, &t.from),
                (&p.name, p.encoding, &p.from)
            );
            assert_eq!((t.rows, t.cols, t.blob.len), (p.rows, p.cols, p.blob.len));
        }
        let t = d.index.tensor(TensorKind::FfnDown, Some(1)).unwrap();
        let at_byte = g.tensor(&t.name).unwrap().range.start;
        all[at_byte] ^= 1;
        std::fs::write(at("m.gguf"), &all).unwrap();
        let e = d.read(t).unwrap_err().to_string();
        assert!(e.contains("m.gguf") && e.contains("link.dnst"), "{e}");
        std::fs::remove_file(at("m.gguf")).unwrap();
        assert!(matches!(
            Dnst::open(&at("link.dnst")),
            Err(Error::Io { .. })
        ));
    }

    /// 名指しした Attention だけを落とし、ほかの行列と、すでに小さい行列は変えない。
    #[test]
    fn attention_is_reduced_only_when_asked() {
        let c = ModelConfig::from_meta(&Gguf::parse(build(&meta(), &[])).unwrap().meta).unwrap();
        let q = Quant {
            attention: Some(Encoding::Q4K),
            ..Quant::default()
        };
        let to = |kind, from| target(&c, kind, from, q, true);
        use TensorKind::*;
        for k in [AttnQ, AttnK, AttnV, AttnOutput, LinearIn, LinearOut] {
            assert_eq!(to(k, Encoding::Q80), Encoding::Q4K);
            assert_eq!(to(k, Encoding::Bf16), Encoding::Q4K);
            assert_eq!(to(k, Encoding::Iq3S), Encoding::Iq3S);
        }
        for k in [FfnUp, Output, TokenEmbd, LinearCtl] {
            assert_eq!(to(k, Encoding::Q80), Encoding::Q80);
        }
    }

    /// 分かれた行を持つ行列と、形式を変えるテンソルが混ざっていても、写したものと同じになる。
    #[test]
    fn linked_and_copied_files_hold_the_same_values() {
        let dir = tempfile::tempdir().unwrap();
        let at = |n: &str| dir.path().join(n);
        std::fs::write(at("m.gguf"), qwen35()).unwrap();
        link(&at("m.gguf"), None, &at("link.dnst"), &mut |_, _| {}).unwrap();
        let run = Quant::default();
        convert(&at("m.gguf"), None, &at("copy.dnst"), run, &mut |_, _| {}).unwrap();
        let [a, b] = ["link.dnst", "copy.dnst"].map(|n| Dnst::open(&at(n)).unwrap());
        assert!(a.index.tensors.iter().any(|t| !t.from.is_empty()));
        assert!(a.index.tensors.iter().any(|t| t.from.is_empty()));
        for (x, y) in a.index.tensors.iter().zip(&b.index.tensors) {
            assert_eq!((&x.name, x.encoding), (&y.name, y.encoding));
            assert_eq!(a.read(x).unwrap(), b.read(y).unwrap(), "{}", x.name);
        }
    }

    #[test]
    fn refuses_split_files() {
        let mut m = meta();
        m.push(("split.count", Value::U64(3)));
        let g = Gguf::parse(build(&m, &[])).unwrap();
        assert!(matches!(outline(&g, None), Err(Error::Unsupported(m)) if m.contains("--merge")));
    }

    #[test]
    fn nvfp4_needs_its_weight_scale() {
        let run = |ty, bytes: &[u8], scale: Option<f32>| {
            let scale = scale.map(f32::to_le_bytes);
            let mut t = vec![("x.weight", &[256, 2][..], ty, bytes)];
            if let Some(s) = &scale {
                t.push(("x.scale", &[1], 0, s));
            }
            let g = Gguf::parse(build(&meta(), &t)).unwrap();
            factor(&g, g.tensor("x.weight").unwrap())
        };
        let nvfp4 = [0; 2 * 4 * 36];
        assert!(
            matches!(run(40, &nvfp4, None), Err(Error::Unsupported(m)) if m.contains(".scale"))
        );
        assert_eq!(run(40, &nvfp4, Some(0.5)).unwrap(), Some(0.5));
        assert_eq!(run(40, &nvfp4, Some(1.0)).unwrap(), None);
        // ほかの形式の倍率は、あれば使い、なければ 1
        assert_eq!(run(12, &[0; 2 * 144], None).unwrap(), None);
        assert_eq!(run(12, &[0; 2 * 144], Some(0.5)).unwrap(), Some(0.5));
    }

    #[test]
    fn refuses_unknown_tensors_and_existing_files() {
        let dir = tempfile::tempdir().unwrap();
        let (src, out) = (dir.path().join("m.gguf"), dir.path().join("m.dnst"));
        std::fs::write(&src, gguf(Some("blk.0.ffn_gate_exps.weight"), |_| false)).unwrap();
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

    /// 層の種類が混ざり、テンソルの並びや名前が違うモデル。どの行も、行番号と同じ値にする。
    fn qwen35() -> Vec<u8> {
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
            rows("blk.4.nextn.eh_proj.weight", 512, 1024),
            rows("blk.4.nextn.enorm.weight", 1, 512),
            rows("blk.4.nextn.hnorm.weight", 1, 512),
        ];
        for l in 0..5 {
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
            if l >= 3 {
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
        build(&m, &refs)
    }

    #[test]
    fn rearranges_the_tensors_of_qwen35() {
        let dir = tempfile::tempdir().unwrap();
        let (src, out) = (dir.path().join("q.gguf"), dir.path().join("q.dnst"));
        std::fs::write(&src, qwen35()).unwrap();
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
        // 本体の後ろの層は、MTP として分けて持つ
        let mtp = d.index.mtp.as_ref().unwrap();
        assert_eq!(mtp.config, DraftConfig::mtp(&d.index.model));
        let row = |name: &str| {
            let e = mtp.tensors.iter().find(|t| t.name == name).unwrap();
            let mut x = vec![0f32; (e.rows * e.cols) as usize];
            quant::decode(&d.read(e).unwrap(), e.encoding, e.cols as usize, &mut x).unwrap();
            x.into_iter().step_by(e.cols as usize).collect::<Vec<_>>()
        };
        near(row("nextn.eh_proj.weight"), &mut (0..512));
        near(
            row("blk.0.attn_gate.weight"),
            &mut (256..512).chain(768..1024),
        );
        near(row("blk.0.ffn_down.weight"), &mut (0..512));
        // 専用の正規化がなければ、本体の最後の正規化を使う
        near(row("output_norm.weight"), &mut (0..1));
        let head = Gguf::open(&src).unwrap();
        let out = outline(&head, None).unwrap().mtp.unwrap();
        assert_eq!(out.config, mtp.config);
        let kinds = |d: &Draft| -> Vec<_> {
            let all = d.tensors.iter();
            all.map(|t| (t.name.clone(), t.encoding, t.rows)).collect()
        };
        assert_eq!(kinds(&out), kinds(mtp));
    }

    /// 層の最後に掛ける値は設定になり、グローバル層の V は K と同じ行列になる。
    #[test]
    fn reads_the_layers_of_gemma4() {
        let n = Value::U64;
        let each = |a: Value, b: Value| Value::Array(vec![a.clone(), b, a]);
        let mut m = meta();
        m.retain(|(k, _)| k.starts_with("tokenizer."));
        m.extend([
            ("general.architecture", Value::Str("gemma4".into())),
            ("gemma4.block_count", n(3)),
            ("gemma4.context_length", n(4096)),
            ("gemma4.embedding_length", n(512)),
            ("gemma4.feed_forward_length", n(512)),
            ("gemma4.attention.head_count", n(2)),
            ("gemma4.attention.head_count_kv", each(n(2), n(1))),
            ("gemma4.attention.key_length", n(512)),
            ("gemma4.attention.value_length", n(512)),
            ("gemma4.attention.key_length_swa", n(256)),
            ("gemma4.attention.value_length_swa", n(256)),
            ("gemma4.attention.sliding_window", n(1024)),
            (
                "gemma4.attention.sliding_window_pattern",
                each(Value::Bool(true), Value::Bool(false)),
            ),
            ("gemma4.attention.layer_norm_rms_epsilon", Value::F64(1e-6)),
            ("gemma4.rope.freq_base", Value::F64(1e6)),
            ("gemma4.rope.freq_base_swa", Value::F64(1e4)),
        ]);
        let fill = |x: f32, len: usize| x.to_le_bytes().repeat(len);
        let file = |v: bool, scale: f32| {
            let mut t = Vec::new();
            let mut add = |name: String, rows: usize, cols: usize, x: f32| {
                let dims = match rows {
                    1 => vec![cols as u64],
                    _ => vec![cols as u64, rows as u64],
                };
                t.push((name, dims, 0u32, fill(x, rows * cols)));
            };
            add("token_embd.weight".into(), 32, 512, 1.0);
            add("output_norm.weight".into(), 1, 512, 1.0);
            add("rope_freqs.weight".into(), 1, 256, 1.0);
            for l in 0..3 {
                let (hd, kv) = if l == 1 { (512, 512) } else { (256, 512) };
                for (stem, rows, cols, x) in [
                    ("attn_norm", 1, 512, 1.0),
                    ("post_attention_norm", 1, 512, 1.0),
                    ("ffn_norm", 1, 512, 1.0),
                    ("post_ffw_norm", 1, 512, 1.0),
                    ("attn_q_norm", 1, hd, 1.0),
                    ("attn_k_norm", 1, hd, 1.0),
                    ("attn_q", 2 * hd, 512, 1.0),
                    ("attn_k", kv, 512, 3.0),
                    ("attn_v", kv, 512, 5.0),
                    ("attn_output", 512, 2 * hd, 1.0),
                    ("ffn_gate", 512, 512, 1.0),
                    ("ffn_up", 512, 512, 1.0),
                    ("ffn_down", 512, 512, 1.0),
                    ("layer_output_scale", 1, 1, scale + l as f32),
                ] {
                    if stem != "attn_v" || v || l != 1 {
                        add(format!("blk.{l}.{stem}.weight"), rows, cols, x);
                    }
                }
            }
            let refs = t
                .iter()
                .map(|(n, d, t, b)| (n.as_str(), &d[..], *t, &b[..]));
            build(&m, &refs.collect::<Vec<_>>())
        };
        let dir = tempfile::tempdir().unwrap();
        let (src, out) = (dir.path().join("g.gguf"), dir.path().join("g.dnst"));
        std::fs::write(&src, file(false, 0.5)).unwrap();
        convert(&src, None, &out, Quant::default(), &mut |_, _| {}).unwrap();
        let d = Dnst::open(&out).unwrap();
        let c = &d.index.model;
        assert_eq!(
            c.layers.iter().map(|l| l.scale).collect::<Vec<_>>(),
            [0.5, 1.5, 2.5]
        );
        assert_eq!(c.rope_factors.len(), 256);
        let first = |l| {
            let e = d.index.tensor(TensorKind::AttnV, Some(l)).unwrap();
            let mut x = vec![0f32; (e.rows * e.cols) as usize];
            quant::decode(&d.read(e).unwrap(), e.encoding, e.cols as usize, &mut x).unwrap();
            x[0].round()
        };
        assert_eq!([first(0), first(1), first(2)], [5.0, 3.0, 5.0]);
        // 別のファイルの MTP。隠れ層も FFN も本体と違い、K と V はない
        let with = |vocab: usize, heads: u64, freq: f32| {
            let mut m = meta();
            m.retain(|(k, _)| k.starts_with("tokenizer."));
            let words = vec![Value::Str("a".into()); vocab];
            m.iter_mut()
                .filter(|(k, _)| *k == "tokenizer.ggml.tokens")
                .for_each(|x| x.1 = Value::Array(words.clone()));
            let own = "gemma4-assistant.";
            let mut all = vec![(
                "general.architecture".into(),
                Value::Str("gemma4-assistant".into()),
            )];
            for (k, v) in [
                ("block_count", n(2)),
                ("embedding_length", n(256)),
                ("feed_forward_length", n(768)),
                ("attention.head_count", n(heads)),
                ("attention.head_count_kv", Value::Array(vec![n(2), n(1)])),
                ("attention.key_length", n(512)),
                ("attention.value_length", n(512)),
                ("attention.key_length_swa", n(256)),
                ("attention.value_length_swa", n(256)),
                ("attention.sliding_window", n(1024)),
                (
                    "attention.sliding_window_pattern",
                    Value::Array(vec![Value::Bool(true), Value::Bool(false)]),
                ),
                ("attention.shared_kv_layers", n(2)),
                ("attention.layer_norm_rms_epsilon", Value::F64(1e-6)),
                ("rope.freq_base", Value::F64(1e6)),
                ("rope.freq_base_swa", Value::F64(1e4)),
            ] {
                all.push((format!("{own}{k}"), v));
            }
            let mut m: Vec<_> = m.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
            m.extend(all);
            let mut t = Vec::new();
            let mut add = |name: String, rows: usize, cols: usize, x: f32| {
                let dims = match rows {
                    1 => vec![cols as u64],
                    _ => vec![cols as u64, rows as u64],
                };
                t.push((name, dims, 0u32, fill(x, rows * cols)));
            };
            add("token_embd.weight".into(), vocab, 256, 1.0);
            add("output_norm.weight".into(), 1, 256, 1.0);
            add("rope_freqs.weight".into(), 1, 256, freq);
            add("nextn.pre_projection.weight".into(), 256, 1024, 1.0);
            add("nextn.post_projection.weight".into(), 512, 256, 1.0);
            for l in 0..2 {
                let q = heads as usize * if l == 1 { 512 } else { 256 };
                for (stem, rows, cols, x) in [
                    ("attn_norm", 1, 256, 1.0),
                    ("post_attention_norm", 1, 256, 1.0),
                    ("ffn_norm", 1, 256, 1.0),
                    ("post_ffw_norm", 1, 256, 1.0),
                    ("attn_q_norm", 1, q / heads as usize, 1.0),
                    ("attn_q", q, 256, 1.0),
                    ("attn_output", 256, q, 1.0),
                    ("ffn_gate", 768, 256, 1.0),
                    ("ffn_up", 768, 256, 1.0),
                    ("ffn_down", 256, 768, 1.0),
                    ("layer_output_scale", 1, 1, 0.25 + l as f32),
                ] {
                    add(format!("blk.{l}.{stem}.weight"), rows, cols, x);
                }
            }
            let m: Vec<_> = m.iter().map(|(k, v)| (&k[..], v.clone())).collect();
            let refs = t
                .iter()
                .map(|(n, d, t, b)| (n.as_str(), &d[..], *t, &b[..]));
            build(&m, &refs.collect::<Vec<_>>())
        };
        let mtp = dir.path().join("mtp.gguf");
        let join = |vocab, heads, freq| {
            std::fs::write(&mtp, with(vocab, heads, freq)).unwrap();
            let _ = std::fs::remove_file(&out);
            convert(&src, Some(&mtp), &out, Quant::default(), &mut |_, _| {})
        };
        // 語彙、ヘッド数、RoPE の補正のどれかが違えば、書き始める前に断る
        for (vocab, heads, freq) in [(31, 4, 1.0), (32, 3, 1.0), (32, 4, 2.0)] {
            let e = join(vocab, heads, freq);
            assert!(matches!(e, Err(Error::Unsupported(_))), "{e:?}");
        }
        join(32, 4, 1.0).unwrap();
        let d = Dnst::open(&out).unwrap();
        let own = d.index.draft.as_ref().unwrap();
        own.check(&d.index.model).unwrap();
        assert_eq!(own.config.kind, Drafter::Assistant);
        assert_eq!(
            own.config
                .layers
                .iter()
                .map(|l| l.scale)
                .collect::<Vec<_>>(),
            [0.25, 1.25]
        );
        assert!(own.tensors.iter().any(|t| t.name == "output.weight"));
        // V のある配布物なら、それを使う。0 を掛ける値は壊れている
        let read = |b| pieces_of(&Gguf::parse(b).unwrap());
        assert_eq!(read(file(true, 0.5)).unwrap(), "blk.1.attn_v.weight");
        assert_eq!(read(file(false, 0.5)).unwrap(), "blk.1.attn_k.weight");
        assert!(matches!(read(file(false, 0.0)), Err(Error::Format(_))));
    }

    /// 1 番目の層の V に使うテンソル。
    fn pieces_of(g: &Gguf<Vec<u8>>) -> Result<String> {
        let c = describe(g)?.model;
        let role = TensorRole {
            kind: TensorKind::AttnV,
            layer: Some(1),
        };
        Ok(sources(g, &c, role)?[0].t.name.clone())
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

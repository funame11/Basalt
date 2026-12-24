//! Hugging Face 形式(`config.json` + SafeTensors)のモデル。
//!
//! 変換の規則は llama.cpp a902b6a89 の `conversion/muse_glimmer.py` に合わせる。
//! 実物の HF チェックポイントでは未検証で、合成したモデルでだけ確かめている。

use crate::tokenizer::TokenizerSpec;
use densil_core::{
    Encoding, Error, Meta, ModelConfig, Result, TensorKind, TensorRole, Value, pick, tr,
};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value as Json;
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;

struct Source {
    shard: usize,
    dtype: Dtype,
    rows: usize,
    cols: usize,
    range: Range<usize>,
}

pub struct HfModel {
    pub name: String,
    pub model: ModelConfig,
    /// QK-norm に掛ける係数。チェックポイントには重みではなく設定値として入っている。
    qk_scale: f32,
    shards: Vec<memmap2::Mmap>,
    tensors: BTreeMap<TensorRole, Source>,
    pub tokenizer: TokenizerSpec,
}

fn json(path: &Path) -> Result<Json> {
    let b = std::fs::read(path).map_err(|e| Error::io(path.display(), e))?;
    serde_json::from_slice(&b).map_err(|e| Error::format(format!("{}: {e}", path.display())))
}

/// HF のテンソル名を内部の役割に対応付ける。`Ok(None)` は、使わないと分かっているもの(画像用など)。
pub fn role(name: &str) -> Result<Option<TensorRole>> {
    let unknown = || Error::unsupported(tr!("tensor {name}", "テンソル {name}"));
    if ["vision_tower.", "multi_modal_projector.", "visual."]
        .iter()
        .any(|p| name.trim_start_matches("model.").starts_with(p))
    {
        return Ok(None);
    }
    let s = name.replacen("language_model.", "", 1);
    let s = s.strip_suffix(".weight").ok_or_else(unknown)?;
    let s = s.trim_start_matches("model.");
    use TensorKind::*;
    let (kind, layer) = match s.strip_prefix("layers.") {
        None => (
            match s {
                "embed_tokens" => TokenEmbd,
                "norm" => OutputNorm,
                "lm_head" => Output,
                _ => return Err(unknown()),
            },
            None,
        ),
        Some(rest) => {
            let (l, s) = rest.split_once('.').ok_or_else(unknown)?;
            let kind = match s {
                "input_layernorm" => AttnNorm,
                "post_attention_layernorm" => AttnPostNorm,
                "pre_feedforward_layernorm" => FfnNorm,
                "post_feedforward_layernorm" => FfnPostNorm,
                "self_attn.q_proj" => AttnQ,
                "self_attn.k_proj" => AttnK,
                "self_attn.v_proj" => AttnV,
                "self_attn.o_proj" => AttnOutput,
                "self_attn.gate_proj" => AttnGate,
                "mlp.gate_proj" => FfnGate,
                "mlp.up_proj" => FfnUp,
                "mlp.down_proj" => FfnDown,
                _ => return Err(unknown()),
            };
            (kind, Some(l.parse().map_err(|_| unknown())?))
        }
    };
    Ok(Some(TensorRole { kind, layer }))
}

/// `config.json` を GGUF と同じ名前のメタデータに直し、同じ検査を通す。
fn config(root: &Json) -> Result<(ModelConfig, f32)> {
    let arch = root["architectures"][0]
        .as_str()
        .unwrap_or(pick("(unknown)", "(不明)"));
    if arch != "MuseGlimmerForConditionalGeneration" {
        return Err(Error::unsupported(tr!(
            "model structure {arch}",
            "モデルの構造 {arch}"
        )));
    }
    let c = root.get("text_config").unwrap_or(root);
    let mut m = Meta::default();
    m.0.insert(
        "general.architecture".into(),
        Value::Str(densil_core::config::MUSE_GLIMMER.into()),
    );
    let mut set = |k: &str, v: Value| m.0.insert(format!("muse-glimmer.{k}"), v);
    for (hf, k) in [
        ("num_hidden_layers", "block_count"),
        ("hidden_size", "embedding_length"),
        ("intermediate_size", "feed_forward_length"),
        ("num_attention_heads", "attention.head_count"),
        ("num_key_value_heads", "attention.head_count_kv"),
        ("head_dim", "attention.key_length"),
        ("head_dim", "attention.value_length"),
        ("sliding_window", "attention.sliding_window"),
        ("vocab_size", "vocab_size"),
        ("max_position_embeddings", "context_length"),
    ] {
        if let Some(v) = c[hf].as_u64() {
            set(k, Value::U64(v));
        }
    }
    for (hf, k) in [
        ("rms_norm_eps", "attention.layer_norm_rms_epsilon"),
        ("output_multiplier", "logit_scale"),
        ("final_logit_softcapping", "final_logit_softcapping"),
    ] {
        if let Some(v) = c[hf].as_f64() {
            set(k, Value::F64(v));
        }
    }
    let rope = &c["rope_parameters"];
    if let Some(v) = [&rope["sliding_attention"], rope, c]
        .iter()
        .find_map(|r| r["rope_theta"].as_f64())
    {
        set("rope.freq_base", Value::F64(v));
    }
    if let Some(types) = c["layer_types"].as_array() {
        let local = types
            .iter()
            .map(|t| match t.as_str() {
                Some("sliding_attention") => Ok(Value::Bool(true)),
                Some("full_attention") => Ok(Value::Bool(false)),
                _ => Err(Error::unsupported(tr!("layer type {t}", "層の種類 {t}"))),
            })
            .collect::<Result<_>>()?;
        set("attention.sliding_window_pattern", Value::Array(local));
    }
    let scale = c["qk_scale_factor"].as_f64().ok_or_else(|| {
        Error::format(pick(
            "config.json has no qk_scale_factor",
            "config.json に qk_scale_factor がありません",
        ))
    })?;
    Ok((ModelConfig::from_meta(&m)?, scale as f32))
}

fn tokenizer(dir: &Path) -> Result<TokenizerSpec> {
    let path = dir.join("tokenizer.json");
    let text = std::fs::read_to_string(&path).map_err(|e| Error::io(path.display(), e))?;
    let t: Json = serde_json::from_str(&text)
        .map_err(|e| Error::format(format!("{}: {e}", path.display())))?;
    let cfg = json(&dir.join("tokenizer_config.json"))?;
    let id = |s: Option<&str>| {
        let s = s?;
        let added = t["added_tokens"].as_array()?;
        let hit = added.iter().find(|a| a["content"].as_str() == Some(s))?;
        u32::try_from(hit["id"].as_u64()?).ok()
    };
    let name = |k: &str| cfg[k].as_str().or_else(|| cfg[k]["content"].as_str());
    let template = dir.join("chat_template.jinja");
    let chat_template = match std::fs::read_to_string(&template) {
        Ok(s) => Some(s),
        Err(_) => cfg["chat_template"].as_str().map(str::to_owned),
    };
    let mut stops: Vec<u32> = [id(name("eos_token")), id(Some("<|eot|>"))]
        .into_iter()
        .flatten()
        .collect();
    stops.dedup();
    Ok(TokenizerSpec {
        bos: id(name("bos_token")),
        stops,
        add_bos: true,
        chat_template,
        hf_json: Some(text),
        ..Default::default()
    })
}

impl HfModel {
    pub fn open(dir: &Path) -> Result<Self> {
        let (model, qk_scale) = config(&json(&dir.join("config.json"))?)?;
        let index = dir.join("model.safetensors.index.json");
        let mut files: Vec<String> = if index.exists() {
            let j = json(&index)?;
            let map = j["weight_map"].as_object().ok_or_else(|| {
                Error::format(pick(
                    "the index of split files has no weight_map",
                    "分割ファイルの目次に weight_map がありません",
                ))
            })?;
            map.values()
                .map(|v| v.as_str().map(str::to_owned))
                .collect::<Option<_>>()
                .ok_or_else(|| {
                    Error::format(pick(
                        "a value in weight_map is not a string",
                        "weight_map の値が文字列ではありません",
                    ))
                })?
        } else {
            vec!["model.safetensors".into()]
        };
        files.sort();
        files.dedup();
        // 目次に書かれた名前で、モデルのフォルダの外を開かない
        if let Some(f) = files.iter().find(|f| f.contains(['/', '\\', ':'])) {
            return Err(Error::format(tr!(
                "invalid split file name {f}",
                "分割ファイルの名前 {f} が不正です"
            )));
        }
        let (mut shards, mut tensors) = (Vec::new(), BTreeMap::new());
        for f in &files {
            let path = dir.join(f);
            let map = crate::map(&path)?;
            let bad = |e| Error::format(format!("{}: {e}", path.display()));
            SafeTensors::deserialize(&map).map_err(bad)?;
            let (head, meta) = SafeTensors::read_metadata(&map).map_err(bad)?;
            for (name, t) in meta.tensors() {
                let Some(role) = role(&name)? else { continue };
                let (rows, cols) = match t.shape[..] {
                    [c] => (1, c),
                    [r, c] => (r, c),
                    _ => {
                        return Err(Error::unsupported(tr!(
                            "number of dimensions of {name}",
                            "{name} の次元数"
                        )));
                    }
                };
                if !matches!(t.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
                    return Err(Error::unsupported(tr!(
                        "{name} in type {:?} (only BF16, F16 and F32 can be used)",
                        "{name} の型 {:?}(BF16、F16、F32 だけに対応)",
                        t.dtype
                    )));
                }
                let known = role.layer.is_none_or(|l| l < model.n_layer());
                let want = model.shape(role.kind, role.layer);
                if !known || (rows, cols) != (want.0 as usize, want.1 as usize) {
                    return Err(Error::format(tr!(
                        "the size of {name}, {rows}x{cols}, does not match config.json",
                        "{name} の寸法 {rows}x{cols} が config.json と一致しません"
                    )));
                }
                let base = 8 + head;
                let source = Source {
                    shard: shards.len(),
                    dtype: t.dtype,
                    rows,
                    cols,
                    range: base + t.data_offsets.0..base + t.data_offsets.1,
                };
                if tensors.insert(role, source).is_some() {
                    return Err(Error::format(tr!(
                        "{name} appears twice",
                        "{name} が重複しています"
                    )));
                }
            }
            shards.push(map);
        }
        let name = dir
            .file_name()
            .map_or_else(|| "model".into(), |s| s.to_string_lossy().into_owned());
        Ok(Self {
            name,
            model,
            qk_scale,
            shards,
            tensors,
            tokenizer: tokenizer(dir)?,
        })
    }

    /// `rows` の範囲を f32 で返す。並べ替えと補正は済ませてある。
    pub fn rows(&self, role: TensorRole, rows: Range<usize>) -> Result<Vec<f32>> {
        use TensorKind::*;
        let hd = self.model.head_dim as usize;
        match role.kind {
            AttnQNorm => return Ok(vec![self.qk_scale; hd]),
            AttnKNorm => return Ok(vec![1.0; hd]),
            _ => {}
        }
        let t = self
            .tensors
            .get(&role)
            .ok_or_else(|| Error::format(tr!("{} is missing", "{} がありません", role.name())))?;
        let b = &self.shards[t.shard][t.range.clone()];
        let row = |r: usize, out: &mut Vec<f32>| match t.dtype {
            Dtype::F32 => out.extend(
                b[r * t.cols * 4..][..t.cols * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            ),
            d => out.extend(
                b[r * t.cols * 2..][..t.cols * 2]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| {
                        let v = u16::from_le_bytes([b[0], b[1]]);
                        if d == Dtype::BF16 {
                            bf16::from_bits(v).to_f32()
                        } else {
                            f16::from_bits(v).to_f32()
                        }
                    }),
            ),
        };
        debug_assert!(rows.end <= t.rows);
        let mut out = Vec::with_capacity(rows.len() * t.cols);
        for r in rows {
            // HF の Q と K は「前半 / 後半」の RoPE 用に並んでいるので、隣り合う 2 つを組にする並びへ戻す
            let src = match role.kind {
                AttnQ | AttnK => r / hd * hd + r % 2 * (hd / 2) + r % hd / 2,
                _ => r,
            };
            row(src, &mut out);
        }
        if matches!(role.kind, AttnNorm | AttnPostNorm | FfnNorm | FfnPostNorm) {
            out.iter_mut().for_each(|v| *v += 1.0);
        }
        Ok(out)
    }

    pub fn encoding(
        &self,
        role: TensorRole,
        asked: Option<Encoding>,
        matrix: Encoding,
    ) -> Encoding {
        match (self.model.shape(role.kind, role.layer).0, role.kind) {
            (1, _) => Encoding::F32,
            (_, TensorKind::Output) => asked.unwrap_or(Encoding::Q6K),
            _ => asked.unwrap_or(matrix),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    /// 2 層の小さなモデルを、2 つの分割ファイルとして書く。
    pub(crate) fn write(dir: &Path) {
        let cfg = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 2, "hidden_size": 512, "intermediate_size": 512,
                "num_attention_heads": 8, "num_key_value_heads": 1, "head_dim": 128,
                "sliding_window": 64, "vocab_size": 32, "max_position_embeddings": 4096,
                "rms_norm_eps": 1e-5, "output_multiplier": 0.5, "final_logit_softcapping": 20.0,
                "qk_scale_factor": 3.0, "rope_parameters": {"rope_theta": 10000.0},
                "layer_types": ["sliding_attention", "full_attention"]
            }
        });
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let tok =
            serde_json::json!({"added_tokens": [{"id": 1, "content": "<|eot|>"}], "model": {}});
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        let model = config(&cfg).unwrap().0;
        let mut shard = [Vec::new(), Vec::new()];
        let global = [
            ("embed_tokens", TensorKind::TokenEmbd),
            ("norm", TensorKind::OutputNorm),
        ];
        let mut add = |i: usize, name: String, kind| {
            let (r, c) = model.shape(kind, None);
            let shape = if r == 1 {
                vec![c as usize]
            } else {
                vec![r as usize, c as usize]
            };
            // 行番号が分かる値にする
            let data: Vec<u8> = (0..r * c)
                .flat_map(|i| bf16::from_f32((i / c) as f32 / 256.0 + (i % 7) as f32).to_le_bytes())
                .collect();
            shard[i].push((name, shape, data));
        };
        for (n, k) in global {
            add(0, format!("model.language_model.{n}.weight"), k);
        }
        add(1, "lm_head.weight".into(), TensorKind::Output);
        for l in 0..2 {
            for (n, k) in [
                ("input_layernorm", TensorKind::AttnNorm),
                ("post_attention_layernorm", TensorKind::AttnPostNorm),
                ("pre_feedforward_layernorm", TensorKind::FfnNorm),
                ("post_feedforward_layernorm", TensorKind::FfnPostNorm),
                ("self_attn.q_proj", TensorKind::AttnQ),
                ("self_attn.k_proj", TensorKind::AttnK),
                ("self_attn.v_proj", TensorKind::AttnV),
                ("self_attn.o_proj", TensorKind::AttnOutput),
                ("self_attn.gate_proj", TensorKind::AttnGate),
                ("mlp.gate_proj", TensorKind::FfnGate),
                ("mlp.up_proj", TensorKind::FfnUp),
                ("mlp.down_proj", TensorKind::FfnDown),
            ] {
                add(l, format!("model.language_model.layers.{l}.{n}.weight"), k);
            }
        }
        let mut map = serde_json::Map::new();
        for (i, s) in shard.iter().enumerate() {
            let file = format!("model-0000{}-of-00002.safetensors", i + 1);
            let views = s.iter().map(|(n, shape, d)| {
                map.insert(n.clone(), file.clone().into());
                (
                    n.clone(),
                    TensorView::new(Dtype::BF16, shape.clone(), d).unwrap(),
                )
            });
            let bytes = safetensors::serialize(views.collect::<Vec<_>>(), None).unwrap();
            std::fs::write(dir.join(&file), bytes).unwrap();
        }
        let index = serde_json::json!({ "weight_map": map });
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    }

    fn at(kind: TensorKind) -> TensorRole {
        TensorRole {
            kind,
            layer: Some(1),
        }
    }

    #[test]
    fn reads_shards_and_applies_the_conversion_rules() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path());
        let m = HfModel::open(dir.path()).unwrap();
        assert_eq!(m.model.layers[0].window, Some(64));
        assert_eq!(m.model.layers[1].window, None);
        assert_eq!(m.tokenizer.stops, [1]);
        // 列 0 の値は「行番号 / 256 + (行番号 * 512 % 7)」
        let first = |r: usize| r as f32 / 256.0 + (r * 512 % 7) as f32;
        let q = |r: usize| m.rows(at(TensorKind::AttnQ), r..r + 1).unwrap()[0];
        // ヘッド 1 の 0, 1, 2 行目は、元の 128, 192, 129 行目
        for (r, src) in [(128, 128), (129, 192), (130, 129)] {
            assert_eq!(q(r), bf16::from_f32(first(src)).to_f32());
        }
        assert_eq!(m.rows(at(TensorKind::AttnNorm), 0..1).unwrap()[1], 2.0);
        let out = TensorRole {
            kind: TensorKind::OutputNorm,
            layer: None,
        };
        assert_eq!(m.rows(out, 0..1).unwrap()[1], 1.0);
        assert_eq!(m.rows(at(TensorKind::AttnQNorm), 0..1).unwrap(), [3.0; 128]);
    }

    #[test]
    fn names() {
        let r = role("model.layers.7.mlp.up_proj.weight").unwrap().unwrap();
        assert_eq!(r.name(), "blk.7.ffn_up.weight");
        assert!(role("model.vision_tower.ln_pre.weight").unwrap().is_none());
        for bad in [
            "model.layers.7.mlp.experts.0.weight",
            "model.layers.x.mlp.up_proj.weight",
            "foo",
        ] {
            assert!(role(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn shard_names_cannot_leave_the_folder() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path());
        let j = r#"{"weight_map": {"lm_head.weight": "../x.safetensors"}}"#;
        std::fs::write(dir.path().join("model.safetensors.index.json"), j).unwrap();
        assert!(matches!(HfModel::open(dir.path()), Err(Error::Format(_))));
    }
}

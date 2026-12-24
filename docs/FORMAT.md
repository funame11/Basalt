<sub><b>English</b> · <a href="ja/FORMAT.md">日本語</a></sub>

# `.dnst` v4

A file format that holds the main model, the drafter and the tokenizer in one file. Only `crates/densil-format/src/dnst.rs` reads and writes it; the compute engine just receives memory addresses.

## Layout

All numbers are little-endian. Every section starts on a 4,096-byte boundary, and the gaps are filled with zeros.

| Offset | Contents |
|---|---|
| 0 | Header (4,096 bytes) |
| 4,096 on | Tensors, tokenizer, drafter tensors |
| Last section | Index (JSON) |

### Header

| Offset | Type | Contents |
|---|---|---|
| 0 | 8 bytes | `DNSLDNST` |
| 8 | u32 | Version: 4 |
| 12 | u32 | Header size: 4096 |
| 16 | u64 | Size of the whole file |
| 24 | u64 | Offset of the index |
| 32 | u64 | Size of the index (64 MiB at most) |
| 40 | 32 bytes | BLAKE3 of the index |
| 72 | 32 bytes | BLAKE3 of bytes 0–71 |

Versions 1 to 4 are read. An incompatible change increments the version. Version 2 added `first_row`, `from` and `source` to the index. Version 3 added `model.factors` and new entries in `model.structure`. Version 4 added `model.layers[].scale`, `model.global`, more entries in `model.structure`, and `kind`, `layers` and `global_head_dim` for the drafter of Gemma 4.

### Index

| Field | Contents |
|---|---|
| `name`, `model`, `sampling` | Model name, structure (`densil_core::ModelConfig`), and recommended sampling settings |
| `tensors` | Tensors of the main model: name, format, `first_row`, rows, columns, `factor`, offset, size, BLAKE3, `from`. `factor` multiplies the result of the matrix product; without it, the factor is 1 |
| `tokenizer` | Offset, size and BLAKE3 of the tokenizer definition (JSON) |
| `draft` | The separate drafter (DFlash-2, or the MTP file of Gemma 4): its configuration and list of tensors. `null` if there is none |
| `mtp` | The MTP layer that comes with the model, in the same form as `draft`. Left out if there is none |
| `source` | Path and size of the original GGUF, if some tensors are read from it |

`model.structure` describes how a model family computes. Older files without it are read as Muse Glimmer. `model.layers[].linear` marks linear attention layers, whose dimensions are in `model.linear`. `model.global` holds the number of KV heads and the head size of global layers when they differ from local layers. `model.layers[].scale` comes from `layer_output_scale.weight` in the GGUF. `model.rope_factors` comes from `rope_freqs.weight` in the GGUF. If the GGUF has no output head, `token_embd` is also stored as `output`.

Tensor names are the same as in GGUF. A vector is treated as a matrix with one row.

If the format changes partway through a matrix, several entries share its name, ordered by `first_row`, and cover all rows without gaps.

If `from` is not empty, the data is not in this file. It is the listed ranges of `source`, joined in order. The BLAKE3 is still checked on every read, so a changed file is noticed.

## Tensor formats

| Name | Bytes per 256 elements | Contents |
|---|---|---|
| `f32`, `f16`, `bf16` | 1024, 512, 512 | As is |
| `int4_group` | 133 (4.156 bits) | See below |
| `q2_k`, `q3_k`, `q4_k`, `q5_k`, `q6_k` | 84, 110, 144, 176, 210 | The same blocks as ggml |
| `q2_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0` | 72, 144, 160, 176, 192, 272 | The same blocks as ggml |
| `iq1_s`, `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s` | 50, 56, 66, 74, 82 | The same blocks as ggml |
| `iq3_xxs`, `iq3_s`, `iq4_xs`, `iq4_nl` | 98, 110, 136, 144 | The same blocks as ggml |
| `mxfp4`, `nvfp4` | 136, 144 | The same blocks as ggml |

### `int4_group`

INT4 with one set of coefficients per group of 256 elements: `value = scale × code − min_base × min_mul`. No group spans two rows. For R rows of G groups each, these three parts follow one another with no gaps:

| Order | Size | Contents |
|---|---|---|
| 1 | R × G × 128 | Codes. Each 32 bytes hold 64 elements: the low 4 bits are the first 32, the high 4 bits the last 32 |
| 2 | R × G × 4 | `scale` (f16) and `min_base` (f16) |
| 3 | R × G × 1 | `min_mul` (u8, 0–63) |

In the official INT4 GGUF, all eight sub-blocks of each Q4_K block have the same coefficients, so the weights can move to this format without changing any value. If even one block in a tensor has differing coefficients, or a `scale` that f16 cannot represent exactly, the whole tensor stays in `q4_k`.

The minimum is stored as the product `min_base × min_mul` because it needs up to 17 significant bits, which a single f16 cannot hold. In the main model this is true of about 95% of the blocks.

### What conversion changes

| Original weights | Stored as |
|---|---|
| Quantized matrices | As is. Only Q4_K matrices that can move without changing any value become `int4_group` |
| 16-bit matrices, in a file whose other matrices are quantized | As is |
| 16-bit and 32-bit matrices, in a file with no quantized matrices | `q4_k`. The output head and the small matrices for linear attention's `α` and `β` become `q6_k` |
| Matrices named with `--quant-attention` or `--quant-output` in `densil convert` | The given `q4_k` or `q6_k`. Matrices already smaller than that stay as they are |
| Normalization and other vectors | `f32` |
| DFlash-2 matrices (Q8_0, BF16 and others) | `q4_k`. Weights not used in matrix products become `bf16` |

- **`densil launch <model.gguf>` does not copy the weights.** Tensors used as they are point into the GGUF through `from`. Only the tensors that change format and the drafter are written to this file. Nothing moves to `int4_group`.
- `attn_q` in Qwen3.5–3.8 holds Q and the gate side by side for each head, so it is split into `attn_q` and `attn_gate`. `post_attention_norm` in the GGUF is the normalization before the FFN, so it is stored as `ffn_norm`.
- In Gemma 4, some files leave out V in global layers because it is the same matrix as K. In that case `attn_v` points to the data of `attn_k`.
- The MTP file of Gemma 4 is stored in `draft` in its original formats. `nextn.pre_projection` becomes `nextn.eh_proj`, and its `token_embd` becomes `output`. `rope_freqs` must be the same as in the main model.
- If a Qwen3.5–3.8 GGUF includes an MTP layer, it is stored in `mtp` without changing its formats.
- Image input is not stored.

## Detecting damage

- On open: the header and index checksums, the file size, section positions and overlaps, and missing, extra or wrongly sized tensors are checked.
- On read: the BLAKE3 of each section is checked.
- On write: data goes to a temporary file ending in `.partial`. The header is written last, and then the file is renamed. A file left by an interrupted write can never look valid.

`densil inspect --verify` checks every section.

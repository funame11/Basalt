<sub><b>English</b> · <a href="ja/NUMERICS.md">日本語</a></sub>

# Order of operations and rounding

These rules keep the output bit-for-bit identical no matter which device computes what (NVIDIA GPU, CPU or integrated GPU) and how many tokens are computed together. `engine/tests/reference.hpp` is a reference implementation written directly from this document.

## General

- Unless stated otherwise, arithmetic is IEEE 754 single precision, rounding to nearest even. Denormals are not flushed to zero.
- Fused multiply-add is used only where the formulas below say `fma`. Automatic contraction by the compiler is disabled (`--fmad=false` in CUDA, `FP_CONTRACT OFF` in OpenCL).
- Each token is computed independently; other tokens computed at the same time do not affect it.

## Identical on every device

This covers the three matrix products of the FFN and the steps between them. Every device returns the same bits. Each matrix may have its own format; the formulas for ggml formats are under "Matrix products in ggml formats" below.

### Converting activations to INT8

Split the vector into groups of 256 elements from the start, and compute for each group:

```
m     = max(1e-20, max |v[i]|)
q[i]  = rint(v[i] * (127 / m))      integer, -127 to 127
xs    = m / 127
xsum  = float(Σ q[i]) * xs
```

### INT4 × INT8 matrix product

A weight group has codes `code[i]` (0–15), `scale`, and `min = min_base * min_mul` ([FORMAT.md](FORMAT.md)). The product for `min` is exact in single precision. For each row, start with `acc = 0` and add the groups in order from the first:

```
s   = Σ code[i] * q[i]              integer, exact in single precision
acc = fma(float(s) * xs, scale, acc)
acc = fma(-xsum, min, acc)
```

### Activation function

```
p = (g / (1 + e(-g))) * u           SwiGLU
```

For Gemma 4 (`GELU`), the tanh approximation of GELU is written in the same form:

```
y = g * fma(g * g, 0.071354816272, 1.5957691216)
p = (g / (1 + e(-y))) * u
```

`e(x)` is this polynomial:

```
x = min(max(x, -87), 87)
n = rint(x * 1.44269504)
r = fma(-n, 0.693145752, x)
r = fma(-n, 1.42860677e-6, r)
p = 1/720
p = fma(p, r, c)                    for c = 1/120, 1/24, 1/6, 1/2, 1, 1 in this order
e = p * 2^n
```

## NVIDIA GPU only

Normalization, RoPE, attention and the processing after the output head always run on the NVIDIA GPU. Their order of operations is fixed regardless of how many tokens are computed together, so the same GPU reproduces the result bit for bit. They are compared with the reference implementation within a tolerance.

- Matrix products in ggml formats: see below. They match the reference implementation bit for bit.
- RMSNorm: `v * rsqrt(Σv²/n + eps) * w`. `Σ` adds partial sums, one for each index modulo 512, in a fixed tree.
- RoPE: the CPU computes the cosines and sines of the angles in double precision and rounds them to a single-precision table.
- Attention: processes the visible range 256 positions at a time from its start. Softmax uses exponents relative to the maximum so far, and corrects the running sums whenever the maximum changes.
- Steps that only some structures have: the input embedding is multiplied by `embed_scale` after it is read. A value added to the residual is multiplied by `residual_scale` after normalization. The biases for Q, K and V are added before normalization. `rope_scale` multiplies both the cosine and the sine. When normalization covers all heads at once (`WIDE_QK_NORM`), `Σv²` runs across the heads. The dot product of Q and K is multiplied by `attn_scale`, or by `1 / √head_dim` if that is 0. Q at position `p` is multiplied by `1 + temp_beta * ln(1 + floor(p / temp_origin))`. With `V_NORM`, V is normalized for each head too, without a weight or RoPE. After the FFN has been added to the residual, the sum is multiplied by the layer's `out_scale`.
- Linear attention: see below.
- KV cache: local layers, and every layer of models with biases on Q, K and V (Qwen2.5, Seed-OSS), store K and V in f16. Other global layers use INT8 with, for the elements of one head at one position (128, 256 or 512), `m = max(1e-20, max |v|)`, `q = rint(v * (127 / m))` and the coefficient `m / 127`.
- Logits: `v = logit * logit_scale`, then `cap * tanh(v / cap)` if there is a cap.

### Matrix products in ggml formats

Every quantized ggml format is integers and a few coefficients. For element `i` of a group (256 elements):

```
weight = d[i/16] * scale[i/16] * value[i] − dmin * min[i/16] + low[i/32]
```

Decoding in this order, from left to right, gives the same single-precision value as ggml, bit for bit, except for the sign of zero. The table shows what each format stores. Divisions of `d` are by powers of two, so they are exact.

| Format | `value` | `scale` | `d` |
|---|---|---|---|
| Q2_K | 0–3 | 0–15, and `min` 0–15 | 1 per group, and `dmin` |
| Q3_K | −4–3 | −32–31 | 1 per group |
| Q4_K, Q5_K | 0–15, 0–31 | 0–63, and `min` 0–63 | 1 per group, and `dmin` |
| Q6_K | −32–31 | −128–127 | 1 per group |
| IQ1_S, IQ1_M | 8 × (−1, 0, 1) ± 1 | 1–15, odd | `d / 8` |
| IQ2_XXS, IQ2_XS, IQ2_S | ±8, ±25, ±43 | 1–31, odd | `d / 8` |
| IQ3_XXS | ±(4, 12, 20, 28, 36, 44, 52, 62) | 1–31, odd | `d / 4` |
| IQ3_S | ±(1, 3, 5, …, 15) | 1–31, odd | 1 per group |
| IQ4_XS | −127 to 113, 16 fixed levels | −32–31 | 1 per group |
| IQ4_NL | The same 16 levels | 1 | 1 per 32 elements |
| Q8_0 | −128–127 | 1 | 1 per 32 elements |
| Q2_0 | −1–2 | 1 | 1 per 64 elements |
| Q4_0, Q5_0 | −8–7, −16–15 | 1 | 1 per 32 elements |
| Q4_1, Q5_1 | 0–15, 0–31 | 1 | 1 per 32 elements, plus `low` |
| MXFP4 | ±(0, 1, 2, 3, 4, 6, 8, 12) | 1 | 1 per 32 elements, a power of 2 |
| NVFP4 | The same 16 levels | 1 | 1 per 16 elements, half of an 8-bit float |

Activations are converted to INT8 as above, and groups are added in order from the first. `s` and `t` fit in 32-bit integers, so the order inside them does not matter.

```
One d per group:
  s   = Σ scale[i/16] * value[i] * q[i]                integer
  acc = fma(float(s) * xs, d, acc)
  acc = fma(-(float(t) * xs), dmin, acc)               only with min; t = Σ min[i/16] * q[i], integer

Several d per group (IQ4_NL, Q8_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, MXFP4), for each 32 elements in order:
  s   = Σ value[i] * q[i]
  acc = fma(float(s) * xs, d, acc)
  acc = fma(float(Σ q[i]) * xs, low, acc)              only with low

NVFP4:
  p[k] = float(Σ value[i] * q[i]) * d[k]               for each 16 elements, exact in single precision
  g    = neighbors in p added in pairs, repeatedly, until one value is left
  acc  = fma(g, xs, acc)

F16 and BF16:
  lane[i % 8] = fma(w[i], float(q[i]), lane[i % 8])    from 0 for each group
  s   = ((lane0 + lane4) + (lane1 + lane5)) + ((lane2 + lane6) + (lane3 + lane7))
  acc = fma(s, xs, acc)
```

The result for each row is finally multiplied by the matrix's `factor`. Only some NVFP4 files have a factor other than 1 (`.scale` in the GGUF).

### Expanded forms in RAM

The CPU and the integrated GPU read formats that are slow to unpack in an expanded form. Expanding only rearranges integers, so the result is the same bit for bit.

| Form | One group (256 elements) | Bytes | Used for |
|---|---|---|---|
| W4 | 16 `scale` (int8), 256 numbers of 4 bits; separately `d` (f32) | 148 | IQ1 to IQ4_XS, Q3_K |
| W4 with min | 16 `scale`, 16 `min` (int8), 256 numbers of 4 bits; separately `d` and `dmin` (f32) | 168 | Q2_K |
| W8 | 16 `scale` (int8), 256 `value` (int8); separately `d` (f32) | 276 | Q6_K |
| W8 with min | 16 `scale`, 16 `min`, 256 `value` (int8); separately `d` and `dmin` (f32) | 296 | Q5_K |
| F4 | 256 numbers of 4 bits; separately 8 `d` (f32) | 160 | IQ4_NL, Q2_0, Q4_0, MXFP4 |
| F4 per 16 elements | 256 numbers of 4 bits; separately 16 `d` (f16, which holds them exactly) | 160 | NVFP4 |
| F4 with low | 256 numbers of 4 bits; separately 8 `d` and 8 `low` (f32) | 192 | Q4_1 |
| F8 | 256 `value` (int8); separately 8 `d` (f32) | 288 | Q8_0, Q5_0 |
| F8 with low | 256 `value` (int8); separately 8 `d` and 8 `low` (f32) | 320 | Q5_1 |
| As is | The same blocks as the file | | INT4_GROUP, Q4_K, F16, BF16 |

Coefficients marked "separately" are stored together after the blocks of all rows of the matrix. A 4-bit number stands for one of up to 16 values; `level()` in `engine/src/common.hpp` gives the values for each format.

### Linear attention (Gated DeltaNet)

Each head keeps a 128 × 128 matrix `S`, which starts at 0. Q, K and V go through a depthwise convolution and SiLU, and Q and K are normalized to length 1. Tokens advance one at a time in order of position:

```
g = exp(decay * softplus(α + bias))
β = sigmoid(output of the β row)
S = S * g
δ = (v - Sᵀ k) * β
S = S + k δᵀ
o = Sᵀ q / sqrt(128)
```

The convolution inputs, `k` and `δ` are rounded to f16 before use. The order stays the same however many tokens are computed together. Where speculative branches split, the same updates are replayed from saved `k`, `δ` and `g`, which restores the same values.

The output `o` goes through RMSNorm, is multiplied by `SiLU(gate)`, and then passes to the output matrix.

## Choosing a token

1. Log probabilities are computed and returned from the logits before the mask and the temperature are applied.
2. Tokens forbidden by the mask are removed.
3. With `temperature = 0`, the largest logit wins. Ties go to the lower token number.
4. Otherwise, tokens are sorted by descending logit (ties by ascending number) and narrowed by top-k, top-p and min-p, in that order. Then the temperature is applied and one token is sampled. This is the same order as in llama.cpp.

A probability is the integer `floor(exp(l - l0) * 2^40)`, where `l0` is the largest logit. Because the cumulative sums are integers, adding them in parallel does not change the result.

The random number `r` is a 64-bit integer that depends only on the seed and the position of the token being chosen:

```
mix(z): z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        return z ^ (z >> 31)
r = mix(mix(seed + 0x9E3779B97F4A7C15) + (position + 1) * 0x9E3779B97F4A7C15)
```

The chosen token is the first whose cumulative sum exceeds `r * total / 2^64`.

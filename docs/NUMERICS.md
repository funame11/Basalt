<sub><b>English</b> · <a href="ja/NUMERICS.md">日本語</a></sub>

# Order of operations and rounding

These rules keep the output bit-for-bit identical no matter which device computes what (NVIDIA GPU, CPU or integrated GPU) and how many tokens are computed together. `engine/tests/reference.hpp` is a reference implementation written directly from this document.

## General

- Unless stated otherwise, arithmetic is IEEE 754 single precision, rounding to nearest even. Denormals are not flushed to zero.
- Fused multiply-add is used only where the formulas below say `fma`. Automatic contraction by the compiler is disabled (`--fmad=false` in CUDA, `FP_CONTRACT OFF` in OpenCL).
- Each token is computed independently; other tokens computed at the same time do not affect it.

## Identical on every device

This covers the three matrix products of the FFN and the steps between them. Every device returns the same bits. Each matrix may have its own format; the formulas for ggml formats are under "Q4_K and Q6_K matrix products" below.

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

### SwiGLU

```
p = (g / (1 + e(-g))) * u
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

- Q4_K and Q6_K matrix products: see below. They match the reference implementation bit for bit.
- RMSNorm: `v * rsqrt(Σv²/n + eps) * w`. `Σ` adds partial sums, one for each index modulo 512, in a fixed tree.
- RoPE: the CPU computes the cosines and sines of the angles in double precision and rounds them to a single-precision table.
- Attention: processes the visible range 256 positions at a time from its start. Softmax uses exponents relative to the maximum so far, and corrects the running sums whenever the maximum changes.
- Linear attention: see below.
- KV cache: local layers store K and V in f16. Global layers use INT8 with, for the elements of one head at one position (128 or 256), `m = max(1e-20, max |v|)`, `q = rint(v * (127 / m))` and the coefficient `m / 127`.
- Logits: `v = logit * logit_scale`, then `cap * tanh(v / cap)` if there is a cap.

### Q4_K and Q6_K matrix products

Activations are converted to INT8 as above, and groups are added in order from the first. `k` is the sub-block (8 of 32 elements in Q4_K, 16 of 16 elements in Q6_K).

```
Q4_K:  s = Σk ls[k] * (Σ code[i] * q[i])      integer
       t = Σk lm[k] * (Σ q[i])                integer
       acc = fma(float(s) * xs, d, acc)
       acc = fma(-(float(t) * xs), dmin, acc)

Q6_K:  s = Σk scale[k] * (Σ (code[i] - 32) * q[i])
       acc = fma(float(s) * xs, d, acc)
```

### Expanded forms in RAM

The CPU and the integrated GPU read formats that are slow to unpack in an expanded form. Expanding only rearranges integers, so the result is the same bit for bit.

| Form | One group (256 elements) | Used for |
|---|---|---|
| W8 | 276 bytes: `d` (f32), 16 scales (int8), 256 values (int8) | Q6_K (`value = code − 32`) |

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

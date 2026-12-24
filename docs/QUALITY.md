<sub><b>English</b> · <a href="ja/QUALITY.md">日本語</a></sub>

# Output quality

Densil's output is checked in several different ways.

| Question | Method | Requirement |
|---|---|---|
| Does the arithmetic follow the specification? | Compare with a reference implementation written directly from [NUMERICS.md](NUMERICS.md) | FFN and activation quantization match bit for bit; attention is within tolerance |
| Does the result depend on which device does the work? | Change the settings with a real model and compare logit files | Bit-for-bit match |
| Do speculation, batching or sharing change the result? | Generate replies to the same prompts in different ways | Same tokens |
| Is the model read and built correctly? | Compare probabilities at each position with llama.cpp using the same weights | Within the tolerance below |

## Results at a glance

Probabilities at each position, compared with the CUDA version of llama.cpp using the same GGUF. A model passes only if all 6 measures do.

| Model | Mean KL | Tolerance | Result |
|---|---|---|---|
| [Muse Glimmer 1.5 30B INT4](#results) | 0.0091 | 0.0207 | Pass |
| [Qwen3.8 27B GSQ-RCO IQ3_S](#qwen38-27b-gsq-rco-iq3_s) | 0.0042 | 0.0050 | Pass |
| [Qwen3.8 27B GSQ-RCO IQ3_XXS](#qwen38-27b-gsq-rco-iq3_xxs) | 0.0025 | 0.0040 | Pass |
| [Gemma 4 31B Q4_K_M](#gemma-4-31b-q4_k_m) | 0.0078 | 0.0093 | Pass |
| [Gemma 4 12B Q4_K_M](#gemma-4-12b-q4_k_m) | 0.0150 | 0.0240 | Pass |
| [GLM-4 32B 0414 IQ2_M](#glm-4-32b-0414-iq2_m) | 0.0037 | 0.0052 | Pass |
| [Mistral Small 3.2 24B Q4_K_M](#mistral-small-32-24b-q4_k_m) | 0.0050 | 0.0083 | Pass |
| [Qwen3 14B Q4_K_M](#qwen3-14b-q4_k_m) | 0.0033 | 0.0041 | Pass |
| [Ministral 3 8B Q4_K_M](#ministral-3-8b-q4_k_m) | 0.0034 | 0.0054 | Pass |
| [Granite 4.1 8B Q4_K_M](#granite-41-8b-q4_k_m) | 0.0058 | 0.0076 | Pass |
| [Qwen2.5 7B Q4_K_M](#qwen25-7b-q4_k_m) | 0.0041 | 0.0060 | Pass |
| [OLMo 3 7B Q4_K_M](#olmo-3-7b-q4_k_m) | 0.0031 | 0.0037 | Pass |
| [Qwen2.5 7B Q4_0](#q4_0-mxfp4-and-nvfp4) | 0.0043 | 0.0060 | Pass |
| [Qwen3.5 4B MXFP4](#q4_0-mxfp4-and-nvfp4) | 0.0031 | 0.0037 | **Fail** (1 of 6 measures over) |
| [Qwen3 8B NVFP4](#q4_0-mxfp4-and-nvfp4) | 0.0059 | 0.0049 | **Fail** (3 of 6 measures over) |

- Smaller is closer to llama.cpp. The tolerance is 1.5 times the difference between llama.cpp's CPU and CUDA versions, so it differs between models. For the last three it comes from the same model in Q4_K_M instead.
- Gemma 4 alone was compared at every position in its chat format. Its sections explain why.
- For every model, the output stays the same wherever the weights are placed, with or without speculation, and with any number of requests ([placement](#moving-work-between-devices), [ways of running](#changing-how-requests-run)).

## Comparison with llama.cpp

Measured on 2026-12-22 with llama.cpp b13525 and a `.dnst` converted from the same GGUF (INT4-Q4_K). It was measured again after Phase 2 switched to a block-based KV cache, and every Densil value was the same.

### Why this tolerance

Even with identical weights, probabilities differ because each implementation handles activations (the inputs to the matrix products) differently.

| Implementation | Activations | KV of global layers |
|---|---|---|
| llama.cpp CUDA | INT8, one coefficient per **32** elements (Q8_1) | f16 |
| llama.cpp CPU | INT8, one coefficient per **256** elements (Q8_K) | f16 |
| Densil | INT8, one coefficient per **256** elements | INT8 |

llama.cpp's handling was confirmed in `ggml/src/ggml-cuda/mmq.cu` and `ggml-common.h` at the same commit.

The CUDA version is the baseline because it has the finest coefficients and so the smallest rounding error. llama.cpp's CPU and CUDA versions are both considered correct. **The difference between those two therefore shows how much a different quantization scheme can matter**, and Densil must stay within 1.5 times that difference from the CUDA version. The factor 1.5 is the same margin used against the reference implementation (`engine/tests/engine_test.cpp`). A mistake in the model structure, normalization or positions would spread differences everywhere, not just to certain positions, so the median is checked as well as the mean.

This tolerance was set after seeing the measurements of all three. Future changes will be judged by the same standard. The exception is formats such as Q4_0, MXFP4 and NVFP4, which use [a different rule](#q4_0-mxfp4-and-nvfp4).

### Results

698 positions out of 7,794 tokens in 10 sequences (code, Japanese, English, JSON and others), with the CUDA version as the baseline:

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0091 | 0.0138 | ≤ 0.0207 | Pass |
| KL divergence, median | 0.0024 | 0.0019 | ≤ 0.0028 | Pass |
| Difference in log probability of the actual next token, mean | 0.092 | 0.099 | ≤ 0.149 | Pass |
| Same most likely token | 96.1% | 95.3% | ≥ 93.3% | Pass |
| Negative log likelihood (CUDA: 3.170) | 3.162 | 3.164 | Within 0.02 | Pass |
| KL mean from position 2,112 on (140 positions) | 0.0078 | 0.0238 | ≤ 0.0357 | Pass |

- The last row covers positions past the local-layer window (2,048), after old KV blocks have been released. The difference shows no sign of growing at distant positions.
- The largest KL was 0.62 for Densil and 2.21 for the CPU version. In both, large differences are limited to a few positions.
- Negative log likelihood is almost the same for all three, so Densil's predictions are not worse overall.

### Limits

- This covers one model and 10 sequences only. Other models need their own measurement.
- It compares probabilities at each position. The quality of long generated texts and benchmark scores was not measured.
- Small errors within the tolerance cannot be found this way. The tests against the reference implementation cover those.

## Qwen3.8 27B

Measured the same way on 2026-12-23. The published Q4_K_M GGUF stores the FFN in Q4_K, but **attention and the output head in Q8_0**. The part that must be on the GPU alone is then 8.6 GB, which does not fit in 8 GB of VRAM. Densil converts attention to Q4_K and the output head to Q6_K. The comparison is with the original GGUF (on llama.cpp CUDA), so it includes the effect of that conversion.

For reference, a GGUF reduced to the same precision with llama.cpp's `llama-quantize` was also measured. The figures cover 389 positions out of 3,134 tokens in 10 sequences (code, Japanese, English, JSON and others).

| Difference from the original GGUF | Densil | llama.cpp (same precision) |
|---|---|---|
| KL divergence, mean | 0.0138 | 0.0131 |
| KL divergence, median | 0.0058 | 0.0047 |
| Difference in log probability of the actual next token, mean | 0.098 | 0.092 |
| Same most likely token | 96.7% | 96.1% |
| Negative log likelihood (original: 1.861) | 1.873 | 1.867 |

- The effect of the lower precision is small: about the same as the difference between llama.cpp's CPU and CUDA versions on Muse Glimmer (KL 0.0138).
- The tokenizer matched llama.cpp exactly on a text of 31,528 tokens that mixed symbols, combining characters, emoji and line breaks. The chat template matched Hugging Face's (jinja2) output in four examples.
- Each sequence was at most 512 tokens long; differences at later positions were not measured.

## Qwen3.8 27B GSQ-RCO IQ3_XXS

Measured on 2026-12-24 against llama.cpp b13525 with the same GGUF, using the tolerances above. Densil keeps the weights in their original formats. The CUDA version is the reference.

| Measure | Long texts: Densil | llama.cpp CPU | Tolerance | Chats: Densil | llama.cpp CPU | Tolerance |
|---|---|---|---|---|---|---|
| KL divergence, mean | 0.0025 | 0.0027 | 0.0040 or less | 0.0016 | 0.0013 | 0.0020 or less |
| KL divergence, median | 0.0008 | 0.0008 | 0.0012 or less | 0.0002 | 0.0002 | 0.0003 or less |
| Difference in log probability of the actual next token, mean | 0.039 | 0.040 | 0.060 or less | 0.026 | 0.026 | 0.039 or less |
| Same most likely token | 98.3% | 98.2% | 96.2% or more | 99.2% | 99.2% | 97.2% or more |
| Negative log likelihood (CUDA: 1.362 and 0.907) | 1.363 | 1.365 | within 0.02 | 0.907 | 0.904 | within 0.02 |
| KL divergence from position 2,112 on, mean | 0.0025 | 0.0024 | 0.0037 or less | — | — | — |

- Every measure is within tolerance. The long texts are a Japanese design document, an English plan and Rust code, 4,096 tokens each (1,536 positions). The chats are 8 questions with the model's own answers (3,054 tokens, 379 positions).
- **On unnatural input, the three implementations disagree widely.** The first attempt reused 10 sequences written in Muse Glimmer's chat format. KL between Densil and the CUDA version exceeded 0.5 at 26 of 801 positions, and between the CPU and CUDA versions at 21. The means, 0.27 and 0.24, are within tolerance, but from position 2,112 on the mean was 0.20 against a tolerance of 0.12. Which implementation stands out depends on the position, and neither an f16 KV cache nor a different batch size reduced the number of such positions. In the two sets above, no position exceeds 0.5.
- Results stay the same however requests are run (`check`) and with constrained output (`grammar`). The API checks (`api_check.py`) and a three-turn conversation also passed.

## Qwen3.8 27B GSQ-RCO IQ3_S

The GGUF chosen as the default was checked on 2026-12-24 with `check.py` (see "Running it again"), at 1,241 positions in 7 sequences. The reference is the CUDA version of llama.cpp with the same GGUF.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0042 | 0.0033 | 0.0050 or less | Pass |
| KL divergence, median | 0.0005 | 0.0004 | 0.0006 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.043 | 0.038 | 0.057 or less | Pass |
| Most likely token matches | 97.2% | 98.0% | 96.0% or more | Pass |
| Difference in negative log-likelihood | 0.0047 | 0.0016 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0016 | 0.0016 | 0.0024 or less | Pass |

## Qwen3 14B Q4_K_M

On 2026-12-24, `check.py` was run on the Q4_K_M file from `bartowski/Qwen_Qwen3-14B-GGUF`, the first real model from a family outside the built-in list. It covers 7 sequences and 1,213 positions. The reference is the CUDA version of llama.cpp with the same GGUF. All 37,593 tokens match.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0033 | 0.0027 | 0.0041 or less | Pass |
| KL divergence, median | 0.0007 | 0.0006 | 0.0010 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.048 | 0.042 | 0.063 or less | Pass |
| Most likely token matches | 98.0% | 98.1% | 96.1% or more | Pass |
| Difference in negative log-likelihood | 0.0046 | 0.0028 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0019 | 0.0015 | 0.0023 or less | Pass |

## Mistral Small 3.2 24B Q4_K_M

On 2026-12-24, `check.py` was run on the Q4_K_M file from `bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF`. It covers 7 sequences and 1,712 positions. The reference is the CUDA version of llama.cpp with the same GGUF. All 40,421 tokens match.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0050 | 0.0055 | 0.0083 or less | Pass |
| KL divergence, median | 0.0010 | 0.0008 | 0.0013 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.055 | 0.062 | 0.093 or less | Pass |
| Most likely token matches | 97.7% | 97.7% | 95.7% or more | Pass |
| Difference in negative log-likelihood | 0.0132 | 0.0091 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0010 | 0.0007 | 0.0011 or less | Pass |

## Qwen2.5 7B Q4_K_M

On 2026-12-24, `check.py` was run on the Q4_K_M file from `bartowski/Qwen2.5-7B-Instruct-GGUF`. It covers 7 sequences and 1,233 positions. The reference is the CUDA version of llama.cpp with the same GGUF. All 38,931 tokens match.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0041 | 0.0040 | 0.0060 or less | Pass |
| KL divergence, median | 0.0012 | 0.0015 | 0.0022 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.051 | 0.054 | 0.081 or less | Pass |
| Most likely token matches | 97.1% | 97.0% | 95.0% or more | Pass |
| Difference in negative log-likelihood | 0.0039 | 0.0012 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0024 | 0.0024 | 0.0036 or less | Pass |

It failed at first: the mean KL divergence was 0.0086, against a tolerance of 0.0060. The cause was the INT8 KV cache. Biases on K and V make a few elements large, which costs the other elements sharing their coefficient precision. Switching only the KV cache to f16, with the same input, lowered the mean to 0.0041. Models with biases on Q, K and V therefore keep the KV cache in f16. The table shows the values after this fix.

## Ministral 3 8B Q4_K_M

On 2026-12-24, `check.py` was run on the Q4_K_M file from `bartowski/mistralai_Ministral-3-8B-Instruct-2512-GGUF`. It covers 7 sequences and 1,740 positions. The reference is the CUDA version of llama.cpp with the same GGUF. All 41,584 tokens match.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0034 | 0.0036 | 0.0054 or less | Pass |
| KL divergence, median | 0.0008 | 0.0007 | 0.0011 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.051 | 0.047 | 0.070 or less | Pass |
| Most likely token matches | 97.2% | 96.6% | 94.6% or more | Pass |
| Difference in negative log-likelihood | 0.0059 | 0.0118 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0007 | 0.0005 | 0.0008 or less | Pass |

## Granite 4.1 8B Q4_K_M

On 2026-12-24, `check.py` was run on the Q4_K_M file from `ibm-granite/granite-4.1-8b-GGUF`. It covers 7 sequences and 1,219 positions. The reference is the CUDA version of llama.cpp with the same GGUF. All 42,609 tokens match.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0058 | 0.0051 | 0.0076 or less | Pass |
| KL divergence, median | 0.0015 | 0.0013 | 0.0019 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.059 | 0.054 | 0.081 or less | Pass |
| Most likely token matches | 97.7% | 97.5% | 95.5% or more | Pass |
| Difference in negative log-likelihood | 0.0076 | 0.0026 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0048 | 0.0055 | 0.0082 or less | Pass |

## OLMo 3 7B Q4_K_M

On 2026-12-24, `check.py` was run on the Q4_K_M file from `bartowski/allenai_Olmo-3-7B-Instruct-GGUF`. It covers 7 sequences and 1,185 positions. The reference is the CUDA version of llama.cpp with the same GGUF. All 42,609 tokens match.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0031 | 0.0025 | 0.0037 or less | Pass |
| KL divergence, median | 0.0008 | 0.0008 | 0.0012 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.050 | 0.046 | 0.069 or less | Pass |
| Most likely token matches | 97.3% | 97.8% | 95.8% or more | Pass |
| Difference in negative log-likelihood | 0.0021 | 0.0017 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0018 | 0.0024 | 0.0035 or less | Pass |

## GLM-4 32B 0414 IQ2_M

On 2026-12-24, `check.py` was run on the IQ2_M file from `bartowski/THUDM_GLM-4-32B-0414-GGUF`. It covers 7 sequences and 1,208 positions. The reference is the CUDA version of llama.cpp with the same GGUF. All 39,138 tokens match.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0037 | 0.0035 | 0.0052 or less | Pass |
| KL divergence, median | 0.0015 | 0.0015 | 0.0022 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.048 | 0.048 | 0.073 or less | Pass |
| Most likely token matches | 97.5% | 97.8% | 95.8% or more | Pass |
| Difference in negative log-likelihood | 0.0043 | 0.0012 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0030 | 0.0024 | 0.0035 or less | Pass |

## Gemma 4 12B Q4_K_M

On 2026-12-24, `check.py --chat --stride 1` was run on the Q4_K_M file from `unsloth/gemma-4-12b-it-GGUF`. It covers 7 sequences and 4,870 positions. The reference is the CUDA version of llama.cpp with the same GGUF. All of the roughly 40,300 tokens match.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0150 | 0.0160 | 0.0240 or less | Pass |
| KL divergence, median | 0.0011 | 0.0009 | 0.0013 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.129 | 0.120 | 0.180 or less | Pass |
| Most likely token matches | 96.3% | 96.7% | 94.7% or more | Pass |
| Difference in negative log-likelihood | 0.0027 | 0.0004 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0132 | 0.0294 | 0.0441 or less | Pass |

**The way of measuring changed three times before it passed.** The tolerances did not change. The mean and median KL divergence were within tolerance every time.

| Method | Out of tolerance | What it showed |
|---|---|---|
| Same as other models | Negative log-likelihood (0.049; llama.cpp's CPU version also 0.064) | The input lacked the start token that Gemma always uses |
| With the start token | Negative log-likelihood (0.040; CPU version also 0.028) and KL from position 2,112 on (0.153 against 0.151) | Without the chat format, even the CUDA reference cannot predict plain text (negative log-likelihood of 5.7 on the English text) |
| Text passed in the chat format as the model's answer (`--chat`) | KL from position 2,112 on (0.021 against 0.008) | Every 4th token gives only 112 positions there, and a single one (1.5) decided the mean |
| The same, at every position (`--stride 1`) | None | The table above |

- The INT8 KV cache was ruled out as a cause along the way. Keeping the global layers' KV in f16 only moved the mean KL from 0.0150 to 0.0145, so it stays INT8.
- All 8 outputs were identical with and without the official MTP, with different numbers of requests at once, while moving layers, and when sharing a prefix (`check`). Constrained output (`grammar`) and the API checks (`api_check.py`) also passed.

## Gemma 4 31B Q4_K_M

On 2026-12-25, the Q4_K_M file from `unsloth/gemma-4-31B-it-GGUF` was checked in the same way as 12B (`--chat --stride 1`). It covers 7 sequences and 4,870 positions. The reference is the CUDA version of llama.cpp with the same GGUF. All 40,862 tokens match.

| Measure | Densil | llama.cpp CPU | Tolerance | Result |
|---|---|---|---|---|
| KL divergence, mean | 0.0078 | 0.0062 | 0.0093 or less | Pass |
| KL divergence, median | 0.0001 | 0.0001 | 0.0002 or less | Pass |
| Difference in log-probability of the actual next token, mean | 0.093 | 0.087 | 0.130 or less | Pass |
| Most likely token matches | 97.7% | 98.0% | 96.0% or more | Pass |
| Difference in negative log-likelihood | 0.0040 | 0.0022 | 0.0200 or less | Pass |
| KL divergence from position 2,112 on, mean | 0.0030 | 0.0060 | 0.0090 or less | Pass |

All 8 outputs were identical with and without the official MTP, with n-gram candidates, when sharing a prefix and after cancelling (`check`). The attention weights of 22 layers were in RAM and sent to the GPU at every step. VRAM is short for this model, so this was checked with one request at a time only.

## Q4_0, MXFP4 and NVFP4

Measured on 2026-12-24. These formats store one weight coefficient per 32 or 64 elements. **Only Q4_0 stayed within the tolerance; MXFP4 and NVFP4 did not.**

### The tolerance is set differently for these formats

For these formats, llama.cpp's CPU version rounds activations with one coefficient per 32 elements (Q8_0). That is the same granularity as the CUDA version, so the gap between the two no longer shows how much a different quantization scheme can matter, and the tolerance becomes about 2 to 7 times stricter for these three. The tolerance used here is therefore **1.5 times the CPU-CUDA difference of the same model in Q4_K_M, on the same input** (`check.py --like`). This change was made after Q4_0 and MXFP4 had failed under the original rule.

Each cell shows Densil's value / the tolerance. Bold values exceed it.

| Measure | Qwen2.5 7B Q4_0 | Qwen3.5 4B MXFP4 | Qwen3 8B NVFP4 |
|---|---|---|---|
| KL divergence, mean | 0.0043 / 0.0060 | 0.0031 / 0.0037 | **0.0059** / 0.0049 |
| KL divergence, median | 0.0017 / 0.0022 | 0.0012 / 0.0012 | **0.0015** / 0.0010 |
| Difference in log-probability of the actual next token, mean | 0.052 / 0.081 | 0.045 / 0.054 | 0.069 / 0.072 |
| Most likely token matches | 97.2% / 94.9% | 97.9% / 94.8% | 96.4% / 95.9% |
| Difference in negative log-likelihood | 0.0054 / 0.02 | 0.0008 / 0.02 | 0.0081 / 0.02 |
| KL divergence from position 2,112 on, mean | 0.0023 / 0.0036 | **0.0017** / 0.0016 | **0.0030** / 0.0024 |
| Result | Pass | **Fail** | **Fail** |

### Where the difference comes from

The same input was run through an experimental engine in which only Densil's intermediate precision was raised. Values are the mean KL divergence from the CUDA version of the same file.

| Activation coefficients | KV of global layers | Q4_0 7B | MXFP4 4B | NVFP4 8B |
|---|---|---|---|---|
| Per 256 elements (Densil) | Model default | 0.0043 | 0.0031 | 0.0059 |
| Per 256 elements | f16 | — | — | 0.0042 |
| Per 32 elements | Model default | 0.0007 | 0.0007 | — |
| About 16 bits | Model default | 0.0008 | 0.0007 | 0.0046 |
| About 16 bits | f16 | — | — | 0.0004 |
| llama.cpp CPU | f16 | 0.0022 | 0.0006 | 0.0005 |

- With finer rounding, the difference becomes about the same as the CPU version's or smaller. It would not drop this far if the weights were misread or the model structure were wrong. It comes from rounding activations per 256 elements and from keeping the KV cache in INT8.
- Densil's Qwen3 8B slightly exceeds the tolerance in Q4_K_M as well: mean KL 0.0050 (tolerance 0.0049), median 0.0010 (tolerance 0.0010). The problem is not specific to NVFP4.
- A single outlier can move the mean KL a lot. The 0.0046 for NVFP4 with about 16 bits and the default KV drops to 0.0023 without one position (2.8).

### NVFP4 weight scales

NVFP4 coefficients can represent values below about 0.002 only coarsely, so they are meant to be used with a scale for the whole matrix (`.scale`). Like llama.cpp, Densil refuses files without it. In the one file examined, 99.6% of the coefficients were in the coarse range.

## Comparing quantizations

Compared on 2026-12-24 to choose the default quantizations. Speed is Densil with one request at a time, 96 tokens for each of 4 prompts, two rounds in opposite orders (DFlash-2 on, calibrated, GPU at 55–58 °C). Quality uses 3,072 positions of the long texts above.

| Qwen3.8 27B | Download with drafter | Speed | KL from the original, mean | Median | Increase in negative log likelihood |
|---|---|---|---|---|---|
| Published Q4_K_M as is (attention in Q8_0) | 21.5 GB | 3.5 tok/s (one run, no speculation) | 0 (reference) | 0 | 0 (reference, 1.340) |
| Attention reduced to 4-bit (conversion before P4-02) | 21.5 GB | 16.5 (16.0, 17.1) | 0.018 | 0.005 | +0.010 ± 0.004 |
| GSQ-RCO IQ3_S (default) | 13.8 GB | 20.9 (20.8, 20.9) | 0.047 | 0.013 | +0.021 ± 0.006 |
| GSQ-RCO IQ3_XXS | 12.2 GB | 24.1 (24.1, 24.0) | 0.081 | 0.023 | +0.051 ± 0.009 |

| Muse Glimmer 1.5 30B | Download with drafter | Speed | Negative log likelihood |
|---|---|---|---|
| Official INT4 (default) | 17.6 GB | 18.1 (18.0, 18.2) | 1.374 |
| GSQ-RCO IQ3_XXS | 14.5 GB | 17.7 (17.6, 17.8) | 1.402 (+0.029 ± 0.010) |

- **On 2026-12-24, the default for Qwen3.8 changed to GSQ-RCO IQ3_S, and Muse stayed on the official INT4.** IQ3_S is 27% faster than the earlier conversion, and loses less than half as much quality as IQ3_XXS. For Muse, GSQ-RCO is no faster.
- ± is the standard error from the spread across positions.
- The reference for Qwen3.8 is the published Q4_K_M computed by llama.cpp CUDA. It was not compared with the original 16-bit model.
- There are no higher-precision logits for Muse, so KL is not given. GSQ-RCO steps are 20% shorter, but speculation advances 3.1 tokens per step instead of 3.5, so the speed is the same.
- Against llama.cpp with the same GGUF (1,055 positions), Muse GSQ-RCO is within tolerance on 5 of 6 measures. **Only the median KL exceeds it** (0.0030; the tolerance is 0.0028, 1.5 times the CPU version's 0.0019). The mean is 0.039, below the CPU version's 0.040.

## Moving work between devices

The logits of 2 sequences (814 tokens) matched bit for bit in these four setups:

| Layers in VRAM | Layers streamed | Layers on the RAM side | Tokens computed together | Integrated GPU |
|---|---|---|---|---|
| 18 | 9 | 25 | 64 | Yes |
| 20 | 0 | 32 | 64 | Yes |
| 5 | 3 | 44 | 16 | Yes |
| 18 | 14 | 20 | 64 | No |

The integrated GPU's share changes automatically while running. `engine_test.cpp` checks fixed shares.

The Phase 2 engine (block-based KV, speculation, batching) also gave logits bit-for-bit identical to Phase 1 for the same input. That stayed true with VRAM limited to 3,000 MiB (all FFN layers on the RAM side) and to 1,800 MiB (30 attention layers in RAM as well).

## Changing how requests run

Replies to eight prompts, 32 tokens each, were compared with running them one at a time without speculation. Half used greedy decoding and half sampled with the model's recommended settings. **Every token sequence compared was identical, however the requests ran.**

| How they ran | Matches |
|---|---|
| 8 at once, no speculation | 8 / 8 |
| 3 at once, n-gram speculation | 8 / 8 |
| One at a time, DFlash-2 speculation | 8 / 8 |
| 8 at once, DFlash-2 speculation | 8 / 8 |
| 4 at once, moving layers from VRAM to RAM during inference | 8 / 8 |
| Sharing a common prefix (4 requests) | 4 / 4 |
| After 1,000 cancellations in between (only 2 compared) | 2 / 2 |

The random number for sampling depends only on the seed and the position. Speculation advances only when a candidate matches the token sampled from the main model's distribution. So speculation does not just keep the distribution the same: with the same seed, the output itself is the same.

## Constrained output

Constraining the output with a JSON Schema or a tool grammar also gives the same result with and without speculation.

| Check | Result |
|---|---|
| Tokens with and without speculation (4 prompts × 110 tokens) | 4 / 4 match |
| Finished JSON fits the schema (6 cases; in 2 of them the instructions contradict the schema) | 6 / 6 |
| Tool arguments fit the definition (4 calls) | 4 / 4 |
| On a mock engine, with a constraint whose allowed tokens depend on history, results match computing one token at a time by definition (random inputs) | Match |

These samples are too few to prove 100% compliance by measurement alone. The guarantee comes from the mechanism: tokens that break the grammar are always removed before sampling.

## Running it again

Given a GGUF, one command compares it with llama.cpp, judges the result and prints a table like the ones above.

```powershell
uv run --no-project --python 3.12 --with numpy tools\quality\check.py <model.gguf> [--draft <drafter.gguf>] [--like <same model in Q4_K_M.gguf>] [--chat] [--stride 1]
```

1. It checks that about 30,000 tokens of documents, code, many languages and randomly mixed characters match llama.cpp. If they differ, it stops here.
2. It makes the input in the model's own vocabulary and chat format: 2,560 tokens of code, 768 of Japanese, 768 of English, and the model's own answers to 4 questions.
3. It runs the same input through Densil and the CUDA and CPU versions of llama.cpp, and writes the logits of every 4th token.
4. It applies the tolerances above. If everything is within them, the exit code is 0.

A 27B model takes about 10 minutes, mostly for the CPU version. The CUDA and CPU results are kept if you stop partway. The llama.cpp folder is set by `LLAMA` in `tools/bench.py`.

For files in Q4_0, Q4_1, Q5_0, Q5_1, MXFP4 or NVFP4, pass the same model in Q4_K_M to `--like`; the tolerance is then taken from it.

Some chat models, such as Gemma 4, are tuned so strongly that even the CUDA reference cannot predict plain text. For these, `--chat` passes the texts as the model's own answers. `--stride 1` compares every position instead of every 4th token.

When a file passes, add its SHA-256 to `VERIFIED` in `crates/densil-cli/src/hub.rs`. `densil launch hf:` then shows it as "verified".

The checks for different ways of running and for constrained output are separate.

```powershell
cargo run --release -p densil-sched --example check -- <model.dnst> n=32
cargo run --release -p densil-sched --example grammar -- <model.dnst> same
cargo run --release -p densil-sched --example grammar -- <model.dnst> speed
```

The tables for Muse Glimmer and Qwen3.8 up to 2026-12-24 were measured with other inputs, before this command existed.

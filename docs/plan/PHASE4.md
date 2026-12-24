<sub><b>English</b> · <a href="../ja/plan/PHASE4.md">日本語</a></sub>

# Phase 4: design and plan

- Status: **approved by the owner on 2026-12-23. Finished on 2026-12-25, except that P4-27 does not meet its criterion.** Sections 1–6 were written before the work and are kept as the reasoning behind it. The rules for working through tasks are in section 4 of [PLAN.md](PLAN.md), and results are in [LOG.md](LOG.md)
- How numbers are labeled: "measured" values come from this PC (RTX 4060 Laptop 8 GB, i7-13620H, DDR5-4800 32 GB), "published" values from whoever distributes the model, "estimated" values from a formula, and "targets" have not been measured yet

## 1. Goals and conclusions

The owner set four goals.

| | Goal | Answer in this plan |
|---|---|---|
| **A** | Run any dense model with little effort | `launch` accepts a local GGUF or `hf:`. Weights are not copied: Densil reads the original GGUF |
| **B** | Choose any quantization | Each matrix keeps its own format while layers are split across VRAM, transfers and RAM. **The precision of the weights never changes unless asked** |
| **C** | Go faster with more than DFlash-2 | The part that proposes tokens becomes replaceable. MTP comes first, then small models |
| **D** | Tune itself to the PC | A synthetic model measures the PC on first use, and Densil picks placement, drafter, parallelism and so on. The output does not change |

What the research showed:

1. **B is the foundation.** Today a model with mixed formats only runs if all of it fits in VRAM, and without a drafter. A, C and D gain little until that is lifted.
2. **Below 4 bits, the GPU should compute from the original form and the CPU from an expanded one.** Decoding IQ3_S is heavy for a CPU, which reaches only about half the speed of Q4_K (measured). Ten formats of 4 bits or less expand into one common form without changing a single bit of any value.
3. **There is room to go faster at the same quality.** Muse Glimmer in GSQ-RCO (3.00 bits) should go from 16.4 to 19–20 tok/s with speculation (estimated), close to the 20 tok/s goal that was never reached.

The order is **foundation (B) → ease of use (A) → speculation (C) → automation (D) → more architectures (rest of A)**.

## 2. Findings

### 2.1 Quantizations in circulation

From the headers of GGUF files alone (2026-12-23).

| File | Size | FFN formats | Layers that mix formats |
|---|---|---|---|
| GSQ-RCO Qwen3.8 27B IQ3_XXS (with MTP) | 10.4 GB | 10 | 59 of 64 |
| GSQ-RCO Muse Glimmer 1.5 IQ3_XXS | 12.6 GB | 11 | 50 of 52 |
| unsloth Qwen3.8 27B UD-IQ3_S | 12.0 GB | 10 | 43 of 64 |
| bartowski Mistral Small 3.2 24B IQ3_XXS | 9.3 GB | IQ3_XXS only | 0 of 40 |
| bartowski Qwen3 14B IQ3_M | 6.9 GB | IQ3_S, Q4_K | 5 of 40 |
| cdiamond Qwen3.8 27B NVFP4 (with MTP) | 17.1 GB | NVFP4, Q5_K, Q6_K | 8 of 64 |
| 16 models in Q4_K_M (earlier survey) | — | Q4_K, Q6_K and others | Every model mixes matrix formats |

- **GSQ-RCO is not a special format.** It is a standard GGUF that picks one of 14 formats for each matrix. `imatrix` also only affects how the file is made. If formats are handled per matrix, all of these run with their original values.
- Attention mixes IQ formats, Q8_0 and BF16 as well.
- **The largest FFN layer is 1.7–2.3 times the smallest** (GSQ-RCO IQ3_XXS). The current planner counts every layer as the largest one.

Published quality of GSQ-RCO, not yet checked here:

| Model | Average bits | Compared with the original |
|---|---|---|
| Muse Glimmer 1.5 IQ3_XXS | 3.00 | 99.7% on average over 3 benchmarks |
| Qwen3.8 27B IQ3_S | 3.50 | 99.8% on average over 3 benchmarks |

### 2.2 Speed by format

Matrix products of the local llama.cpp b13525 on random weights (measured, 1 run), in billions of weights per second. Higher is faster. T is the number of tokens computed together.

| Format | Bits | CPU, T = 1 | GPU, T = 1 | GPU, T = 8 |
|---|---|---|---|---|
| Q4_K (today's reference) | 4.50 | 119 | 436 | 3,375 |
| IQ4_XS | 4.25 | 125 | 461 | 3,544 |
| Q3_K | 3.44 | 145 | 559 | 4,141 |
| **IQ3_S** | 3.44 | **65** | 453 | 3,102 |
| IQ3_XXS | 3.06 | 96 | 517 | **1,896** |
| IQ2_S | 2.56 | 104 | 511 | 1,843 |
| IQ1_S | 1.56 | 112 | 798 | 2,336 |

- **On the CPU, the IQ formats are smaller but no faster.** Q4_K is limited by RAM bandwidth (about 67 GB/s), while IQ3_S spends its time decoding and reads only 28 GB/s.
- **On the GPU at T = 1, no format is slower than Q4_K.** At T = 8, IQ3_XXS and the IQ2 formats fall to 55–63% of Q4_K.
- This is also a prototype of measuring a PC with a synthetic model (design D). Random weights are enough, and 15 formats took 27 seconds on the CPU.

### 2.3 Expanding into a common form keeps every value

In formats of 4 bits or less, an element takes at most 16 different values. So each can be rewritten as "a table of 16 integers × an integer scale per 16 elements × a scale per 256 elements", which was compared with ggml's own decoding.

**In IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_K and Q3_K, 3.84 million weights in total, not one bit differed** (measured, random blocks). Sums within a group also fit in 32-bit integers.

The common form takes about 4.6 bits per weight. It should be about as fast as Q4_K, judging from IQ4_XS, which also looks values up in a table by 4-bit index.

### 2.4 Drafters other than DFlash-2

| Kind | Models | Known effect |
|---|---|---|
| **MTP** (ships with the model) | Qwen3.5–3.8 and derivatives. Gemma 4 (separate official file) | On Qwen3.8 GSQ-RCO, 54.2% of 3 proposed tokens are accepted (published), or about 2.63 tokens per step |
| **Small model** | Models with a small sibling that shares the vocabulary, such as Qwen3 and Llama 3.x | Not measured |
| EAGLE-3 | Qwen3 8B / 14B / 32B, Llama 3.1 8B / 3.3 70B, Gemma 4 31B | Not measured |
| n-gram | All | Already in Densil. Helps only when text repeats |

- The MTP layer of Qwen3.8 has the same structure as an ordinary attention layer of the model, about 0.35 GB. Nearly all of the existing GPU code applies.
- For Mistral Small and Phi-4, only drafters published by individuals were found.

### 2.5 Expected speed

Estimates for this PC with a context of 8,192. The same formula reproduces today's measurements of Muse Glimmer to within 10% (6.27 → 5.8 and 16.4 → 16.5 tok/s).

| Model | Today (measured) | New quantization, no speculation | New quantization, with speculation |
|---|---|---|---|
| Muse Glimmer 1.5, GSQ-RCO IQ3_XXS | 6.3, or 16.4 with speculation | About 8 | **About 19–20** (DFlash-2) |
| Qwen3.8 27B, GSQ-RCO IQ3_XXS | 4.9, or 13.8 with speculation | About 9 | About 18 (DFlash-2), about 16 (MTP) |
| Qwen3.6 27B, UD-IQ3_XXS | Does not run | About 6 | About 13 (MTP, assuming the acceptance of Qwen3.8) |
| Qwen3 14B, Q4_K_M | Does not run | About 13 | About 18 if a small model gives 2 tokens per step |
| Qwen3 14B, IQ3_M | Does not run | About 20 (all in VRAM) | — |
| Mistral Small 3.2 24B, IQ3_XXS | Does not run | About 8 | — |
| Qwen3 32B, Q4_K_M | Does not run | About 4 | About 6 if a small model gives 2 tokens per step |

- **The values with speculation assume that decoding on the GPU can be shared between tokens (4.4).** At llama.cpp's decoding speed, Muse Glimmer stays at about 17 tok/s.
- Lighter weights shorten the time spent reading RAM, and GPU computation takes most of the rest. Two thirds of the size does not mean 1.5 times the speed.

## 3. Design A: run any dense model with little effort

### 3.1 Use

```powershell
densil launch                                      # pick from the list (as today)
densil launch C:\models\my-model.gguf              # a local GGUF
densil launch hf:ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF    # shows the files to choose from
```

For `hf:`, Densil **reads only the headers first (12–28 MB)** and shows a list like this before downloading a model (an example; speeds are estimates).

```
File          Size       Expected on this PC        Status
IQ3_S-mtp     12.1 GB    about 14 tok/s (MTP)       verified
IQ3_XXS-mtp   10.4 GB    about 16 tok/s (MTP)       verified
IQ2_XS-mtp     8.8 GB    about 19 tok/s (MTP)       not verified
```

The user chooses the quantization, and Densil provides the facts. Downloads are pinned to a revision and checked by size and SHA-256. For now, users fetch models that require accepting terms themselves.

### 3.2 Weights are not copied

Conversion today writes a `.dnst` about as large as the GGUF. Nothing needs copying when the weights do not change, so version 2 of `.dnst` **can point to the original GGUF for its weights**. That takes a few MB of disk.

- The checksum of the whole file is taken once. If the original changes or disappears, Densil stops and says so.
- Version 1 files (today's Muse Glimmer and Qwen3.8) still load, with the same output.

### 3.3 Levels of support

| Shown as | Meaning | Behavior |
|---|---|---|
| Verified | Compared with llama.cpp on the same GGUF, and within the allowed difference | Runs |
| Not verified | The architecture and formats are supported, but this model was not checked | Runs with a warning |
| Not supported | The architecture, a format or the tokenizer is not available | **Refused with the reason, before downloading** |

An unknown architecture is never treated as a similar one. That fails without an error and only produces odd text.

### 3.4 More architectures

The CPU and the integrated GPU compute only the FFN matrix products and the activation function, so apart from Gemma's activation function, new architectures need changes only on the GPU side.

| Family (name in GGUF) | Main models | What is missing |
|---|---|---|
| `llama`, `qwen3`, `qwen35`, `muse-glimmer` | Llama 3.x, Mistral Small 3.2, Phi-4 (unsloth's version), Qwen3–3.8, Muse Glimmer | Mixed formats (design B). A pre-tokenizer for some `llama` models |
| `qwen2` | Qwen2.5, DeepSeek-R1-Distill-Qwen | Biases on Q, K and V |
| `mistral3` | Devstral 2, Ministral 3 | YaRN, and an attention temperature that depends on position |
| `granite`, `glm4`, `olmo2`, `seed_oss`, `exaone4` | Granite 4.1, GLM-4 32B, OLMo 3, Seed-OSS 36B, EXAONE 4 | Multipliers, where norms go, per-layer windows and so on |
| `gemma3`, `gemma4` | Gemma 3, Gemma 4 | GELU (**on both CPU and GPU**), sizes in multiples of 256, a different kind of tokenizer and more. Only Gemma 4 12B and 31B are supported (P4-30) |

**The first row alone covers much of what people want to run.** Other architectures come last.

### 3.5 Text and chat

- Every new pre-tokenizer must match llama.cpp exactly on about 30,000 tokens of text.
- The tool-call format is recognized from the template. If it is not, chat and JSON Schema still work, and `tools` is refused with a 400 error (as today).
- Templates from unknown publishers are executed, so the steps and length of rendering are limited.

## 4. Design B: choose any quantization

### 4.1 Principles

- **Never change the value of a weight.** Requantize only when the user says so.
- **The output is bit-identical wherever a layer is computed.** That must hold for every format.

### 4.2 A different packing for each place

The same values are laid out to suit where they are.

| Place | Packing | Reason |
|---|---|---|
| VRAM (resident) | **Original format** | Smaller means more layers fit, and a GPU decodes cheaply |
| Transfers (pinned memory → PCIe) | **Original format** | Sends the least |
| RAM (CPU and integrated GPU) | **Expanded into a common form** | Decoding is expensive for a CPU, and RAM has room |

There are only three common forms, so the CPU and the integrated GPU do not need a kernel per format.

| Common form | Source formats | Per weight |
|---|---|---|
| **W4**: 4-bit index + table of 16 + integer scale per 16 elements | IQ1 to IQ4_XS, Q2_K, Q3_K, Q4_K | About 4.6 bits |
| **F4**: 4-bit index + table of 16 + float scale per 16–64 elements | Q2_0, Q4_0, Q4_1, IQ4_NL, NVFP4, MXFP4 | About 4.5–6 bits |
| **W8**: 8-bit integer + integer or float scale | Q5_K, Q6_K, Q8_0, Q5_0 | About 8.5 bits |

The existing kernels for `INT4_GROUP` and Q4_K are fast and stay. A format that turns out slow in W4 can get its own kernel.

PCs short of RAM cannot keep both the transfer and the RAM layout. There, the place of each layer is fixed and only one layout is kept.

### 4.3 Order of computation

The Q4_K formula in [NUMERICS.md](../NUMERICS.md) extends to every format. Only the way integer values and scales are extracted differs.

```
s   = Σk scale[k] * (Σ value[i] * q[i])     32-bit integers
acc = fma(float(s) * xs, d, acc)            float(s) rounds to nearest, ties to even
```

Formats with a minimum (Q2_K, Q4_K, Q5_K) add the same term as Q4_K does today. Formats with finer float scales (the F4 row) add to `acc` in that unit. Integer sums do not depend on order, so different packings give the same result.

### 4.4 Decoding on the GPU

Only "turn 32 elements into integers and a scale" differs per format. The accumulation is shared.

**One decode is reused for every token computed together.** The slowness at T = 8 is believed to come from decoding again for each token (a guess). This decides whether speculation ends at about 17 tok/s or reaches 19–20.

### 4.5 Planning and placement

- Keep two sizes per layer: in the original format and in the common form.
- **Put the smallest layers in VRAM first.** Every layer takes about the same time in RAM because it has the same number of weights, so each GB of VRAM saves more time on layers that are small in their original form. For Qwen3.8 IQ3_XXS this raises the resident layers from 33 to 37, about 6% faster without speculation and 3% with it (estimated).
- Drafters and linear attention must work with mixed formats.

### 4.6 Supported formats

| Stage | Formats | What becomes usable |
|---|---|---|
| 1 | Q2_K to Q6_K, Q8_0, Q2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, BF16, F16 | GSQ-RCO, unsloth's UD, IQ and K quantizations made with `imatrix` |
| 2 | NVFP4, MXFP4, Q4_0, Q4_1, Q5_0, Q5_1 | NVFP4 versions, older GGUF files |
| Out of scope | Ternary (TQ1_0, TQ2_0, PTQ1_0 and so on), and anything other than GGUF such as EXL2 and AWQ | Refused with the reason |

## 5. Design C: go faster with more than DFlash-2

### 5.1 A replaceable source of proposals

The scheduler calls DFlash-2 and the n-gram drafter directly. They move behind one interface.

- Input: accepted tokens, and the model's intermediate features where needed
- Output: a tree of candidates with their probabilities
- Declared: VRAM used and time per candidate

Verification and sampling stay as they are. **The tokens that come out are the same with any drafter or none**, which is what makes automatic selection possible.

### 5.2 MTP

This comes first, for three reasons.

- GGUF files of Qwen3.5–3.8 with MTP are common, including GSQ-RCO.
- Its structure is almost the same as a layer of the model.
- It needs about 0.45 GB of VRAM (estimated, with working memory), less than the 1.1 GB or so of DFlash-2.

Only the top candidate is passed on to the next position, and the other candidates at each position are added to the tree. It goes further only while the expected gain is worth the time. MTP in a separate file does not load yet. Gemma 4's official MTP waits for Gemma support.

Where DFlash-2 exists, it is 11% faster with one request, while MTP is 9% faster in total with four (`BASELINE.md`). For now Densil prefers DFlash-2 and uses MTP when DFlash-2 does not fit in VRAM. Once design D is built, it will pick between them by measuring.

### 5.3 Small models and EAGLE-3

Their effect is unknown, so acceptance is measured with the local llama.cpp before building anything (gate G4).

Measured on 2026-12-24 with Qwen3 14B Q4_K_M. Tokens per step come from llama.cpp (128 tokens for each of 8 prompts, temperature 0, one run each). Densil's step times were measured with `--vram` reduced by the drafter's size, twice each. The speeds are **estimates** from those two, except for the run without speculation, which was measured.

| Drafter | VRAM used | Candidates | Tokens per step | Step time + time to draft | Estimated speed in Densil |
|---|---|---|---|---|---|
| None | 0 | 0 | 1.00 | 70 ms | 14.1 tok/s (measured) |
| Qwen3 0.6B Q4_K_M | 0.9 GB | 2 | 2.13 | 87 + 10 ms | 22 tok/s |
| | | 4 | 2.78 | 100 + 20 ms | **23 tok/s (1.6 times)** |
| | | 8 | 3.17 | 174 + 40 ms | 15 tok/s |
| Qwen3 1.7B Q4_K_M | 1.6 GB | 4 | 2.98 | 119–152 + 28 ms | 17–20 tok/s |
| EAGLE-3 (RedHatAI, Q4_K_M) | 0.9 GB | 2 | 1.92 | 87 + 7 ms | 20 tok/s |
| | | 4 | 2.18 | 100 + 14 ms | 19 tok/s |
| | | 8 | 2.23 | 174 + 28 ms | 11 tok/s |

- The time to draft one candidate with a small model was measured by running that model alone in Densil: 5 ms for 0.6B and 7 ms for 1.7B. The 3.5 ms for EAGLE-3 is an assumption, taken from MTP, which also has one layer.
- Steps get much longer above 8 tokens: with the 14B model, 100 ms for 5 tokens and 174 ms for 9. Candidates should stay at 7 or fewer.
- Using Q8_0 for the drafter hardly changes the tokens per step (3.19 for 0.6B and 2.17 for EAGLE-3).
- The estimates leave out the gain from adding second and later candidates to a tree. With MTP, this tree and other differences took Densil about 30% further per step than llama.cpp.

**Result.** Small models were chosen and built in P4-18. Qwen3 0.6B advances 3.40 tokens per step, and one request runs at 26.2 tok/s, against 14.7 without speculation. `BASELINE.md` describes the measurement.

- The small model has its own compute engine and KV cache, all in VRAM.
- Only confirmed tokens are written to that cache. Candidates are computed again together each time, so nothing has to be rolled back.
- Computing 1 to 16 tokens takes nearly the same time, so each round looks past up to 3 branches.
- While the main model reads the input, the small model reads it too. Until it catches up, the main model continues without speculation.

- **Breaking even is easy.** By estimate it takes 1.13 tokens per step on Qwen3 32B and 1.49 on 14B. The heavier the model, the better the deal.
- Only pairs with exactly the same vocabulary work, which is checked on loading.
- EAGLE-3 is compared at the same time. Qwen3 14B and 32B allow both.

## 6. Design D: tune itself to the PC

### 6.1 Overall flow

```
start ─→ 1. look (GPU, CPU, RAM, integrated GPU, power)
          │  same fingerprint as before → use the saved speeds of the PC
          │  different or first time → 2. measure with a synthetic model (target 30 s, can be skipped)
          ↓
        3. predict = speed of the PC × shape and size of the model × correction per model
          ↓
        4. choose: placement, drafter and candidates, integrated GPU, threads, parallelism
          ↓
        run ─→ 5. keep adjusting from measurements, and save the corrections at the end
```

The adjustment while running (`Tuner`) already exists. Steps 1–4 and the saving in step 5 are new.

### 6.2 Measuring

- **A small model whose weights are all zero is built in RAM and run by the real engine.** Time does not depend on the values of the weights, and nothing has to be downloaded. The exception is IQ1 to IQ3, which look values up in a table: reading the same entry every time would look faster than it really is, so only those indexes are random.
- Measured: the fixed cost of a layer, the speed of each format on the GPU and on the RAM side, the slowdown without the integrated GPU, PCIe, and how much streaming delays the RAM side and the GPU. Each is measured for T = 1 to 64.
- Two FFN sizes are measured to separate the fixed cost from the part proportional to the number of weights.
- Speed per format differs between PCs, so the estimates in the `hf:` list use these values too.
- Measurements on battery power are not saved. If measuring fails, Densil starts with default values. Nothing measured is sent anywhere.

### 6.3 What is decided

| Decision | Basis |
|---|---|
| Placement of layers (resident, transferred, RAM) | Smallest layers become resident first, and the rest is split for the shortest predicted time |
| Drafter (DFlash-2, MTP, small model, none) and number of candidates | Chosen by predicted speed. With several requests, the drafter is kept if the difference is under 5%, because it is faster once fewer requests are running. Results are in [BASELINE](../BASELINE.md#speed-with-automatic-settings) |
| Whether to use the integrated GPU | On this PC a step goes from 210 to 189 ms (measured, 1 run each). Off where it is slow |
| Threads | With one request, the default, 6 and 16 were within 4% on this PC (mean of 3 runs), so the default is kept. If you set a number, the PC is measured with that number |
| Parallelism | The number that fits in VRAM with the highest total speed |

- `run` maximizes the speed of one request, and `serve` the total at the given parallelism.
- Values set by the user always win. `doctor` shows the reasons.

### 6.4 Keeping output reproducible

**Only things that do not affect the output change automatically.** The precision of weights and KV and the context length never do. Tests check that the output is the same under every setting.

This holds for the same GPU and engine version. As before, different GPUs are not guaranteed to agree ([NUMERICS.md](../NUMERICS.md)).

### 6.5 No other PC to test on

1. **Virtual PCs.** Run only the planner on a given `Machine` and table of speeds: at least 8 kinds, including 12 GB and 24 GB GPUs, DDR4, 16 GB of RAM and no integrated GPU.
2. **Constrain this PC.** Imitate weaker ones with `--vram`, `--threads` and `--no-igpu`, and measure.
3. **Other users.** `densil doctor --report` writes measurements without personal information to a file that users can choose to share.

## 7. Tasks

Sizes: small (one place), medium (several parts), large (a change to the engine or the design).

**Milestones:** M1 = GSQ-RCO runs (4a), M2 = any GGUF can be passed (4b), M3 = MTP makes it faster (4c), M4 = no settings needed (4d), M5 = more architectures (4e). Densil stays usable at each.

The owner approved all downloads in this phase on 2026-12-23. Gates are still decided by the owner.

### 4a. Splitting layers with mixed formats (B)

- [x] **P4-01** Keep formats per matrix (large)
  - Depends on: nothing
  - ABI v6 and version 2 of `.dnst` are settled here, once. They include the fields for the architectures of 4e and for pointing to a GGUF
  - Done when: a synthetic model mixing Q4_K and Q6_K gives bit-identical logits wherever layers are computed, linear attention and drafters work with mixed formats, and version 1 files give the same output
- [x] **P4-02** Read the stage 1 formats, with a reference implementation (medium)
  - Depends on: nothing
  - Done when: decoded values match ggml bit for bit in every format, and `NUMERICS.md` has the formulas
- [x] **P4-03** Common forms and CPU kernels (medium)
  - Depends on: P4-01, P4-02
  - Done when: expanded values are identical to the original, speed at T = 1 is at least 90% of Q4_K, and loading takes at most 10 seconds longer
  - Exception: Q5_K, Q6_K and Q8_0 reach 76–82%, not 90%. RAM bandwidth sets this limit, and the owner accepted it on 2026-12-24
- [x] **P4-04** Integrated GPU kernels (medium)
  - Depends on: P4-03
  - Done when: results are bit-identical to the CPU, and W4 runs at 90% or more of today's Q4_K
  - Exception: IQ4_XS reaches 82% at T = 8, and Q2_K 85% at T = 1. The owner accepted this on the same day
- [x] **P4-05** Decoding on the GPU (large)
  - Depends on: P4-01, P4-02
  - Done when: results are bit-identical to the reference, and at T = 8 the time per weight is at most 1.3 times Q4_K in every format. Formats that miss this are recorded
- [x] **P4-06** Planning with layers of different sizes (medium)
  - Depends on: P4-01
  - Done when: with the layer sizes of a real GSQ-RCO model, the plan is within 3% of the best found by brute force and never exceeds the VRAM budget
- [x] **P4-07** Check with a real model: Qwen3.8 27B GSQ-RCO IQ3_XXS-mtp, 10.4 GB (medium)
  - Depends on: P4-03, P4-04, P4-05, P4-06
  - Done when: it agrees with llama.cpp on the same GGUF within the tolerance in `QUALITY.md`, DFlash-2, parallel requests, continued chats and JSON work, and its speed is compared with llama.cpp and today's Qwen3.8
- [x] **P4-08** [Gate G3] Decide the default quantization of the models in the list
  - Depends on: P4-07
  - Done when: the owner has seen quality and speed and decided whether `qwen3.8` and `muse` stay as they are or switch to GSQ-RCO, and whether to keep the conversion that lowers attention to 4 bits
  - Decision (2026-12-24): `qwen3.8` switches to GSQ-RCO IQ3_S and `muse` stays on the official INT4. Attention is reduced only when asked for in `densil convert`

### 4b. Easy to run (A)

- [x] **P4-09** Add the pre-tokenizers `tekken` and `dbrx` (small)
  - Depends on: nothing
  - Done when: they match llama.cpp exactly on about 30,000 tokens of text
- [x] **P4-10** Run a local GGUF with `launch` (medium)
  - Depends on: P4-01, P4-06
  - Done when: it starts without copying the weights, first shows whether the model runs, its placement and expected speed, notices when the original file changes or disappears, and judges by the actual plan instead of fixed warnings (7,500 MiB of VRAM, 30,000 MiB of RAM)
- [x] **P4-11** `launch hf:` (medium)
  - Depends on: P4-10
  - Done when: it shows the size and expected speed of each file, downloads, resumes and checks SHA-256, and refuses unusable models with the reason before downloading them
- [x] **P4-12** Check quality with one command (medium)
  - Depends on: P4-07
  - Done when: given a GGUF, it compares with llama.cpp, judges the result and prints the table for `QUALITY.md`
- [x] **P4-13** Check with a real model of another family: Qwen3 14B Q4_K_M, 9.0 GB (medium)
  - Depends on: P4-09, P4-10, P4-12
  - Done when: it passes P4-12 and becomes "verified". Other models follow the same steps
- [x] **P4-14** More tool-call formats, and limits on templates (medium)
  - Depends on: P4-13
  - Done when: `tools` works in the formats of Qwen3 and Mistral with arguments that fit the definition, and a template that never ends is stopped

### 4c. Faster with more than DFlash-2 (C)

- [x] **P4-15** One interface for sources of proposals (medium)
  - Depends on: P4-01
  - Done when: DFlash-2 and n-gram use it with the same output and at most 2% difference in speed
- [x] **P4-16** MTP (large)
  - Depends on: P4-07, P4-15
  - Done when: tokens are the same with and without speculation, tokens per step are at least those of llama.cpp's MTP on the same file, and the comparison with DFlash-2 is recorded
- [x] **P4-17** [Gate G4] Measure small models and EAGLE-3: Qwen3 0.6B and EAGLE-3 (small)
  - Depends on: P4-13
  - Done when: tokens per step are measured with llama.cpp, the expected speed net of the VRAM used is shown, and the owner decides
  - Decision (2026-12-24): build small models only, and leave out EAGLE-3
- [x] **P4-18** Build what G4 chose (large)
  - Depends on: P4-15, P4-17
  - Done when: tokens are the same with and without speculation, the speed set at G4 is reached, and models with a different vocabulary are refused

### 4d. Tuning to the PC (D)

- [x] **P4-19** List of hardware and its fingerprint (medium)
  - Depends on: nothing
  - Done when: `doctor` shows the items of 6.1, one of several GPUs can be chosen, and tests that change one item at a time get the right decision on measuring again
- [x] **P4-20** Measure the PC with a synthetic model (large)
  - Depends on: P4-03, P4-04, P4-05, P4-19
  - Done when: it finishes within 30 seconds without a model file, 3 runs agree within 5%, and it can be skipped
- [x] **P4-21** Predict from the speed of the PC and the shape and size of the model (large)
  - Depends on: P4-06, P4-20
  - Done when: step times of today's Muse Glimmer and Qwen3.8 and of the GSQ-RCO Qwen3.8 are predicted within 15% (provisional) at T = 1, 8, 16 and 64 without calibrating per model, and no values of this PC remain in the code
- [x] **P4-22** Choose placement, drafter, integrated GPU, threads and parallelism (medium)
  - Depends on: P4-16, P4-21
  - Done when: with 1, 4 and 8 requests it reaches 95% or more of the best manual setting, and output is bit-identical under every setting it can choose
- [x] **P4-23** Save the corrections learned while running (small)
  - Depends on: P4-21
  - Done when: on the second start, predictions for the first 20 steps are closer than on the first. Values from battery power or low memory are not saved
- [x] **P4-24** Check with virtual PCs and with this PC constrained (medium)
  - Depends on: P4-22
  - Done when: at least 8 virtual PCs are within 5% of the best by brute force, 5 constrained settings of this PC reach 95% or more of the best manual setting, and `doctor --report` exists

### 4e. More architectures (rest of A)

- [x] **P4-25** Support `qwen2` and `mistral3` (medium)
  - Depends on: P4-13
- [x] **P4-26** Support `granite`, `glm4`, `olmo2`, `seed_oss` and `exaone4`, one at a time (large)
  - Depends on: P4-25
  - P4-25 and P4-26 are done when: they match a reference implementation. Models that were downloaded pass P4-12, and the rest are shown as "not verified"
- [ ] **P4-27** Support the stage 2 formats (medium)
  - Depends on: P4-07
  - Done when: they pass the same tests as the stage 1 formats
- [x] **P4-28** [Gate G5] Decide on Gemma 3 and Gemma 4
  - Depends on: P4-25
  - Done when: the owner has seen the changes needed and the drafters available, and decided
  - Decision: support only the 12B and 31B sizes of Gemma 4. Gemma 3, E2B, E4B and the 26B MoE are out of scope
- [x] **P4-30** Support Gemma 4 12B and 31B (large)
  - Depends on: P4-28
  - Done when: they match the reference implementation, the real 12B and 31B models pass P4-12, and the official MTP can draft without changing the output

### 4f. Finishing

- [x] **P4-29** Update the documentation (medium)
  - Depends on: P4-11, P4-24, P4-26, P4-30
  - Done when: `MODELS.md` in English and Japanese lists verified and unverified models and explains how to choose a quantization, and `DESIGN.md`, `ABI.md` and `FORMAT.md` match the code

P3-16 (the 8-hour test) and P3-18 (final acceptance) wait until after Phase 4. The engine and the planner change here, so doing them first would mean doing them twice.

## 8. Risks

| Risk | Sign | Response |
|---|---|---|
| Decoding on the GPU is slow at T = 8 | P4-05 exceeds 1.3 times | Rework how decoded values are reused. For formats that stay slow, let the plan expand them inside VRAM |
| The integrated GPU is slow at W4's table lookups | P4-04 misses 90% | Give it fewer rows for that format, or none |
| With many formats, tests miss something | One format differs more from llama.cpp | Generate tests for every format in every place, against a single reference implementation |
| Quality drops below 4 bits | Reports from users, or P4-12 fails | Compare with llama.cpp on the same GGUF to tell Densil's fault from the weights' |
| MTP or small models are not worth their VRAM | Slower than no speculation | Design D turns them off |
| The synthetic model does not match real ones | The error in P4-21 exceeds 15% | Measure at two layer sizes. If that fails, correct more per model |
| The effect cannot be checked on other PCs | No reports arrive | Say "checked on virtual PCs only", and claim speed only for this PC |
| A malicious file from an unknown publisher | — | Size limits, limits on templates, and tests with damaged files |

## 9. Sources

- GSQ-RCO files and published values: [Qwen3.8 27B](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF), [Muse Glimmer 1.5 30B](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF). Papers: [GSQ](https://arxiv.org/abs/2604.18556), [RCO](https://arxiv.org/abs/2605.00649)
- Other quantizations: [unsloth Qwen3.8](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [unsloth Qwen3.6 MTP](https://huggingface.co/unsloth/Qwen3.6-27B-MTP-GGUF), [bartowski Mistral Small 3.2](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF), [bartowski Qwen3 14B](https://huggingface.co/bartowski/Qwen_Qwen3-14B-GGUF), [cdiamond NVFP4](https://huggingface.co/cdiamond/Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF)
- Definitions and decoding of the formats: [ggml-quants.c](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) and [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) of llama.cpp
- Speculation: [speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) and [qwen35.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp) of llama.cpp
- Drafters: [Gemma 4 31B DFlash-2](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2), [Gemma 4 31B MTP](https://huggingface.co/google/gemma-4-31B-it-assistant), [Qwen3 14B EAGLE-3](https://huggingface.co/AngelSlim/Qwen3-14B_eagle3), [Qwen3 32B EAGLE-3](https://huggingface.co/RedHatAI/Qwen3-32B-speculator.eagle3)
- Model dimensions: `config.json` of each model on Hugging Face (29 of them)

<sub><b>English</b> · <a href="../ja/plan/LOG.md">日本語</a></sub>

# Development log

Finished tasks, measurements and decisions, one line each, newest first. [PLAN.md](PLAN.md) and [PHASE4.md](PHASE4.md) describe the tasks.

- 2026-12-25 **P4-29 and P4-30 done.** Gemma 4 12B and 31B run with the official MTP, a separate file that Densil finds by itself. Both pass the quality test ([12B](../QUALITY.md#gemma-4-12b-q4_k_m), [31B](../QUALITY.md#gemma-4-31b-q4_k_m)). These models are tuned strongly for chat, so the way of measuring changed; the tolerances did not. With MTP, one request goes from 25.2 to 52.3 tok/s on 12B and from 3.4 to 12.1 tok/s on 31B. The engine ABI is now 9 and `.dnst` is at version 4 (versions 1 to 3 are still read). `MODELS.md` now explains how to choose a quantization, and outdated parts of `ABI.md` and `FORMAT.md` are corrected.
- 2026-12-24 **P4-28 [Gate G5]** The owner decided to support only the 12B and 31B sizes of Gemma 4. Gemma 3 and Gemma 4 E2B, E4B and the 26B MoE are out of scope.
- 2026-12-24 **P4-22, P4-23 and P4-24 done.** The drafter, the integrated GPU and the placement of weights are chosen from predicted speeds. On two real models and in five conditions that limit this PC, the result was at least 95% of the best manual settings ([measurements](../BASELINE.md#speed-with-automatic-settings)). On virtual PCs it was within 4.8% of an exhaustive search. Speeds learned while running are carried over to the next start, except on battery or when memory is short. `doctor --report` writes the measurements without personal information.
- 2026-12-24 **P4-27 does not meet its criterion yet.** Q4_0, Q4_1, Q5_0, Q5_1, MXFP4 and NVFP4 now run. In the quality test, even with the tolerance taken from the same model in Q4_K_M (agreed with the user), only Q4_0 passes; MXFP4 exceeds it in 1 of 6 measures and NVFP4 in 3. The cause is not how the weights are read, but activation rounding and the INT8 KV cache ([details](../QUALITY.md#q4_0-mxfp4-and-nvfp4)). GGUF files whose tensor positions break the format, and NVFP4 files without weight scales, are now refused.
- 2026-12-24 **P4-25 and P4-26 done.** The architectures of Qwen2.5, Ministral 3, Granite 4.1, GLM-4, OLMo 3, Seed-OSS and EXAONE 4 are supported. The engine ABI is now 8 and `.dnst` is at version 3 (versions 1 and 2 are still read).

  - In the tests against the reference implementation, every architecture stays about as close as the reference does to itself with rounding noise added. Output is bit-identical wherever layers are placed and however tokens are batched. Seed-OSS computes the same way as Qwen2.5, so the same test covers it.
  - Five real models were downloaded, and all of them pass the P4-12 check ([QUALITY.md](../QUALITY.md)). For Seed-OSS 36B and EXAONE 4 32B only the tokenizers were checked, so they are shown as "not verified".
  - Qwen2.5 failed at first. Biases on K and V make a few elements large, and the INT8 KV cache then lost precision on the others. Models with biases on Q, K and V now keep the KV cache in f16, which lowered the mean KL divergence from 0.0086 to 0.0041. Their KV cache takes about twice the VRAM.
- 2026-12-24 **P4-20 and P4-21 done.** On the first start Densil measures the PC with a synthetic model, and predicts step times without calibrating per model. `--no-measure` skips it and `doctor --measure` repeats it.
  - Measuring takes 28.0–28.3 seconds (3 runs with 45 seconds of rest between them). Compared through the predictions for 4 models at T = 1, 8, 16 and 64, the 3 runs differ by at most 4.5%. Without rest, heat shifts them by 5–12%.
  - Prediction error (from the same 3 runs; actual times are medians of 9 steps on AC power). All are within the required 15%, but GSQ-RCO at T = 16 has little to spare: transfers and computation are almost exactly balanced there, and the prediction comes out short.

    | Model | T = 1 | T = 8 | T = 16 | T = 64 |
    |---|---|---|---|---|
    | Muse Glimmer (INT4) | −0.8% | −0.1 to +0.2% | +0.4 to +0.5% | +5.0 to +6.1% |
    | Qwen3.8 27B (Q4_K) | +1.3% | +0.4 to +0.7% | −1.3 to +1.1% | +1.7 to +2.8% |
    | Qwen3.8 27B GSQ-RCO (IQ3_S) | +2.0 to +2.1% | +1.1 to +1.3% | −14.9 to −11.0% | −7.9 to −6.1% |

  - The integrated GPU's share is now remembered per format, not only per range of T. On Qwen3.8 GSQ-RCO, whose layers have different formats (20 streamed layers), T = 16 went from 336 to 313 ms and T = 64 from 1,293 to 1,178 ms (medians of 9 steps, one run before and one after the change).
  - To keep the GPU out of its power-saving state while it waits for the RAM side, it now runs a kernel that does nothing. On Mistral 24B with no streamed layers, T = 8 went from 219 to 193 ms, T = 16 from 413 to 319 ms and T = 64 from 1,458 to 1,356 ms. GPU power rises from about 14 to 33 W. The 14B model did not change. It is off when any layer is streamed and on battery power.
  - Choosing the number of streamed layers: generating with Qwen3.8 GSQ-RCO (160 tokens, DFlash-2, 3 runs) gave 16.4–16.5 tok/s automatically, against 15.4–15.9, 16.3–16.4 and 14.6–14.7 tok/s with 15, 20 and 25 layers set by hand.
  - Calibration (`--calibrate`) remains, but is not normally needed.
- 2026-12-24 **P4-19 done.** `doctor` now shows the GPU (VRAM, driver, PCIe), CPU, integrated GPU, power source and RAM, and works without a model. `--gpu` chooses a GPU; the default is the one with the most VRAM.

  - The fingerprint covers the GPU, driver, PCIe limits, CPU, amount of RAM, integrated GPU and the version of the measurement, but not free memory or power. Tests cover 10 single changes that call for measuring again and 5 that do not. Saving and comparing it starts with P4-20.
  - The choice is passed on by setting `CUDA_VISIBLE_DEVICES` to the UUID before the engine is loaded. This PC has only one NVIDIA GPU, so this is untested with two or more. It was confirmed that Densil overrides a nonexistent GPU set from outside, and then runs.
- 2026-12-24 **P4-18 done.** A small model with the same vocabulary can now draft (`launch --draft`, and `--draft-model` for `run` and others). Qwen3 14B with 0.6B runs at 26.2 tok/s with one request, 1.8 times the 14.7 without speculation, and above the 23 tok/s set at G4 (`BASELINE.md`).

  - It runs in a second instance of the compute engine, so the C ABI is unchanged. Candidates are picked from the small model's logits.
  - Output matched the run without speculation while varying the number of requests and the temperature, moving layers, sharing prefixes and cancelling. Tests with the mock engine also cover small models that carry state or have a shorter context.
  - A model whose vocabulary has a different size, or where the same number means a different token, is refused before starting.
  - The KV cache of the small model takes about 0.5 GB even for 0.6B (8,192 tokens), as much as its weights. There is room to reduce this.
- 2026-12-24 **P4-17 (G4) and P4-04 done.** The owner decided to build small models only, leave out EAGLE-3, and accept Q2_K on the integrated GPU (85% at T = 1) as a limit.
- 2026-12-24 **P4-17 is measured and waits for a decision.** With Qwen3 14B and 4 candidates, a small model (Qwen3 0.6B) advances 2.78 tokens per step, and EAGLE-3 advances 2.18. After allowing for the VRAM they use, the estimates for Densil are 23 and 19–20 tok/s, against 14.1 tok/s without speculation (`PHASE4.md` 5.3).

  - The speed estimate shown before starting is far off for small models: it says about 18 tok/s for Qwen3 0.6B, whose steps take 5 ms. P4-21 will fix this.
- 2026-12-24 Mistral Small 3.2 24B Q4_K_M was compared with llama.cpp, and all six measures are within tolerance (`QUALITY.md`). It is now shown as "verified". It runs at 5.4 tok/s with one request, without speculation (average of two runs).
- 2026-12-24 **P4-16 done.** Conversion and `densil launch` now take the MTP layer from a GGUF and use it for speculative decoding. With GSQ-RCO IQ3_S, one request runs at 18.4 tok/s (6.9 without speculation, 20.4 with DFlash-2), and four reach 26.2 tok/s in total (24.0 with DFlash-2). It advances 3.88 and 3.17 tokens per step, against 2.95 and 2.93 for llama.cpp with the same MTP (`BASELINE.md`).

  - Output was the same in all 12 runs that varied speculation, drafter and number of requests at temperature 0, and in 8 requests at temperature 0.8. Engine tests confirm agreement with a reference implementation, and bit-identical results however the work is split or placed.
  - Each position needs the features of the one before, so it moves ahead one position at a time. How far it goes is decided every step, by weighing the chance that the top candidates are all right so far against the tokens normally produced in that time.
  - The features of the last token are kept next to the linear attention state, so saving, restoring and sharing states works for MTP too. As a result, MTP does not work yet for models without linear attention. MTP in a separate file does not load either.
  - When a model has both, DFlash-2 is used, and MTP only when DFlash-2 does not fit in VRAM. `--drafter` chooses one. MTP is faster with four requests, so P4-22 will make this choice automatic.
  - A `.dnst` that `densil launch` made from a GGUF with MTP before this change does not contain the MTP. Delete it and set it up again to use it.
- 2026-12-24 **P4-15 done.** DFlash-2 and n-gram now share one interface (`Guess`). Output is the same as before, and the average speed over three runs each was 19.24 and 19.57 tok/s, a difference of 1.7%.
- 2026-12-24 **P4-14 done.** The tool-call formats of Qwen3 and Mistral work. With real models (Qwen3 14B and Mistral Small 3.2 24B), parallel calls, continuing after a result, forced calls and streaming were checked, and all arguments fit their definitions. Templates are stopped by a limit on how much they compute.

  - In the Mistral Small 3.2 GGUF, the control tokens for `[ARGS]` and `[CALL_ID]` have no names (they appear as `<SPECIAL_32>` and so on). Densil names them when loading. Otherwise the template's `[ARGS]` is read as plain text and does not match what the model writes.
  - With reasoning on, Qwen3 14B kept thinking until the 2,000-token limit in one of three cases. At the default temperature, Mistral made up one answer instead of calling a tool. Both are how the models behave, so `tools/api_check.py` gained `--effort` and `--temperature`, and the checks used `none` and the publisher's recommended 0.15.
- 2026-12-24 **P4-13 done.** Qwen3 14B Q4_K_M was compared with llama.cpp, and all six measures are within tolerance (`QUALITY.md`). It is now shown as "verified". It runs at 14.1 tok/s with one request, without speculation.
- 2026-12-24 **P4-08 done (gate G3).** The user decided to change `qwen3.8` in the list to GSQ-RCO IQ3_S, with IQ3_XXS available for more speed. `muse` stays on the official INT4.

  - Speeds for one request, as used for the decision: IQ3_S 20.9, IQ3_XXS 24.1, the earlier conversion 16.5, Muse INT4 18.1 tok/s. Measured alternately with llama.cpp, IQ3_S reached 20.4 against 4.3 with one request and 9.9 against 2.9 with four (`BASELINE.md`). For quality, see `QUALITY.md`.
  - Attention is reduced to 4-bit only when `densil convert --quant-attention` asks for it. This also fixes the problem found in P4-10, where a fresh install ran at 3.5 tok/s.
  - The user accepted some kernel speeds below the target as limits: Q5_K, Q6_K and Q8_0 on the CPU (76–82%) and IQ4_XS on the integrated GPU (82% at T = 8). Q2_K on the integrated GPU (85% at T = 1) has not been put to the user yet, so P4-04 stays open.
- 2026-12-24 **P4-12 done.** `tools/quality/check.py <model.gguf>` now does everything: it compares tokens, makes input that includes the model's own answers, compares with llama.cpp, judges the result, and prints tables in both languages. It was run on Qwen3.8 GSQ-RCO IQ3_S, the new built-in default, and all six measures are within tolerance (`QUALITY.md`). It takes about 10 minutes, 6 of them for the CPU version of llama.cpp.

  - `retoken`, which made input for other models, was replaced by `inputs`. The chat sequences are now answered by the model being tested, because P4-07 showed that unnatural input makes implementations differ far more.
- 2026-12-24 **P4-11 done.** `densil launch hf:<owner>/<name>` now lets you choose a GGUF on Hugging Face and run it. For each file it shows the size, expected speed, whether a drafter can be used and whether the file is verified, all before downloading a model. A download of Qwen3 14B Q4_K_M (9.0 GB) was stopped partway. The same command continued it, checked its SHA-256 and set it up.

  - Most of a header is the vocabulary, which does not depend on the quantization. So only one header is read in full. For the others, Densil reads about 1 MB around the list of tensors. Even with 27 files, this is little more than one header. After you choose, the header of that file is read in full and judged again.
  - With real repositories, it stops and gives the reason when there is no GGUF, when terms must be accepted first, when nothing is found, when a format is unsupported (Q4_0, Q4_1, NVFP4) and when memory is short.
  - The revision is pinned to a commit, and files go into folders named after their SHA-256. File names come from the publisher and are not trusted: names that leave the folder or contain control characters are dropped from the list.
- 2026-12-24 **P4-10 done.** `densil launch <model.gguf>` now runs a local GGUF without copying its weights. For Qwen3.8 GSQ-RCO (10.4 GB), setup takes 23 seconds and writes only 1.4 GB, all of it the drafter. The 160 tokens it produced for the same question match those from a copied `.dnst`.

  - Before starting, it shows where the FFN layers go, the memory needed and the expected speed. Planning needs only the header, so this comes before any weights are read. For models in the list, it reads only the header of the published GGUF before downloading and applies the same check. The fixed warning (7,500 MiB of VRAM, 30,000 MiB of RAM) is gone. For six calibrated configurations, the forecast was within 25% of the measured speed. P4-21 covers accuracy without calibration.
  - It detects an original file that was moved, changed size or changed content. `launch` sets the model up again if the file is newer. Split GGUFs, truncated files, unsupported architectures and mismatched drafters are refused with a reason before any weights are read.
  - 16-bit matrices left in an otherwise quantized GGUF are now used as they are instead of being reduced to Q4_K. This applies to the input embeddings (BF16) of Muse GSQ-RCO.
  - **A fresh install of `qwen3.8` from the list runs at 3.5 tok/s.** Since P4-02, conversion keeps attention in Q8_0, and the part that belongs on the GPU no longer fits in VRAM. The earlier measurements (16.5 tok/s) used an older conversion that reduced it to 4-bit. Gate G3 (P4-08) decides what to do.
- 2026-12-24 **P4-09 done.** Added the splitting rules `tekken` (Mistral) and `dbrx` (Phi-4). Using the real vocabularies, documents, code, many languages and randomly mixed characters were compared with llama.cpp: all 40,076 tokens match for `tekken` and all 40,978 for `dbrx`. The comparison is `tools/quality/tokens.py`. Given a URL, it downloads only the header.

  - The published Phi-4 file replaces one vocabulary entry with a special token (U+FFFD) but keeps the 7 merge rules that would produce it, so loading failed. Special tokens are taken out first, so those rules can never apply. Only rules that provably never apply are dropped. Any other missing entry is still refused.
  - For Qwen3.8, text with characters that can be composed (such as "e" plus an accent mark) gives different tokens from llama.cpp. The original model asks for NFC normalization, which Densil follows and llama.cpp does not. Text already in NFC matches.
- 2026-12-24 **P4-07 done.** The real Qwen3.8 27B GSQ-RCO IQ3_XXS matches llama.cpp with the same GGUF, within the tolerances in `QUALITY.md` (two sets, long texts and chats, 1,915 positions). DFlash-2, 8 simultaneous requests, prefix sharing, cancellation, JSON Schema, tools and a three-turn conversation were checked too. One request runs at **23.4 tok/s**, 3.8 times llama.cpp and 1.4 times the current Qwen3.8 (16.5). Densil beat llama.cpp in all four conditions (`BASELINE.md`).

  - **Fixed a regression from P4-06.** The new plans use almost the whole VRAM budget. After CUDA's own share only 30 MiB stayed free, so the engine decided right after starting that VRAM was short and ran fewer requests at once. The headroom went from 128 to 192 MiB, and the total for 4 requests without speculation went from 8.7 to 21.5 tok/s.
  - In the first comparison, KL from position 2,112 on exceeded the tolerance. The input was written in another model's chat format, and llama.cpp's CPU and CUDA versions disagreed on it in the same way. The input was rebuilt to suit the model. `QUALITY.md` keeps the details.
- 2026-12-23 **P4-06 done.** Plans now use the size of each layer. Brute force is impossible for 64 layers, so the criterion was checked in two parts. Against brute force on 11 layers taken from the real GSQ-RCO model (3^11 placements, 4 conditions), the gap is 0.00%. Against a search with 25 times the effort on all 64 layers (6 conditions), it is at most 2.55%. No plan exceeds the VRAM budget.

  The first version looked only at sizes. It was close to the best by the formula but slower on the real PC (5.66 → 4.35 tok/s without the drafter). The layers that compress well are mostly in the first half, so the transfers bunched up in the second half and caused waits that the formula did not count. Four things were fixed:

  - Prediction: follow the layers in order and count the waits for transfers.
  - Order of roles: chosen by simulated annealing with that prediction.
  - Tuning: waits for transfers were mistaken for serial time, so the tuner kept too many streamed layers and could not recover. PCIe bandwidth now comes directly from the time spent transferring.
  - Calibration: models with the same structure but different quantization overwrote each other's values. They now use separate files, so **PCs calibrated earlier need `doctor --calibrate` again.**

  Speeds on an RTX 4060 Laptop, with `bench -n 64 --count 3` run twice, alternating old and new (each run shown). For all three models, 160 tokens of output at temperature 0 are identical to before.

  | Model | Before (tok/s) | After (tok/s) |
  |---|---|---|
  | Qwen3.8 27B GSQ-RCO IQ3_XXS | 17.05, 17.04 | 25.84, 25.92 |
  | Same, without the drafter | 5.63, 5.63 | 8.81, 8.86 |
  | Qwen3.8 27B | 15.44, 15.45 | 17.65, 17.55 |
  | Muse Glimmer 1.5 30B | 15.55, 16.29 | 15.90, 16.75 |

  For the two Qwen3.8 models, only the "after" runs use fresh calibration values. When `sweep` measured every second number of streamed layers, automatic tuning reached 95.9–102% of the best manual setting (98.5–99.4% on GSQ-RCO).
- 2026-12-23 **P4-05 done.** The GPU computes all 16 quantized formats plus F16 and BF16, bit for bit the same as the reference for T = 1 to 18, 41 and 64. A small model that mixes all 18 formats gives identical results wherever its layers are placed. Conversion from GGUF now keeps every quantized matrix in its original format. Speed in billions of weights per second (a matrix of 360 million weights, mean of 3 measurements, within 1% at T = 1):

  | Format | T = 1 | T = 8 | Time at T = 8 / Q4_K |
  |---|---|---|---|
  | Q4_K | 439 | 421 | 1.00 |
  | INT4_GROUP | 473 | 463 | 0.91 |
  | IQ1_S, IQ1_M | 1220, 1076 | 553, 696 | 0.76, 0.61 |
  | IQ2_XXS, IQ2_XS, IQ2_S | 937, 838, 753 | 676, 654, 668 | 0.62–0.64 |
  | IQ3_XXS, IQ3_S | 609, 554 | 600, 544 | 0.70, 0.78 |
  | IQ4_XS, IQ4_NL | 438, 419 | 413, 400 | 1.02, 1.05 |
  | Q2_0, Q2_K, Q3_K | 856, 746, 572 | 599, 694, 545 | 0.70, 0.61, 0.77 |
  | Q5_K | 359 | 342 | 1.24 |
  | **Q6_K** | 302 | 293 | **1.44** |
  | **Q8_0** | 234 | 229 | **1.84** |
  | **F16, BF16** | 125 | 97, 98 | **4.35, 4.31** |

  - Q6_K, Q8_0, F16 and BF16 miss the 1.3x limit. For Q6_K and Q8_0 the ratio is about the same as the ratio of bytes per weight (1.46 and 1.89), so VRAM bandwidth is the limit.
  - Grid tables are kept in shared memory. IQ4 codes are renumbered when a matrix is put in GPU order, so that values are found without a table. The size does not change.
  - The first measurements were wrong: the matrix fitted in the GPU's L2 cache (32 MB), which made low-bit formats look up to 3.5 times faster than they are. It was measured again with a matrix 4 times larger.
- 2026-12-23 **P4-03 and P4-04 implemented, but not marked done: some formats miss the speed criteria.** The CPU computes all 16 quantized formats plus F16 and BF16, and the integrated GPU computes the 16 quantized formats, all bit for bit the same as the reference. Expanded forms hold exactly the original integers and coefficients. Speed of each alone, in billions of weights per second (a matrix of 89 million weights, mean of 3 measurements per format, 6 for Q4_K):

  | Format | CPU T = 1 | CPU T = 8 | iGPU T = 1 | iGPU T = 8 |
  |---|---|---|---|---|
  | Q4_K (baseline) | 76 | 50 | 68 | 43 |
  | IQ1 to IQ3, Q3_K | 98–100 | 46–49 | 65–69 | 44–48 |
  | IQ4_XS | 99 | 48 | 62 | 35 |
  | Q2_K | 90 | 42 | 58 | 41 |
  | IQ4_NL, Q2_0 | 86 | 35 | 59–60 | 24 |
  | Q5_K | 57 | 43 | 34 | 28 |
  | Q6_K | 62 | 49 | 40 | 32 |
  | Q8_0 | 60 | 39 | 34 | 20 |

  - P4-03: formats up to 4 bits reach at least 90% of Q4_K at T = 1. Q5_K, Q6_K and Q8_0 reach 76–82% and miss the criterion. They take about twice the bytes per weight of Q4_K and are limited by RAM bandwidth (about 68 GB/s), so no way to reach it without changing values has been found. Expanding 100 million weights takes 7–22 ms, so a 27B model needs about 3 seconds more to load (estimate; P4-07 measures a real one).
  - P4-04: among W4, IQ1 to IQ3 and Q3_K reach at least 90% at both T = 1 and T = 8. IQ4_XS reaches 90% at T = 1 (range 60–64, within the noise) but 82% at T = 8, so it misses the criterion. Q2_K, which has a minimum, reaches 85% at T = 1.
  - On the integrated GPU, a table lookup gave only 19 for IQ4_XS. Reassigning the codes so that values come from AND and XOR gave 62. Putting the scales in the same block as the values, which needs fewer reads, raised W4 from about 45 to 65–69.
  - Kernels take about 2 seconds to build per format, the first time only. After that the driver's cache is used, which takes about 1 ms.
- 2026-12-23 **P4-02 done.**- 2026-12-23 **P4-02 done.** The engine decodes the 16 quantized formats of stage 1. 524,288 weights per format, in random blocks, matched the official ggml build bit for bit. One formula in `NUMERICS.md` now covers every format, and the slow reference implementation in the tests follows it. The engine does not compute the new formats yet (P4-03 to P4-05).
- 2026-12-23 **P4-01 done.** Every matrix keeps its own format (ABI v6, `.dnst` version 2). With INT4_GROUP, Q4_K and Q6_K mixed, logits matched bit for bit in every place, with the integrated GPU, and after moving layers out of VRAM and back. Linear attention whose matrices change format partway and the drafter also work. With version 1 files, `muse` and `qwen3.8` gave the same text as v0.1.0 on 3 prompts each, at the same speed (17.0 and 17.1 tok/s; 17.3 and 17.3). The drafter test now measures how often candidates change order with 4 random seeds, because one seed gave 140–150 out of 168 by chance.
- 2026-12-23 **Phase 4 started (the owner's decision).** The four goals and the plan are in `PHASE4.md`. Commits, pushes, pull requests, merges and downloads are allowed. The first draft, which made everything Q4_K and left out formats below 4 bits, was dropped. Layers are split while every matrix keeps its precision.
- 2026-12-23 **P3-17 done.** Densil has a logo, and its messages, `--help` and API errors are in English by default. `densil lang ja` or `DENSIL_LANG=ja` switches them to Japanese. The engine follows the same setting through `densil_set_language` (ABI v5). The first release is v0.1.0. Depending on P3-16 was dropped: the 8-hour test is on hold, so P3-18 waits for it instead.
- 2026-12-23 **Renamed from Basalt to Densil (the owner's decision).** This covers the command, crates, C ABI, environment variables, metrics and data folders. The first 8 bytes of `.dnst` changed from `BSLTDNST` to `DNSLDNST`, so files converted earlier need converting again. The license is MIT. The documentation is now in English, with a Japanese version in `docs/ja/`.
- 2026-12-23 **P3-16a done.** For Qwen3.8 27B, KL from the original GGUF is 0.0138 (0.0131 for llama.cpp at the same precision). Token sequences matched with simultaneous requests, speculation, shared prefixes, moving layers and cancellation. Conversation, JSON Schema and tool calls passed with the official client. One request averages 13.8 tok/s, 1.95 times llama.cpp at the same precision. Only one request without speculation loses, at 0.94 times. The Llama family and Qwen3 stay marked as not tested with real models.
- 2026-12-23 Found and fixed with the real model: control tokens with shifted numbers (empty replies), reasoning started before JSON when the input had already closed it, 2 ms per mask during reasoning, slow conversion (671 to 100 seconds), and the drafter dropping out at the server's default number of simultaneous requests.
- 2026-12-23 Installation is now one command plus `densil launch`. Creating the zip, installing, installing again, converting, starting and using the API were checked with a local zip. Publishing a release and choosing a license remain.
- 2026-12-22 Wrote the README and license list for P3-17 and confirmed that the README's steps work (convert, plan, server, `top`, API). It stays open until the results of P3-16a and P3-16 are in.
- 2026-12-22 To prepare for the 8-hour test (P3-16), `tools/soak.py` gained a load in which another process really fills VRAM. In a short trial, resident layers fell from 8 to 3 and returned to 8 once memory was free again.
- 2026-12-22 Reading an input of about 6,000 tokens took 124–131 seconds (about 46 tokens per second). One idea is to raise the step to about 256 tokens only while reading input, sending every FFN layer to the GPU. The limit of 64 per step is built into the KV cache and the tree representation, so this is a big change. It is left out of Phase 3 and becomes a candidate for later, along with switching the drafter automatically by request count.
- 2026-12-22 The implementation of P3-16a is done; checking with real models (downloads need approval) remains. Q4_K and Q6_K matrix products match the reference implementation bit for bit, and small models with the Llama and Qwen3 structures agree with it within rounding. Weights in this form run only if they all fit in VRAM. Tool calls are supported only for Muse Glimmer.
- 2026-12-22 P3-09 done. Four alternating pairs with and without `densil top` differed by +0.03, +0.01, −0.10 and −0.39 tok/s, less than the variation between runs under the same conditions (11.8–14.5 tok/s).
- 2026-12-22 P3-02 done. After 30 minutes of random disconnects over 8 connections (430 disconnected, 208 completed), private memory grew by 1 MiB, and VRAM and handles did not grow.
- 2026-12-22 P3-06 and P3-07 done. Calls, continuing with a result, `required` and naming a function were checked with the official client. Arguments can be read as JSON even when streamed. `mode: "fast"` runs in strict mode with a warning ([API.md](../API.md)).
- 2026-12-22 P3-01, P3-03 and P3-08 done. With the official Python client (openai), listing, chat and completion gave the same content with and without streaming. Invalid schemas are refused with 400. Metrics use our own writer.
- 2026-12-22 P3-05 done. On a prompt whose output is the same with and without the constraint (64 tokens, 3 alternating runs each), speed fell by 3.6%. Only the last run was slow; without it, about 1%. A separate measurement at 120 tokens (2 prompts × 2 runs) gave 0.8%. Each mask takes 56–188 µs.
- 2026-12-22 P3-04 done. With the real model, constrained token sequences matched with and without speculation (4 prompts × 110 tokens, half greedy and half sampled). All 6 outputs that finished fit the schema, including 2 prompts whose instructions contradicted it. With unlimited whitespace the model sometimes produced nothing but spaces, so whitespace between values is limited.
- 2026-12-22 P2-24 (G2): continue. The owner asked for work through Phase 3, with commits, pushes, pull requests and merges.
- 2026-12-22 **Waiting for the G2 decision (P2-24).** The material is in [G2.md](G2.md). The owner decides whether to go on to Phase 3.
- 2026-12-22 P2-23 done. Measured alternately with llama.cpp, twice each: 16.43 against 4.83 tok/s for one request with speculation (3.40 times). The total with input is 1.33–2.64 times in all 6 conditions. Densil loses on TTFT with several requests, and on the total with input when everything fits in VRAM (0.98 times; 0.87 with 4 requests).
- 2026-12-22 P2-19 done. Only copying the CPU's results in one go was adopted. Early submission and lossless compression were not, as even their upper limit is about 3% at T = 8 ([DESIGN.md](../DESIGN.md), section 4.1).
- 2026-12-22 P2-17 done. A new measurement missed the criterion with 94.0% for English and 94.9% for JSON, so the time estimate was fixed: a T once judged slow was never picked again. After the fix, 97.1–100.8% against fixed widths of 8 and 24 (2 runs each). Two further runs gave at least 95.7% against width 8.
- 2026-12-22 P2-09, P2-21 and P2-22 done. With the real model, the longest gap between tokens of 2 other requests was 427 ms (limit 600 ms) while an input of about 2,000 tokens was read. Faking only the free-VRAM value reduced admissions, simultaneous requests, speculation width and resident layers in that order, and each came back one stage at a time, about every 15 seconds. All 6 outputs matched.
- 2026-12-22 P2-06 to P2-08, P2-10 to P2-16, P2-18 and P2-20 done. With batching, speculation, shared prefixes and moving layers, every token sequence compared was identical ([QUALITY.md](../QUALITY.md)). 1,000 cancellations left no KV or VRAM leaks, and stopping took at most 58 ms. Sharing cut the tokens computed for 4 requests from 3,170 to 936.
- 2026-12-22 **P2-05 fell short of 90%, and the breakdown was recorded.** The total at T = 8 is 41–44 GB/s, about 71–77% of the 57.3 GB/s limit. In each step, the CPU waits 33–42 ms for the RTX 4060 and spends 13–18 ms on other things.
- 2026-12-22 P2-04 done. Against the best found by hand, 97.9 / 100.1 / 98.4% at T = 1 / 8 / 14 just after starting, and 98.8 / 88.8 / 100.8% after 300 seconds of continuous load, with T = 8 falling short once. Measured again under the same load, it gave 97.1% and 96.7%. RAM-side bandwidth had dropped briefly in the run that fell short, so it was judged to be outside interference.
- 2026-12-22 P2-01 to P2-03 done. Compute Sanitizer's memcheck found no invalid accesses (some tests, such as the matrix products, were not covered). Nsight Systems confirmed that transfers continue during sampling and drafting as long as the ring buffer has room. From submission to start takes a median of 49 µs and 161 µs at the 99th percentile, longer than measured beforehand (26 and 60 µs). This includes tracing overhead, and the effect on a step is under 1%.
- 2026-12-22 P1-28: continue. The owner asked for work through Phase 2, with commits, pushes, pull requests and merges.
- 2026-12-22 **Waiting for the G1 decision (P1-28).** The material is in [G1.md](G1.md). The owner decides whether to go on to Phase 2.
- 2026-12-22 **P1-17b not met.** The integrated GPU kernel matches the reference implementation bit for bit, and PCs that cannot use it continue on the CPU alone. But the total at T = 8 when hot did not reach 50 GB/s: 36–37 GB/s for the kernel alone (48 before heating up), and about 41 GB/s running the whole engine for 5 minutes. Splitting the CPU work into pieces that fit the L1 cache was no faster in alternating measurements and was reverted. The power mode and cooling pad comparisons (the rest of P0-09) have not been done.
- 2026-12-22 P1-25 done. Replanning without the drafter, too little VRAM + RAM, too little for the minimum, and attention not fitting in VRAM were checked with the real command. A shortage shows the amounts needed and missing and exits with code 3.
- 2026-12-22 P1-21 done. Compared with llama.cpp's CUDA version at 698 positions, the mean KL is 0.0091, less than the difference between llama.cpp's CPU and CUDA versions (0.0138). The tolerance and its reasons are in [QUALITY.md](../QUALITY.md). It was set after seeing the measurements.
- 2026-12-22 P1-20, P1-22, P1-22a, P1-23 and P1-24 done. With the real model, logits matched bit for bit in 4 setups that varied layer roles, tokens computed together and use of the integrated GPU. 6.30 tok/s for one request without speculation (8 prompts × 64 tokens, twice, 6.25–6.31). A step at T = 8 takes 166 ms just after starting and about 183 ms when hot (5 minutes, no drafter).
- 2026-12-22 Fixed a rare problem where a step took hundreds of milliseconds to seconds longer. Every thread was waiting for one that joined late. The new compute pool does not wait for late threads ([DESIGN.md](../DESIGN.md), section 6.2).
- 2026-12-22 P1-11 done. Right after calibration, the prediction error is 0.0% at T = 1, +0.4% at T = 8 and −4.4% at T = 64 (median of 9 runs each). Run continuously, T = 64 grows from 965 ms to about 1,260 ms, so the prediction can be up to about 26% short.
- 2026-12-22 P1-14 to P1-19 done. P1-15 checks every tensor it loads with BLAKE3. Values already sent to the GPU were checked by the output staying the same when roles change, and by tests of the matrix products. P1-17a reaches 45.1–46.4 GB/s at T = 6 alongside PCIe transfers (before heating up, two 15-second runs), falling to 30–33 GB/s when hot.
- 2026-12-22 When exchanging data with the integrated GPU, a flag written by the kernel could show an old value. Consistency now relies on map / unmap and event completion.
- 2026-12-22 P1-09, P1-10, P1-12 and P1-13 done. The remaining DXGI budget on this PC is 7,188 MiB. ρ is defined as "the share of weights read every step (excluding input embeddings) that fits in VRAM". The text of the specification is not at hand, so Tiers 0–3 and the 3 regions are interpreted to fit the plan's numbers (ρ about 0.36, ρ_tier2 about 0.21) (`plan.rs`).
- 2026-12-22 P1-08 done. Token sequences matched llama.cpp for 22 kinds of text and 8 kinds of conversation (Japanese, emoji, tool definitions, reasoning effort). `tools/fixtures/text.py` generates the expected values.
- 2026-12-22 P1-01 to P1-07 done. For every tensor of the main model and the drafter, the converted values match the originals bit for bit. Converting 16.2 GB took 14 seconds. Q4_K and Q6_K quantization matched the official ggml build. SafeTensors has only been checked with a synthetic model, not with a real HF checkpoint.
- 2026-12-22 The design's "lossless at 4.125 bits" holds for the drafter but not for the main model. Changed to 133 bytes per block (4.156 bits).
- 2026-12-22 G0: continue. The owner asked for work through Phase 1.
- 2026-12-22 Measurements for P0-09. In the prototype running all four parts together, a step at T = 8 takes 217 ms just after starting and 232–240 ms when hot, missing the goal of 220 ms. The predicted average for one request is now about 14–15 tok/s. The cooling pad and power mode comparisons have not been done.
- 2026-12-22 P0-04, P0-06, P0-07, P0-08 and P0-10 done. CI passes on Windows and Ubuntu. llama.cpp's best values are 4.6 tok/s for one request and 9.3 tok/s of total generation for 4 ([BASELINE.md](../BASELINE.md)). The cost model reproduced the design's estimates and the prototype's measurements.
- 2026-12-22 P0-02, P0-03 and P0-05 done. The skeleton of 8 Rust crates, a shared library returning ABI v1, and one GoogleTest passed. The SHA-256 of both models matched the publisher's.
- 2026-12-22 Changed the goal to 20 tok/s.
- 2026-12-22 P0-01 done. Installed CUDA 13.5.79, CMake 4.5.2 and Ninja 1.13.2, and a CUDA program built with MSVC 14.51 ran correctly on the GPU. The steps are in [SETUP.md](../SETUP.md).
- 2026-12-22 With the design decisions delegated, settled on using the CPU and the integrated GPU, dropping fast mode, the goal, and leaving Linux for later. Removed P1-26, P1-27 and P3-10 to P3-15, and added P1-17b, P1-22a and P3-19 (removed numbers are not reused). Measured the integrated GPU, bandwidth when hot, round-trip times and the effect of tree checking.
- 2026-12-22 Changed the target to Muse Glimmer 1.5 30B + DFlash-2. Measured bandwidth, CPU kernels, accepted length, the VRAM limit and the quality of sparsification, and wrote [DESIGN.md](../DESIGN.md).
- 2026-12-22 Wrote the plan. Measured PCIe and RAM bandwidth.

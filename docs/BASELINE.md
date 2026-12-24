<sub><b>English</b> · <a href="ja/BASELINE.md">日本語</a></sub>

# Benchmarks against llama.cpp

All speeds are in tok/s. "Per request" is the average of (tokens − 1) ÷ (time from the first token to the last), calculated the same way for both engines. "Total with input" includes the time spent reading the input. TTFT is the time to the first token.

## Qwen3.8 27B GSQ-RCO IQ3_S (built-in default)

Measured on 2026-12-24 in the same way as Qwen3.8 27B below. Both engines use the same GGUF for the main model, with every weight unchanged. The GPU peaked at 52–66 °C.

| Requests | Speculation | Per request, llama.cpp | Densil | Ratio | Total with input, llama.cpp | Densil | Ratio | TTFT, llama.cpp | Densil |
|---|---|---|---|---|---|---|---|---|---|
| 1 | On | 4.33 (4.28–4.39) | **20.42** (20.21–20.63) | **4.71** | 3.83 | 16.72 | 4.37 | 3.0 s | 1.0 s |
| 1 | Off | 4.38 (4.28–4.48) | **7.10** (7.05–7.16) | 1.62 | 3.68 | 6.63 | 1.80 | 2.9 s | 0.8 s |
| 4 | On | 2.88 (2.67–3.08) | **9.85** (9.85–9.86) | 3.43 | 7.92 | **22.19** | 2.80 | 8.3 s | 4.1 s |
| 4 | Off | 1.44 (1.44–1.45) | **5.71** (5.70–5.73) | 3.95 | 4.67 | 16.97 | 3.63 | 8.5 s | 3.1 s |

- For speculation, llama.cpp uses the MTP included in the GGUF and Densil uses DFlash-2. The drafters differ, so the gap with speculation on reflects both the engine and the drafter.
- For llama.cpp (`bench/llama_config_qwen_iq3s.json`), two values for the number of FFN layers on the CPU were tried per condition and the faster was used. That is fewer than for IQ3_XXS. With one request there is no room to put more FFN layers on the GPU (it already uses 7.9 GB of VRAM).
- Densil was calibrated with `doctor --calibrate` first.

To run it again: `$env:PYTHONPATH = "tools"; uv run --no-project --python 3.12 tools/compare.py --model qwen3.8-iq3s`.

### Comparing drafters

Measured on 2026-12-24 under the same conditions (context of 2,048, 96 output tokens, 4 requests, temperature 0), changing only Densil's drafter, twice each. The GPU was at 48–59 °C. The MTP is the one in `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, which llama.cpp also used in the table above.

| Requests | Drafter | Per request | Total with input | Tokens per step | Time to draft |
|---|---|---|---|---|---|
| 1 | DFlash-2 | **20.38** (19.98–20.78) | 16.63 | 4.41 | 11 ms |
| 1 | MTP | 18.43 (18.19–18.66) | 15.90 | 3.88 | 29 ms |
| 1 | None | 6.94 (6.86–7.02) | 6.60 | 1.00 | – |
| 4 | DFlash-2 | 9.81 (9.75–9.87) | 23.95 | 3.49 | 29 ms |
| 4 | MTP | **9.88** (9.84–9.91) | **26.15** | 3.17 | 33 ms |
| 4 | None | 5.77 (5.66–5.87) | 19.64 | 1.00 | – |

- **With the same MTP, Densil advances further per step than llama.cpp**: 3.88 against 2.95 with one request, and 3.17 against 2.93 with four. llama.cpp ran with its fastest setting, a single line of up to 3 candidates. Densil checks a tree that also holds the second and later candidates, and varies how far ahead it goes.
- With one request, DFlash-2 is 11% faster. With four, MTP uses less VRAM and gives a 9% higher total.
- All 12 runs gave the same output, whatever the drafter and the number of requests.

### Speed with automatic settings

On 2026-12-24 the settings Densil chose were compared with settings chosen by hand (context of 2,048, 96 output tokens). Values are the total including input processing, in tok/s. The same settings can vary by 10–15% because of heat and other effects.

| Model | Condition | Automatic (what it chose) | Best by hand | Ratio |
|---|---|---|---|---|
| Qwen3.8 27B IQ3_S | 1 request | 17.35 (DFlash-2, 3 runs) | 17.34 (16 threads, 3 runs) | 100% |
| Qwen3.8 27B IQ3_S | 4 requests | 27.09 (MTP, 1 run) | 27.53 (MTP set by hand, 1 run) | 98% |
| Qwen3.8 27B IQ3_S | 8 requests | 27.99 (MTP, 3 runs) | 28.39 (MTP set by hand, 1 run) | 99% |
| Muse Glimmer 30B | 4 requests | 15.36 (DFlash-2, 3 runs) | 15.31 (none, 3 runs) | 100% |
| Muse Glimmer 30B | 8 requests | 21.37 (none, 1 run) | 18.70 (none set by hand, 1 run) | 114% |

With this PC limited to resemble weaker ones:

| Model | Condition | Automatic (what it chose) | Best by hand | Ratio |
|---|---|---|---|---|
| Qwen3.8 27B IQ3_S | 1 request, 6 GB of VRAM | 15.76 (DFlash-2, 1 run) | 15.65 (DFlash-2 set by hand, 1 run) | 101% |
| Qwen3.8 27B IQ3_S | 4 requests, 5 GB of VRAM, no integrated GPU | 13.08 (none, 2 runs) | 13.11 (DFlash-2 set by hand, 2 runs) | 100% |
| Muse Glimmer 30B | 1 request, 6.5 GB of VRAM, 4 threads | 9.96 (DFlash-2, 1 run) | 9.93 (DFlash-2 set by hand, 1 run) | 100% |
| Qwen3.8 27B IQ3_S | 8 requests, 4 threads, no integrated GPU | 16.86 (none, 4 runs) | 17.42 (none set by hand, 3 runs) | 97% |
| Qwen3 14B | 1 request, 4 GB of VRAM | 9.49 (none, 1 run) | 9.40 (none set by hand, 1 run) | 101% |

- Every condition reached at least 95%. With 4 threads, Densil first chose MTP and reached 91%. Two predictions were corrected: the CPU's speed when a thread count is set, and how far one candidate token advances. The table shows the values after that.
- Rows above 100% are variation between identical settings.
- In 134 runs, the output for the same question was identical under every setting.
- When speeds learned in the previous run are carried over, the error in predicting the first 20 steps became smaller in all 10 pairs across 4 models (8.1% → 5.1% on average).

## Qwen3.8 27B GSQ-RCO IQ3_XXS

Measured on 2026-12-24 in the same way as Qwen3.8 27B below. Both engines use the same GGUF for the main model, with every weight unchanged. The GPU peaked at 55–65 °C.

| Requests | Speculation | Per request, llama.cpp | Densil | Ratio | Total with input, llama.cpp | Densil | Ratio | TTFT, llama.cpp | Densil |
|---|---|---|---|---|---|---|---|---|---|
| 1 | On | 6.21 (6.18–6.24) | **23.40** (23.07–23.73) | **3.77** | 5.38 | 20.27 | 3.77 | 2.3 s | 0.7 s |
| 1 | Off | 7.35 (7.34–7.35) | **9.11** (9.10–9.12) | 1.24 | 6.08 | 8.50 | 1.40 | 2.0 s | 0.6 s |
| 4 | On | 3.68 (3.62–3.74) | **11.72** (11.59–11.85) | 3.18 | 10.84 | **30.68** | 2.83 | 5.9 s | 2.7 s |
| 4 | Off | 2.06 (2.05–2.07) | **7.14** (7.12–7.15) | 3.46 | 6.73 | 21.51 | 3.20 | 5.7 s | 2.3 s |

- For speculation, llama.cpp used the MTP included in the GGUF. In the settings tried it was faster (5.3–6.9 tok/s) than DFlash-2 (3.0–3.5 tok/s). Even so, a single request on llama.cpp is faster without speculation. Densil uses DFlash-2.
- Both engines were set up for this model (`bench/llama_config_qwen_gsq.json` for llama.cpp, `doctor --calibrate` for Densil).
- Densil's Qwen3.8 27B (4-bit), measured the same day under the same conditions, is below. GSQ-RCO is 1.4–2.8 times as fast. The figures in the next section predate the new placement from P4-06.

| Requests | Speculation | Per request | Total with input | TTFT |
|---|---|---|---|---|
| 1 | On | 16.51 (16.13–16.88) | 13.55 | 1.3 s |
| 1 | Off | 5.01 (4.90–5.11) | 4.60 | 1.3 s |
| 4 | On | 4.19 (4.00–4.37) | 12.96 | 4.2 s |
| 4 | Off | 4.38 (4.14–4.61) | 12.82 | 4.3 s |

To run it again: `$env:PYTHONPATH = "tools"; uv run --no-project --python 3.12 tools/compare.py --model qwen3.8-gsq`.

## Qwen3.8 27B (previous default)

This is the earlier conversion, with attention reduced to 4-bit. Measured on 2026-12-23. The two engines ran alternately, twice per condition, with the order reversed the second time. Prompts, context, greedy decoding and power mode are as in [Conditions](#conditions) below. The GPU peaked at 50–59 °C.

| Requests | Speculation | Per request, llama.cpp | Densil | Ratio | Total with input, llama.cpp | Densil | Ratio | TTFT, llama.cpp | Densil |
|---|---|---|---|---|---|---|---|---|---|
| 1 | On | 7.12 | **13.84** (13.60–14.09) | **1.95** | 5.63 | 11.62 | 2.06 | 3.3 s | 1.2 s |
| 1 | Off | **5.24** | 4.92 (4.86–4.99) | 0.94 | 4.10 | 4.58 | 1.12 | 3.6 s | 1.2 s |
| 4 | On | 2.37 | 5.53 (5.37–5.69) | 2.33 | 7.24 | 12.08 | 1.67 | 8.3 s | **8.7 s** |
| 4 | Off | 2.40 | 4.37 (4.11–4.63) | 1.82 | 7.74 | 12.56 | 1.62 | 5.2 s | 4.5 s |

- **Weights are at the same precision.** The published GGUF needs 8.6 GB for the GPU part alone, so on llama.cpp it overflowed VRAM and dropped to 1.4–3.8 tok/s. Densil converts attention to 4-bit, so comparing the files as they are would be unfair. llama.cpp used a GGUF and a drafter reduced to the same precision ([how they were made](../bench/ASSETS.md)).
- For llama.cpp, several values were tried for the number of FFN layers on the GPU, the number of candidates and the number of threads, and the fastest was used (`bench/llama_config_qwen.json`).
- **Densil loses on a single request without speculation.** On Muse Glimmer it was 1.31 times faster. The reason has not been investigated.
- Densil was calibrated with `doctor --calibrate` first.
- With 4 requests, the context was limited to 2,048 tokens each. With default settings the drafter would not fit in VRAM, so the server runs one request at a time. The total speed is almost the same either way (11.6 and 12.1).

To run it again: `$env:PYTHONPATH = "tools"; uv run --no-project --python 3.12 tools/compare.py --model qwen3.8`.

## Qwen3 14B Q4_K_M (speculation with a small model)

Measured on 2026-12-24 with Qwen3 14B, which has no drafter of its own. A smaller model of the same family drafts for it, both in Q4_K_M. 96 output tokens, 4 requests, temperature 0, GPU at 54–59 °C. The 0.6B and "none" rows with one request were run twice, the others once.

| Requests | Drafting model | Per request | Total with input | Tokens per step | Time to draft |
|---|---|---|---|---|---|
| 1 | None | 14.7 (14.71, 14.71) | 14.3 | 1.00 | – |
| 1 | Qwen3 0.6B | **26.2** (25.88, 26.47) | 24.7 | 3.40 | 29 ms |
| 1 | Qwen3 1.7B | 22.8 | 21.6 | 4.09 | 54 ms |
| 4 | None | 13.5 | 48.0 | 1.00 | – |
| 4 | Qwen3 0.6B | 14.0 | 50.1 | 2.80 | 49 ms |

- The 1.7B model advances further, but uses more VRAM and time, so the 0.6B model is faster.
- With four requests there is little difference.
- Output matched the run without speculation in every case, and also at temperature 0.8 with four requests.

## Gemma 4 12B Q4_K_M (official MTP)

On 2026-12-24, the effect of the official MTP, published as a separate file (`mtp-gemma-4-12B-it-Q8_0.gguf`), was measured. The 8 `bench` prompts, 128 output tokens, temperature 0, GPU at 57 °C, one run each. Another model was being downloaded at the time (about 8 MB/s).

| Requests | MTP | Speed per request | Total including input | Tokens advanced per step | Step | Drafting |
|---|---|---|---|---|---|---|
| 1 | No | 25.2 | 24.6 | 1.08 | 44 ms | None |
| 1 | Yes | **52.3** | 49.1 | 4.15 | 63 ms | 20 ms |
| 4 | No | 14.3 | 54.2 | 1.06 | 76 ms | None |
| 4 | Yes | 23.3 | **73.5** | 3.29 | 131 ms | 21 ms |

Rows without MTP advance more than one token per step because n-gram candidates from repeated text are still used.

### Gemma 4 31B Q4_K_M

Measured on 2026-12-25 with 4 prompts and 64 output tokens, one run each. GPU at 53 °C partway through.

| Requests | MTP | Speed per request | Total including input | Tokens advanced per step | Step |
|---|---|---|---|---|---|
| 1 | No | 3.4 | 3.2 | 1.02 | 324 ms |
| 1 | Yes | **12.1** | 9.3 | 4.65 | 477 ms |
| 2 | No | 3.3 | 5.8 | 1.02 | 351 ms |

- Not even the attention weights fit in 8 GB of VRAM, so some are sent at every step. Densil used to leave out the drafter whenever this happened. Advancing more tokens per step with MTP outweighs the extra transfer, so the choice now depends on predicted speed.
- With 2 requests, MTP does not fit in VRAM. With 4, about 2.4 GB of VRAM is missing and the model does not start.

## Muse Glimmer 1.5 30B

Measured on 2026-12-22 against llama.cpp b13525. The files are listed in [ASSETS.md](../bench/ASSETS.md) and the settings in `bench/llama_config.json`.

### Densil (Phase 2)

The two engines ran alternately, twice per condition, with the order reversed the second time. Prompts, token counts, context and greedy decoding are as in [Conditions](#conditions). The power mode was "Balanced", and the GPU peaked at 53–61 °C with both engines.

| Requests | Speculation | Per request, llama.cpp | Densil | Ratio | Total with input, llama.cpp | Densil | Ratio | TTFT, llama.cpp | Densil |
|---|---|---|---|---|---|---|---|---|---|
| 1 | On | 4.83 | **16.43** (16.14–16.71) | **3.40** | 4.05 | 10.67 | 2.64 | 3.6 s | 2.9 s |
| 1 | Off | 4.79 | 6.27 (6.07–6.47) | 1.31 | 3.94 | 5.24 | 1.33 | 3.1 s | 2.2 s |
| 4 | On | 2.20 | 8.33 (8.32–8.33) | 3.78 | 6.34 | **12.07** | **1.90** | 8.8 s | **10.8 s** |
| 4 | Off | 2.57 | 5.56 (5.49–5.62) | 2.16 | 7.39 | 11.32 | 1.53 | 7.7 s | **8.5 s** |
| 8 | On | 1.51 | 4.57 (4.52–4.61) | 3.03 | 7.20 | 10.31 | 1.43 | 17.3 s | **24.1 s** |
| 8 | Off | 1.18 | 5.14 (4.94–5.34) | 4.35 | 7.04 | **13.92** | **1.98** | 14.3 s | **18.2 s** |

Values in parentheses are the two runs.

- **The single-request average is 16.4 tok/s, short of the 20 tok/s goal.** Each step advances 3.37 tokens, against 2.21 for llama.cpp. llama.cpp drafts a single line of candidates and was fastest when limited to 2. Densil drafts a tree and mostly checks 7–8 tokens per step, including the one already confirmed.
- Speed depends heavily on the content: about 21 tok/s for JSON, 18 for English, 15 for code and 11 for Japanese.
- Four prompts do not represent average real use. In a separate measurement (`width`) of the same four prompts at 128 tokens each, the average was 13.9–14.5 tok/s. The easily predicted opening makes up less of a longer reply.
- With several requests, those whose input is read later start generating later. This inflates the per-request ratio, so "Total with input" is the better measure there.

On 2026-12-24, only the conditions with speculation and 1 or 4 requests were measured again, after P4-06 changed how layers are placed. The method is the same. The GPU peaked at 56–64 °C.

| Requests | Speculation | Per request, llama.cpp | Densil | Ratio | TTFT, llama.cpp | Densil |
|---|---|---|---|---|---|---|
| 1 | On | 4.73 (4.66–4.81) | **17.04** (16.21–17.86) | 3.60 | 3.6 s | 2.6 s |
| 4 | On | 2.17 (2.07–2.27) | **9.26** (9.23–9.29) | 4.27 | 10.2 s | 10.3 s |

### Where Densil loses

- **TTFT with several requests.** With 4 and 8 requests it is 0.8–6.8 seconds slower than llama.cpp. Densil reads at most 64 input tokens per step and also keeps the gap between tokens of running requests under 600 ms. These are probably the main causes, but they have not been measured separately.
- **Speculation makes 8 requests slower.** The drafter takes the VRAM of about 8 FFN layers, while each request gets few candidates and advances only 1.38 tokens per step. Densil now chooses by predicted speed and drops the drafter in this case ([measurements](#speed-with-automatic-settings)).

### When everything fits in VRAM

Measured with a test model made of only the first 20 layers (`tools/cut_layers.py`), without speculation, at 128 tokens. Its output is meaningless; only the speed matters.

| Requests | Per request, llama.cpp | Densil | Ratio | Total with input, llama.cpp | Densil | Ratio | TTFT, llama.cpp | Densil |
|---|---|---|---|---|---|---|---|---|
| 1 | 36.82 | 38.46 | 1.04 | **35.42** | 34.70 | 0.98 | 0.2 s | 0.4 s |
| 4 | 33.41 | 36.99 | 1.11 | **118.28** | 102.49 | 0.87 | 0.5 s | 1.6 s |

The two runs were within 2% of each other. Generation is slightly faster, but **input is read more slowly, so Densil loses overall.**

### Limits

- Each condition was measured only twice, before the laptop had fully heated up, so these are not sustained speeds.
- After the measurement, the choice of speculation width was adjusted slightly (P2-17). It narrows the gap to a fixed width of 8 by a few percent and is not reflected in the tables.
- Every request generated up to its token limit. The texts differ between the two engines because they quantize activations differently ([QUALITY.md](QUALITY.md)).

To run it again: `$env:PYTHONPATH = "tools"; uv run --no-project --python 3.12 tools/compare.py --model muse`. If interrupted, the same command continues with what is left.

### Densil (Phase 1)

The Phase 1 version of 2026-12-22, measured with one request, no speculation, 64 tokens each, greedy decoding and a context of 2,048. Both used the same four kinds of prompts: Densil ran two of each (8), llama.cpp one of each (4). The power mode was "Balanced" for both.

| | Speed after the first token | Total with input | TTFT |
|---|---|---|---|
| llama.cpp | 4.84 tok/s (4.72–4.95) | 3.97 tok/s | 3.1 s |
| Densil | **6.30 tok/s** (6.25–6.31, 8 prompts twice) | 4.97 tok/s | 2.9 s |

- Speed is 63 tokens ÷ the time from the first token to the last for both. The 4.6 tok/s in the tuning table below was reported by llama-server under a different definition, so it is not used here.
- The two engines did not run back to back, and their temperatures were not matched. For an alternating comparison, see "Densil (Phase 2)" above.

## Tuning llama.cpp

These measurements were used to find the best llama.cpp settings for Muse Glimmer.

| Requests | Speculation | Per request | Total generation | Total with input | TTFT | ITL | Tokens per step | VRAM |
|---|---|---|---|---|---|---|---|---|
| 1 | On | 4.5 tok/s | 4.5 | 3.9 | 3.7 s | 222 ms | 2.21 | 7,395 MiB |
| 1 | Off | **4.6 tok/s** | 4.6 | 4.0 | 3.1 s | 207 ms | 1.00 | 7,398 MiB |
| 4 | On | 2.1 tok/s | 8.2 | 6.0 | 10.8 s | 470 ms | 2.32 | 7,628 MiB |
| 4 | Off | 2.3 tok/s | **9.3** | 6.8 | 9.4 s | 401 ms | 1.00 | 7,284 MiB |
| 8 | On | 1.4 tok/s | **10.8** | 7.1 | 16.9 s | 690 ms | 2.36 | 7,585 MiB |
| 8 | Off | 1.1 tok/s | 8.6 | 6.9 | 14.7 s | 857 ms | 1.00 | 7,272 MiB |

- "Per request" here is the average speed after the first token. "Total generation" is that times the number of requests; use it when comparing with Densil's predictions.
- With one request, speculation does not help llama.cpp. Checking more tokens lengthens the CPU work, which cancels out the correct guesses.

| What was tried | Result (speed per request) |
|---|---|
| One request, 44 / 45 / 46 FFN layers on the CPU | 5.57 / 5.13 / 5.60 (48 tokens) |
| One request, 6 / 8 / 10 threads | 5.60 / 5.37 / 5.58 (48 tokens) |
| One request, draft length 5 / 3 / 2 | 4.00 / 4.42 / 4.72 (96 tokens) |
| 4 requests, draft length 1 / 2 / 4 | 1.49 / 2.03 / 1.90 (6 threads) |
| 4 requests, draft length 2, 6 / 10 threads | 2.03 / 2.15 |

With only 48 tokens, the easily predicted opening weighs more, which favors speculation. The draft length for one request was therefore chosen again at 96 tokens.

- Each condition was generally measured once. Repeating "one request, speculation on" with the same settings gave 4.72 and 4.47, about 5% apart. The gap between on and off is no larger than that.
- The settings for 8 requests were not tuned separately. They are based on those for 4, adjusted to fit in VRAM.
- These results replace the early preliminary measurement (4.8 tok/s on average).

To run it again: `uv run --no-project --python 3.12 tools/bench.py matrix`.

## Conditions

- Four kinds of prompts (code, Japanese, English, JSON), two of each with 8 requests. Greedy decoding, with reasoning effort set to low.
- Tokens generated: 96 (speculation on) or 64 (off) for one request, 64 or 48 for 4 requests, and 48 for 8. The context is 2,048 tokens per request, with Q8 KV and Flash Attention enabled.
- Plugged in, with the Windows power mode set to "Balanced".

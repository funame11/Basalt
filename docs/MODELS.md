<sub><b>English</b> · <a href="ja/MODELS.md">日本語</a></sub>

# Choose a model

| If you want | Use |
|---|---|
| A safe default, speed, or no reasoning | `densil launch qwen3.8` |
| 4-bit weights made by the model's own publisher | `densil launch muse` |
| The fastest replies (a smaller model) | `densil launch hf:unsloth/gemma-4-12b-it-GGUF` |
| A GGUF you already have | [Other GGUF files](#other-gguf-files) |

## Built-in models

`densil launch` downloads, checks and converts these for you. Both have been confirmed to work on a PC with 8 GB of VRAM and 32 GB of RAM.

| | Qwen3.8 27B | Muse Glimmer 1.5 30B |
|---|---|---|
| Name to use | `qwen3.8` | `muse` |
| Download | 13.8 GB | 17.6 GB |
| Size after conversion | 13.1 GB | 16.2 GB |
| Weight precision | About 3.5 bits on average (GSQ-RCO IQ3_S) | 4-bit |
| Speculative decoding (DFlash-2) | Yes | Yes |
| Requests at once (default) | Up to 4 | Up to 4 |
| Reasoning effort | `none`, `low`, `medium`, `xhigh` | `low`, `medium`, `high`, `xhigh` |
| Tool calls, JSON Schema | Yes | Yes |
| Image input | No | No |
| Speed (one request, average) | 20.9 tok/s | 18.1 tok/s |
| Publisher | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) (drafter: [ggml-org](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF)) | [meta-models](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) |

Each model comes under its publisher's own terms.

### Qwen3.8 precision

GSQ-RCO picks one of 14 formats for each matrix to make the model smaller with little loss in quality. Densil uses the weights as they are, without changing any value. Compared with the widely used Q4_K_M, the download is about two thirds the size and the loss in quality is small. [Measurements](QUALITY.md#comparing-quantizations)

| Option | Speed | How to use it |
|---|---|---|
| IQ3_S (default) | 20.9 tok/s | `densil launch qwen3.8` |
| IQ3_XXS (faster still) | 24.1 tok/s | Choose it in `densil launch hf:ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF --draft hf:ggml-org/Qwen3.8-27B-GGUF` |
| Q4_K_M with attention reduced to 4-bit | 16.5 tok/s | `densil convert <model.gguf> --draft <drafter.gguf> --quant-attention q4_k --quant-output q6_k -o <name>.dnst` |

If you set up `qwen3.8` before 2026-12-24, you have the third option, and it still works. To switch to the new default, delete `qwen3.8.dnst` from your model folder and run `densil launch qwen3.8` again.

### Requests at once

The API server picks the highest number of simultaneous requests that costs no speed. For both built-in models on 8 GB of VRAM, that is 4, and other requests wait their turn. For a larger model it can be 1. You can raise it with, for example, `densil serve <model.dnst> --parallel 8`, but the drafter may then no longer fit in VRAM.

### Continuing a conversation

With both models, Densil reuses what it has already read when a new request starts with the same text. Qwen3.8 contains linear attention, which cannot return to an arbitrary earlier position, so it can resume only from saved points. Densil keeps up to 8 of them, using about 1.2 GB of RAM.

## Other GGUF files

```powershell
densil launch <model.gguf> --draft <drafter.gguf>    # a file you have
densil launch hf:<owner>/<name>                      # choose from Hugging Face
```

With `hf:`, Densil lists each GGUF with its size, its expected speed on this PC, and whether a drafter can be used. Only the headers are read at this point. Once you choose a file, Densil downloads it and checks its SHA-256. Use `hf:<owner>/<name>/<file.gguf>` to name a file, or `hf:<owner>/<name>@<revision>` for a revision.

- "Verified" means that the probabilities stayed within [tolerance](QUALITY.md) of llama.cpp using the same GGUF. Files marked "not verified" run too, but their output has not been checked.
- If the publisher offers a DFlash-2 drafter next to the model, Densil uses it automatically. For one published elsewhere, add `--draft hf:<owner>/<name>`.
- If the GGUF includes an MTP layer (often marked `mtp` in the file name), speculative decoding works without a separate drafter. This is supported for Qwen3.5–3.8.
- For Gemma 4, the official MTP is a separate file (`mtp-gemma-4-…`). If it is published next to the model, Densil uses it automatically.
- If a model asks you to accept its terms, download it yourself and run `densil launch <file.gguf>`.

The weights are neither copied nor quantized again. The one exception is a GGUF with only 16-bit weights, which is converted to 4-bit.

| Kind | Status |
|---|---|
| Qwen3.5–3.8 dense models | Supported. Only Qwen3.8 27B has been tested |
| Muse Glimmer 1.5 INT4 | Supported |
| Qwen3 | Supported. Tested with Qwen3 14B. A small model makes it faster |
| Mistral | Supported. Tested with Mistral Small 3.2 24B. No drafter is available |
| Qwen2.5 | Supported. Tested with Qwen2.5 7B. DeepSeek-R1-Distill-Qwen has the same structure |
| Ministral 3, Devstral 2 | Supported. Tested with Ministral 3 8B. Image input is not supported |
| Granite 4.1 | Supported. Tested with Granite 4.1 8B |
| OLMo 3 | Supported. Tested with OLMo 3 7B |
| GLM-4 32B | Supported. Tested with GLM-4 32B 0414 |
| Gemma 4 12B, 31B | Supported. Both sizes have been tested. The official MTP makes them faster. With 8 GB of VRAM, 31B runs at most 2 requests at once, and MTP only with 1. Image and audio input are not supported |
| Seed-OSS, EXAONE 4 | Expected to run, but **not tested with real models.** Only the tokenizers have been checked against llama.cpp |
| Other Llama-family models | Run, but **not tested with real models.** No drafter is available |
| Gemma 3, Gemma 4 E2B, E4B and 26B | Not supported |
| MoE, image or audio input | Not supported |

The supported quantizations are IQ1_S to IQ4_XS, IQ4_NL, Q2_K to Q6_K, Q2_0, Q8_0, NVFP4, MXFP4, Q4_0, Q4_1, Q5_0 and Q5_1. Q4_1 and Q5_1 are slower for layers kept in RAM. MXFP4 and NVFP4 work, but their difference from llama.cpp [slightly exceeds the tolerance](QUALITY.md#q4_0-mxfp4-and-nvfp4). If you have a choice, use Q4_K_M or IQ4_XS of a similar size instead. Like llama.cpp, Densil refuses NVFP4 files without weight scales (`.scale`). Files that use a different format for each matrix, such as `imatrix` and GSQ-RCO files, work as they are.

### Choosing a quantization

When a model comes in several quantizations, choose in this order:

1. **If there is one from quantization-aware training (QAT), or one made specially for the model such as GSQ-RCO, use it.** It loses less quality at the same size.
2. **Otherwise use Q4_K_M.** If it is too slow, go smaller: IQ4_XS, then IQ3_S, then IQ3_XXS.
3. **Use Q8_0 or Q6_K only if the model fits in VRAM.** If it does not, the extra data to read makes it slower.

| Example with Qwen3.8 27B | Download | Speed | Loss in quality (increase in negative log-likelihood) |
|---|---|---|---|
| 4-bit (Q4_K_M with attention reduced to 4-bit) | 21.5 GB | 16.5 tok/s | 0.010 |
| About 3.5 bits on average (GSQ-RCO IQ3_S) | 13.8 GB | 20.9 tok/s | 0.021 |
| Smaller still (GSQ-RCO IQ3_XXS) | 12.2 GB | 24.1 tok/s | 0.051 |

For models that do not fit in VRAM, smaller is faster. Download sizes include the drafter. See the [measurements](QUALITY.md#comparing-quantizations) for details. The expected speeds listed by `densil launch hf:` can also help you choose.

### Adding a drafter

`--draft` takes one of these:

- **A DFlash-2 drafter made for that exact model, or the MTP file of Gemma 4.** A drafter for another model will not work.
- **A small model from the same family.** This speeds up models that have no drafter of their own. A model with a different vocabulary is refused.

```powershell
densil launch hf:bartowski/Qwen_Qwen3-14B-GGUF/Qwen_Qwen3-14B-Q4_K_M.gguf --draft hf:bartowski/Qwen_Qwen3-0.6B-GGUF
```

This pair went from 14.7 to 26.2 tok/s ([measurements](BASELINE.md)). The small model uses about 0.9 GB of VRAM. With `run`, `serve` or `bench`, pass a `.dnst` that is already set up to `--draft-model`.

If a model has both, Densil uses DFlash-2, or the smaller MTP when DFlash-2 does not fit in VRAM. To choose yourself, add `--drafter mtp` or `--drafter dflash2` to `run`, `serve` or `bench`. The output is the same with either one, or with none.

Tool calls work in the formats of Muse Glimmer, Qwen3 or later, Mistral and Gemma 4. Qwen3 sometimes reasons until it reaches the token limit. If that happens, set `reasoning_effort` to `none`. Gemma 4 reasons only if you set `reasoning_effort` to `low` or higher; all levels do the same.

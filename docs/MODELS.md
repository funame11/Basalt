<sub><b>English</b> · <a href="ja/MODELS.md">日本語</a></sub>

# Choose a model

| If you want | Use |
|---|---|
| A safe default, Japanese, or tools | `densil launch qwen3.8` |
| Speed first | `densil launch muse` |
| A GGUF you already have | [Other GGUF files](#other-gguf-files) |

## Built-in models

`densil launch` downloads, checks and converts these for you. Both have been confirmed to work on a PC with 8 GB of VRAM and 32 GB of RAM.

| | Qwen3.8 27B | Muse Glimmer 1.5 30B |
|---|---|---|
| Name to use | `qwen3.8` | `muse` |
| Download | 21.5 GB | 17.6 GB |
| Size after conversion | 16.8 GB | 16.2 GB |
| Weight precision | 4-bit (6-bit output head) | 4-bit |
| Speculative decoding (DFlash-2) | Yes | Yes |
| Requests at once (default) | 1 | Up to 4 |
| Reasoning effort | `none`, `low`, `medium`, `xhigh` | `low`, `medium`, `high`, `xhigh` |
| Tool calls, JSON Schema | Yes | Yes |
| Image input | No | No |
| Speed (one request, average) | 13.8 tok/s | 16.4 tok/s |
| Publisher | [ggml-org](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) | [meta-models](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) |

Each model comes under its publisher's own terms.

### Qwen3.8 precision

The published GGUF stores the FFN in 4-bit, but attention and the output head in 8-bit. That does not fit in 8 GB of VRAM, so Densil converts attention to 4-bit and the output head to 6-bit. The most likely token still matches the original GGUF 96.7% of the time, about the same as llama.cpp at the same precision (96.1%). [Measurements](QUALITY.md#qwen38-27b)

### Requests at once

The API server picks the highest number of simultaneous requests that costs no speed. Qwen3.8 needs a lot of VRAM per request, so on 8 GB that number is 1, and other requests wait their turn. You can raise it with, for example, `densil serve <model.dnst> --parallel 4`, but the drafter may then no longer fit in VRAM.

### Continuing a conversation

With both models, Densil reuses what it has already read when a new request starts with the same text. Qwen3.8 contains linear attention, which cannot return to an arbitrary earlier position, so it can resume only from saved points. Densil keeps up to 8 of them, using about 1.2 GB of RAM.

## Other GGUF files

```powershell
densil launch <model.gguf> --draft <drafter.gguf>
```

The weights are neither copied nor quantized again.

| Kind | Status |
|---|---|
| Qwen3.5–3.8 dense models | Supported. Only Qwen3.8 27B has been tested |
| Muse Glimmer 1.5 INT4 | Supported |
| Llama family and Qwen3 | Runs, but **not tested with real models.** No drafter is available for them |
| MoE, image or audio input | Not supported |

The supported quantizations are IQ1_S to IQ4_XS, Q2_K to Q6_K, Q2_0 and Q8_0. Files that use a different format for each matrix, such as `imatrix` and GSQ-RCO files, work as they are.

`--draft` takes a DFlash-2 drafter made for that exact model. A drafter for another model will not work.

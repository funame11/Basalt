<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/brand/densil-lockup-dark.svg">
    <img src="docs/media/brand/densil-lockup-light.svg" alt="Densil" width="340">
  </picture>
</p>

<h3 align="center">Run AI models too big for your graphics card, on one laptop.</h3>
<p align="center">Chat with 12B–31B models locally, or use them through an API.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#using-it">Using it</a> ·
  <a href="#speed">Speed</a> · <a href="#help">Help</a>
</p>

<p align="center">
  <a href="https://github.com/funame11/Densil/releases/latest"><img src="https://img.shields.io/github/v/release/funame11/Densil?label=download&color=0b7a86" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
  <a href="#hardware"><img src="https://img.shields.io/badge/platform-Windows%2011-8250df" alt="Windows 11"></a>
  <a href="docs/SETUP.md"><img src="https://img.shields.io/badge/Rust-1.99%2B-d9703c" alt="Rust 1.99+"></a>
  <a href="docs/SETUP.md"><img src="https://img.shields.io/badge/CUDA-13.x-76b900" alt="CUDA 13.x"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="README.ja.md">日本語</a></sub></p>

**Free, open source, and yours to run.** Your NVIDIA GPU, CPU and integrated GPU share the work of a single model. Densil never changes the output to go faster: however the work is split, drafted ahead or batched, the same PC gives the same reply.

## Models

| Model | Download | Speed | Good for |
|---|---|---|---|
| **Qwen3.8 27B** (`qwen3.8`) | 13.8 GB | 20.4 tok/s | A good default. Adjustable reasoning, or none at all |
| **Muse Glimmer 1.5 30B** (`muse`) | 17.6 GB | 17.0 tok/s | Its publisher's own 4-bit weights |
| **Gemma 4 12B** (`hf:unsloth/gemma-4-12b-it-GGUF`) | 7.6 GB | 52.3 tok/s | Speed |
| **Gemma 4 31B** (`hf:unsloth/gemma-4-31B-it-GGUF`) | 18.8 GB | 12.1 tok/s | The largest one tested. One request at a time |

Speeds are averages for one request at a time on an RTX 4060 Laptop with 8 GB of VRAM. All of them support tool calls and JSON Schema.

**Bring your own model.** Densil also runs GGUF files from your PC or Hugging Face without changing their weights: Qwen, Mistral, Granite, OLMo, GLM-4 and more, from 1-bit to 8-bit.

[Choose a model](docs/MODELS.md)

## Install

Run this in PowerShell. You don't need administrator rights, the CUDA Toolkit or Python.

```powershell
irm https://raw.githubusercontent.com/funame11/Densil/main/install.ps1 | iex
```

Then pick a model. Densil downloads, checks, converts and starts it for you.

```powershell
densil launch
```

[Full install guide](docs/INSTALL.md) · [Build from source](docs/SETUP.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

## Hardware

| | You need |
|---|---|
| **System** | Windows 11 |
| **Graphics card** | NVIDIA RTX 20 series or newer, 8 GB of VRAM, driver 580 or newer |
| **RAM** | 32 GB |
| **Disk** | About 35 GB during setup, then 8–19 GB per model |

Densil has been tested on one PC only: an RTX 4060 Laptop with a Core i7-13620H. Linux is untested.

## Using it

| To do this | Run |
|---|---|
| Chat in the terminal | `densil launch qwen3.8 --chat` |
| Run a GGUF on your PC | `densil launch C:\models\my-model.gguf` |
| Pick a GGUF from Hugging Face | `densil launch hf:unsloth/gemma-4-12b-it-GGUF` |
| Start the API server | `densil launch qwen3.8 --serve` |
| Watch speed and memory | `densil top` (in another window, while the server runs) |
| Measure your PC again (the first start does it automatically) | `densil doctor --measure` |
| Show messages in Japanese | `densil lang ja` (`densil lang en` to go back) |

The API is OpenAI-compatible. Point any tool that supports OpenAI at `http://127.0.0.1:8080/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(model="densil", messages=[{"role": "user", "content": "Hello"}])
print(r.choices[0].message.content)
```

There is no authentication. By default, only your own PC can connect. [API guide](docs/API.md)

## Speed

Compared with llama.cpp (b13525, tuned settings) on the same PC, with weights at the same precision (December 24, 2026):

| Speed per request (tok/s) | llama.cpp | Densil | Ratio |
|---|---|---|---|
| Qwen3.8 27B, 1 request | 4.3 | **20.4** | 4.7× |
| Qwen3.8 27B, 4 at once | 2.9 | **9.9** | 3.4× |
| Muse Glimmer 1.5 30B, 1 request | 4.7 | **17.0** | 3.6× |
| Muse Glimmer 1.5 30B, 4 at once | 2.2 | **9.3** | 4.3× |

All of these use speculative decoding. Densil uses DFlash-2. llama.cpp uses DFlash-2 for Muse and the MTP built into the model for Qwen3.8. Without speculation, a single Qwen3.8 request runs at 4.4 against 7.1.

**Where Densil is weak**

- **Long inputs are slow to read**, at about 40–50 tokens per second. A document of a few thousand tokens takes one to two minutes.
- **With about 8 requests at once on Muse Glimmer**, the first token takes longer than with llama.cpp.
- **Under sustained load**, a hot laptop runs 10–20% slower.

[How this was measured, and where Densil loses](docs/BASELINE.md)

## Help

| Using Densil | How it works |
|---|---|
| [Install guide](docs/INSTALL.md) | [Design and evidence](docs/DESIGN.md) |
| [Choose a model](docs/MODELS.md) | [Output quality](docs/QUALITY.md) |
| [API guide](docs/API.md) | [Benchmarks](docs/BASELINE.md) |
| [Troubleshooting](docs/TROUBLESHOOTING.md) · [Changelog](docs/CHANGELOG.md) | [Arithmetic and rounding](docs/NUMERICS.md) · [File format](docs/FORMAT.md) · [Engine ABI](docs/ABI.md) |
| [Report a bug](https://github.com/funame11/Densil/issues) | [Build from source](docs/SETUP.md) · [All documents](docs/README.md) |

[MIT license](LICENSE) · [Third-party software](THIRD_PARTY.md) · Each model comes under its publisher's own terms.

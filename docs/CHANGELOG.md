<sub><b>English</b> · <a href="ja/CHANGELOG.md">日本語</a></sub>

# Changelog

## 0.2.0 (2026-12-25)

Densil now runs many more models and quantizations, and sets itself up for your PC.

### New

- **Run your own GGUF.** `densil launch my-model.gguf` runs it without copying or changing the weights.
- **Pick models from Hugging Face.** `densil launch hf:<owner>/<name>` lists each file with its size, the speed to expect on your PC, and whether it has been verified against llama.cpp.
- **More model families:** Gemma 4 (12B and 31B), Qwen2.5, Qwen3, Mistral, Ministral 3, Granite 4.1, OLMo 3 and GLM-4 have been tested with real models. Seed-OSS, EXAONE 4 and other Llama-family models should run but have not been tested.
- **More quantizations,** from 1-bit to 8-bit, including files that mix formats: IQ, Q2_K–Q8_0, GSQ-RCO, MXFP4 and NVFP4.
- **More ways to speed up.** Besides DFlash-2, Densil can draft with the MTP that comes with a model, the official MTP of Gemma 4, or a small model from the same family. Replies stay the same.
- **Automatic tuning.** The first start measures your PC for about 30 seconds. Densil then chooses where to place the weights, which drafter to use and whether to use the integrated GPU, and keeps learning while it runs.
- `--gpu` selects a graphics card. `densil doctor --report` writes your PC's hardware and speeds to a file for bug reports, without personal information.

### Changed

- **`qwen3.8` is faster: 20.4 tok/s instead of 13.8.** Most of this comes from a smaller quantization (GSQ-RCO IQ3_S), which also cuts the download from 21.5 to 13.8 GB. The [loss in quality](QUALITY.md#comparing-quantizations) is small. If you already have `qwen3.8`, it stays as it is until you [switch](MODELS.md#qwen38-precision).
- `qwen3.8` answers up to 4 requests at once on 8 GB of VRAM, instead of 1.
- Weights are never converted to a lower precision unless you ask. Files that only contain 16-bit weights are the exception; they become 4-bit.

### Compatibility

- Models prepared with 0.1.0 keep working. Models prepared with 0.2.0 do not open in 0.1.0.
- For developers: the engine ABI is now 9 and `.dnst` is at version 4.

### Known limits

- Tested on one PC only: an RTX 4060 Laptop with a Core i7-13620H. Linux is untested.
- An 8-hour stability test has not been run yet.
- MXFP4 and NVFP4 run, but differ from llama.cpp by [slightly more than the tolerance](QUALITY.md#q4_0-mxfp4-and-nvfp4).
- Long inputs are slow to read, at about 40–50 tokens per second with the 27B–30B models.
- Gemma 4 31B on 8 GB of VRAM uses MTP only with one request at a time.

## 0.1.0 (2026-12-23)

The first release.

- Runs Qwen3.8 27B and Muse Glimmer 1.5 30B, sharing the work between the NVIDIA GPU, the CPU and an Intel integrated GPU
- `densil launch` downloads, checks, converts and starts a model
- Chat in the terminal, or an OpenAI-compatible API with tool calls and JSON Schema
- Messages in English or Japanese

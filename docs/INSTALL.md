<sub><b>English</b> · <a href="ja/INSTALL.md">日本語</a></sub>

# Install guide

| To do this | Go to |
|---|---|
| Get started quickly | [Install with one command](#install), then `densil launch` |
| Use a GGUF you already have | [Run it as it is](#use-your-own-gguf) |
| Get a newer version | [Update](#update) |
| Remove Densil | [Uninstall](#uninstall) |
| Build it yourself | [Build from source](SETUP.md) |

## What you need

| | Requirement |
|---|---|
| System | Windows 11 (64-bit) |
| Graphics card | NVIDIA RTX 20 series or newer, 8 GB of VRAM |
| Driver | One that supports CUDA 13 (580 or newer) |
| CPU | AVX2, FMA and F16C (most CPUs since about 2013) |
| RAM | 32 GB |
| Disk | About 35 GB during setup, then 8–19 GB per model. An SSD is recommended |

You don't need the CUDA Toolkit or Python. If your PC has an Intel integrated GPU, Densil uses it automatically.

Densil has been tested on one PC only: an RTX 4060 Laptop, a Core i7-13620H and 32 GB of RAM. It has not been tested on Linux yet.

## Install

Run this in PowerShell. You don't need administrator rights.

```powershell
irm https://raw.githubusercontent.com/funame11/Densil/main/install.ps1 | iex
```

The script downloads the zip from [Releases](https://github.com/funame11/Densil/releases), checks its SHA-256, puts it in `%LOCALAPPDATA%\Programs\Densil`, and adds that folder to your user PATH.

Then choose a model and start:

```powershell
densil launch
```

1. Pick a model ([which one?](MODELS.md)).
2. Densil shows the download size and your free disk space. Check them and press Enter.
3. After the download, Densil converts the model to its own format (`.dnst`) and deletes the GGUF it downloaded. Models chosen with `hf:` are not converted; Densil reads the GGUF directly and keeps it.
4. Choose between a chat and the API server.

If you stop partway, run `densil launch` again to pick up the download where it left off. From the second time on, the model starts right away.

### Skip the questions

```powershell
densil launch qwen3.8 --chat           # start chatting right away
densil launch qwen3.8 --serve --yes    # start the API server without confirming
densil launch qwen3.8 --prepare        # download and convert only
```

| Option | What it does |
|---|---|
| `--dir <folder>` | Where to keep models. You can also set the `DENSIL_MODELS` environment variable |
| `--port <number>` | Port for the API server. The default is 8080 |
| `--keep` | Keep the GGUF after converting it |

## Tune for your PC

The first time it starts, Densil spends about 30 seconds measuring your PC so it can decide where to place the weights. The result is saved, so this happens only once. If you change the GPU, the driver, the memory or similar, Densil says what changed and measures again. It does not measure on battery power, and nothing it measures is sent anywhere.

- To start without measuring, add `--no-measure`. Densil then starts from standard values and adjusts while it runs.
- To measure again, run `densil doctor --measure` while nothing else heavy is going on.
- Densil uses these speeds to decide where to place the weights, which drafter to use and whether to use the integrated GPU. Options such as `--drafter`, `--no-draft` and `--no-igpu` override it. None of these settings changes the model's replies.
- If you set the number of threads with `--threads`, Densil measures once more with that number.
- What Densil learns about the speed while running is saved for each model and used at the next start.
- `densil doctor --report report.json` writes the PC's hardware and measured speeds to a file. It contains no names, file locations or serial numbers, so you can attach it to a bug report.

You can also calibrate with one particular model to make its predictions more accurate. It takes a few minutes, and you normally do not need it.

```powershell
densil doctor "$env:LOCALAPPDATA\densil\models\qwen3.8.dnst" --calibrate
```

## Change the language

Messages are in English. To switch to Japanese, or back:

```powershell
densil lang ja
densil lang en
```

Densil remembers the choice, including for `--help` and API errors. The `DENSIL_LANG` environment variable (`en` or `ja`) comes first if it is set. The language of the model's replies does not change.

## Connect your apps

The API server is OpenAI-compatible. Set the base URL to `http://127.0.0.1:8080/v1` and enter any text as the API key. The [API guide](API.md) lists the supported options.

There is no authentication. If you expose the server to a network, put authentication in front of it.

## Use your own GGUF

```powershell
densil launch C:\models\my-model.gguf
densil launch C:\models\my-model.gguf --draft C:\models\dflash-my-model.gguf
```

Densil first shows whether the model runs on this PC, where the weights will go and how fast to expect it to be. If the model cannot run, it stops and tells you why.

The weights are not copied; they are read from your GGUF. The first time, Densil reads the whole file once to record its checksums. If you change the file, the next `densil launch` sets it up again. If you move it, give the new location.

`--draft` is the small model used for speculative decoding (the drafter). You can leave it out. See [MODELS.md](MODELS.md) for the GGUF files that work.

To make a single file that works without the original GGUF, use `densil convert <model.gguf> --draft <drafter.gguf> -o <name>.dnst`.

## Update

Close Densil, then run the install command again. Your models keep working. The [changelog](CHANGELOG.md) lists what is new.

After updating from 0.1.0, the first start measures your PC, which takes about 30 seconds. `qwen3.8` keeps using the file you already have; [Choose a model](MODELS.md#qwen38-precision) explains how to switch to the new, faster one.

## Where files go

| What | Where |
|---|---|
| Densil | `%LOCALAPPDATA%\Programs\Densil` |
| Models | `%LOCALAPPDATA%\densil\models` (files that point to your own GGUFs are in `links` inside it) |
| Speed measurements and the language setting | `%LOCALAPPDATA%\densil` |

## Uninstall

Delete the folders above. Then open "Edit environment variables for your account" in Windows and remove the `Programs\Densil` entry from PATH. Densil adds nothing else to the registry and installs no services.

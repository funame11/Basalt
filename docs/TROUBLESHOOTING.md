<sub><b>English</b> · <a href="ja/TROUBLESHOOTING.md">日本語</a></sub>

# Troubleshooting

Look for your symptom below. These two commands reveal most causes:

```powershell
densil --version
densil doctor <model.dnst>     # your hardware, free memory, and the plan for placing the weights (the model is optional)
```

## Install

**`densil` is not recognized.**
Open a new PowerShell window. Windows that were already open don't see the change to PATH.

**"compute engine … not found" or "could not load the compute engine".**
Update your NVIDIA driver to 580 or newer. If that doesn't help, run the install command again.

**"no NVIDIA GPU was found".**
Check whether `nvidia-smi` works. If it doesn't, the problem is the driver. Densil does not run on PCs that only have AMD or Intel graphics.

**The PC has two or more NVIDIA GPUs.**
Densil uses the one with the most VRAM. To change this, pass `--gpu` with the number shown by `densil doctor` or part of the name (for example, `densil launch --gpu 2`). The environment variable `CUDA_VISIBLE_DEVICES` is not used.

**The download stops partway.**
Run `densil launch` again to resume it. If a file is damaged, Densil deletes it and downloads it again on the next run.

**Not enough disk space.**
Choose another drive, for example `densil launch --dir D:\models`.

## Starting

**"not enough VRAM" or "not enough RAM".**
The message tells you what is short and by how much.

| Short of | Try |
|---|---|
| RAM | Close browsers and other apps that use a lot of memory |
| VRAM | Close games, video editors and other apps that use the GPU. Shorten the context, for example `-c 4096`. Add `--no-draft` |

**Loading takes about a minute.**
This is normal. Densil reads 13–16 GB and checks all of it.

**The port is already in use.**
Choose another one, for example `densil launch --serve --port 8081`.

## Speed

**It is slower than the published numbers.**
Check these in order:

1. Is another app using the CPU or a lot of memory? Densil uses nearly all of your RAM's bandwidth, so other work slows it down a lot.
2. Is the laptop plugged in?
3. Was the PC measured properly? If something heavy was running during the first start, measure again with `densil doctor --measure`. Corrections saved for each model then start over from the new values.
4. Is it hot? Laptops run 10–20% slower under sustained load.

To watch what is happening, run `densil top` in another window.

**The first token takes a long time.**
Densil reads input at about 50 tokens per second, so a long document can take minutes. When a later request starts with the same text, Densil reuses the part it has already read.

**Requests sent together run one after another.**
Densil runs only as many at once as it can without losing speed, and the rest wait. For the built-in models on 8 GB of VRAM, that is 4. `densil serve <model.dnst> --parallel 8` raises the number, but each request gets slower. Densil decides whether to use a drafter based on that number.

**"Running without the drafter" or "the plan leaves out the drafter".**
There is not enough VRAM for speculative decoding (this also applies to "The small model for drafting does not fit in VRAM"), and speed drops to less than half. Close apps that use the GPU, or lower `--parallel`.

## Replies

**The reply is cut off.**
If `finish_reason` is `length`, it reached the length limit. Reasoning tokens count too, so raise `max_completion_tokens` or set `reasoning_effort` to `low`.

**A request fails with error 400.**
Densil rejects options it does not support instead of ignoring them. See the [API guide](API.md) for what you can use.

**Densil says the `.dnst` version is different, or that the file is not a `.dnst` file.**
The format has changed. Convert the GGUF again.

## Still stuck?

Open an [issue](https://github.com/funame11/Densil/issues) with the output of `densil --version` and `densil doctor <model.dnst>`, and the command you ran.

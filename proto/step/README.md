<sub><b>English</b> · <a href="README.ja.md">日本語</a></sub>

# One-step prototype (P0-09)

Runs the CPU, the integrated GPU, PCIe transfers and the RTX 4060 at the same time with real weights, and measures how long one step takes. The results are in section 3.5 of [DESIGN.md](../../docs/DESIGN.md). The engine itself does not use this code.

```powershell
tools\engine.ps1 -Source proto\step -NoTest
proto\step\build\step.exe --gguf <model.gguf> --T 8 --stream 12 --secs 60 --report 20
```

| Option | Meaning |
|---|---|
| `--T` | Tokens computed at once (8 or 16) |
| `--stream` | Number of FFN layers sent over PCIe. `--vram` (MiB) decides how many stay in VRAM; the rest run on the RAM side |
| `--igpu 0` | Don't use the integrated GPU |
| `--threads` | CPU threads (10 at most) |
| `--check <file>` | On known token sequences, compare the predicted next tokens with llama.cpp's greedy output. The file has the same format as `sequences.txt` from `tools/drafter/make_sequences.py` |
| `--profile 1` | Measure each piece of RTX 4060 work separately |

It uses about 9 GB of RAM and 7.2 GB of VRAM. The drafter only reproduces the amount of computation and makes no candidates.

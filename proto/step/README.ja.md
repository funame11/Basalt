<sub><a href="README.md">English</a> · <b>日本語</b></sub>

# 1 ステップの試作(P0-09)

実際の重みで、CPU、内蔵 GPU、PCIe 転送、RTX 4060 を同時に動かし、1 ステップの時間を測る。結果は `docs/DESIGN.md` の 3.5 にある。エンジン本体には使わない。

```powershell
tools\engine.ps1 -Source proto\step -NoTest
proto\step\build\step.exe --gguf <本体.gguf> --T 8 --stream 12 --secs 60 --report 20
```

| オプション | 意味 |
|---|---|
| `--T` | 1 回に計算するトークン数(8 か 16) |
| `--stream` | PCIe で送る FFN の層数。常駐する層数は `--vram`(MiB)から決まり、残りは RAM 側で計算する |
| `--igpu 0` | 内蔵 GPU を使わない |
| `--threads` | CPU のスレッド数(最大 10) |
| `--check <ファイル>` | 既知のトークン列で、次のトークンの予測を llama.cpp の greedy 出力と比べる。ファイルは `tools/drafter/make_sequences.py` の `sequences.txt` と同じ形式 |
| `--profile 1` | RTX 4060 の処理を 1 つずつ測る |

RAM を約 9 GB、VRAM を約 7.2 GB 使う。ドラフターは計算量だけを再現し、候補は作らない。

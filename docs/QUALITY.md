# 出力の品質

Basalt の出力が正しいことを、性質の違う 3 つの方法で確かめる。

| 確かめること | 方法 | 基準 |
|---|---|---|
| 計算が仕様どおりか | 計算順序の文書(`NUMERICS.md`)をそのまま書いた参照実装と比べる | FFN と活性値の量子化はビット単位で一致。Attention は許容誤差内 |
| 担当や割合で結果が変わらないか | 実際のモデルで設定を変え、ロジットのファイルを比べる | ビット単位で一致 |
| モデルの読み方や構造に誤りがないか | 同じ重みを使う llama.cpp と、位置ごとの確率を比べる | 下の許容差 |

## llama.cpp との比較

2026-12-22 に、llama.cpp b13525 と、同じ GGUF(INT4-Q4_K)から変換した `.dnst` で測った。

### 許容差の根拠

重みは同じでも、活性値(行列積の入力)の扱いが違うため、確率は一致しない。

| 実装 | 活性値 | グローバル層の KV |
|---|---|---|
| llama.cpp CUDA | INT8、**32 個**ごとに 1 つの係数(Q8_1) | f16 |
| llama.cpp CPU | INT8、**256 個**ごとに 1 つの係数(Q8_K) | f16 |
| Basalt | INT8、**256 個**ごとに 1 つの係数 | INT8 |

llama.cpp の活性値の扱いは、同じコミットの `ggml/src/ggml-cuda/mmq.cu` と `ggml-common.h` で確かめた。

CUDA 版は係数の単位が最も細かく、丸めの誤差が小さいので基準にする。llama.cpp の CPU 版と CUDA 版は、どちらも正しいとされている実装である。そこで、**この 2 つの間の差を「量子化方式の違いで生じる差」の大きさとみなし**、Basalt と CUDA 版の差がその 1.5 倍以内に収まることを求める。1.5 倍は、参照実装との比較(`engine/tests/engine_test.cpp`)で使っている余裕と同じにした。モデルの構造、正規化、位置の扱いなどを誤れば、差は特定の位置だけでなく全体に広がるため、平均だけでなく中央値でも判定する。

この許容差は、3 者の測定結果を見たあとで決めた。今後の変更の合否には、同じ基準をそのまま使う。

### 結果

10 系列(コード、日本語、英語、JSON など)、7,794 トークンのうち 698 か所で比べた。CUDA 版を基準とする。

| 指標 | Basalt | llama.cpp CPU | 許容差 | 判定 |
|---|---|---|---|---|
| KL ダイバージェンスの平均 | 0.0091 | 0.0138 | 0.0207 以下 | 合格 |
| 同、中央値 | 0.0024 | 0.0019 | 0.0028 以下 | 合格 |
| 実際の次のトークンの対数確率の差、平均 | 0.092 | 0.099 | 0.149 以下 | 合格 |
| 最も確率の高いトークンの一致 | 96.1 % | 95.3 % | 93.3 % 以上 | 合格 |
| 負の対数尤度(CUDA 版は 3.170) | 3.162 | 3.164 | 差が 0.02 以下 | 合格 |
| 位置 2,112 以降(140 か所)の KL の平均 | 0.0078 | 0.0238 | 0.0357 以下 | 合格 |

- 最後の行は、ローカル層の範囲(2,048)を超え、KV の循環バッファが一周したあとの位置である。離れた位置で差が広がる様子はない。
- KL の最大値は Basalt が 0.62、CPU 版が 2.21。どちらも、差が大きいのは一部の位置に限られる。
- 負の対数尤度は 3 者でほぼ等しく、Basalt の予測が全体として悪くなってはいない。

### 限界

- 1 つのモデル、10 系列だけの結果である。ほかのモデルでは測り直す。
- 比べたのは位置ごとの確率で、長い文章を生成したときの品質や、ベンチマークの正答率は測っていない。
- 許容差の範囲に収まる小さな誤りは、この比較では見つけられない。その部分は参照実装とのテストで補う。

## 担当を変えたときの一致

2 系列、814 トークンのロジットが、次の 4 通りでビット単位で一致した。

| 常駐 | 転送 | RAM 側 | まとめて計算するトークン数 | 内蔵 GPU |
|---|---|---|---|---|
| 18 | 9 | 25 | 64 | あり |
| 20 | 0 | 32 | 64 | あり |
| 5 | 3 | 44 | 16 | あり |
| 18 | 14 | 20 | 64 | なし |

内蔵 GPU の割合は実行中に自動で変わる。割合を固定した場合の一致は `engine_test.cpp` で確かめている。

## 再実行

```powershell
.\tools\drafter\build.ps1 -Source tools\quality\llama_logits.cpp
$env:PATH = "C:\MyFolder\AI\llama-cpp\bin;$env:PATH"
.\tools\drafter\build\llama_logits.exe C:\MyFolder\AI\llama-cpp\bin <本体.gguf> bench\raw\quality.txt cuda.bin cuda
.\tools\drafter\build\llama_logits.exe C:\MyFolder\AI\llama-cpp\bin <本体.gguf> bench\raw\quality.txt cpu.bin cpu
cargo run --release -p basalt-sched --example logits -- <モデル.dnst> bench\raw\quality.txt basalt.bin
uv run --no-project --python 3.12 --with numpy tools\quality\compare.py bench\raw\quality.txt cuda.bin "Basalt=basalt.bin" "llama CPU=cpu.bin"
```

CPU 版は約 10 分、ほかは 1〜3 分かかる。入力は `bench/raw/sequences.txt`(`tools/drafter/make_sequences.py` で作る)から、1,000 トークン未満の 9 系列と 4,360 トークンの 1 系列を選んだ。

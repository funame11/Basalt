<sub><a href="../MODELS.md">English</a> · <b>日本語</b></sub>

# モデルを選ぶ

| こう使いたい | 選ぶもの |
|---|---|
| 迷っている、日本語やツールを使う | `densil launch qwen3.8` |
| 速さを優先する | `densil launch muse` |
| 手元の GGUF を使う | [ほかの GGUF](#ほかの-gguf) |

## 一覧にあるモデル

`densil launch` が、取得、検査、変換まで行います。どちらも、VRAM 8 GB と RAM 32 GB の PC で動くことを確かめました。

| | Qwen3.8 27B | Muse Glimmer 1.5 30B |
|---|---|---|
| 指定 | `qwen3.8` | `muse` |
| 取得する大きさ | 21.5 GB | 17.6 GB |
| 変換後の大きさ | 16.8 GB | 16.2 GB |
| 重みの精度 | 4 bit(出力ヘッドは 6 bit) | 4 bit |
| 投機(DFlash-2) | あり | あり |
| 同時に進めるリクエスト(既定) | 1 件 | 4 件まで |
| 推論の強さ | `none`、`low`、`medium`、`xhigh` | `low`、`medium`、`high`、`xhigh` |
| ツール呼び出し、JSON Schema | あり | あり |
| 画像の入力 | なし | なし |
| 速さ(単一、平均) | 13.8 tok/s | 16.4 tok/s |
| 配布元 | [ggml-org](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) | [meta-models](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) |

モデルには、それぞれの配布元の利用条件が適用されます。

### Qwen3.8 の精度

配布されている GGUF は、FFN が 4 bit、Attention と出力ヘッドが 8 bit です。そのままでは 8 GB の VRAM に載らないため、変換のときに Attention を 4 bit、出力ヘッドを 6 bit に落とします。元の GGUF と最も確率の高いトークンが一致した割合は 96.7 % で、llama.cpp を同じ精度にした場合(96.1 %)と同じくらいです([測定](QUALITY.md#qwen38-27b))。

### 同時に進める数

API サーバーは、速さを保てる範囲で同時数を決めます。Qwen3.8 はリクエストごとに使う VRAM が多く、8 GB では 1 件です。残りは順番を待ちます。`densil serve <モデル.dnst> --parallel 4` のように指定すると、投機に使うドラフターが VRAM に載らなくなることがあります。

### 会話の続き

どちらのモデルも、同じ書き出しの 2 回目からは、読み終えた部分を使い回します。Qwen3.8 は、途中の好きな位置には戻れない仕組み(線形 Attention)を含むため、使い回せる位置が限られます。控えは 8 か所までで、RAM を約 1.2 GB 使います。

## ほかの GGUF

```powershell
densil convert <本体.gguf> --draft <ドラフター.gguf> -o <名前>.dnst
densil doctor <名前>.dnst     # この PC で動くかと、置き場所の計画
```

| 種類 | 状態 |
|---|---|
| Qwen3.5〜3.8 の Dense モデル、Q4_K 以上 | 動きます。確かめたのは Qwen3.8 27B だけです |
| Muse Glimmer 1.5 の INT4 | 動きます |
| Llama 系、Qwen3(Q4_K か Q6_K) | 動きますが、**実物では未検証です。** 専用のドラフターはありません |
| MoE、画像や音声の入力、4 bit 未満の量子化 | 対応していません |

`--draft` には、そのモデル用に作られた DFlash-2 のドラフターを指定します。別のモデルのものは使えません。

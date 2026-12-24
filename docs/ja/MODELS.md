<sub><a href="../MODELS.md">English</a> · <b>日本語</b></sub>

# モデルを選ぶ

| こう使いたい | 選ぶもの |
|---|---|
| 迷っている、速さを優先する、推論なしで使う | `densil launch qwen3.8` |
| 配布元が作った 4 bit をそのまま使う | `densil launch muse` |
| 小さくてもよいので、とにかく速くしたい | `densil launch hf:unsloth/gemma-4-12b-it-GGUF` |
| 手元の GGUF を使う | [ほかの GGUF](#ほかの-gguf) |

## 一覧にあるモデル

`densil launch` が、取得、検査、変換まで行います。どちらも、VRAM 8 GB と RAM 32 GB の PC で動くことを確かめました。

| | Qwen3.8 27B | Muse Glimmer 1.5 30B |
|---|---|---|
| 指定 | `qwen3.8` | `muse` |
| 取得する大きさ | 13.8 GB | 17.6 GB |
| 変換後の大きさ | 13.1 GB | 16.2 GB |
| 重みの精度 | 平均で約 3.5 bit(GSQ-RCO IQ3_S) | 4 bit |
| 投機(DFlash-2) | あり | あり |
| 同時に進めるリクエスト(既定) | 4 件まで | 4 件まで |
| 推論の強さ | `none`、`low`、`medium`、`xhigh` | `low`、`medium`、`high`、`xhigh` |
| ツール呼び出し、JSON Schema | あり | あり |
| 画像の入力 | なし | なし |
| 速さ(単一、平均) | 20.9 tok/s | 18.1 tok/s |
| 配布元 | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)(ドラフターは [ggml-org](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF)) | [meta-models](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) |

モデルには、それぞれの配布元の利用条件が適用されます。

### Qwen3.8 の精度

GSQ-RCO は、行列ごとに 14 種類の形式から選んで、品質の低下を抑えながら小さくした量子化です。Densil は、値を変えずにそのまま使います。広く配布されている Q4_K_M と比べると、取得する大きさは約 3 分の 2 で、品質の低下はわずかです([測定](QUALITY.md#量子化どうしの比較))。

| 選択肢 | 速さ | 使い方 |
|---|---|---|
| IQ3_S(標準) | 20.9 tok/s | `densil launch qwen3.8` |
| IQ3_XXS(さらに速い) | 24.1 tok/s | `densil launch hf:ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF --draft hf:ggml-org/Qwen3.8-27B-GGUF` で選ぶ |
| Q4_K_M の Attention を 4 bit に落とす | 16.5 tok/s | `densil convert <本体.gguf> --draft <ドラフター.gguf> --quant-attention q4_k --quant-output q6_k -o <名前>.dnst` |

2026-12-24 より前に用意した `qwen3.8` は、3 つ目と同じものです。そのまま使えます。新しい標準に替えるには、モデルのフォルダにある `qwen3.8.dnst` を消してから、もう一度 `densil launch qwen3.8` を実行します。

### 同時に進める数

API サーバーは、速さを保てる範囲で同時数を決めます。一覧の 2 つは、VRAM 8 GB で 4 件までです。残りは順番を待ちます。大きいモデルでは 1 件になることがあります。`densil serve <モデル.dnst> --parallel 8` のように増やすと、投機に使うドラフターが VRAM に載らなくなることがあります。

### 会話の続き

どちらのモデルも、同じ書き出しの 2 回目からは、読み終えた部分を使い回します。Qwen3.8 は、途中の好きな位置には戻れない仕組み(線形 Attention)を含むため、使い回せる位置が限られます。控えは 8 か所までで、RAM を約 1.2 GB 使います。

## ほかの GGUF

```powershell
densil launch <本体.gguf> --draft <ドラフター.gguf>    # 手元のファイル
densil launch hf:<所有者>/<名前>                       # Hugging Face から選ぶ
```

`hf:` では、配布されている GGUF ごとに、大きさ、この PC での速さの見込み、ドラフターを使えるかを表示します。このとき読むのは目次だけです。1 つ選ぶと、取得して SHA-256 を確かめます。`hf:<所有者>/<名前>/<ファイル.gguf>` でファイルを、`hf:<所有者>/<名前>@<版>` で版を指定できます。

- 「検証済み」は、同じ GGUF を使う llama.cpp と、確率の差が[許容差](QUALITY.md)に収まったファイルです。「未検証」でも動きますが、出力の正しさは確かめていません。
- DFlash-2 のドラフターが一緒に配布されていれば、自動で使います。別の場所にあるものは、`--draft hf:<所有者>/<名前>` で指定します。
- GGUF に MTP の層が入っていれば(ファイル名に `mtp` が付くものなど)、専用のドラフターがなくても投機で速くなります。今は Qwen3.5〜3.8 の MTP に対応しています。
- Gemma 4 では、公式の MTP が別のファイル(`mtp-gemma-4-…`)になっています。同じ場所で配布されていれば、自動で使います。
- 利用条件への同意が要るモデルは、自分で取得してから `densil launch <ファイル.gguf>` で動かしてください。

重みは写さず、量子化も変えません。16 bit だけの GGUF は例外で、4 bit に変換します。

| 種類 | 状態 |
|---|---|
| Qwen3.5〜3.8 の Dense モデル | 動きます。確かめたのは Qwen3.8 27B だけです |
| Muse Glimmer 1.5 の INT4 | 動きます |
| Qwen3 | 動きます。確かめたのは Qwen3 14B です。小型モデルを付けると速くなります |
| Mistral | 動きます。確かめたのは Mistral Small 3.2 24B です。専用のドラフターはありません |
| Qwen2.5 | 動きます。確かめたのは Qwen2.5 7B です。DeepSeek-R1-Distill-Qwen も同じ構造です |
| Ministral 3、Devstral 2 | 動きます。確かめたのは Ministral 3 8B です。画像の入力には対応していません |
| Granite 4.1 | 動きます。確かめたのは Granite 4.1 8B です |
| OLMo 3 | 動きます。確かめたのは OLMo 3 7B です |
| GLM-4 32B | 動きます。確かめたのは GLM-4 32B 0414 です |
| Gemma 4 の 12B、31B | 動きます。両方とも確かめました。公式の MTP で速くなります。VRAM 8 GB では、31B は同時 2 件までで、MTP を使えるのは 1 件のときだけです。画像と音声の入力には対応していません |
| Seed-OSS、EXAONE 4 | 動くはずですが、**実物では未検証です。** 文字の分割だけは、llama.cpp との一致を確かめました |
| ほかの Llama 系 | 動きますが、**実物では未検証です。** 専用のドラフターはありません |
| Gemma 3、Gemma 4 の E2B、E4B、26B | 対応していません |
| MoE、画像や音声の入力 | 対応していません |

使える量子化は、IQ1_S〜IQ4_XS、IQ4_NL、Q2_K〜Q6_K、Q2_0、Q8_0、NVFP4、MXFP4、Q4_0、Q4_1、Q5_0、Q5_1 です。Q4_1 と Q5_1 は、RAM に置いた層の計算が遅めです。MXFP4 と NVFP4 は動きますが、llama.cpp との差が[許容差を少し超えています](QUALITY.md#q4_0mxfp4nvfp4)。選べるなら、同じくらいの大きさの Q4_K_M か IQ4_XS をおすすめします。倍率(`.scale`)のない NVFP4 のファイルは、llama.cpp と同じく断ります。`imatrix` や GSQ-RCO のように、行列ごとに形式が違うものも、そのまま使えます。

### 量子化の選び方

同じモデルにいくつもの量子化があるときは、次の順に選んでください。

1. **量子化を意識した学習(QAT)やモデル専用の量子化(GSQ-RCO など)があれば、それを使います。** 同じ大きさなら、品質の低下が小さくなります。
2. **なければ Q4_K_M を使います。** 遅いと感じたら、IQ4_XS、IQ3_S、IQ3_XXS の順に小さくします。
3. **Q8_0 や Q6_K は、モデルが VRAM に収まるときだけにします。** 収まらないと、読む量が増えた分だけ遅くなります。

| Qwen3.8 27B での例 | 取得する大きさ | 速さ | 品質の低下(負の対数尤度の増え方) |
|---|---|---|---|
| 4 bit(Q4_K_M の Attention を 4 bit に落としたもの) | 21.5 GB | 16.5 tok/s | 0.010 |
| 平均で約 3.5 bit(GSQ-RCO IQ3_S) | 13.8 GB | 20.9 tok/s | 0.021 |
| さらに小さいもの(GSQ-RCO IQ3_XXS) | 12.2 GB | 24.1 tok/s | 0.051 |

VRAM に収まらないモデルでは、小さい量子化ほど速くなります。大きさには、ドラフターを含みます。詳しくは[測定](QUALITY.md#量子化どうしの比較)を見てください。`densil launch hf:` の一覧に出る速さの見込みも、選ぶときの目安になります。

### ドラフターを付ける

`--draft` には、次のどちらかを指定します。

- **そのモデル用に作られた DFlash-2 のドラフターか、Gemma 4 の MTP のファイル。** 別のモデルのものは使えません。
- **同じ系列の小さなモデル。** 専用のドラフターがないモデルも速くできます。語彙が違うモデルは断ります。

```powershell
densil launch hf:bartowski/Qwen_Qwen3-14B-GGUF/Qwen_Qwen3-14B-Q4_K_M.gguf --draft hf:bartowski/Qwen_Qwen3-0.6B-GGUF
```

この組み合わせでは、14.7 tok/s が 26.2 tok/s になりました([測定](BASELINE.md))。小さなモデルは VRAM を 0.9 GB ほど使います。`run`、`serve`、`bench` では、用意済みの `.dnst` を `--draft-model` で指定します。

DFlash-2 と MTP の両方があるときは、DFlash-2 を使います。VRAM に載らなければ、小さい MTP に替えます。自分で選ぶなら、`run`、`serve`、`bench` に `--drafter mtp` か `--drafter dflash2` を付けます。どれを使っても、使わなくても、出力は変わりません。

ツール呼び出しは、Muse Glimmer、Qwen3 以降、Mistral、Gemma 4 の書式で使えます。Qwen3 は、推論が長くなって上限に達することがあります。その場合は `reasoning_effort` を `none` にしてください。Gemma 4 は、`reasoning_effort` を指定しなければ推論しません。`low` などを指定すると推論します(強さの区別はありません)。

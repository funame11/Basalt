<sub><a href="../INSTALL.md">English</a> · <b>日本語</b></sub>

# 導入

Densil を初めて入れる人、更新する人のための説明です。

| したいこと | 方法 |
|---|---|
| すぐに使う | [1 行のコマンドで入れる](#入れる) → `densil launch` |
| 手元の GGUF を使う | [そのまま使う](#手元の-gguf-を使う) |
| 新しい版にする | [更新](#更新) |
| 取り除く | [削除](#削除) |
| 自分でビルドする | [ソースからのビルド](SETUP.md) |

## 必要なもの

| 項目 | 条件 |
|---|---|
| OS | Windows 11(64 bit) |
| GPU | NVIDIA RTX 20 シリーズ以降、VRAM 8 GB |
| ドライバ | CUDA 13 に対応するもの(580 以降) |
| CPU | AVX2、FMA、F16C に対応するもの(2013 年ごろ以降のほとんどの製品) |
| RAM | 32 GB |
| ディスク | 用意するときに約 35 GB、その後はモデル 1 つにつき 8〜19 GB。SSD を勧めます |

CUDA Toolkit や Python は要りません。Intel の内蔵 GPU があれば、自動で使います。

動作を確かめたのは、RTX 4060 Laptop と Core i7-13620H、RAM 32 GB の PC 1 台だけです。Linux ではまだ確かめていません。

## 入れる

PowerShell で実行します。管理者の権限は要りません。

```powershell
irm https://raw.githubusercontent.com/funame11/Densil/main/install.ps1 | iex
```

[Release](https://github.com/funame11/Densil/releases) から zip を取得し、SHA-256 を確かめて、`%LOCALAPPDATA%\Programs\Densil` に置きます。そのフォルダを、利用者の PATH に加えます。

続けて、モデルを選んで始めます。

```powershell
densil launch
```

1. モデルを選びます([どれを選ぶか](MODELS.md))。
2. 取得する大きさと、ディスクの空きが表示されます。確かめて、Enter を押します。
3. 取得が終わると、Densil の形式(`.dnst`)に変換します。変換が済んだ GGUF は消します。`hf:` で選んだモデルは変換せず、GGUF を残して直接読みます。
4. 対話か、API サーバーかを選びます。

途中で止めても、もう一度 `densil launch` を実行すれば、続きから取得します。2 回目からは、すぐに起動します。

### 選ばずに始める

```powershell
densil launch qwen3.8 --chat           # すぐ対話を始める
densil launch qwen3.8 --serve --yes    # 確認せずに API サーバーを動かす
densil launch qwen3.8 --prepare        # 取得と変換だけ
```

| 指定 | 内容 |
|---|---|
| `--dir <フォルダ>` | モデルを置く場所。環境変数 `DENSIL_MODELS` でも指定できます |
| `--port <番号>` | API サーバーのポート。既定は 8080 |
| `--keep` | 変換した後も GGUF を残す |

## 速さを合わせる

最初の起動で、PC の速さを 30 秒ほどかけて測ります。重みの置き場所を決めるのに使い、結果は保存するので、次からは測りません。GPU やドライバ、メモリなどを変えると、理由を示して測り直します。電池で動いているときは測りません。測った値を外へ送ることはありません。

- 測らずに始めるには、`--no-measure` を付けます。その場合は標準の値から始め、動かしながら合わせます。
- 測り直すには、ほかの重い作業をしていないときに `densil doctor --measure` を実行します。
- 重みの置き場所、ドラフター、内蔵 GPU を使うかどうかは、測った速さから自動で決まります。`--drafter`、`--no-draft`、`--no-igpu` などを付けると、その指定を優先します。どの設定でも、モデルの返事は変わりません。
- `--threads` で計算のスレッド数を指定すると、その数での速さを初回だけ測ります。
- 動かしている間にわかった速さはモデルごとに保存し、次の起動で使います。
- `densil doctor --report report.json` は、PC の構成と測った速さをファイルに書きます。名前、ファイルの場所、固有の番号は含みません。不具合の報告に添えるときに使えます。

特定のモデルの見込みをさらに正確にしたいときは、そのモデルで較正することもできます。数分かかります。ふだんは要りません。

```powershell
densil doctor "$env:LOCALAPPDATA\densil\models\qwen3.8.dnst" --calibrate
```

## 表示の言語を変える

標準は英語です。日本語にするとき、英語に戻すときは、次を実行します。

```powershell
densil lang ja
densil lang en
```

設定は保存され、`--help` や API のエラーにも効きます。環境変数 `DENSIL_LANG`(`en` か `ja`)があれば、そちらを優先します。モデルの返事の言語は変わりません。

## アプリから使う

API サーバーは OpenAI 互換です。接続先に `http://127.0.0.1:8080/v1` を指定し、API キーには適当な文字を入れます。使える項目は [API の説明](API.md) にあります。

認証はないので、外へ公開する場合は手前に置いてください。

## 手元の GGUF を使う

```powershell
densil launch C:\models\my-model.gguf
densil launch C:\models\my-model.gguf --draft C:\models\dflash-my-model.gguf
```

最初に、この PC で動くか、重みをどこに置くか、どのくらいの速さかを表示します。動かないモデルは、理由を示して止まります。

重みは写さず、元の GGUF から読みます。初回だけ、中身を確かめるために全体を 1 度読みます。元のファイルを変えたときは、次の `densil launch` で準備し直します。移したときは、新しい場所を指定してください。

`--draft` は投機に使う小さなモデル(ドラフター)で、省略できます。使える GGUF は [MODELS.md](MODELS.md) にあります。

元の GGUF がなくても使える 1 つのファイルにまとめるときは、`densil convert <本体.gguf> --draft <ドラフター.gguf> -o <名前>.dnst` を使います。

## 更新

Densil を終わらせてから、最初と同じコマンドをもう一度実行します。モデルはそのまま使えます。新しくなった点は [変更点](CHANGELOG.md) にあります。

0.1.0 から更新したときは、最初の起動で PC の速さを 30 秒ほどかけて測ります。`qwen3.8` は、前に用意したファイルを使い続けます。速い新しい標準に替える方法は、[モデルを選ぶ](MODELS.md#qwen38-の精度) にあります。

## ファイルの場所

| 内容 | 場所 |
|---|---|
| 本体 | `%LOCALAPPDATA%\Programs\Densil` |
| モデル | `%LOCALAPPDATA%\densil\models`(手元の GGUF を指すファイルは、その中の `links`) |
| 速さの測定の結果、言語の設定 | `%LOCALAPPDATA%\densil` |

## 削除

上の 3 つのフォルダを消し、Windows の「環境変数を編集」で、PATH から `Programs\Densil` の行を消します。レジストリやサービスには、ほかに何も加えていません。

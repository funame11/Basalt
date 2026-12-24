<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/brand/densil-lockup-dark.svg">
    <img src="docs/media/brand/densil-lockup-light.svg" alt="Densil" width="340">
  </picture>
</p>

<h3 align="center">VRAM に収まらない大きな AI を、ノート PC 1 台で動かす。</h3>
<p align="center">12B〜31B のモデルと、手元で会話し、API から使えます。</p>

<p align="center">
  <a href="#モデル">モデル</a> · <a href="#導入"><b>導入</b></a> ·
  <a href="#必要なもの">必要なもの</a> · <a href="#使い方">使い方</a> ·
  <a href="#速さ">速さ</a> · <a href="#文書">文書</a>
</p>

<p align="center">
  <a href="https://github.com/funame11/Densil/releases/latest"><img src="https://img.shields.io/github/v/release/funame11/Densil?label=download&color=0b7a86" alt="最新の Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT ライセンス"></a>
  <a href="#必要なもの"><img src="https://img.shields.io/badge/platform-Windows%2011-8250df" alt="Windows 11"></a>
  <a href="docs/ja/SETUP.md"><img src="https://img.shields.io/badge/Rust-1.99%2B-d9703c" alt="Rust 1.99+"></a>
  <a href="docs/ja/SETUP.md"><img src="https://img.shields.io/badge/CUDA-13.x-76b900" alt="CUDA 13.x"></a>
</p>

<p align="center"><sub><a href="README.md">English</a> · <b>日本語</b></sub></p>

**無料で、オープンソースです。** NVIDIA GPU、CPU、内蔵 GPU が 1 つのモデルを分担して計算します。速くするために出力を変えることはありません。分担、投機、同時実行のどれを変えても、同じ PC なら同じ返事になります。

## モデル

| モデル | 取得 | 速さ | 特徴 |
|---|---|---|---|
| **Qwen3.8 27B**(`qwen3.8`) | 13.8 GB | 20.4 tok/s | 迷ったらこれ。推論の強さを選べ、推論なしも可 |
| **Muse Glimmer 1.5 30B**(`muse`) | 17.6 GB | 17.0 tok/s | 配布元が作った 4 bit の重みをそのまま使う |
| **Gemma 4 12B**(`hf:unsloth/gemma-4-12b-it-GGUF`) | 7.6 GB | 52.3 tok/s | 速い |
| **Gemma 4 31B**(`hf:unsloth/gemma-4-31B-it-GGUF`) | 18.8 GB | 12.1 tok/s | 確かめた中で最も大きい。1 件ずつ動かす |

速さは、RTX 4060 Laptop(VRAM 8 GB)で 1 件ずつ動かしたときの平均です。どれもツール呼び出しと JSON Schema に対応します。

**好きなモデルも使えます。** 手元や Hugging Face の GGUF を、重みを変えずに動かします。Qwen、Mistral、Granite、OLMo、GLM-4 などの系列と、1 bit から 8 bit までの量子化に対応します。[モデルの選び方](docs/ja/MODELS.md)

## 導入

PowerShell で実行します。管理者の権限、CUDA Toolkit、Python は要りません。

```powershell
irm https://raw.githubusercontent.com/funame11/Densil/main/install.ps1 | iex
```

続けて、モデルを選びます。取得、検査、変換、起動まで案内します。

```powershell
densil launch
```

> [!TIP]
> 画面の表示は、はじめは英語です。`densil lang ja` を 1 回実行すると、日本語になります。

[詳しい導入の説明](docs/ja/INSTALL.md) · [ソースからのビルド](docs/ja/SETUP.md) · [困ったとき](docs/ja/TROUBLESHOOTING.md)

## 必要なもの

| 項目 | 条件 |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA RTX 20 シリーズ以降、VRAM 8 GB、ドライバ 580 以降 |
| RAM | 32 GB |
| ディスク | 用意するときに約 35 GB、その後はモデル 1 つにつき 8〜19 GB |

確かめた PC は、RTX 4060 Laptop と Core i7-13620H の 1 台だけです。Linux は未検証です。

## 使い方

| したいこと | コマンド |
|---|---|
| 対話する | `densil launch qwen3.8 --chat` |
| 手元の GGUF を動かす | `densil launch C:\models\my-model.gguf` |
| Hugging Face の GGUF から選ぶ | `densil launch hf:unsloth/gemma-4-12b-it-GGUF` |
| API サーバーを動かす | `densil launch qwen3.8 --serve` |
| 速さと配置を見る | `densil top`(サーバーを動かしている間、別のウィンドウで) |
| PC の速さを測り直す(最初の起動では自動で測る) | `densil doctor --measure` |
| 表示を日本語にする | `densil lang ja`(英語に戻すには `densil lang en`) |

API は OpenAI 互換です。接続先を `http://127.0.0.1:8080/v1` にすれば、OpenAI に対応したツールから使えます。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(model="densil", messages=[{"role": "user", "content": "こんにちは"}])
print(r.choices[0].message.content)
```

認証はありません。既定では、この PC からしか接続できません。[API の説明](docs/ja/API.md)

## 速さ

同じ PC で、同じ精度の重みを使う llama.cpp(b13525、設定は調整済み)と比べました(2026-12-24)。

| 1 件の生成速度(tok/s) | llama.cpp | Densil | 比 |
|---|---|---|---|
| Qwen3.8 27B、1 件 | 4.3 | **20.4** | 4.7 倍 |
| Qwen3.8 27B、同時 4 件 | 2.9 | **9.9** | 3.4 倍 |
| Muse Glimmer 1.5 30B、1 件 | 4.7 | **17.0** | 3.6 倍 |
| Muse Glimmer 1.5 30B、同時 4 件 | 2.2 | **9.3** | 4.3 倍 |

どれも投機を使った値です。Densil は DFlash-2 を使います。llama.cpp は、Muse では DFlash-2、Qwen3.8 ではモデルに入っている MTP を使いました。投機を使わない場合、Qwen3.8 の 1 件は 4.4 対 7.1 です。

**苦手なこと。** 長い入力を読むのは遅く、毎秒 40〜50 トークンほどです。数千トークンの文書を渡すと、1〜2 分待ちます。Muse Glimmer に 8 件ほど同時に送ると、最初の返事までの時間は llama.cpp より長くなります。使い続けて熱くなると、1〜2 割遅くなります。[測定の条件と、負けている点](docs/ja/BASELINE.md)

## 文書

| 使う人向け | 仕組みを知りたい人向け |
|---|---|
| [導入](docs/ja/INSTALL.md) | [設計と根拠](docs/ja/DESIGN.md) |
| [モデルを選ぶ](docs/ja/MODELS.md) | [出力の品質](docs/ja/QUALITY.md) |
| [API](docs/ja/API.md) | [速度の比較](docs/ja/BASELINE.md) |
| [困ったとき](docs/ja/TROUBLESHOOTING.md)、[変更点](docs/ja/CHANGELOG.md) | [計算の順序と丸め](docs/ja/NUMERICS.md)、[ファイル形式](docs/ja/FORMAT.md)、[エンジンの境界](docs/ja/ABI.md) |
| | [ソースからのビルド](docs/ja/SETUP.md)、[すべての文書](docs/ja/README.md) |

## ライセンス

Densil は [MIT ライセンス](LICENSE) です。使っている第三者のソフトウェアは [THIRD_PARTY.md](THIRD_PARTY.md) にあります。モデルには、それぞれの配布元の条件が適用されます。

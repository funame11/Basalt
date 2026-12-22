<h1 align="center">Basalt</h1>

<h3 align="center">VRAM に収まらない大きな AI を、ノート PC 1 台で動かす。</h3>
<p align="center">27B〜30B のモデルと、手元で会話し、API から使えます。</p>

<p align="center">
  <a href="#モデル">モデル</a> · <a href="#導入"><b>導入</b></a> ·
  <a href="#必要なもの">必要なもの</a> · <a href="#使い方">使い方</a> ·
  <a href="#速さ">速さ</a> · <a href="#文書">文書</a>
</p>

NVIDIA GPU、CPU、内蔵 GPU が 1 つのモデルを分担して計算します。速くするために出力を変えることはありません。分担、投機、同時実行のどれを変えても、同じ PC なら同じ返事になります。

## モデル

| モデル | 取得 | 速さ | 特徴 |
|---|---|---|---|
| **Qwen3.8 27B** | 21.5 GB | 13.8 tok/s | 推論の強さを選べる。推論なしも可 |
| **Muse Glimmer 1.5 30B** | 17.6 GB | 16.4 tok/s | 2 つのうちで速い |

速さは、RTX 4060 Laptop(VRAM 8 GB)で 1 件ずつ動かしたときの平均です。どちらもツール呼び出しと JSON Schema に対応します。[選び方と、ほかの GGUF](docs/MODELS.md)

## 導入

PowerShell で実行します。管理者の権限、CUDA Toolkit、Python は要りません。

```powershell
irm https://raw.githubusercontent.com/funame11/Basalt/main/install.ps1 | iex
```

続けて、モデルを選びます。取得、検査、変換、起動まで案内します。

```powershell
basalt launch
```

> **最初の Release はまだ公開していません。** 公開するまで、上のコマンドは使えません。それまでは [ソースからビルド](docs/SETUP.md) してください。

[詳しい導入の説明](docs/INSTALL.md) · [ソースからのビルド](docs/SETUP.md) · [困ったとき](docs/TROUBLESHOOTING.md)

## 必要なもの

| 項目 | 条件 |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA RTX 20 シリーズ以降、VRAM 8 GB、ドライバ 580 以降 |
| RAM | 32 GB |
| ディスク | 用意するときに約 40 GB、その後はモデル 1 つにつき約 17 GB |

確かめた PC は、RTX 4060 Laptop と Core i7-13620H の 1 台だけです。Linux は未検証です。

## 使い方

| したいこと | コマンド |
|---|---|
| 対話する | `basalt launch qwen3.8 --chat` |
| API サーバーを動かす | `basalt launch qwen3.8 --serve` |
| 速さと配置を見る | `basalt top`(サーバーを動かしている間、別のウィンドウで) |
| この PC に合わせて調整する | `basalt doctor <モデル.dnst> --calibrate` |

API は OpenAI 互換です。接続先を `http://127.0.0.1:8080/v1` にすれば、OpenAI に対応したツールから使えます。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(model="basalt", messages=[{"role": "user", "content": "こんにちは"}])
print(r.choices[0].message.content)
```

認証はありません。既定では、この PC からしか接続できません。[API の説明](docs/API.md)

## 速さ

同じ PC で、同じ精度の重みを使う llama.cpp(b13525、設定は調整済み)と比べました。

| 1 件の生成速度(tok/s) | llama.cpp | Basalt | 比 |
|---|---|---|---|
| Qwen3.8 27B、1 件 | 7.1 | **13.8** | 1.95 倍 |
| Qwen3.8 27B、同時 4 件 | 2.4 | **5.5** | 2.33 倍 |
| Muse Glimmer 1.5 30B、1 件 | 4.8 | **16.4** | 3.40 倍 |
| Muse Glimmer 1.5 30B、同時 4 件 | 2.2 | **8.3** | 3.78 倍 |

どちらも投機(DFlash-2)を使った値です。使わない場合、Qwen3.8 の 1 件では 5.2 対 4.9 で、llama.cpp のほうがわずかに速くなります。

**苦手なこと。** 長い入力を読むのは遅く、毎秒 40〜50 トークンほどです。数千トークンの文書を渡すと、1〜2 分待ちます。同時に多くのリクエストを送ると、最初の返事までの時間は llama.cpp より長くなります。使い続けて熱くなると、1〜2 割遅くなります。[測定の条件と、負けている点](docs/BASELINE.md)

## 文書

| 使う人向け | 仕組みを知りたい人向け |
|---|---|
| [導入](docs/INSTALL.md) | [設計と根拠](docs/DESIGN.md) |
| [モデルを選ぶ](docs/MODELS.md) | [出力の品質](docs/QUALITY.md) |
| [API](docs/API.md) | [速度の比較](docs/BASELINE.md) |
| [困ったとき](docs/TROUBLESHOOTING.md) | [計算の順序と丸め](docs/NUMERICS.md)、[ファイル形式](docs/FORMAT.md)、[エンジンの境界](docs/ABI.md) |
| | [ソースからのビルド](docs/SETUP.md)、[計画と記録](docs/PLAN.md) |

## ライセンス

Basalt 自体のライセンスは、まだ決まっていません。 使っている第三者のソフトウェアは [THIRD_PARTY.md](THIRD_PARTY.md) にあります。モデルには、それぞれの配布元の条件が適用されます。

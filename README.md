# Basalt

VRAM に収まらない大きな Dense LLM を、ゲーミングノート 1 台で実用的な速さで動かす推論エンジンです。NVIDIA GPU、CPU、内蔵 GPU が 1 つのモデルを分担し、DFlash-2 の投機デコードと OpenAI 互換の API を備えています。

RTX 4060 Laptop(VRAM 8 GB)で Muse Glimmer 1.5 30B(INT4、15.7 GB)を動かすと、単一のリクエストで平均 16.4 tok/s、同じ PC の llama.cpp の 3.4 倍です。目標にしていた 20 tok/s には届いていません。

## できること

- **速さのために出力を変えない。** 層の分担、投機、同時実行のどれを変えても、同じ PC なら同じトークン列になります。
- **置き場所の自動調整。** 空き VRAM と RAM から重みの配置を決め、実行中もメモリの逼迫と発熱に合わせて見直します。足りなければ、理由と不足量を示して起動しません。
- **OpenAI 互換の API。** ストリーミング、JSON Schema に合う出力、ツール呼び出し、Prometheus 形式の計測値。

### 対応するモデル

| モデル | 入力 | 条件 |
|---|---|---|
| Muse Glimmer 1.5 | INT4 の GGUF、SafeTensors | INT4 の GGUF は VRAM に収まらなくても動きます。DFlash-2 とツール呼び出しに対応 |
| Llama 系、Qwen3 | Q4_K / Q6_K の GGUF | **すべて VRAM に載る場合だけ。** ヘッドの次元が 128 のもの。投機とツール呼び出しはなし。**実物のモデルではまだ確かめていません** |

MoE、画像入力、4 bit 未満の量子化には対応しません。

## 必要なもの

- Windows 11、NVIDIA GPU(RTX 20 シリーズ以降)、AVX2 と F16C のある CPU
- 30B のモデルには、RAM 32 GB と、変換後のファイル用に約 17 GB の空き
- ビルドには CUDA Toolkit 13.5、Visual Studio 2026 の C++ ツール、CMake 4 以上、Ninja、Rust 1.99([準備の手順](docs/SETUP.md))

動作を確かめたのは、RTX 4060 Laptop を載せた PC 1 台だけです。Linux では制御層のテストだけを CI で実行しており、計算エンジンは**未検証**です。

## 使い方

PowerShell で、リポジトリのフォルダから実行します。

```powershell
# 1. ビルド。計算エンジンのテストも実行します
tools\engine.ps1
cargo build --release --locked

# 2. モデルを変換(可逆。--draft は省略できます)
target\release\basalt.exe convert Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -o models\muse-glimmer-1.5-30b.dnst

# 3. 配置の計画を見る
target\release\basalt.exe doctor models\muse-glimmer-1.5-30b.dnst

# 4. 1 回だけ質問する。-p を省くと対話になります
target\release\basalt.exe run models\muse-glimmer-1.5-30b.dnst -p "日本の四季を紹介してください。"

# 5. API サーバー
target\release\basalt.exe serve models\muse-glimmer-1.5-30b.dnst --port 8080
```

GGUF は Hugging Face の [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) にあります。

サーバーが動いたら、別のターミナルから使えます。

```powershell
target\release\basalt.exe top    # 速度、配置、KV の使用量を表示し続ける
$body = '{"messages": [{"role": "user", "content": "Hello"}]}'
(irm http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

サーバーに認証はありません。既定ではこの PC からしか接続できず、外へ公開する場合は手前に認証を置いてください。指定できる項目は [API の説明](docs/API.md) にあります。

## 性能

RTX 4060 Laptop で、同じ GGUF を使う llama.cpp b13525 と比べた値です(2026-12-22、4 種類の質問に各 96 トークン。同時 8 件では各 2 件)。速度の単位は tok/s。太字は Basalt が負けている値です。

### VRAM に収まらない場合(Muse Glimmer 1.5 30B)

| 同時数 | 投機 | 1 件の生成速度 llama.cpp → Basalt | 入力処理を含む合計 | 最初のトークンまで |
|---|---|---|---|---|
| 1 | あり | 4.83 → 16.43(3.40 倍) | 4.05 → 10.67 | 3.6 → 2.9 秒 |
| 1 | なし | 4.79 → 6.27(1.31 倍) | 3.94 → 5.24 | 3.1 → 2.2 秒 |
| 4 | あり | 2.20 → 8.33(3.78 倍) | 6.34 → 12.07 | 8.8 → **10.8 秒** |
| 4 | なし | 2.57 → 5.56(2.16 倍) | 7.39 → 11.32 | 7.7 → **8.5 秒** |
| 8 | あり | 1.51 → 4.57(3.03 倍) | 7.20 → 10.31 | 17.3 → **24.1 秒** |
| 8 | なし | 1.18 → 5.14(4.35 倍) | 7.04 → 13.92 | 14.3 → **18.2 秒** |

### すべて VRAM に載る場合(同じモデルの層を減らしたもの)

| 同時数 | 1 件の生成速度 | 入力処理を含む合計 | 最初のトークンまで |
|---|---|---|---|
| 1 | 36.82 → 38.46(1.04 倍) | 35.42 → **34.70** | 0.2 → **0.4 秒** |
| 4 | 33.41 → 36.99(1.11 倍) | 118.28 → **102.49** | 0.5 → **1.6 秒** |

### 不利な条件

- **長い入力。** 30B のモデルでは、約 6,000 トークンの入力を読み終えるまでに 2 分ほどかかります(毎秒約 46 トークン)。入力を 1 回に最大 64 トークンずつ計算するためです。同じ書き出しの 2 回目からは、計算済みの部分を使い回します。
- **同時に届く入力。** 順番に計算するので、最初のトークンまでの時間が llama.cpp より長くなります。
- **同時 8 件での投機。** 使わないほうが合計は速くなります。自動では切り替わらないので、`--no-draft` を付けてください。
- **長い生成と、当てにくい内容。** 96 トークンでは平均 16.4 tok/s ですが、128 トークンでは 13.9〜14.5 tok/s でした。内容による差も大きく、JSON は約 21、日本語は約 11 tok/s です。連続して使うと、発熱でも遅くなります。
- **VRAM に余裕のあるモデル。** 差は小さく、入力処理を含めると llama.cpp のほうが速い条件があります。

測定の条件と方法は [llama.cpp との比較](docs/BASELINE.md)、出力の品質の確認は [品質](docs/QUALITY.md) にあります。

## 文書

| 文書 | 内容 |
|---|---|
| [DESIGN.md](docs/DESIGN.md) | 設計と、その根拠になった実測 |
| [API.md](docs/API.md) | API の項目と制限 |
| [FORMAT.md](docs/FORMAT.md) | `.dnst` の形式 |
| [NUMERICS.md](docs/NUMERICS.md) | 計算の順序と丸め |
| [ABI.md](docs/ABI.md) | Rust と計算エンジンの境界 |
| [PLAN.md](docs/PLAN.md) | 計画と記録 |

## ライセンス

Basalt 自体のライセンスは、まだ決まっていません。使っている第三者のソフトウェアは [THIRD_PARTY.md](THIRD_PARTY.md) にあります。モデルには、それぞれの配布元の条件が適用されます。

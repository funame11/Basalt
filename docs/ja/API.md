<sub><a href="../API.md">English</a> · <b>日本語</b></sub>

# API サーバー

```powershell
densil launch --serve                                 # モデルを選んで動かす
densil serve <モデル.dnst> --port 8080 --parallel 2   # 細かく指定して動かす
```

既定では `127.0.0.1` だけで待ち受ける。認証はないので、`--host` で外に公開する場合は、手前に認証を置くこと。`127.0.0.1` で待ち受けている間は、`localhost`、`127.0.0.1`、`[::1]` 以外の名前(Host)で届いたリクエストを断る。ブラウザーで開いた別のサイトから、名前解決をすり替えて読まれるのを防ぐためである。

| 入口 | 内容 |
|---|---|
| `POST /v1/chat/completions` | 会話 |
| `POST /v1/completions` | 文章の続き |
| `GET /v1/models` | 読み込んだモデル(1 つ) |
| `GET /metrics` | 計測値(Prometheus のテキスト形式) |
| `GET /health` | 動いていれば 200 |

`model` の指定は無視し、いつも読み込んだモデルで答える。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="densil",
    messages=[{"role": "user", "content": "日本の首都は?"}],
    reasoning_effort="low",
)
print(r.choices[0].message.content)
```

## 使える指定

| 指定 | 補足 |
|---|---|
| `messages` | `system`、`developer`、`user`、`assistant`、`tool`。中身は文章だけ |
| `max_completion_tokens`、`max_tokens` | 推論のトークンも含む。省略すると `serve --max-tokens` の値(4096) |
| `temperature`、`top_p`、`seed` | 省略すると、モデルの推奨値と、毎回違うシード |
| `top_k`、`min_p` | OpenAI にはない指定。Python では `extra_body` で渡す |
| `stop` | 16 個まで。応答の本文だけを見る。推論とツールの引数では止まらない |
| `stream`、`stream_options.include_usage` | |
| `response_format` | `text`、`json_object`、`json_schema` |
| `tools`、`tool_choice`、`parallel_tool_calls` | |
| `reasoning_effort` | 推論の強さ。下の表を参照 |
| `chat_template_kwargs` | テンプレートに渡す追加の変数 |
| `mode` | Densil だけの指定。`strict` か `fast` |

| `reasoning_effort` | Muse Glimmer 1.5 | Qwen3.8 | Gemma 4 |
|---|---|---|---|
| 指定なし | モデルの既定 | モデルの既定 | 推論をしない |
| `none` | テンプレートに渡す | 推論をしない | 推論をしない |
| `minimal` | テンプレートに渡す | `low` と同じ | 推論する |
| `low`、`medium`、`xhigh` | 使える | 使える | 推論する(どれも同じ) |
| `high` | 使える | `xhigh` と同じ | 推論する |

結果を変える指定で、対応していないもの(`n` が 2 以上、`logprobs`、`logit_bias`、`presence_penalty`、`frequency_penalty`、画像や音声など)は、無視せずに 400 エラーで断る。

**`mode: "fast"`** を指定しても、厳密モードで実行する。応答の `warnings` にその旨が入る。高速モードは、品質を保てないため作っていない(`DESIGN.md` 7 章)。

## 応答

推論の内容は `reasoning_content` に入る(OpenAI にはない項目)。ツールを使う前の途中経過は、本文に含める。`response_format` で JSON を求めた場合は、本文に JSON だけが入るように、途中経過を `reasoning_content` に回す。

終わり方(`finish_reason`)は `stop`、`length`、`tool_calls` のどれか。`length` で終わった JSON は途中で切れている。

| 状態 | 意味 |
|---|---|
| 400 | 指定が誤っているか、対応していない。推論は始まっていない |
| 403 | 許可していない名前(Host)で呼ばれた |
| 503 | 待っているリクエストが上限(`--max-waiting`)に達している |
| 500 | 計算エンジンの故障など |

接続を切ると、そのリクエストの推論は止まり、KV が解放される。

## JSON とツールの制約

`json_object`、`json_schema`、`tools` を指定すると、文法に合わないトークンを抽選の前に除く。投機の候補にも同じ制約をかける。**最後まで生成された JSON は、必ずスキーマに合う。**

- 使えるのは llguidance が対応する JSON Schema。対応していない書き方は 400 エラーで断る。
- 値の間に置ける空白は、1 つの空白か、改行と 32 文字までの字下げに限る。
- ツールの引数のうち、文字列型の値は、Muse Glimmer でも Qwen でも、引用符なしでそのまま書かれる。検査するのは `enum` と `const` だけで、`pattern`、`minLength`、`maxLength`、`format` は検査しない。ほかの型はスキーマどおりに制約する。
- `tool_choice` が `auto` のときも、モデルがツールを呼べば、名前と引数は定義に合う。

形の正しさは保証するが、内容の正しさは保証しない。指示とスキーマが食い違うと、モデルはスキーマに合う別の内容を書く。

## 状態を見る

```powershell
densil top                      # 1 秒ごとに表示を更新する
densil top --once               # 1 回だけ表示する
curl http://127.0.0.1:8080/metrics
```

| 計測値 | 意味 |
|---|---|
| `densil_tokens_per_second` | 直近 10 秒の生成速度の合計 |
| `densil_ttft_seconds`、`densil_itl_seconds` | 受け付けてから最初のトークンまでと、トークンの間隔の分布。投機でまとめて届いた分は、間隔を等分する |
| `densil_accepted_length` | 1 ステップで進んだトークン数 |
| `densil_pcie_utilization_ratio`、`densil_gpu_utilization_ratio` | 計算している間の利用率 |
| `densil_rho` | 毎ステップ読む重みのうち、VRAM に置いた割合 |
| `densil_tier_bytes{tier}`、`densil_ffn_layers{place}` | VRAM の配分と、FFN の担当 |
| `densil_tier3_hit_ratio` | FFN の計算のうち、VRAM に常駐する層で済んだ割合 |
| `densil_kv_blocks_used{kind}` | 使用中の KV。次に使い回すために残している分を含む |
| `densil_pressure_level` | メモリの逼迫による縮退の段階(0〜4) |

## 確かめ方

```powershell
uv run --no-project --python 3.12 --with openai --with jsonschema tools\api_check.py basic
uv run --no-project --python 3.12 --with openai --with jsonschema tools\api_check.py schema
uv run --no-project --python 3.12 --with openai --with jsonschema tools\api_check.py tools
uv run --no-project --python 3.12 --with psutil tools\soak.py --minutes 30
```

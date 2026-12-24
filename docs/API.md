<sub><b>English</b> · <a href="ja/API.md">日本語</a></sub>

# API server

```powershell
densil launch --serve                                 # choose a model and start
densil serve <model.dnst> --port 8080 --parallel 2    # start with your own settings
```

By default the server listens only on `127.0.0.1`. It has no authentication, so if you expose it with `--host`, put authentication in front of it. While it listens on `127.0.0.1`, it rejects requests whose `Host` is anything other than `localhost`, `127.0.0.1` or `[::1]`. This stops other websites open in your browser from reading replies through DNS rebinding.

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat |
| `POST /v1/completions` | Continue a text |
| `GET /v1/models` | The loaded model (always one) |
| `GET /metrics` | Metrics in Prometheus text format |
| `GET /health` | Returns 200 while the server is running |

The `model` field is ignored; the loaded model always answers.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="densil",
    messages=[{"role": "user", "content": "What is the capital of Japan?"}],
    reasoning_effort="low",
)
print(r.choices[0].message.content)
```

## Supported options

| Option | Notes |
|---|---|
| `messages` | `system`, `developer`, `user`, `assistant`, `tool`. Text content only |
| `max_completion_tokens`, `max_tokens` | Includes reasoning tokens. Defaults to the value of `serve --max-tokens` (4096) |
| `temperature`, `top_p`, `seed` | Default to the model's recommended values and a new seed each time |
| `top_k`, `min_p` | Not part of OpenAI's API. In Python, pass them through `extra_body` |
| `stop` | Up to 16. Matches only the reply text, not reasoning or tool arguments |
| `stream`, `stream_options.include_usage` | |
| `response_format` | `text`, `json_object`, `json_schema` |
| `tools`, `tool_choice`, `parallel_tool_calls` | |
| `reasoning_effort` | How much to reason. See the next table |
| `chat_template_kwargs` | Extra variables for the chat template |
| `mode` | Densil only: `strict` or `fast` |

| `reasoning_effort` | Muse Glimmer 1.5 | Qwen3.8 | Gemma 4 |
|---|---|---|---|
| Not set | The model's default | The model's default | No reasoning |
| `none` | Passed to the template | No reasoning | No reasoning |
| `minimal` | Passed to the template | Same as `low` | Reasons |
| `low`, `medium`, `xhigh` | Supported | Supported | Reasons (all the same) |
| `high` | Supported | Same as `xhigh` | Reasons |

If an option would change the result and is not supported, the server returns error 400 instead of ignoring it. This covers `n` above 1, `logprobs`, `logit_bias`, `presence_penalty`, `frequency_penalty`, and image or audio input.

**`mode: "fast"`** still runs in strict mode, and `warnings` in the response says so. There is no fast mode because it could not keep the output quality ([DESIGN.md](DESIGN.md), section 7).

## Responses

Reasoning is returned in `reasoning_content`, which OpenAI's API does not have. Text the model writes before calling a tool is part of the reply. If you ask for JSON with `response_format`, that text goes to `reasoning_content` instead, so the reply contains only JSON.

`finish_reason` is `stop`, `length` or `tool_calls`. JSON that ends with `length` is incomplete.

| Status | Meaning |
|---|---|
| 400 | An option is wrong or unsupported. Inference has not started |
| 403 | The request used a `Host` that is not allowed |
| 503 | Too many requests are waiting (`--max-waiting`) |
| 500 | The compute engine failed, or a similar internal error |

If you close the connection, Densil stops working on that request and frees its KV cache.

## JSON and tool constraints

With `json_object`, `json_schema` or `tools`, Densil removes every token that breaks the grammar before it samples. The same constraint applies to drafted tokens. **Any JSON that finishes generating is guaranteed to match the schema.**

- You can use the JSON Schema features that llguidance supports. Anything else returns error 400.
- Between values, only a single space or a line break with up to 32 characters of indentation is allowed.
- Muse Glimmer and Qwen both write string arguments for tools as plain text, without quotes. For those, Densil checks only `enum` and `const`, not `pattern`, `minLength`, `maxLength` or `format`. All other types follow the schema.
- Even when `tool_choice` is `auto`, any tool call the model makes has a valid name and valid arguments.

This guarantees the shape of the output, not that its content is right. If your instructions contradict the schema, the model writes something else that fits the schema.

## Monitoring

```powershell
densil top                      # refreshes every second
densil top --once               # prints once
curl http://127.0.0.1:8080/metrics
```

| Metric | Meaning |
|---|---|
| `densil_tokens_per_second` | Total generation speed over the last 10 seconds |
| `densil_ttft_seconds`, `densil_itl_seconds` | Distribution of the time from accepting a request to its first token, and of the time between tokens. Tokens that arrive together through speculation share the interval equally |
| `densil_accepted_length` | Tokens advanced per step |
| `densil_pcie_utilization_ratio`, `densil_gpu_utilization_ratio` | Utilization while computing |
| `densil_rho` | Share of the weights read every step that is in VRAM |
| `densil_tier_bytes{tier}`, `densil_ffn_layers{place}` | How VRAM is divided, and where each FFN layer runs |
| `densil_tier3_hit_ratio` | Share of FFN work done by layers that stay in VRAM |
| `densil_kv_blocks_used{kind}` | KV blocks in use, including those kept for reuse |
| `densil_pressure_level` | How far Densil has scaled back because memory is short (0–4) |

## Checking the server

```powershell
uv run --no-project --python 3.12 --with openai --with jsonschema tools\api_check.py basic
uv run --no-project --python 3.12 --with openai --with jsonschema tools\api_check.py schema
uv run --no-project --python 3.12 --with openai --with jsonschema tools\api_check.py tools
uv run --no-project --python 3.12 --with psutil tools\soak.py --minutes 30
```

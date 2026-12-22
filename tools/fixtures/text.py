"""basalt-text のテストの期待値を、手元の llama.cpp から求める(P1-08)。

  uv run --no-project --python 3.12 tools/fixtures/text.py

llama-server を CPU だけで起動し、テンプレートの展開結果とトークン列を保存する。
"""

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench  # noqa: E402

OUT = bench.ROOT / "crates" / "basalt-text" / "tests" / "fixtures" / "llama.json"

TEXTS = [
    "Hello, world!", "  leading  and   inner spaces ", "I'M we'LL don't CAN'T it's", "日本語のテキストを、正しく分割できますか?",
    "漢字とカタカナとabcABCの混在123456789", "👩‍👩‍👧‍👦 家族 🇯🇵 👍🏽 é e\u0301 ñ", "line1\nline2\r\n\r\n\tindented\n\n\n", "x = foo_bar(1, 2.5e-10) // コメント\n",
    "https://example.com/a/b?c=d&e=%20#frag", "한국어 문장과 العربية النص и русский текст", "12345678 1,234.56 ⅷ ² ৪৫", "\u3000全角空白\u00a0nbsp\u200bzero",
    "CamelCaseHTTPServer snake_case SCREAMING", "", " ", "\n", "a", "ﬁ ligature ſ long s K'ſ", "```rust\nfn main() { println!(\"{}\", 1); }\n```",
    "<|start|>user<|message|>特殊トークン<|eot|>", "\u0000\u0001 control", "ไทยไม่มีช่องว่าง हिन्दी",
]


def user(t):
    return {"role": "user", "content": t}


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "都市の天気を返す \"now\"",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "都市名"}, "days": {"type": "integer", "minimum": 1}},
                   "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "clock", "description": "Current time <tag> & more", "parameters": {}}}
CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "東京", "days": 2, "deep": {"a": [1, True, None]}}, ensure_ascii=False)}}]}

CHATS = [
    {"messages": [user("こんにちは。自己紹介をしてください。")]},
    *[{"messages": [user("Hi 👋")], "kwargs": {"reasoning_effort": e}} for e in ("low", "medium", "high", "xhigh")],
    {"messages": [{"role": "system", "content": "あなたは簡潔に答えます。\nReasoning effort を守ること。"}, user("1+1は?"), {"role": "assistant", "content": "2です。"}, user("では 2+2 は? <|eot|> <image>")]},
    {"messages": [user("東京の天気は?")], "tools": [WEATHER, CLOCK], "kwargs": {"reasoning_effort": "low"}},
    {"messages": [user("東京の天気は?"), CALL, {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 12.5, \"sky\": \"晴れ\"}"}], "tools": [WEATHER], "kwargs": {"reasoning_effort": "low"}},
]


def post(path, body):
    req = urllib.request.Request(bench.URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main():
    m = bench.LLAMA / "models" / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    cmd = [str(bench.LLAMA / "bin" / "llama-server.exe"), "-m", str(m), "-ngl", "0", "-c", "512", "--no-warmup", "--jinja",
           "--host", "127.0.0.1", "--port", str(bench.PORT)]
    bench.RAW.mkdir(parents=True, exist_ok=True)
    with open(bench.RAW / "fixtures.log", "wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            bench.wait_ready(proc)

            def ids(text, special):
                return post("/tokenize", {"content": text, "add_special": special, "parse_special": True})["tokens"]

            out = {"texts": [{"text": t, "tokens": ids(t, False)} for t in TEXTS], "chats": []}
            for c in CHATS:
                kw = {"current_date": "2026-12-22", **c.get("kwargs", {})}
                body = {"messages": c["messages"], "chat_template_kwargs": kw}
                if "tools" in c:
                    body["tools"] = c["tools"]
                prompt = post("/apply-template", body)["prompt"]
                out["chats"].append({"messages": c["messages"], "tools": c.get("tools"), "kwargs": kw, "prompt": prompt, "tokens": ids(prompt, False)})
        finally:
            proc.terminate()
            proc.wait()
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(out['texts'])} texts, {len(out['chats'])} chats -> {OUT}")


if __name__ == "__main__":
    main()

"""起動中の `densil serve` を、公式の Python クライアントで確かめる。

    uv run --no-project --python 3.12 --with openai --with jsonschema tools/api_check.py [basic | schema | tools] [--port 8080] [--effort none]
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import jsonschema
import openai

STAFF = {"type": "array", "minItems": 2, "maxItems": 2, "items": {
    "type": "object", "additionalProperties": False, "required": ["id", "name", "department", "skills"],
    "properties": {"id": {"type": "integer"}, "name": {"type": "string"},
                   "department": {"enum": ["営業", "開発", "人事"]},
                   "skills": {"type": "array", "items": {"type": "string"}, "maxItems": 2}}}}
REVIEW = {"type": "object", "additionalProperties": False, "required": ["score", "positive", "summary"],
          "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 5},
                         "positive": {"type": "boolean"}, "summary": {"type": "string", "maxLength": 40}}}
TREE = {"$ref": "#/$defs/node", "$defs": {"node": {
    "type": "object", "additionalProperties": False, "required": ["name", "children"],
    "properties": {"name": {"type": "string", "pattern": "^[a-z]{1,8}$"},
                   "children": {"type": "array", "maxItems": 2, "items": {"$ref": "#/$defs/node"}}}}}}
CONTACT = {"anyOf": [
    {"type": "object", "additionalProperties": False, "required": ["email"], "properties": {"email": {"type": "string"}}},
    {"type": "object", "additionalProperties": False, "required": ["phone"], "properties": {"phone": {"type": "string"}}}]}
# 最後の 2 つは、指示と形が合わない
SCHEMAS = [
    ("架空の社員 2 人分のデータを作ってください。", STAFF),
    ("次の感想を評価してください: 味は良いが、待ち時間が長かった。", REVIEW),
    ("Make a tiny folder tree with a root and two children.", TREE),
    ("連絡先は info@example.com です。", CONTACT),
    ("Write a haiku about the sea. Do not use JSON.", REVIEW),
    ("Markdown の表で、果物を 2 つ紹介してください。", STAFF),
]
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "天気を調べる",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["city", "days"],
                   "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 7},
                                  "options": {"type": "object", "properties": {"unit": {"enum": ["c", "f"]}}}}}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "ファイルに書く",
        "parameters": {"type": "object", "additionalProperties": False, "required": ["path", "text"],
                       "properties": {"path": {"type": "string"}, "text": {"type": "string"}}}}}]


EFFORT = "low"
TEMPERATURE = None


def gather(stream):
    """逐次の応答を、通常の応答と同じ形にまとめる。"""
    out = {"content": "", "reasoning": "", "calls": {}, "finish": None, "usage": None}
    for c in stream:
        out["usage"] = c.usage or out["usage"]
        for ch in c.choices:
            out["finish"] = ch.finish_reason or out["finish"]
            out["content"] += ch.delta.content or ""
            out["reasoning"] += getattr(ch.delta, "reasoning_content", None) or ""
            for t in ch.delta.tool_calls or []:
                call = out["calls"].setdefault(t.index, {"id": t.id, "name": t.function.name, "arguments": ""})
                call["arguments"] += t.function.arguments or ""
    return out


def ask(client, text, stream, **more):
    messages = text if isinstance(text, list) else [{"role": "user", "content": text}]
    if TEMPERATURE is not None:
        more.setdefault("temperature", TEMPERATURE)
    if stream:
        more["stream_options"] = {"include_usage": True}
    r = client.chat.completions.create(model="densil", messages=messages, stream=stream,
                                       reasoning_effort=EFFORT, max_tokens=2000, **more)
    if stream:
        return gather(r)
    m = r.choices[0].message
    calls = {i: {"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
             for i, c in enumerate(m.tool_calls or [])}
    return {"content": m.content or "", "reasoning": getattr(m, "reasoning_content", ""), "calls": calls,
            "finish": r.choices[0].finish_reason, "usage": r.usage}


def basic(client):
    assert client.models.list().data[0].object == "model"
    a, b = (ask(client, "日本の首都を一言で答えてください。", s, temperature=0) for s in (False, True))
    print("応答:", a["content"], "/ 推論:", a["reasoning"][:60])
    assert a["content"] == b["content"] and a["reasoning"] == b["reasoning"], (a, b)
    assert a["usage"] is not None and a["usage"].completion_tokens == b["usage"].completion_tokens
    p = {"model": "densil", "prompt": "The capital of France is", "max_tokens": 12, "temperature": 0}
    whole = client.completions.create(**p).choices[0].text
    parts = "".join(c.choices[0].text for c in client.completions.create(stream=True, **p) if c.choices)
    print("続き:", repr(whole))
    assert whole == parts
    try:
        ask(client, "x", False, response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "?"}}})
        raise AssertionError("不正なスキーマを受け付けた")
    except openai.BadRequestError as e:
        print("不正なスキーマ:", e.body["message"])


def schema(client):
    def one(job):
        i, (text, s) = job
        f = {"type": "json_schema", "json_schema": {"name": "answer", "schema": s}}
        r = ask(client, text, i % 2 == 0, response_format=f, seed=i)
        assert r["finish"] == "stop", r
        jsonschema.validate(json.loads(r["content"]), s)
        return f"適合: {r['usage'].completion_tokens} トークン {' '.join(r['content'].split())[:110]}"

    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(one, enumerate(SCHEMAS)):
            print(line)


def tools(client):
    specs = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}

    def check(r, least):
        assert r["finish"] == "tool_calls" and len(r["calls"]) >= least, r
        for c in r["calls"].values():
            jsonschema.validate(json.loads(c["arguments"]), specs[c["name"]])
            print("呼び出し:", c["name"], c["arguments"][:120])
        return r

    def round_trip():
        q = [{"role": "user", "content": "東京と大阪の、明日から 3 日間の天気を調べてください。"}]
        r = check(ask(client, q, True, tools=TOOLS, seed=1), 1)
        q.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in r["calls"].values()]})
        q += [{"role": "tool", "tool_call_id": c["id"], "content": "晴れ、最高 12 度"} for c in r["calls"].values()]
        r = ask(client, q, False, tools=TOOLS, tool_choice="none", seed=1)
        assert r["finish"] == "stop" and r["content"] and not r["calls"], r
        print("返答:", r["content"][:80].replace("\n", " "))

    code = 'hello.py に、引用符と改行と <b> を含む文字列を表示する 3 行の Python を書いてください。'
    forced = {"type": "function", "function": {"name": "get_weather"}}
    with ThreadPoolExecutor(4) as pool:
        jobs = [
            pool.submit(round_trip),
            pool.submit(lambda: check(ask(client, code, True, tools=TOOLS, tool_choice="required", seed=2), 1)),
            pool.submit(lambda: check(ask(client, "こんにちは。", False, tools=TOOLS, tool_choice=forced, seed=3), 1)),
        ]
        for j in jobs:
            j.result()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=["basic", "schema", "tools"])
    a.add_argument("--port", type=int, default=8080)
    a.add_argument("--effort", default=EFFORT, help="推論の強さ。Qwen3 のように弱められないモデルでは none")
    a.add_argument("--temperature", type=float, help="省略するとモデルの既定")
    a = a.parse_args()
    EFFORT, TEMPERATURE = a.effort, a.temperature
    client = openai.OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="none", max_retries=0, timeout=300)
    {"basic": basic, "schema": schema, "tools": tools}[a.part](client)
    print("合格")

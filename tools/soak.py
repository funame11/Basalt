"""起動中の `basalt serve` に混ざった負荷をかけ続け、漏れ、停止、減速がないことを確かめる。

    uv run --no-project --python 3.12 --with psutil tools/soak.py --minutes 30 [--connections 8] [--drop 0.7] [--pid PID] [--log 出力.jsonl]

- `--drop` の割合の依頼は、ランダムな時点で接続を切る。
- 1 分ごとに、進んだ量、プロセスのメモリ、VRAM を記録する。
- 始めと終わりに同じ質問をして、答えが変わらないことを確かめる。
- 最後に、KV の大半が必要な長い入力を送り、使えないブロックが残っていないことを確かめる。
"""

import argparse
import http.client
import json
import random
import subprocess
import sys
import threading
import time

import psutil

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["title", "tags"],
          "properties": {"title": {"type": "string", "maxLength": 40},
                         "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 4}}}
TOOLS = [{"type": "function", "function": {"name": "search", "parameters": {
    "type": "object", "required": ["query"], "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}}}}]
TOPICS = ["海", "量子力学", "江戸時代", "sorting algorithms", "the history of tea", "Rust の所有権", "料理", "登山"]
FILLER = "The quick brown fox jumps over the lazy dog. 吾輩は猫である。名前はまだ無い。"


class Load:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.count = {k: 0 for k in ("done", "dropped", "busy", "tokens")}
        self.errors = []
        self.end = time.time() + a.minutes * 60

    def add(self, **n):
        with self.lock:
            for k, v in n.items():
                self.count[k] += v

    def connect(self, timeout=600):
        return http.client.HTTPConnection("127.0.0.1", self.a.port, timeout=timeout)

    def get(self, path):
        c = self.connect(30)
        c.request("GET", path)
        s = c.getresponse().read().decode()
        c.close()
        return s

    def metrics(self):
        lines = (l.rsplit(" ", 1) for l in self.get("/metrics").splitlines() if l and l[0] != "#")
        return {k: float(v) for k, v in lines}

    def post(self, body):
        c = self.connect()
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        return c, c.getresponse()

    def worker(self, seed):
        r = random.Random(seed)
        while time.time() < self.end and not self.errors:
            try:
                self.one(r)
            except Exception as e:  # どの失敗も試験の失敗として記録する
                with self.lock:
                    self.errors.append(repr(e))

    def one(self, r):
        text = f"{r.choice(TOPICS)}について、{r.randint(1, 5)} 文で説明してください。"
        if r.random() < 0.3:
            text = FILLER * r.randint(5, 50) + text
        body = {"messages": [{"role": "user", "content": text}], "stream": True, "reasoning_effort": "low",
                "max_tokens": r.randint(16, 300), "seed": r.randrange(1 << 30)}
        kind = r.random()
        if kind < 0.25:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}
        elif kind < 0.4:
            body["tools"] = TOOLS
        drop = r.random() < self.a.drop
        # 切るのは、待っている間、入力の計算中、生成中のどれか
        limit = time.time() + r.choice([r.uniform(0, 1), r.uniform(0, 8), r.uniform(5, 40)]) if drop else None
        if limit and r.random() < 0.2:
            c = self.connect()
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            time.sleep(max(0, limit - time.time()))
            c.close()
            return self.add(dropped=1)
        c, res = self.post(body)
        if res.status == 503:
            c.close()
            time.sleep(1)
            return self.add(busy=1)
        if res.status != 200:
            raise RuntimeError(f"{res.status} {res.read()[:300]}")
        text, ended = "", False
        for line in res:
            if limit and time.time() > limit:
                res.close()
                c.close()
                return self.add(dropped=1)
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                ended = True
                break
            v = json.loads(line[6:])
            if "error" in v:
                raise RuntimeError(v)
            ch = v["choices"][0]
            text += ch["delta"].get("content") or ""
            if ch["finish_reason"] == "stop" and "response_format" in body:
                json.loads(text)
            self.add(tokens=1)
        c.close()
        if not ended:
            raise RuntimeError("応答が途中で終わった")
        self.add(done=1)

    def fixed(self):
        body = {"messages": [{"role": "user", "content": "1 から 10 までの素数を挙げてください。"}],
                "temperature": 0, "max_tokens": 80, "reasoning_effort": "low"}
        c, res = self.post(body)
        v = json.loads(res.read())
        c.close()
        return v["choices"][0]["message"]


def vram():
    s = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True).stdout
    return [round(float(x)) for x in s.split(",")]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=1)
    p.add_argument("--connections", type=int, default=8)
    p.add_argument("--drop", type=float, default=0.7)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--pid", type=int, help="省略すると、basalt という名前のプロセス")
    p.add_argument("--log", help="1 分ごとの記録の書き出し先")
    a = p.parse_args()
    pids = [a.pid] if a.pid else [q.pid for q in psutil.process_iter(["name"]) if q.info["name"] in ("basalt.exe", "basalt")]
    process = psutil.Process(pids[0])
    load = Load(a)
    before = load.fixed()
    rows = []

    def sample():
        m, (used, temp) = load.metrics(), vram()
        i = process.memory_info()
        rows.append({"t": round(time.time() - start), "private_mib": getattr(i, "private", i.rss) >> 20,
                     "handles": process.num_handles() if hasattr(process, "num_handles") else process.num_fds(),
                     "vram_mib": used, "gpu_c": temp, "step_ms": round(m["basalt_step_seconds"] * 1e3),
                     "level": m["basalt_pressure_level"], "active": m["basalt_requests_active"],
                     "waiting": m["basalt_requests_waiting"], "generated": m["basalt_generated_tokens_total"],
                     "cancelled": m['basalt_requests_total{outcome="cancelled"}'], **load.count})
        print(json.dumps(rows[-1]), flush=True)
        if a.log:
            with open(a.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")

    start = time.time()
    threads = [threading.Thread(target=load.worker, args=(i,), daemon=True) for i in range(a.connections)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        sample()
        until = time.time() + min(60, a.minutes * 15)
        while time.time() < until and any(t.is_alive() for t in threads):
            time.sleep(0.5)
    if load.errors:
        sys.exit(f"失敗: {load.errors}")

    # すべて終わり、解放されるのを待つ
    limit = time.time() + 30
    while (m := load.metrics())["basalt_requests_active"] + m["basalt_requests_waiting"] > 0:
        if time.time() > limit:
            sys.exit("失敗: 接続がないのに、進行中の依頼が残っている")
        time.sleep(0.2)
    sample()
    if load.fixed() != before:
        sys.exit("失敗: 同じ質問の答えが変わった")
    # KV の大半を使う入力(既定の 8,192 トークンに対して約 6,000)
    body = {"messages": [{"role": "user", "content": FILLER * 265}], "max_tokens": 4}
    c, res = load.post(body)
    v = json.loads(res.read())
    if res.status != 200:
        sys.exit(f"失敗: 長い入力 {v}")
    print("長い入力:", v["usage"]["prompt_tokens"], "トークン")
    first, last = rows[min(2, len(rows) - 1)], rows[-1]
    print("メモリの変化:", {k: last[k] - first[k] for k in ("private_mib", "handles", "vram_mib")})
    print("合格")


if __name__ == "__main__":
    main()

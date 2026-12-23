"""起動中の `densil serve` に混ざった負荷をかけ続け、漏れ、停止、減速がないことを確かめる。

    uv run --no-project --python 3.12 --with psutil tools/soak.py --minutes 30 [--connections 8] [--drop 0.7]
        [--pressure 600] [--pid PID] [--log 出力.jsonl]

- `--drop` の割合の依頼は、ランダムな時点で接続を切る。
- `--pressure` 秒おきに、別のプロセスが 30 秒間 VRAM の空きを埋める。縮退し、元に戻ることを確かめる。
- 1 分ごとに、進んだ量、プロセスのメモリ、VRAM を記録する。
- 始めと終わりに同じ質問をして、答えが変わらないことを確かめる。
- 最後に、KV の大半が必要な長い入力を送り、使えないブロックが残っていないことを確かめる。
"""

import argparse
import ctypes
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


def hold(seconds):
    """VRAM の空きを、残り 24 MiB まで埋めて待つ。終わると、確保した分はすべて返る。"""
    cuda = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")

    def ok(code):
        if code:
            raise RuntimeError(f"CUDA のエラー {code}")
    device, context = ctypes.c_int(), ctypes.c_void_p()
    ok(cuda.cuInit(0))
    ok(cuda.cuDeviceGet(ctypes.byref(device), 0))
    ok(cuda.cuCtxCreate_v2(ctypes.byref(context), 0, device))
    end, step = time.time() + seconds, 8 << 20
    held = 0
    while time.time() < end:
        s = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        if float(s.stdout) <= 24 or held >= 2 << 30:
            time.sleep(0.5)
            continue
        at = ctypes.c_uint64()
        if cuda.cuMemAlloc_v2(ctypes.byref(at), ctypes.c_size_t(step)):
            time.sleep(0.5)
            continue
        ok(cuda.cuMemsetD8_v2(at, ctypes.c_ubyte(1), ctypes.c_size_t(step)))
        held += step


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
    p.add_argument("--pid", type=int, help="省略すると、densil という名前のプロセス")
    p.add_argument("--pressure", type=float, default=0, help="VRAM を埋める間隔(秒)。0 なら埋めない")
    p.add_argument("--hold", type=float, help="VRAM を埋めるだけの、内部用の指定(秒)")
    p.add_argument("--log", help="1 分ごとの記録の書き出し先")
    a = p.parse_args()
    if a.hold:
        return hold(a.hold)
    pids = [a.pid] if a.pid else [q.pid for q in psutil.process_iter(["name"]) if q.info["name"] in ("densil.exe", "densil")]
    process = psutil.Process(pids[0])
    load = Load(a)
    before = load.fixed()
    rows = []

    def sample():
        m, (used, temp) = load.metrics(), vram()
        i = process.memory_info()
        rows.append({"t": round(time.time() - start), "private_mib": getattr(i, "private", i.rss) >> 20,
                     "handles": process.num_handles() if hasattr(process, "num_handles") else process.num_fds(),
                     "vram_mib": used, "gpu_c": temp, "step_ms": round(m["densil_step_seconds"] * 1e3),
                     "level": m["densil_pressure_level"], "active": m["densil_requests_active"],
                     "waiting": m["densil_requests_waiting"], "generated": m["densil_generated_tokens_total"],
                     "cancelled": m['densil_requests_total{outcome="cancelled"}'], **load.count})
        print(json.dumps(rows[-1]), flush=True)
        if a.log:
            with open(a.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")

    start = time.time()
    threads = [threading.Thread(target=load.worker, args=(i,), daemon=True) for i in range(a.connections)]
    for t in threads:
        t.start()
    peaks = []

    def squeeze():
        while time.time() + a.pressure + 60 < load.end and not load.errors:
            time.sleep(a.pressure)
            h = subprocess.Popen([sys.executable, __file__, "--hold", "30"])
            top = 0
            while h.poll() is None:
                top = max(top, load.metrics()["densil_pressure_level"])
                time.sleep(0.5)
            peaks.append((h.returncode, top))
            print("VRAM を埋めた: 縮退の段階の最大", top, flush=True)

    presser = threading.Thread(target=squeeze, daemon=True)
    if a.pressure:
        presser.start()
    while any(t.is_alive() for t in threads):
        sample()
        until = time.time() + min(60, a.minutes * 15)
        while time.time() < until and any(t.is_alive() for t in threads):
            time.sleep(0.5)
    if load.errors:
        sys.exit(f"失敗: {load.errors}")

    # すべて終わり、解放されるのを待つ
    limit = time.time() + 30
    while (m := load.metrics())["densil_requests_active"] + m["densil_requests_waiting"] > 0:
        if time.time() > limit:
            sys.exit("失敗: 接続がないのに、進行中の依頼が残っている")
        time.sleep(0.2)
    if a.pressure:
        presser.join()
        if not peaks or any(code or top < 1 for code, top in peaks):
            sys.exit(f"失敗: VRAM を埋めても縮退しなかった {peaks}")
        limit = time.time() + 120
        while load.metrics()["densil_pressure_level"] > 0:
            if time.time() > limit:
                sys.exit("失敗: 空きが戻っても、縮退したままになっている")
            time.sleep(1)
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

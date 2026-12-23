"""llama.cpp と Densil を、同じ条件で交互に測る。結果は bench/raw/compare-<モデル>.json と標準出力に出す。

  uv run --no-project --python 3.12 tools/compare.py [--rounds 2] [--model qwen3.8] [--only 1-on,4-off] [--cut 層を減らしたモデルの、拡張子を除いたパス]
                                                     [--limit 続けて測る数] [--fresh]

結果は 1 つ測るごとに保存し、同じコマンドで残りから再開する。空き RAM が足りなければ始めない。

速度は両エンジンとも「(トークン数 - 1) ÷ 最初から最後のトークンまでの時間」で計算し直す。
"""

import argparse
import ctypes
import json
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.request

import bench

DENSIL = bench.ROOT / "target" / "release" / "densil.exe"
MODEL = "muse"


def free_ram_gb():
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (n, ctypes.c_uint64) for n in ("total", "free", "a", "b", "c", "d", "e")]
    m = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.free / 2**30


class RamWatch:
    """空き RAM の最小値を記録する。"""

    def __enter__(self):
        self.least, self.stop = free_ram_gb(), threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def run(self):
        while not self.stop.wait(0.5):
            self.least = min(self.least, free_ram_gb())

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(
        bench.URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600)


def raw_request(prompt, max_tokens, _):
    """意味を成さない出力は会話用の解析に通らないので、テンプレートだけ適用して生の補完で測る。"""
    with post("/apply-template", {"messages": [{"role": "user", "content": prompt["text"]}],
                                  "chat_template_kwargs": {"reasoning_effort": "low"}}) as r:
        text = json.load(r)["prompt"]
    start, arrivals, timings = time.perf_counter(), [], None
    with post("/completion", {"prompt": text, "n_predict": max_tokens, "stream": True, "cache_prompt": False,
                              "temperature": 0, "ignore_eos": True}) as r:
        for line in r:
            if line.startswith(b"data: "):
                timings = json.loads(line[6:]).get("timings") or timings
                arrivals.append(time.perf_counter())
    n = timings["predicted_n"]
    return {"kind": prompt["kind"], "tokens": n, "tok_s": timings["predicted_per_second"], "ttft_s": arrivals[0] - start,
            "itl_s": (arrivals[-1] - arrivals[0]) / max(1, n - 1), "tokens_per_step": 1.0, "start": start,
            "first": arrivals[0], "end": arrivals[-1]}


def llama(c, cut):
    if cut:
        bench.one_request = raw_request
    cmd = bench.llama_cmd(c["concurrency"], c["spec"], c["cpu_ffn"], c.get("n_max", 0), c["threads"], model=MODEL,
                          mtp=c.get("mtp", False))
    if cut:
        cmd[cmd.index("-m") + 1] = f"{cut}.gguf"
    prompts = json.loads((bench.ROOT / "bench" / "prompts.json").read_text(encoding="utf-8"))
    o = bench.measure(f"compare-{MODEL}-llama-{c['key']}", cmd, c["concurrency"], c["tokens"], 0.0,
                      prompts[:max(4, c["concurrency"])])
    rs = o["requests"]
    return {"speeds": [(r["tokens"] - 1) / max(1e-9, r["end"] - r["first"]) for r in rs], "ttft": o["ttft_s_mean"],
            "wall": o["total_tok_s_wall"], "per_step": o["tokens_per_step_mean"], "tokens": sum(r["tokens"] for r in rs),
            "gpu": o["gpu"]}


def densil(c, cut):
    out = bench.RAW / f"compare-{MODEL}-densil-{c['key']}.json"
    with bench.GpuMonitor() as gpu:
        subprocess.run([DENSIL, "bench", f"{cut}.dnst" if cut else bench.MODELS[MODEL][2], "-c", str(bench.CTX_PER_REQUEST),
                        "-n", str(c["tokens"]), "--parallel", str(c["concurrency"]), "--count",
                        str(max(4, c["concurrency"])), "--spec", "auto" if c["spec"] else "off",
                        *([] if c["spec"] else ["--no-draft"]), "--out", out],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    o = json.loads(out.read_text(encoding="utf-8"))
    return {"speeds": [r["tok_s"] for r in o["requests"]], "ttft": o["ttft_s_mean"], "wall": o["total_tok_s_wall"],
            "per_step": o["tokens_per_step_mean"], "tokens": sum(r["tokens"] for r in o["requests"]),
            "pcie": o["pcie_utilization"], "gpu": gpu.summary()}


def main():
    global MODEL
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--only")
    ap.add_argument("--model", choices=bench.MODELS, default=MODEL)
    ap.add_argument("--cut")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    MODEL = a.model
    if a.cut:
        base = {"cpu_ffn": 0, "threads": 6, "tokens": 128, "spec": False}
        conds = [{**base, "concurrency": n, "key": f"vram-{n}"} for n in (1, 4)]
    else:
        conds = json.loads(bench.MODELS[MODEL][3].read_text(encoding="utf-8"))
        for c in conds:
            c["key"] = f"{c['concurrency']}-{'on' if c['spec'] else 'off'}"
    if a.only:
        conds = [c for c in conds if c["key"] in a.only.split(",")]
    path = bench.RAW / ("compare-vram.json" if a.cut else f"compare-{MODEL}.json")
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() and not a.fresh else []
    need = 10 if a.cut else 18
    todo = [(k, c, e) for k in range(a.rounds) for c in (conds if k % 2 == 0 else conds[::-1])
            for e in ([llama, densil] if k % 2 == 0 else [densil, llama])]
    done = {(r["round"], r["key"], r["engine"]) for r in results}
    todo = [t for t in todo if (t[0], t[1]["key"], t[2].__name__) not in done]
    for k, c, f in todo[:a.limit]:
        for _ in range(20):
            if free_ram_gb() >= need:
                break
            time.sleep(1)
        else:
            sys.exit(f"空き RAM が {free_ram_gb():.1f} GB で、必要な {need} GB に足りません。残りは測っていません")
        with RamWatch() as ram:
            r = {"round": k, "key": c["key"], "engine": f.__name__, **f(c, a.cut)}
        r["ram_free_min_gb"] = ram.least
        results.append(r)
        path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        g = r["gpu"] or {}
        print(f"{k} {c['key']:7} {f.__name__:7} 1 件 {st.mean(r['speeds']):6.2f} tok/s  合計 {r['wall']:6.2f}  "
              f"TTFT {r['ttft']:5.1f} 秒  {r['per_step']:.2f} tok/step  {r['tokens']} トークン  "
              f"VRAM {g.get('vram_max_mib', 0):.0f} MiB  {g.get('temp_max_c', 0):.0f} ℃  空き RAM の最小 {ram.least:.1f} GB",
              flush=True)
    if len(todo) > a.limit:
        print(f"残り {len(todo) - a.limit} 個")
        return
    print("\n条件     llama.cpp   Densil    比    (1 件の速度の平均。各回の平均の最小〜最大)")
    for c in conds:
        v = {e: [st.mean(r["speeds"]) for r in results if r["key"] == c["key"] and r["engine"] == e]
             for e in ("llama", "densil")}
        l, b = st.mean(v["llama"]), st.mean(v["densil"])
        print(f"{c['key']:7}  {l:6.2f}  {b:8.2f}  {b / l:6.2f}  ({min(v['llama']):.2f}〜{max(v['llama']):.2f}、"
              f"{min(v['densil']):.2f}〜{max(v['densil']):.2f})")


if __name__ == "__main__":
    main()

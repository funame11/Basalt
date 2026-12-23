"""OpenAI 互換サーバーの速度を測る。標準ライブラリだけで動く。

  uv run --no-project --python 3.12 tools/bench.py run  --name N --concurrency 1 -- <サーバーの起動コマンド>
  uv run --no-project --python 3.12 tools/bench.py matrix [--only 1-on,4-on]   # llama.cpp の 6 条件

サーバーはこのスクリプトが起動し、終了時に必ず止める。結果は bench/raw/<name>.json に保存する。
"""

import argparse
import json
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "bench" / "raw"
LLAMA = Path(r"C:\MyFolder\AI\llama-cpp")
PORT = 18088
URL = f"http://127.0.0.1:{PORT}"
CTX_PER_REQUEST = 2048


class GpuMonitor:
    """nvidia-smi を 1 秒ごとに読み、温度、クロック、電力、VRAM を記録する。"""

    FIELDS = "temperature.gpu,clocks.sm,power.draw,memory.used"

    def __enter__(self):
        self.rows = []
        self.p = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits", "-lms", "1000"],
            stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def _read(self):
        for line in self.p.stdout:
            try:
                self.rows.append([float(x) for x in line.split(",")])
            except ValueError:
                pass

    def __exit__(self, *_):
        self.p.terminate()
        self.p.wait()

    def summary(self):
        if not self.rows:
            return None
        t, clk, w, mem = zip(*self.rows)
        return {"temp_max_c": max(t), "clock_median_mhz": st.median(clk),
                "power_mean_w": round(st.mean(w), 1), "vram_max_mib": max(mem)}


def one_request(prompt, max_tokens, temperature):
    body = {"messages": [{"role": "user", "content": prompt["text"]}], "max_tokens": max_tokens, "stream": True,
            "cache_prompt": False, "seed": 1, "chat_template_kwargs": {"reasoning_effort": "low"}}
    if temperature is not None:
        body["temperature"] = temperature
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start, arrivals, timings = time.perf_counter(), [], None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            if not raw.startswith(b"data: ") or raw.startswith(b"data: [DONE]"):
                continue
            d = json.loads(raw[6:])
            timings = d.get("timings") or timings
            delta = d["choices"][0].get("delta", {}) if d.get("choices") else {}
            if delta.get("content") or delta.get("reasoning_content"):
                arrivals.append(time.perf_counter())
    if not arrivals or not timings:
        raise RuntimeError("サーバーが生成結果または timings を返さなかった")
    n, acc = timings["predicted_n"], timings.get("draft_n_accepted", 0)
    return {"kind": prompt["kind"], "tokens": n, "tok_s": timings["predicted_per_second"],
            "ttft_s": arrivals[0] - start, "itl_s": (arrivals[-1] - arrivals[0]) / max(1, n - 1),
            "tokens_per_step": n / max(1, n - acc), "start": start, "first": arrivals[0], "end": arrivals[-1]}


def wait_ready(proc, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"サーバーが起動中に終了した (exit {proc.returncode})")
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("サーバーの準備が終わらない")


def measure(name, cmd, concurrency, max_tokens, temperature, prompts, meta=None):
    RAW.mkdir(parents=True, exist_ok=True)
    log = open(RAW / f"{name}.log", "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(proc)
        one_request(prompts[0], 4, 0.0)  # 最初の 1 回だけ遅い分を除く
        with GpuMonitor() as gpu, ThreadPoolExecutor(concurrency) as ex:
            rs = list(ex.map(lambda p: one_request(p, max_tokens, temperature), prompts))
        total = sum(r["tokens"] for r in rs)
        wall = max(r["end"] for r in rs) - min(r["start"] for r in rs)
        # 並列時の合計速度は、全リクエストが生成中の区間だけでなく、入力処理を含む実時間でも示す
        out = {"name": name, "concurrency": concurrency, "max_tokens": max_tokens, "temperature": temperature,
               "total_tok_s_wall": total / wall, "request_tok_s_mean": st.mean(r["tok_s"] for r in rs),
               "ttft_s_mean": st.mean(r["ttft_s"] for r in rs), "itl_ms_mean": 1e3 * st.mean(r["itl_s"] for r in rs),
               "tokens_per_step_mean": st.mean(r["tokens_per_step"] for r in rs),
               "gpu": gpu.summary(), "when": time.strftime("%Y-%m-%d %H:%M:%S"), "cmd": [str(c) for c in cmd],
               "requests": rs, **(meta or {})}
    finally:
        proc.terminate()
        proc.wait()
        log.close()
    (RAW / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def show(o):
    kinds = {}
    for r in o["requests"]:
        kinds.setdefault(r["kind"], []).append(r["tok_s"])
    per = " ".join(f"{k} {st.mean(v):.2f}" for k, v in kinds.items())
    g = o["gpu"] or {}
    print(f"{o['name']:28s} total {o['total_tok_s_wall']:5.2f} tok/s | per request {o['request_tok_s_mean']:5.2f} ({per}) | "
          f"TTFT {o['ttft_s_mean']:.1f}s ITL {o['itl_ms_mean']:.0f}ms | {o['tokens_per_step_mean']:.2f} tok/step | "
          f"VRAM {g.get('vram_max_mib', 0):.0f} MiB {g.get('temp_max_c', 0):.0f}C {g.get('power_mean_w', 0)}W", flush=True)


# モデルごとの (本体, ドラフター, Densil のファイル, llama.cpp の設定)
MODELS = {
    "muse": (LLAMA / "models" / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
             LLAMA / "models" / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
             ROOT / "models" / "muse-glimmer-1.5-30b.dnst", ROOT / "bench" / "llama_config.json"),
    "qwen3.8": (ROOT / "models" / "gguf" / "qwen3.8-same-precision.gguf",  # Densil と同じ精度にそろえたもの(BASELINE.md)
                ROOT / "models" / "gguf" / "dflash-qwen3.8-same-precision.gguf",
                ROOT / "models" / "qwen3.8-27b.dnst", ROOT / "bench" / "llama_config_qwen.json"),
    "qwen3.8-gsq": (ROOT / "models" / "gguf" / "Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",  # 本体は両エンジンで同じ重み
                    ROOT / "models" / "gguf" / "dflash-qwen3.8-same-precision.gguf",
                    ROOT / "models" / "qwen3.8-27b-gsq.dnst", ROOT / "bench" / "llama_config_qwen_gsq.json"),
    "qwen3.8-iq3s": (ROOT / "models" / "gguf" / "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf",  # 一覧の標準。MTP 以外は同じ重み
                     ROOT / "models" / "gguf" / "dflash-qwen3.8-same-precision.gguf",
                     ROOT / "models" / "qwen3.8.dnst", ROOT / "bench" / "llama_config_qwen_iq3s.json"),
}


def llama_cmd(parallel, spec, cpu_ffn, n_max, threads, extra=(), model="muse", mtp=False):
    main_file, draft, _, _ = MODELS[model]
    cmd = [LLAMA / "bin" / "llama-server.exe", "-m", main_file,
           "-ngl", "99", "--n-cpu-ffn", str(cpu_ffn), "-t", str(threads), "-np", str(parallel),
           "-c", str(CTX_PER_REQUEST * parallel), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--fit", "off",
           "--jinja", "--host", "127.0.0.1", "--port", str(PORT)]
    if spec and mtp:  # 本体のファイルに入っている MTP
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max)]
    elif spec:
        cmd += ["-md", draft, "-ngld", "99",
                "--spec-type", "draft-dflash2", "--spec-draft-n-max", str(n_max)]
    return [str(c) for c in cmd] + list(extra)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--tokens", type=int, default=64)
    r.add_argument("--prompts", type=int, default=4)
    r.add_argument("--temperature", type=float, default=0.0)
    m = sub.add_parser("matrix")
    m.add_argument("--only", help="例: 1-on,4-off")
    t = sub.add_parser("tune", help="llama.cpp の設定を 1 つ試す")
    for p in (m, t):
        p.add_argument("--model", choices=MODELS, default="muse")
    t.add_argument("--concurrency", type=int, default=1)
    t.add_argument("--cpu-ffn", type=int, required=True)
    t.add_argument("--n-max", type=int, default=5)
    t.add_argument("--threads", type=int, default=6)
    t.add_argument("--no-spec", action="store_true")
    t.add_argument("--mtp", action="store_true", help="本体のファイルに入っている MTP で投機する")
    t.add_argument("--tokens", type=int, default=48)
    t.add_argument("--prompts", type=int, default=4)
    argv, tail = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, tail = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    prompts = json.loads((ROOT / "bench" / "prompts.json").read_text(encoding="utf-8"))

    if a.mode == "run":
        if not tail:
            ap.error("-- の後にサーバーの起動コマンドが必要です")
        show(measure(a.name, tail, a.concurrency, a.tokens, a.temperature, prompts[:a.prompts]))
    elif a.mode == "tune":
        name = f"tune-{a.model}-c{a.concurrency}-ffn{a.cpu_ffn}-n{0 if a.no_spec else a.n_max}-t{a.threads}"
        cmd = llama_cmd(a.concurrency, not a.no_spec, a.cpu_ffn, a.n_max, a.threads, tail, a.model, a.mtp)
        show(measure(name, cmd, a.concurrency, a.tokens, 0.0, prompts[:a.prompts]))
    else:
        for c in json.loads(MODELS[a.model][3].read_text(encoding="utf-8")):
            key = f"{c['concurrency']}-{'on' if c['spec'] else 'off'}"
            if a.only and key not in a.only.split(","):
                continue
            cmd = llama_cmd(c["concurrency"], c["spec"], c["cpu_ffn"], c.get("n_max", 0), c["threads"], model=a.model,
                            mtp=c.get("mtp", False))
            show(measure(f"llama-{a.model}-{key}", cmd, c["concurrency"], c["tokens"], 0.0,
                         prompts[:max(4, c["concurrency"])], {"config": c}))


if __name__ == "__main__":
    main()

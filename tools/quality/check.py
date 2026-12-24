"""GGUF を 1 つ渡すと、同じ GGUF を使う llama.cpp と比べ、判定と、QUALITY.md に載せる表を出す。

  uv run --no-project --python 3.12 --with numpy tools/quality/check.py <モデル.gguf> [--draft ドラフター.gguf] [--like 同じモデルの Q4_K_M.gguf] [--chat] [--stride 4] [--keep]

順に、文字の分割、モデル自身の答え、位置ごとの確率を確かめる。すべて合格したら終了コード 0。
27B で約 10 分かかり、ほとんどは llama.cpp の CPU 版。途中の結果は bench/raw/check/<モデル>/ に残し、
同じコマンドで続きから進める。ロジット(約 4 GB)は、終わったら消す(--keep で残す)。
"""

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import bench  # noqa: E402
import compare  # noqa: E402

ROOT = bench.ROOT
EXAMPLES = ROOT / "target" / "release" / "examples"
PROBE = ROOT / "tools" / "drafter" / "build" / "llama_logits.exe"
# 1 つ目は、ローカル層の範囲(2,048)を超える長さにする
TEXTS = [("code.txt", 2560), ("ja.txt", 768), ("en.txt", 768)]
QUESTIONS, ANSWER, STRIDE = 4, 160, 4
TABLE = {
    "KL 平均": ("KL ダイバージェンスの平均", "KL divergence, mean", "{:.4f}"),
    "KL 中央値": ("同、中央値", "KL divergence, median", "{:.4f}"),
    "次の語の対数確率の差の平均": ("実際の次のトークンの対数確率の差、平均", "Difference in log-probability of the actual next token, mean", "{:.3f}"),
    "1 位の一致率": ("最も確率の高いトークンの一致", "Most likely token matches", "{:.1%}"),
    "負の対数尤度の差": ("負の対数尤度の差", "Difference in negative log-likelihood", "{:.4f}"),
    "範囲を超えた位置の KL 平均": ("位置 2,112 以降の KL の平均", "KL divergence from position 2,112 on, mean", "{:.4f}"),
}


def run(cmd, log, **kw):
    t = time.time()
    with open(log, "wb") as f:
        subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, check=True, cwd=ROOT, **kw)
    return time.time() - t


def build():
    cargo = ["cargo", "build", "--release", "--locked", "-q"]
    subprocess.run([*cargo, "-p", "densil-cli", "-p", "densil-text", "-p", "densil-sched", "--bins", "--examples"], check=True, cwd=ROOT)
    source = HERE / "llama_logits.cpp"
    if not PROBE.exists() or PROBE.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        ROOT / "tools" / "drafter" / "build.ps1", "-Source", source], check=True, stdout=subprocess.DEVNULL)


def prepare(model, draft):
    """GGUF を指す `.dnst` を用意し、そのパスを返す。"""
    cmd = [ROOT / "target" / "release" / "densil.exe", "launch", model, "--prepare", "--yes"]
    out = subprocess.run([str(c) for c in cmd + (["--draft", draft] if draft else [])], stdout=subprocess.PIPE, check=True,
                         cwd=ROOT, env={**os.environ, "DENSIL_MODELS": str(ROOT / "models")}).stdout.decode()
    print(out.strip())
    return out.strip().splitlines()[-1].split(" ", 1)[1]


def table(rows, checks, japanese, like):
    cpu = "llama.cpp CPU" + (" (Q4_K_M)" if like else "")
    head = ("指標", "Densil", cpu, "許容差", "判定") if japanese else ("Measure", "Densil", cpu, "Tolerance", "Result")
    print("\n| " + " | ".join(head) + " |\n" + "|---" * len(head) + "|")
    for c in checks:
        name, v, other, op, limit = c
        ja, en, form = TABLE[name]
        ok = compare.passed(c)
        text = lambda x: form.format(x).replace("%", " %" if japanese else "%")
        word = {("<=", True): "{} 以下", (">=", True): "{} 以上", ("<=", False): "{} or less", (">=", False): "{} or more"}[op, japanese]
        result = ("合格" if ok else "**不合格**") if japanese else ("Pass" if ok else "**Fail**")
        print(f"| {ja if japanese else en} | {text(v)} | {text(other)} | {word.format(text(limit))} | {result} |")
    n = len({s for s, _, _ in rows})
    print(f"\n{n} 系列、{len(rows)} か所。" if japanese else f"\n{n} sequences, {len(rows)} positions.")


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--draft", type=Path)
    ap.add_argument("--like", type=Path, help="許容差を決めるための、同じモデルの Q4_K_M。Q4_0 や NVFP4 など、32 個か 64 個ごとの形式で使う")
    ap.add_argument("--chat", action="store_true", help="文章を、会話の書式で書いたモデルの答えとして渡す。生の文章では、基準の llama.cpp も答えが定まらないモデルで使う")
    ap.add_argument("--stride", type=int, default=STRIDE, help="何トークンごとに比べるか。1 なら全部の位置を比べる(ロジットは約 4 倍の大きさになる)")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    a.model = a.model.resolve()
    build()

    print("1/4 文字の分割")
    done = subprocess.run([sys.executable, HERE / "tokens.py", a.model])
    if done.returncode:
        sys.exit("トークン列が llama.cpp と違うので、ここで止めます")

    print("\n2/4 入力")
    path = prepare(a.model, a.draft)
    at = a.model.stat()
    key = hashlib.sha256(f"{a.model}{at.st_size}{at.st_mtime_ns}".encode()).hexdigest()[:8]
    work = bench.RAW / "check" / f"{a.model.stem}-{key}{'-chat' if a.chat else ''}{f'-{a.stride}' if a.stride != STRIDE else ''}"
    work.mkdir(parents=True, exist_ok=True)
    inputs = work / "inputs.txt"
    if not inputs.exists():
        texts = [f"{HERE / 'texts' / n}={most}" for n, most in TEXTS]
        part = work / "inputs.partial"
        run([EXAMPLES / "inputs.exe", *(["--chat"] if a.chat else []), path, part, ROOT / "bench" / "prompts.json", QUESTIONS, ANSWER, *texts], work / "inputs.log")
        part.replace(inputs)
    print((work / "inputs.log").read_text(encoding="utf-8").strip().replace("\n", "、"))

    print("\n3/4 ロジット")
    env = {**os.environ, "STRIDE": str(a.stride), "PATH": f"{bench.LLAMA / 'bin'};{os.environ['PATH']}"}
    os.environ["STRIDE"] = str(a.stride)
    llama = lambda kind, model=a.model, name=None: [PROBE, bench.LLAMA / "bin", model, inputs, work / f"{name or kind}.partial", kind]
    tools = [("densil", [EXAMPLES / "logits.exe", path, inputs, work / "densil.partial"]), ("cuda", llama("cuda")), ("cpu", llama("cpu"))]
    if a.like:
        like = f"like-{a.like.stem}"
        tools += [(f"{like}-{k}", llama(k, a.like.resolve(), f"{like}-{k}")) for k in ("cuda", "cpu")]
    for name, cmd in tools:
        out = work / f"{name}.bin"
        if name == "densil":
            out.unlink(missing_ok=True)  # Densil は直しながら測るので、いつも測り直す
        if not out.exists():
            sec = run(cmd, work / f"{name}.log", env=env)
            (work / f"{name}.partial").replace(out)
            print(f"{name}: {sec:.0f} 秒")

    print("\n4/4 判定(基準は llama.cpp CUDA)")
    rows = compare.positions(inputs)
    res = compare.measure(rows, work / "cuda.bin", [("Densil", work / "densil.bin"), ("llama CPU", work / "cpu.bin")])
    base = res["llama CPU"]
    if a.like:
        base = compare.measure(rows, work / f"{like}-cuda.bin", [("like", work / f"{like}-cpu.bin")])["like"]
        print("参考(同じファイルの CPU 版): " + "、".join(f"{c[0]} {c[2]:.4f}" for c in compare.judge(rows, res["Densil"], res["llama CPU"])))
    checks = compare.judge(rows, res["Densil"], base)
    table(rows, checks, True, a.like)
    table(rows, checks, False, a.like)
    x = res["Densil"]
    print(f"\n負の対数尤度: CUDA {np.nanmean(x[:, 5]):.3f}、Densil {np.nanmean(x[:, 6]):.3f}")
    ok = all(map(compare.passed, checks))
    print("\n合格" if ok else "\n不合格")
    if not a.keep:
        for name, _ in tools:
            (work / f"{name}.bin").unlink(missing_ok=True)
    sys.exit(not ok)


if __name__ == "__main__":
    main()

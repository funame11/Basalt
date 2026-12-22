"""probe.exe が書き出した候補から、1 ステップで進むトークン数を求める(P0-10)。

  uv run --no-project --python 3.12 --with numpy tools/drafter/evaluate.py

確率の補正値(温度)は、評価する種類を除いた残りの種類で選ぶ。評価に使うデータでは選ばない。
"""

import heapq
import json
import sys
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parent.parent.parent / "bench" / "raw"
SIZES = (4, 8, 12, 16, 24, 32)  # 1 回に検証するトークン数 T。確定済みの 1 個を含む
TEMPS = (1.0, 1.2, 1.4, 1.7, 2.0)


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def load():
    meta = json.loads((RAW / "sequences.json").read_text(encoding="utf-8"))
    out = []
    with open(RAW / "lattice.bin", "rb") as f:
        for m in meta:
            np_, n, na, k = np.fromfile(f, "<i4", 4)
            t = np.fromfile(f, "<i4", n)
            anchors = np.fromfile(f, "<i4", na)
            lat = np.fromfile(f, "<f4", na * 15 * (k + k * k)).reshape(na, 15, k + k * k)
            assert t.tolist() == m["tokens"] and k == 16
            out.append((m["kind"], t, anchors, lat[..., :16].astype(np.int64), lat[..., 16:].reshape(na, 15, 16, 16)))
    return out


def chain_hits(ids, sc, fut):
    prev = hits = 0
    for d in range(min(15, len(fut))):
        prev = int(sc[d, prev].argmax())
        if ids[d, prev] != fut[d]:
            break
        hits += 1
    return hits


def tree_hits(ids, sc, fut, temp, sizes):
    """確率の高い順に枝を伸ばし、正解の経路がどこまでツリーに入るかを数える。"""
    lp = log_softmax(sc / temp)
    heap = [(-lp[0, 0, k], 0, k, True) for k in range(16)]
    heapq.heapify(heap)
    hits, reached, order = 0, {}, 0
    want = max(sizes) - 1
    while order < want and heap:
        neg, d, k, on_path = heapq.heappop(heap)
        order += 1
        on_path = on_path and d < len(fut) and ids[d, k] == fut[d]
        if on_path:
            hits = d + 1
        reached[order] = hits
        if d + 1 < 15:
            for j in range(16):
                heapq.heappush(heap, (neg - lp[d + 1, k, j], d + 1, j, on_path))
    return [reached.get(s - 1, hits) for s in sizes]


def walk(hits, starts=8):
    """実際のデコードと同じように、進んだ先から次のステップを始めたときの平均。"""
    tok = steps = 0
    for s in range(starts):
        i = s
        while i < len(hits) - 16:
            tok += hits[i] + 1
            steps += 1
            i += int(hits[i]) + 1
    return tok / steps


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    seqs = load()
    kinds = list(dict.fromkeys(s[0] for s in seqs))
    chain = {s: [] for s in SIZES}
    tree = {(t, s): [] for t in TEMPS for s in SIZES}
    first = []
    for _, t, anchors, ids, sc in seqs:
        futs = [t[a + 1:] for a in anchors]
        c = np.array([chain_hits(i, x, f) for i, x, f in zip(ids, sc, futs)])
        first.append((c >= 1).mean())
        for s in SIZES:
            chain[s].append(walk(np.minimum(c, s - 1)))
        for temp in TEMPS:
            h = np.array([tree_hits(i, x, f, temp, SIZES) for i, x, f in zip(ids, sc, futs)])
            for k, s in enumerate(SIZES):
                tree[temp, s].append(walk(h[:, k]))
    kind_of = np.array([s[0] for s in seqs])
    print("系列数", len(seqs), "位置数", sum(len(s[2]) for s in seqs), "最初の候補の正解率(全位置)", round(float(np.mean(first)), 3))
    print("\n1 ステップで進むトークン数")
    print("T".ljust(22) + "".join(f"{s:7d}" for s in SIZES))
    result = {"chain": {}, "tree": {}, "temperature": {}}

    def row(label, v):
        print(label.ljust(22) + "".join(f"{x:7.2f}" for x in v))

    cv = np.zeros((len(seqs), len(SIZES)))
    for kind in kinds:
        held = kind_of == kind
        best = max(TEMPS, key=lambda t: np.mean([np.array(tree[t, s])[~held].mean() for s in (8, 16)]))
        result["temperature"][kind] = best
        for k, s in enumerate(SIZES):
            cv[held, k] = np.array(tree[best, s])[held]
    ch = np.array([chain[s] for s in SIZES]).T
    row("1 列 平均", ch.mean(0))
    row("ツリー 平均", cv.mean(0))
    row("ツリー 補正なし", [np.mean(tree[1.0, s]) for s in SIZES])
    for kind in kinds:
        row(f"ツリー {kind}", cv[kind_of == kind].mean(0))
    greedy = np.array([m["greedy"] for m in json.loads((RAW / "sequences.json").read_text(encoding="utf-8"))])
    row("ツリー greedy", cv[greedy].mean(0))
    row("ツリー 温度 1.0", cv[~greedy].mean(0))
    print("選ばれた補正値", result["temperature"])
    result["sizes"] = SIZES
    result["chain"] = ch.mean(0).tolist()
    result["tree"] = {"avg": cv.mean(0).tolist(), **{k: cv[kind_of == k].mean(0).tolist() for k in kinds}}
    (RAW / "acceptance.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

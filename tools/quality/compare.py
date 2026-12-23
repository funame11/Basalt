"""ロジットのファイルどうしを比べる(P1-21)。

使い方: uv run --with numpy compare.py <入力.txt> <基準.bin> <名前=対象.bin>...
語彙の大きさは、ファイルの大きさと位置の数から求める。
位置ごとに softmax し、基準の分布に対する差を調べる。
"""
import os
import sys
import numpy as np


def positions(path):
    v = list(map(int, open(path).read().split()))
    i, rows = 1, []
    for s in range(v[0]):
        n = v[i + 1]
        t = v[i + 2:i + 2 + n]
        stride = int(os.environ.get("STRIDE", 16 if n > 1024 else 8))
        rows += [(s, p, t[p + 1] if p + 1 < n else -1) for p in range(stride - 1, n, stride)]
        i += 2 + n
    return rows


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max()
    return x - np.log(np.exp(x).sum())


def main():
    rows = positions(sys.argv[1])
    V, rest = divmod(os.path.getsize(sys.argv[2]), len(rows) * 4)
    assert not rest, "位置の数とファイルの大きさが合わない"
    ref = np.memmap(sys.argv[2], "<f4", "r").reshape(-1, V)
    named = [a.split("=", 1) for a in sys.argv[3:]]
    files = [(n, np.memmap(f, "<f4", "r").reshape(-1, V)) for n, f in named]
    res = {n: [] for n, _ in files}
    for i, (s, p, nxt) in enumerate(rows):
        a = log_softmax(ref[i])
        pa = np.exp(a)
        top = np.argpartition(a, -10)[-10:]
        for n, f in files:
            b = log_softmax(f[i])
            res[n].append((
                float((pa * (a - b)).sum()),                    # KL(基準 || 対象)
                0.5 * float(np.abs(pa - np.exp(b)).sum()),      # 全変動距離
                abs(a[nxt] - b[nxt]) if nxt >= 0 else np.nan,   # 実際の次のトークンの対数確率の差
                float(np.abs(a[top] - b[top]).max()),           # 上位 10 個の対数確率の差の最大
                float(a.argmax() == b.argmax()),
                -a[nxt] if nxt >= 0 else np.nan, -b[nxt] if nxt >= 0 else np.nan,
                float(s), float(p)))
    print(f"{len(rows)} 箇所。基準 {sys.argv[2]}")
    print(f"{'':12} {'KL 平均':>9} {'中央値':>9} {'99%点':>9} {'最大':>8} | {'全変動':>7} | {'次の語 平均':>9} {'99%点':>7} | {'上位10 平均':>9} | 1位一致 | 負の対数尤度(基準→対象)")
    for n, r in res.items():
        r = np.array(r)
        k = r[:, 0]
        d = r[:, 2]
        print(f"{n:12} {k.mean():9.5f} {np.median(k):9.5f} {np.percentile(k, 99):9.4f} {k.max():8.3f} | {r[:, 1].mean():7.4f} | {np.nanmean(d):9.4f} {np.nanpercentile(d, 99):7.3f} | {r[:, 3].mean():9.4f} | {r[:, 4].mean() * 100:5.1f} % | {np.nanmean(r[:, 5]):.4f} → {np.nanmean(r[:, 6]):.4f}")
    long = [i for i, (_, p, _) in enumerate(rows) if p >= 2048 + 64]
    if long:
        print(f"位置 2,112 以降(ローカル層の範囲を超えた {len(long)} 箇所)の KL 平均: " + "、".join(f"{n} {np.array(r)[long, 0].mean():.5f}" for n, r in res.items()))

    if {"Densil", "llama CPU"} <= res.keys():
        # 許容差。根拠は docs/QUALITY.md
        x, y = (np.array(res[n]) for n in ("Densil", "llama CPU"))
        nll = [abs(np.nanmean(r[:, 6]) - np.nanmean(r[:, 5])) for r in (x, y)]
        checks = [
            ("KL 平均", x[:, 0].mean(), "<=", 1.5 * y[:, 0].mean()),
            ("KL 中央値", np.median(x[:, 0]), "<=", 1.5 * np.median(y[:, 0])),
            ("次の語の対数確率の差の平均", np.nanmean(x[:, 2]), "<=", 1.5 * np.nanmean(y[:, 2])),
            ("1 位の一致率", x[:, 4].mean(), ">=", y[:, 4].mean() - 0.02),
            ("負の対数尤度の差", nll[0], "<=", 0.02),
        ]
        if long:
            checks.append(("範囲を超えた位置の KL 平均", x[long, 0].mean(), "<=", 1.5 * y[long, 0].mean()))
        bad = 0
        for name, v, op, limit in checks:
            ok = v <= limit if op == "<=" else v >= limit
            bad += not ok
            print(f"{'合格' if ok else '不合格'}  {name}: {v:.5f} {op} {limit:.5f}")
        sys.exit(bad > 0)


if __name__ == "__main__":
    main()

"""トークン列が llama.cpp と一致することを、実物の語彙で確かめる。

  uv run --no-project --python 3.12 tools/quality/tokens.py <モデル.gguf か URL> [文章 ...]

URL では目次だけを取得する。文章を省くと、リポジトリの文書とコード、多くの言語の文、乱数で選んだ文字を使う。
先に `cargo build --release --locked -p densil-text --example tokenize` が必要。
"""

import ast
import random
import struct
import subprocess
import sys
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fixtures"))
import bench  # noqa: E402
import text  # noqa: E402

HEAD = 48 << 20
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY = 8, 9


def vocab_only(head):
    """GGUF の先頭から、重みを 1 つも持たない GGUF を作る。"""
    assert head[:4] == b"GGUF", "GGUF ではありません"
    count = struct.unpack_from("<Q", head, 16)[0]

    def skip(at, ty):
        if ty == STRING:
            return at + 8 + struct.unpack_from("<Q", head, at)[0]
        if ty != ARRAY:
            return at + SIZES[ty]
        inner, n = struct.unpack_from("<IQ", head, at)
        at += 12
        if inner not in (STRING, ARRAY):
            return at + n * SIZES[inner]
        for _ in range(n):
            at = skip(at, inner)
        return at

    at = 24
    for _ in range(count):
        at = skip(at, STRING)
        at = skip(at + 4, struct.unpack_from("<I", head, at)[0])
    assert at <= len(head), "目次が途中で切れています"
    return head[:8] + struct.pack("<Q", 0) + head[16:at] + bytes(-at % 32)


def read_head(src):
    if not src.startswith("https://"):
        with open(src, "rb") as f:
            return f.read(HEAD)
    req = urllib.request.Request(src, headers={"Range": f"bytes=0-{HEAD - 1}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read(HEAD)


def scramble(n):
    """いろいろな範囲の文字、空白、改行、短縮形、数字を、乱数で並べる。"""
    rng = random.Random(1)
    ranges = [(0x20, 0x7F), (0xA0, 0x250), (0x300, 0x370), (0x370, 0x530), (0x590, 0x700), (0x900, 0xE80),
              (0x1E00, 0x2000), (0x2000, 0x2BFF), (0x3000, 0x3100), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0x1F300, 0x1FAFF)]
    parts = [" ", "  ", "\n", "\r\n", "\t", "/", "'s", "'LL", "'ve", "123", "4567", "Ab", "aB", "HTTPServer", "...", "\n\n  "]
    out = []
    for _ in range(n):
        out.append(rng.choice(parts) if rng.random() < 0.4 else chr(rng.randrange(*rng.choice(ranges))))
    return "".join(out)


def samples():
    root = bench.ROOT
    files = ["docs/ja/DESIGN.md", "docs/DESIGN.md", "crates/densil-sched/src/sched.rs", "engine/CMakeLists.txt"]
    yield from ((f, (root / f).read_bytes().decode()) for f in files)
    yield "多くの言語", "\n".join(t for t in text.TEXTS if "\0" not in t)
    yield "乱数", scramble(6000)


def both(model, path, body):
    """同じ文章の、Densil と llama.cpp のトークン列。"""
    path.write_bytes(body.encode())
    ours = [bench.ROOT / "target" / "release" / "examples" / "tokenize.exe", model, path]
    theirs = [bench.LLAMA / "bin" / "llama-tokenize.exe", "-m", model, "-f", path, "--ids", "--no-bos", "--log-disable"]
    out = [subprocess.run([str(a) for a in c], stdout=subprocess.PIPE, check=True).stdout for c in (ours, theirs)]
    return [ast.literal_eval(o.decode()) for o in out]


def main():
    src, *files = sys.argv[1:]
    given = [(f, Path(f).read_bytes().decode()) for f in files] or list(samples())
    total = wrong = 0
    with tempfile.TemporaryDirectory() as d:
        model, path = Path(d) / "vocab.gguf", Path(d) / "text.txt"
        model.write_bytes(vocab_only(read_head(src)))
        for name, body in given:
            a, b = both(model, path, body)
            note = ""
            if a != b:
                # Qwen3.5 以降は NFC に正規化する決まりだが、llama.cpp は正規化しない
                a, b = both(model, path, unicodedata.normalize("NFC", body))
                note = "(文章を NFC に直した場合)"
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
            total, wrong = total + len(b), wrong + (at is not None)
            print(f"{name}: {len(b)} トークン", f"一致{note}" if at is None else f"{at} 番目から違う: Densil {a[at:at + 6]}、llama.cpp {b[at:at + 6]}")
    print(f"合計 {total} トークン、不一致 {wrong} 件")
    sys.exit(wrong > 0)


if __name__ == "__main__":
    main()

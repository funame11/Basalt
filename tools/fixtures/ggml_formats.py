"""ggml の形式の、表と試験の期待値を作る。

  表(engine/src/grids.inc):  uv run --no-project --python 3.12 tools/fixtures/ggml_formats.py grids <ggml-common.h>
  試験の期待値:             uv run --no-project --with numpy --python 3.12 tools/fixtures/ggml_formats.py hashes [llama.cpp の bin]

期待値は engine/tests/formats_test.cpp に貼る。乱数のブロックを公式ビルドの ggml で復元し、すべての値を混ぜ合わせた数である。
"""

import ctypes
import os
import re
import sys

BIN = r"C:\MyFolder\AI\llama-cpp\bin"
BLOCKS = 2048  # 256 要素を 1 つと数える
# 名前 → (256 要素のバイト数, 16 ビットの小数が置かれている位置)
FORMATS = {
    "q2_K": (84, [80, 82]),
    "q3_K": (110, [108]),
    "q4_K": (144, [0, 2]),
    "q5_K": (176, [0, 2]),
    "q6_K": (210, [208]),
    "q8_0": (272, range(0, 272, 34)),
    "iq1_s": (50, [0]),
    "iq1_m": (56, [54]),  # 4 つに分かれた係数の、最上位の 4 ビット
    "iq2_xxs": (66, [0]),
    "iq2_xs": (74, [0]),
    "iq2_s": (82, [0]),
    "iq3_xxs": (98, [0]),
    "iq3_s": (110, [0]),
    "iq4_xs": (136, [0]),
    "iq4_nl": (144, range(0, 144, 18)),
    "q2_0": (72, range(0, 72, 18)),
    "q4_0": (144, range(0, 144, 18)),
    "q4_1": (160, [i + j for i in range(0, 160, 20) for j in (0, 2)]),
    "q5_0": (176, range(0, 176, 22)),
    "q5_1": (192, [i + j for i in range(0, 192, 24) for j in (0, 2)]),
    "mxfp4": (136, []),
    "nvfp4": (144, []),
}


def grids(header):
    text = open(header, encoding="utf-8").read()
    table = {}
    for m in re.finditer(r"GGML_TABLE_BEGIN\((\w+), (\w+), (\w+)\)(.*?)GGML_TABLE_END", text, re.S):
        table[m[2]] = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+", re.sub(r"//.*", "", m[4]))]
    levels = {1: [0xFF, 0x00, 0x01], 2: [8, 25, 43], 3: [4, 12, 20, 28, 36, 44, 52, 62], 4: list(range(1, 16, 2))}
    print("// ggml の IQ 系の形の表(ggml/src/ggml-common.h)。1 要素を、段階の番号で表す。")
    print("// IQ1 と IQ2 は 8 要素を 2 ビットずつ、IQ3 は 4 要素を 3 ビットずつ、先頭の要素を下位に詰めてある。")
    print("// tools/fixtures/ggml_formats.py が作る。MIT License, Copyright (c) 2023-2026 The ggml authors(THIRD_PARTY.md)")
    for name, bits, count, level in (("iq1s_grid", 2, 8, 1), ("iq2xxs_grid", 2, 8, 2), ("iq2xs_grid", 2, 8, 2),
                                     ("iq2s_grid", 2, 8, 2), ("iq3xxs_grid", 3, 4, 3), ("iq3s_grid", 3, 4, 4)):
        v = [sum(levels[level].index(x >> 8 * i & 255) << bits * i for i in range(count)) for x in table[name]]
        print(f"DENSIL_TABLE uint16_t {name}[{len(v)}] = {{")
        for i in range(0, len(v), 24):
            print("    " + ", ".join(map(str, v[i:i + 24])) + ",")
        print("};")


def hashes(bin_dir):
    import numpy as np

    os.add_dll_directory(bin_dir)
    ggml = ctypes.CDLL(os.path.join(bin_dir, "ggml-base.dll"))
    n = BLOCKS * 256
    for name, (size, halves) in FORMATS.items():
        s, data = 12345, bytearray(BLOCKS * size)
        for i in range(len(data)):
            s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
            data[i] = s >> 24
        for b in range(BLOCKS):  # 係数が無限大や NaN にならないようにする
            for h in halves:
                data[b * size + h + 1] &= 0xBF
        out = np.zeros(n, np.float32)
        f = getattr(ggml, "dequantize_row_" + name)
        f.argtypes, f.restype = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int64], None
        f(bytes(data), out.ctypes.data, n)
        bits = (out + np.float32(0)).view(np.uint32).astype(np.uint64)  # -0 は 0 とみなす
        with np.errstate(over="ignore"):
            x = bits ^ (np.arange(n, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15))
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            total = int((x ^ (x >> np.uint64(31))).sum())
        print(f"{name:8} 0x{total:016X}")


if __name__ == "__main__":
    grids(sys.argv[2]) if sys.argv[1] == "grids" else hashes(sys.argv[2] if len(sys.argv) > 2 else BIN)

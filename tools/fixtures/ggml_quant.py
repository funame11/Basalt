"""crates/densil-format/src/quant.rs のテストの期待値を、公式ビルドの ggml から求める。

  uv run --no-project --with blake3 --python 3.12 tools/fixtures/ggml_quant.py [llama.cpp の bin]
"""

import ctypes
import os
import struct
import sys

import blake3

BIN = sys.argv[1] if len(sys.argv) > 1 else r"C:\MyFolder\AI\llama-cpp\bin"
N = 64 * 256


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def main():
    s, x = 12345, (ctypes.c_float * N)()
    for i in range(N):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        u = f32((s >> 8) / (1 << 24) - 0.5)
        x[i] = f32(f32(f32(u * u) * u) * f32(1.0 + i // 256 % 7))
    os.add_dll_directory(BIN)
    ggml = ctypes.CDLL(os.path.join(BIN, "ggml-base.dll"))
    for name, size in (("quantize_row_q4_K_ref", 144), ("quantize_row_q6_K_ref", 210)):
        out = ctypes.create_string_buffer(N // 256 * size)
        f = getattr(ggml, name)
        f.argtypes, f.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64], None
        f(x, out, N)
        print(name, blake3.blake3(out.raw).hexdigest())


if __name__ == "__main__":
    main()

"""GGUF の先頭 N 層だけを取り出し、VRAM に全部載る大きさの試験用モデルを作る。文章としては意味を成さない。

  uv run --no-project --python 3.12 --with gguf tools/cut_layers.py <元.gguf> <出力.gguf> 20
"""

import sys

from gguf import GGUFReader, GGUFValueType, GGUFWriter

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
r = GGUFReader(src)
arch = r.fields["general.architecture"].contents()
w = GGUFWriter(dst, arch)
for key, f in r.fields.items():
    if key.startswith("GGUF.") or key == "general.architecture":
        continue
    v = f.contents()
    if key == f"{arch}.block_count":
        v = n
    elif key == f"{arch}.attention.sliding_window_pattern":
        v = v[:n]
    sub = f.types[-1] if f.types[0] == GGUFValueType.ARRAY else None
    w.add_key_value(key, v, f.types[0], sub)
for t in r.tensors:
    layer = t.name.split(".")[1] if t.name.startswith("blk.") else "0"
    if int(layer) < n:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

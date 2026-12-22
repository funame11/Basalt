# 測定に使う既存ファイル

2026-12-22 に記録した。場所は `C:\MyFolder\AI\llama-cpp\`。このリポジトリには複製せず、読むだけで変更しない。

## モデル

出所は Hugging Face の `meta-models/Muse-Glimmer-1.5-30B-GGUF`。SHA-256 は、配布元が公開している値と一致した。

| ファイル | バイト数 | SHA-256 |
|---|---|---|
| `models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15,686,273,440 | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| `models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1,883,980,192 | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |

## llama.cpp

出所は `ggml-org/llama.cpp` の公式リリース b13525(コミット `a902b6a89`)、Windows CUDA 13.5 版。配布 zip は残っていないため、配布元の値とは照合していない。

| ファイル | SHA-256 |
|---|---|
| `bin/llama-server.exe` | `d142c81ab6d8f7799d039d3e3f36f29b83ea3a00d81e33dd0397c5ec02d6ffc5` |
| `bin/llama.dll` | `e61a43f9080d6fd59df9913c45ed8d5c8ce8433c83731e0b677191246f13079e` |
| `bin/ggml-base.dll` | `ac1170a606efb98dd73e587128603a88d8988f855fb5f0a0c657979d8ea2db13` |
| `bin/ggml-cuda.dll` | `62985f7d4a5d1d18768d0c4c3bc2bb5b7d3f21363166edae5c4f0abe516c8904` |
| `bin/ggml-cpu-alderlake.dll` | `b09d14ffe0e10c57338477e0b31303844dafb69b628e48179ea8c0280ea6c964` |

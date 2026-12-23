<sub><a href="ASSETS.md">English</a> · <b>日本語</b></sub>

# 測定に使う既存ファイル

2026-12-22 に記録した。場所は `C:\MyFolder\AI\llama-cpp\`。このリポジトリには複製せず、読むだけで変更しない。

## モデル

出所は Hugging Face の `meta-models/Muse-Glimmer-1.5-30B-GGUF`。SHA-256 は、配布元が公開している値と一致した。

| ファイル | バイト数 | SHA-256 |
|---|---|---|
| `models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15,686,273,440 | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| `models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1,883,980,192 | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |

### Qwen3.8 27B

2026-12-23 に、Hugging Face の `ggml-org/Qwen3.8-27B-GGUF`(版 `04022f64f79dd60cc01a1916a0021683f6bf5a06`)から `models/gguf/` に取得した。SHA-256 は、配布元が公開している値と一致した。

| ファイル | バイト数 | SHA-256 |
|---|---|---|
| `Qwen3.8-27B-Q4_K_M.gguf` | 19,403,678,976 | `53c76c79094c8f908c185c12a7b341454be014f18bf43f140c4589890657c8cb` |
| `dflash-Qwen3.8-27B-Q8_0.gguf` | 2,056,414,752 | `36217a655ca56629c8e7aa594ade5e9806bd379c9fbd8fdc63aa49d7d3d28ee0` |

### GSQ-RCO

2026-12-23 と 24 に、Hugging Face の `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` と `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF` から `models/gguf/` に取得した。SHA-256 は、配布元が公開している値と一致した。

| ファイル | バイト数 | SHA-256 |
|---|---|---|
| `Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf` | 10,442,827,840 | `63f29a2189a6b4cc31f81e093d3856ad293a5583114439f41ae1ed7af4093262` |
| `Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf` | 11,771,546,784 | `64b53b64c7aa39f20a7e54bd80582fe595b1d745624ee8a72e92508c0326d810` |
| `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` | 12,120,016,960 | `58fd826723939933dc86f45b7fe04545cbc2de1c70f6fe2cdd3858c87a98c12f` |
| `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` | 12,627,774,976 | `744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762` |

### 同じ精度に落とした Qwen3.8

速度の比較では、Densil と同じ精度に落としたものを llama.cpp に使う。次のコマンドで作る。

```powershell
llama-quantize --allow-requantize --output-tensor-type q6_k --token-embedding-type q4_k `
  --tensor-type "ffn_=q4_k" --tensor-type "attn_=q4_k" --tensor-type "ssm_out=q4_k" --tensor-type "ssm_beta_alpha=q6_k" `
  Qwen3.8-27B-Q4_K_M.gguf qwen3.8-same-precision.gguf Q4_K_S
llama-quantize --allow-requantize dflash-Qwen3.8-27B-Q8_0.gguf dflash-qwen3.8-same-precision.gguf Q4_K_S
```

## llama.cpp

出所は `ggml-org/llama.cpp` の公式リリース b13525(コミット `a902b6a89`)、Windows CUDA 13.5 版。配布 zip は残っていないため、配布元の値とは照合していない。

| ファイル | SHA-256 |
|---|---|
| `bin/llama-server.exe` | `d142c81ab6d8f7799d039d3e3f36f29b83ea3a00d81e33dd0397c5ec02d6ffc5` |
| `bin/llama.dll` | `e61a43f9080d6fd59df9913c45ed8d5c8ce8433c83731e0b677191246f13079e` |
| `bin/ggml-base.dll` | `ac1170a606efb98dd73e587128603a88d8988f855fb5f0a0c657979d8ea2db13` |
| `bin/ggml-cuda.dll` | `62985f7d4a5d1d18768d0c4c3bc2bb5b7d3f21363166edae5c4f0abe516c8904` |
| `bin/ggml-cpu-alderlake.dll` | `b09d14ffe0e10c57338477e0b31303844dafb69b628e48179ea8c0280ea6c964` |

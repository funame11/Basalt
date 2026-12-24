<sub><b>English</b> · <a href="ja/ABI.md">日本語</a></sub>

# C ABI v9

The boundary between Rust (`crates/densil-engine`) and C++ / CUDA (`engine/`). The types and functions are declared in `engine/include/densil_abi.h`; this document sets the rules for using them.

## Versioning

- Every incompatible change increments `DENSIL_ABI_VERSION`. Rust checks `densil_abi_version()` when it loads the library and refuses a different version.
- Struct sizes are pinned to the same numbers by `static_assert` in C++ and by tests in Rust. `densil_config.struct_size` catches the case where the version is the same but one side is outdated.

## Ownership

| Item | Owner | Valid for |
|---|---|---|
| `densil_engine` | The caller gets it from `create` and frees it exactly once with `destroy` | — |
| Pointers passed in (inputs to `submit`, `commit` and so on) | Caller | The call only. The engine copies the data before returning |
| Memory returned by `tensor_begin` | Engine | Until the next `tensor_commit`. The caller writes `bytes` bytes |
| Destinations for `wait`, `info`, `stats`, `timeline` | Caller | The call only |
| The `last_error` string | Engine | Until the next failure on the same thread |

Only Rust reads `.dnst`. The engine never touches files.

## Model structure

`densil_config.features` tells the engine how each model family computes.

| Bit | Meaning | Used by |
|---|---|---|
| `EMBED_NORM` | Normalize the input embedding | Muse Glimmer |
| `ATTN_GATE` | Gate on the attention output | Muse Glimmer, Qwen3.5–3.8 |
| `QK_NORM` | Normalize Q and K | Muse Glimmer, Qwen3, Qwen3.5–3.8, OLMo 2 and 3, EXAONE 4, Gemma 4 |
| `POST_NORM` | Normalize before adding to the residual | Muse Glimmer, GLM-4, OLMo 2 and 3, EXAONE 4, Gemma 4 |
| `HALF_ROPE` | RoPE pairs elements of the first and second half | Qwen2.5, Qwen3, Qwen3.5–3.8, OLMo 2 and 3, Seed-OSS, EXAONE 4, Gemma 4 |
| `NO_PRE_NORM` | No normalization before attention and the FFN. Used together with `POST_NORM` | OLMo 2 and 3, EXAONE 4 |
| `WIDE_QK_NORM` | `QK_NORM` covers all heads at once instead of each head | OLMo 2 and 3 |
| `GLOBAL_SCALING` | `rope_factors` and `rope_scale` apply only to layers whose `window` is 0 | OLMo 3, Gemma 4 |
| `V_NORM` | Normalize V for each head too, without a weight | Gemma 4 |
| `GELU` | The FFN uses GELU (tanh approximation) instead of SiLU | Gemma 4 |

- Passing a tensor that the structure does not have returns `DENSIL_INVALID`.
- `rope_dims` is how many elements, from the start of each head, RoPE rotates. 0 means all.
- `global_kv_heads` and `global_head_dim` are the number of KV heads and the head size of layers whose `window` is 0. 0 means the same as `n_kv_head` and `head_dim`. Gemma 4 uses them.
- `densil_layer.out_scale` multiplies the hidden state at the end of a layer. It is 1 except in Gemma 4.
- `rope_factors` are the divisors for the RoPE frequencies (Llama 3.1 and later).
- `embed_scale`, `residual_scale` and `attn_scale` are the Granite factors, `rope_scale` is the YaRN factor, and `temp_beta` and `temp_origin` define the Ministral 3 factor on Q that changes with position. The formulas are in [NUMERICS.md](NUMERICS.md#nvidia-gpu-only). The values for not using them are 1, 1, 0, 1, 0, 0.
- The biases for Q, K and V (`ATTN_Q_BIAS` and so on) must be passed all together or not at all. Qwen2.5 and Seed-OSS use them.
- The hidden size and the FFN size must be multiples of 256. The vocabulary can have any size.

## Tensor list

`densil_config.tensors` describes every tensor that will be loaded: which one it is, its format, and its rows and columns. `create` checks the list against the model structure and allocates all memory from it, so a missing tensor, a wrong size or a shortage of VRAM is reported before any weight is read. `tensor_begin` accepts only tensors in the list.

- Every matrix has its own `encoding`. Any mix works in any place.
- A matrix whose format changes partway is listed as several tensors with different `first_row` values that cover all rows without gaps. The FFN, embedding, output head and drafter matrices must be whole.
- `INT4_GROUP` and `Q4_K` are kept in RAM as they are. Every other quantization is expanded without changing any value ([NUMERICS.md](NUMERICS.md#expanded-forms-in-ram)). VRAM and the pinned memory for PCIe always hold the original format.
- A layer that leaves VRAM can come back if the engine holds its original format in pinned memory, or if its RAM form is the original format. Otherwise the engine keeps the original bytes in RAM while the layer is away.

## Threads

- Never call functions of the same engine from several threads at once. It is fine for the calling thread to change over time.
- The exception is `densil_step_cancel`, which may be called while another thread is in `wait`.
- `submit` hands over the work and returns immediately. The computation runs on threads owned by the engine.
- The engine never calls back into Rust.

## Call order

1. `create`
2. For each tensor: `tensor_begin` → write → `tensor_commit`. Any order; each tensor exactly once
3. `ready`
4. For each step: `submit` → (`mask`, if `n_masks` is 1 or more) → `wait` → (`commit`, to keep results in the KV cache)
5. Between steps, as needed: `draft_run`, `kv_copy`, `set_places`
6. `destroy`, at any time. It waits for a submitted step to finish

Only one step can be submitted at a time. Calling in the wrong order returns `DENSIL_INVALID` and changes nothing.

## KV cache and sequences

The engine only holds the contents of blocks. It does not know which sequence uses which block; Rust allocates, shares and frees them.

- One block covers 256 positions. Global and local layers use separately numbered blocks. The drafter's KV is part of the local-layer blocks for DFlash-2, and of the global-layer blocks for MTP. `ASSISTANT` has no KV of its own.
- Entry `i` of a sequence's table is the number of the block holding positions `256i` to `256i + 255`.
- Positions entirely outside the local-layer window may be `DENSIL_NONE`. The window is the larger of the main model's `window` and the drafter's.
- Several sequences may read the same block. The caller guarantees that a block being written is not shared.

## Linear attention state

Instead of KV, layers where `densil_layer.linear` is 1 keep a state whose size does not depend on length.

- State numbers run through the `states` in VRAM first, then the `saved_states` in RAM. Each sequence uses one VRAM state (`densil_seq.state`). RAM states are saved copies and cannot be used directly in computation.
- **A state cannot go back to an earlier length.** Reusing a prefix needs a copy saved at exactly that length. `save_at` and `save_to` in `commit` copy the state partway through an advance.
- `densil_state_copy` copies one state to another. With `DENSIL_NONE` as the source, the result is the state at the start of a sequence. Every new sequence must begin this way.
- As with KV, a step does not change the state; it advances on `commit`.

## Steps

- Tokens are passed as a tree. `parent` is a token that comes earlier in the list, and a token's position is the sequence length plus its depth from the root. Other branches and other sequences are invisible to each other.
- **A step does not change the KV cache.** Only accepted tokens are written, by `commit`. Branches that are not passed are dropped, so nothing needs to be rolled back.
- `commit` takes one branch per sequence, starting at the root. Call it once per step, before the next `submit`.
- How work is divided into steps, which sequences share a step, and where layers run do not affect the result.
- The random number used for sampling depends only on `seed` and the position of the token being chosen ([NUMERICS.md](NUMERICS.md)).
- `mask` may arrive while the step is running. The engine waits for it just before sampling.
- `cancel` skips the remaining layers and any transfers not yet submitted, and `wait` returns `DENSIL_CANCELLED`. The KV cache is unchanged.

## Drafting

`draft_run` returns candidates that follow the last confirmed token, which has not been passed to the main model yet. Its input is the main model's intermediate features saved during `commit`. Those features never leave VRAM.

`densil_draft_config.kind` chooses the kind of drafter.

- `DENSIL_DRAFT_DFLASH2` returns candidates for all positions at once, with a score for each pair of neighboring candidates.
- `DENSIL_DRAFT_MTP` is one layer that comes with the main model and moves ahead one position at a time, passing on only the top candidate. It stops once the chance that every top candidate so far is right falls below `densil_draft.least`, and returns the number of positions it covered in `depth`. It keeps the features of the last token together with the linear attention state, so it only works with models that have linear attention.
- `DENSIL_DRAFT_ASSISTANT` is a few small layers published apart from the main model (Gemma 4's MTP). They have their own hidden size (`d_model`), `layers` and output head, but no K or V: each layer reads the KV of the last main-model layer of the same kind (global or local). It moves ahead one position at a time like `MTP`, but its attention always uses the position right after the confirmed sequence. The features of the last token are kept for each global-layer KV block, so nothing has to be saved or restored when a sequence is resumed. It needs at least one confirmed token.

## Moving layers

`set_places` can only move a layer to a place where `ffn_copies` put a copy. Weights that were already prefetched are dropped and sent again in the new order. If bringing layers back to VRAM would exceed the budget, it returns `DENSIL_NO_MEMORY` and keeps running with the layers it managed to move.

## Errors

- C++ exceptions never cross the boundary. They all become return values and `last_error`.
- `densil_set_language` chooses the language of `last_error` and `densil_info.note` for the whole process. English is the default. It can be called at any time, from any thread.
- After `DENSIL_DEVICE`, the engine can only be destroyed. Every other function returns the same error.

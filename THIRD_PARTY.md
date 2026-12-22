# 第三者のソフトウェア

## ggml / llama.cpp

`crates/basalt-format/src/quant.rs` は、llama.cpp(コミット a902b6a89)の `ggml/src/ggml-quants.c` にある Q4_K と Q6_K の量子化を Rust に移したものです。

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

トークナイザの分割規則(`crates/basalt-text/src/tokenizer.rs`)も、同じコミットの `src/llama-vocab.cpp` に合わせています。

## NVIDIA CUDA Toolkit

計算エンジンは、CUDA ランタイムを静的にリンクし、CUB(CCCL、Apache-2.0 WITH LLVM-exception ほか)のヘッダーを使います。ランタイムには NVIDIA の CUDA Toolkit EULA が適用されます。

## GoogleTest

テストだけに使います(BSD-3-Clause)。ビルド時に取得し、リポジトリには含みません。

## Rust のクレート

実行ファイルに含まれるもの(ビルド中だけに動くマクロを含む)。版は `Cargo.lock` で固定しています。実行ファイルを配布するときは、各クレートのライセンスの全文を添えてください。`colored` は MPL-2.0 で、変更せずに使っています。

<!-- tools/licenses.py が作る部分 -->
| ライセンス | クレート |
|---|---|
| Apache-2.0 OR MIT | ahash 0.8.17, allocator-api2 0.2.22, anes 0.1.6, anstream 1.0.1, anstyle 1.0.15, anstyle-parse 1.0.1, anstyle-query 1.1.6, anstyle-wincon 3.0.12, anyhow 1.0.105, arbitrary-chunks 0.4.1, arrayvec 0.7.9, atomic-waker 1.1.2, base64 0.13.1, base64 0.22.1, bit-set 0.8.0, bit-vec 0.8.0, bitflags 2.13.2, block-buffer 0.12.3, block-pseudorand 0.1.2, bumpalo 3.20.4, cast 0.3.0, cfg-if 1.0.5, chacha20 0.10.2, chiapos-chacha8 0.1.0, clap 4.6.10, clap_builder 4.6.10, clap_derive 4.6.9, clap_lex 1.1.2, colorchoice 1.0.6, const-oid 0.10.3, cpufeatures 0.3.2, criterion 0.5.1, criterion-plot 0.5.0, crossbeam-deque 0.8.8, crossbeam-epoch 0.9.21, crossbeam-utils 0.8.23, crypto-common 0.2.2, digest 0.11.3, either 1.19.0, equivalent 1.0.3, errno 0.3.15, fastrand 2.5.0, fnv 1.0.7, futures-core 0.3.34, futures-task 0.3.34, futures-util 0.3.34, fxhash 0.2.1, getrandom 0.3.4, getrandom 0.4.4, half 2.7.1, hashbrown 0.16.1, hashbrown 0.17.2, heck 0.5.0, hermit-abi 0.5.3, http 1.6.0, httparse 1.10.1, httpdate 1.0.4, hybrid-array 0.4.16, ident_case 1.0.1, indexmap 2.15.0, is_terminal_polyfill 1.70.2, itertools 0.10.5, itertools 0.15.0, itoa 1.0.19, js-sys 0.3.107, libc 0.2.192, lock_api 0.4.14, log 0.4.35, mem_dbg 0.4.4, mem_dbg-derive 0.3.4, memmap2 0.9.12, mime 0.3.18, minimal-lexical 0.2.1, num-traits 0.2.19, nvml-wrapper 0.13.0, nvml-wrapper-sys 0.10.0, once_cell 1.21.4, once_cell_polyfill 1.70.2, parking_lot 0.12.5, parking_lot_core 0.9.12, partition 0.1.2, percent-encoding 2.3.2, pin-project-lite 0.2.19, ppv-lite86 0.2.21, proc-macro2 1.0.107, quote 1.0.47, rand 0.10.5, rand_chacha 0.10.1, rand_core 0.10.1, rayon 1.12.0, rayon-core 1.13.0, rdst 0.20.14, ref-cast 1.0.27, ref-cast-impl 1.0.27, regex 1.13.2, regex-automata 0.4.19, regex-syntax 0.8.12, scopeguard 1.2.0, serde 1.0.230, serde_core 1.0.230, serde_derive 1.0.230, serde_json 1.0.157, serde_path_to_error 0.1.20, sha2 0.11.3, signal-hook-registry 1.4.9, smallvec 1.16.7, socket2 0.6.7, static_assertions 1.1.0, syn 2.0.119, syn 3.0.10, tempfile 3.27.0, thiserror 1.0.69, thiserror 2.0.21, thiserror-impl 1.0.69, thiserror-impl 2.0.21, tikv-jemalloc-sys 0.5.4+5.3.0-patched, tikv-jemallocator 0.5.4, tinytemplate 1.2.1, typenum 1.20.1, unicode-normalization 0.1.25, unicode-segmentation 1.14.0, unicode_categories 0.1.1, utf8parse 0.2.2, wasm-bindgen 0.2.130, wasm-bindgen-macro 0.2.130, wasm-bindgen-macro-support 0.2.130, wasm-bindgen-shared 0.2.130, web-sys 0.3.107, windows 0.101.0, windows-collections 0.101.0, windows-core 0.101.0, windows-future 0.101.0, windows-implement 0.101.0, windows-interface 0.101.0, windows-link 0.101.0, windows-link 0.2.1, windows-numerics 0.101.0, windows-reference 0.101.0, windows-result 0.101.0, windows-strings 0.101.0, windows-sys 0.101.0, windows-sys 0.61.2, windows-threading 0.101.0, windows-time 0.101.0, wrapcenum-derive 0.4.1 |
| MIT | axum 0.8.9, axum-core 0.5.6, bitvec 1.1.1, bytes 1.12.2, crunchy 0.2.4, darling 0.20.11, darling_core 0.20.11, darling_macro 0.20.11, derivre 0.3.13, fancy-regex 0.19.2, fluent-uri 0.4.1, funty 2.0.0, hifijson 0.5.1, http-body 1.1.0, http-body-util 0.1.5, hyper 1.13.1, hyper-util 0.1.22, is-terminal 0.4.17, llguidance 1.11.0, micromap 0.3.0, mio 1.2.6, nom 7.1.3, oorandom 11.1.5, plotters 0.3.7, plotters-backend 0.3.7, plotters-svg 0.3.7, prefetch-index 0.2.1, ptr_hash 2.1.5, radium 0.7.0, redox_syscall 0.5.18, referencing 0.65.0, slab 0.4.12, strsim 0.11.1, strum 0.28.0, strum_macros 0.28.0, tap 1.0.1, tokio 1.55.0, tokio-macros 2.7.2, toktrie 1.11.0, tower 0.5.3, tower-layer 0.3.3, tower-service 0.3.3, voracious_radix_sort 1.2.2, wyz 0.5.1, zmij 1.0.23 |
| Apache-2.0 | bitcannon 0.1.0, ciborium 0.2.2, ciborium-io 0.2.2, ciborium-ll 0.2.2, minijinja 3.1.0, minijinja-contrib 3.1.0, safetensors 0.8.0, spm_precompiled 0.1.4, sync_wrapper 1.0.3, tk-convert 0.1.0, tk-encode 0.1.0, tk-serialize 0.1.0, tokenizers 1.0.0 |
| MIT OR Unlicense | aho-corasick 1.1.5, byteorder 1.5.1, memchr 2.8.4, same-file 1.0.6, walkdir 2.5.1, winapi-util 0.1.11 |
| Apache-2.0 OR Apache-2.0 WITH LLVM-exception OR MIT | linux-raw-sys 0.12.1, rustix 1.1.7, wasi 0.11.1+wasi-snapshot-preview1, wasip2 1.0.4+wasi-0.2.12, wit-bindgen 0.57.1 |
| Apache-2.0 OR MIT OR Zlib | bytemuck 1.25.2, bytemuck_derive 1.12.1, tinyvec 1.13.3, wide 1.8.0 |
| Apache-2.0 OR BSD-2-Clause OR MIT | zerocopy 0.8.66, zerocopy-derive 0.8.66 |
| Apache-2.0 OR LGPL-2.1-or-later OR MIT | r-efi 5.3.0, r-efi 7.2.0 |
| ISC | libloading 0.8.9, libloading 0.9.1 |
| Zlib | foldhash 0.2.0, nanorand 0.6.1 |
| (MIT OR Apache-2.0) AND Unicode-3.0 | unicode-ident 1.0.27 |
| Apache-2.0 OR Apache-2.0 WITH LLVM-exception OR CC0-1.0 | blake3 1.8.9 |
| Apache-2.0 OR CC0-1.0 OR MIT-0 | constant_time_eq 0.6.2 |
| BSL-1.0 | xxhash-rust 0.8.21 |
| MIT AND BSD-3-Clause | matchit 0.8.4 |
| MIT-0 | borrow-or-share 0.2.4 |
| MPL-2.0 | colored 3.1.1 |

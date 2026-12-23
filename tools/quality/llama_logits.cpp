// 既知のトークン列を llama.cpp に通し、一部の位置のロジットを書き出す(P1-21)。
// 使い方: llama_logits <llama.cpp の bin> <本体.gguf> <入力.txt> <出力.bin> <cuda|cpu> [まとめて計算する数]
//   cuda: 行列積をすべて GPU で計算する。活性値は INT8(Q8_1、32 個ごとに 1 つの係数)になる
//   cpu:  すべて CPU で計算する。活性値は INT8(Q8_K、256 個ごとに 1 つの係数)になる
// 入力: 系列数、続けて系列ごとに「入力部分の長さ 全体の長さ トークン列」
// 出力: 選んだ位置ごとに float × 語彙数。位置の選び方は crates/densil-sched/examples/logits.rs と同じ。
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define NEED(x) do { if (!(x)) { std::printf("failed: %s (line %d)\n", #x, __LINE__); return 1; } } while (0)

int main(int argc, char** argv) {
  NEED(argc == 6 || argc == 7);
  const bool cuda = !std::strcmp(argv[5], "cuda");
  NEED(cuda || !std::strcmp(argv[5], "cpu"));
  ggml_backend_load_all_from_path(argv[1]);
  llama_log_set([](ggml_log_level l, const char* s, void*) { if (l == GGML_LOG_LEVEL_ERROR) std::fputs(s, stderr); }, nullptr);
  std::ifstream in(argv[3]);
  int ns = 0, longest = 0;
  in >> ns;
  std::vector<std::vector<llama_token>> seqs(ns);
  for (auto& s : seqs) {
    int np, n;
    in >> np >> n;
    s.resize(n);
    for (auto& x : s) in >> x;
    longest = std::max(longest, n);
  }
  NEED(in && ns > 0);

  const int batch = argc == 7 ? std::atoi(argv[6]) : cuda ? 512 : 64;
  NEED(batch > 0);
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = cuda ? 99 : 0;
  auto* host = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
  // FFN は VRAM に入りきらないので RAM に置く。op_offload により、計算は GPU で行われる
  llama_model_tensor_buft_override ov[] = {{"ffn_(gate|up|down)\\.weight", host}, {nullptr, nullptr}};
  if (cuda) mp.tensor_buft_overrides = ov;
  auto* model = llama_model_load_from_file(argv[2], mp);
  NEED(model);
  auto cp = llama_context_default_params();
  cp.n_ctx = (longest + 255) / 256 * 256;
  cp.n_batch = cp.n_ubatch = batch;
  cp.n_threads = cp.n_threads_batch = 10;
  cp.offload_kqv = cp.op_offload = cuda;
  auto* ctx = llama_init_from_model(model, cp);
  NEED(ctx);
  const int V = llama_vocab_n_tokens(llama_model_get_vocab(model));
  std::ofstream out(argv[4], std::ios::binary);
  NEED(out);
  const char* every = std::getenv("STRIDE");  // 書き出す位置の間隔。3 つの道具で同じ値にする
  const auto start = std::chrono::steady_clock::now();
  for (int s = 0; s < ns; ++s) {
    const auto& t = seqs[s];
    const int n = int(t.size()), stride = every ? std::atoi(every) : n > 1024 ? 16 : 8;
    llama_memory_clear(llama_get_memory(ctx), true);
    for (int o = 0; o < n; o += batch) {
      const int m = std::min(batch, n - o);
      llama_batch b = llama_batch_init(m, 0, 1);
      b.n_tokens = m;
      for (int i = 0; i < m; ++i) b.token[i] = t[o + i], b.pos[i] = o + i, b.n_seq_id[i] = 1, b.seq_id[i][0] = 0, b.logits[i] = (o + i) % stride == stride - 1;
      NEED(llama_decode(ctx, b) == 0);
      for (int i = 0; i < m; ++i)
        if (b.logits[i]) out.write(reinterpret_cast<const char*>(llama_get_logits_ith(ctx, i)), size_t(V) * 4);
      llama_batch_free(b);
    }
    std::printf("sequence %d: %d tokens, %.0f s\n", s, n, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    std::fflush(stdout);
  }
  return out ? 0 : 1;
}

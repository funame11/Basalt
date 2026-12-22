// 既知のトークン列の各位置で DFlash-2 を動かし、候補とその相性スコアを書き出す(P0-10)。
// 使い方: probe <llama.cpp の bin> <本体.gguf> <ドラフター.gguf> <入力.txt> <出力.bin> <位置の間隔>
// 入力: 系列数、続けて系列ごとに「入力部分の長さ 全体の長さ トークン列」
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define NEED(x) do { if (!(x)) { std::printf("failed: %s (line %d)\n", #x, __LINE__); return 1; } } while (0)
constexpr int BATCH = 512, BLOCK = 16;
constexpr llama_token MASK = 201818;  // ドラフターの学習で使われたマスク

int main(int argc, char** argv) {
  NEED(argc == 7);
  ggml_backend_load_all_from_path(argv[1]);
  llama_log_set([](ggml_log_level l, const char* s, void*) { if (l == GGML_LOG_LEVEL_ERROR) std::fputs(s, stderr); }, nullptr);
  std::ifstream in(argv[4]); int ns = 0; in >> ns;
  struct Seq { int np; std::vector<llama_token> t; }; std::vector<Seq> seqs(ns); int longest = 0;
  for (auto& s : seqs) { int n; in >> s.np >> n; s.t.resize(n); for (auto& x : s.t) in >> x; longest = std::max(longest, n); }
  NEED(in && ns > 0);
  const int stride = std::atoi(argv[6]), n_ctx = (longest + BLOCK + 255) / 256 * 256;

  auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
  auto* cpu = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
  llama_model_tensor_buft_override ov[] = {{"blk\\.([0-9]|[1-3][0-9]|4[0-9])\\.ffn_(gate|up|down)\\.weight", cpu}, {nullptr, nullptr}};
  mp.tensor_buft_overrides = ov;
  auto* mt = llama_model_load_from_file(argv[2], mp); NEED(mt);
  auto ct = llama_context_default_params();
  ct.n_ctx = n_ctx; ct.n_batch = ct.n_ubatch = BATCH; ct.n_threads = ct.n_threads_batch = 6; ct.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  auto* xt = llama_init_from_model(mt, ct); NEED(xt);
  auto dp = llama_model_default_params(); dp.n_gpu_layers = 99;
  auto* md = llama_model_load_from_file(argv[3], dp); NEED(md);
  auto cd = llama_context_default_params(); cd.n_ctx = n_ctx; cd.n_batch = cd.n_ubatch = BATCH; cd.ctx_other = xt; cd.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  auto* xd = llama_init_from_model(md, cd); NEED(xd);

  const int D = llama_model_n_embd(mt), nid = int(llama_model_target_layer_ids_n(md)), K = llama_model_dflash_selector_top_k(md), R = K + K * K;
  const int32_t* ids = llama_model_target_layer_ids(md);
  for (int i = 0; i < nid; ++i) llama_set_embeddings_layer_inp(xt, ids[i], true);
  llama_set_embeddings_nextn(xd, true, false); llama_set_causal_attn(xd, false);
  std::ofstream out(argv[5], std::ios::binary); NEED(out);
  auto *inject = llama_batch_ext_init(xd), *block = llama_batch_ext_init(xd);
  std::vector<float> feat;
  for (int s = 0; s < ns; ++s) {
    const auto& t = seqs[s].t; const int np = seqs[s].np, n = int(t.size());
    llama_memory_clear(llama_get_memory(xt), true); llama_memory_clear(llama_get_memory(xd), true);
    feat.resize(size_t(n) * nid * D);
    for (int o = 0; o < n; o += BATCH) {  // 本体を通し、ドラフターが使う中間特徴を集める
      const int m = std::min(BATCH, n - o); llama_batch b = llama_batch_init(m, 0, 1); b.n_tokens = m;
      for (int i = 0; i < m; ++i) { b.token[i] = t[o + i]; b.pos[i] = o + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
      NEED(llama_decode(xt, b) == 0);
      for (int k = 0; k < nid; ++k) { const float* p = llama_get_embeddings_layer_inp(xt, ids[k]); NEED(p); for (int i = 0; i < m; ++i) std::memcpy(&feat[(size_t(o + i) * nid + k) * D], p + size_t(i) * D, D * sizeof(float)); }
      llama_batch_free(b);
    }
    std::vector<int> anchors; std::vector<float> lattice; int done = 0;
    for (int a = np; a < n - 1; a += stride) {
      while (done < a) {
        const int m = std::min(BATCH, a - done); llama_batch_ext_clear(inject);
        for (int i = 0; i < m; ++i) { llama_pos p = done + i; const int j = llama_batch_ext_add_embd(inject, 0, {&feat[size_t(done + i) * nid * D], 1, size_t(nid) * D}); NEED(j >= 0 && llama_batch_ext_set_pos(inject, j, &p)); }
        NEED(llama_process(xd, LLAMA_PROCESS_TYPE_DECODE, inject) == 0); done += m;
      }
      llama_batch_ext_clear(block);
      for (int i = 0; i < BLOCK; ++i) { llama_pos p = a + i; const int j = llama_batch_ext_add_token(block, 0, i ? MASK : t[a]); NEED(j >= 0 && llama_batch_ext_set_pos(block, j, &p)); }
      NEED(llama_process(xd, LLAMA_PROCESS_TYPE_DECODE, block) == 0);
      const float* l = llama_get_embeddings_nextn(xd); NEED(l); const size_t w = llama_model_n_embd(md);
      anchors.push_back(a); for (int i = 1; i < BLOCK; ++i) lattice.insert(lattice.end(), l + i * w, l + i * w + R);
      llama_memory_seq_rm(llama_get_memory(xd), 0, a, -1);
    }
    const int head[4] = {np, n, int(anchors.size()), K};
    out.write(reinterpret_cast<const char*>(head), sizeof head); out.write(reinterpret_cast<const char*>(t.data()), n * 4);
    out.write(reinterpret_cast<const char*>(anchors.data()), anchors.size() * 4); out.write(reinterpret_cast<const char*>(lattice.data()), lattice.size() * 4);
    std::printf("sequence %d: %d tokens, %zu positions\n", s, n, anchors.size()); std::fflush(stdout);
  }
  return out ? 0 : 1;
}

#pragma once
#include "common.hpp"
#include "host.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace basalt {

// CPU と GPU の両方から見える固定メモリ。
template <class T>
struct Shared {
  T* host = nullptr;
  T* dev = nullptr;
};

struct Kv {
  int window = 0;  // 0 はグローバル層
  int cap = 0;     // 保持する位置の数。ローカル層は循環して使う
  // ローカル層は f16、グローバル層は INT8 と、1 位置ごとの係数。[KV ヘッド][位置][128]
  uint8_t *k = nullptr, *v = nullptr;
  float *k_scale = nullptr, *v_scale = nullptr;

  static Kv shape(int window, int context, int max_batch);
  size_t bytes(int heads) const { return size_t(cap) * heads * HEAD_DIM * (window ? 2 : 1); }
  size_t scale_bytes(int heads) const { return window ? 0 : size_t(cap) * heads * 4; }
};

struct Device {
  std::string name;
  size_t total;
};

// NVIDIA GPU のメモリと計算。計算の関数は命令を投入してすぐ戻り、投入した順に実行される。
class Gpu {
 public:
  Gpu();
  ~Gpu();
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;
  const Device& device() const;
  size_t free_bytes() const;

  // --- メモリ ---
  // 必要な領域をすべて予約してから、まとめて 1 度だけ確保する。
  template <class T>
  void reserve(T** p, size_t bytes) {
    wants_.push_back({reinterpret_cast<uint8_t**>(p), bytes});
  }
  size_t commit(size_t budget);
  uint8_t* pinned(size_t bytes, size_t budget);
  size_t pinned_used() const { return pinned_used_; }
  void* dev(void* host) const;
  template <class T>
  Shared<T> share(size_t n) {
    void* p = share_bytes(n * sizeof(T));
    return {static_cast<T*>(p), static_cast<T*>(dev(p))};
  }
  void upload(void* dst, const void* src, size_t n);    // 完了まで待つ
  void download(void* dst, const void* src, size_t n);  // 完了まで待つ
  // CPU 用の並びの行列を、GPU 用の並びへ変えながら送る。at は書き始める行。
  void upload_matrix(const Mat& src, const Mat& dst, int at, Pool& pool);
  double measure_pcie(void* scratch, size_t n);

  // --- 計算。T はまとめて計算するトークン数。float の配列は [要素][T] ---
  void copy_words(const void* src, void* dst, size_t words);
  void matmul(const Mat& m, const Act& x, int T, float* out);
  struct Vec {
    const float* add = nullptr;   // 正規化して h に足すもの
    const float* post = nullptr;  // その重み
    float post_eps = 0;
    float* h = nullptr;
    const float* norm = nullptr;  // INT8 にする前の正規化の重み。なければ正規化しない
    float eps = 0;
    int n = 0, T = 0;
    const uint32_t* map = nullptr;  // INT8 にするトークン。なければ全部
    int outputs = 0;
  };
  void vec(const Vec& v, const Act& out, float* tmp);
  void swiglu(const float* gate_up, float* p, int ff, int T);
  // qkv は Q、K、V を縦につないだもの。rope は [T][64] の余弦と正弦
  void qkv(const float* qkv, const float* q_norm, const float* k_norm, float eps, const float* rope, const Kv& kv, int heads, int kv_heads, int p0, int T, float* q);
  void attend(const float* q, const Kv& kv, const float* gate, int heads, int kv_heads, int p0, int T, float* out);

  struct Head {
    int vocab, outputs;
    float scale, softcap;
    const uint32_t* mask;  // 選んでよいトークンのビット列。なければ全部
    basalt_sampling sampling;
    uint32_t position;     // 先頭のトークンの位置
    const uint32_t* map;   // CPU から見える、選ぶ位置の一覧
  };
  static size_t sampler_bytes(int vocab, int outputs);
  void logits(const float* raw, const Head& h, float* logits);
  void sample(const Head& h, const float* logits, uint8_t* work, basalt_output* out);

  // --- 順序と時間 ---
  void begin_span();  // 計算時間の測定を始める
  void end_span();
  void signal();      // ここまでの計算が終わったことを CPU へ知らせる
  void wait();        // 直前の signal を待つ
  void sync();
  uint64_t take_busy_ns();  // 終わった分の計算時間

  // --- 重みの転送 ---
  // layers の順に、2 段の slot へ繰り返し送る。
  void stream_start(std::vector<const uint8_t*> layers, uint8_t* const slot[2], size_t bytes);
  const uint8_t* stream_acquire();  // 次の層の転送を待つ命令を投入し、置き場所を返す
  void stream_release();            // 使い終わった段へ、次の層を送る
  void take_copied(uint64_t& ns, uint64_t& bytes);  // 終わった分の転送

 private:
  struct Impl;
  struct Want {
    uint8_t** p;
    size_t n;
  };
  void* share_bytes(size_t n);
  std::unique_ptr<Impl> d;
  std::vector<Want> wants_;
  size_t pinned_used_ = 0;
};

}  // namespace basalt

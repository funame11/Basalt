#pragma once
#include "densil_abi.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace densil {

// 表示する言語(densil_set_language)。文は 2 つの言語を並べて書く。
inline std::atomic<uint32_t> language{DENSIL_LANG_EN};
inline const char* tr(const char* en, const char* ja) { return language.load(std::memory_order_relaxed) == DENSIL_LANG_JA ? ja : en; }

struct Error {
  densil_status status;
  std::string what;
};
[[noreturn]] inline void fail(densil_status s, std::string what) { throw Error{s, std::move(what)}; }

// HEAD_DIM はドラフターと線形 Attention のヘッドの次元。本体の Attention は 128 か 256
constexpr int GROUP = 256, HEAD_DIM = 128, KV_BLOCK = DENSIL_KV_BLOCK, MAX_BATCH = 64;
constexpr size_t PAGE = 4096;
constexpr size_t pages(size_t n) { return (n + PAGE - 1) / PAGE * PAGE; }

// INT4 行列。1 群 = 256 要素。値 = scale * code - min_base * min_mul(docs/FORMAT.md)。
// 領域は 符号[rows * groups * 128]、{scale, min_base}[rows * groups * 4]、min_mul[rows * groups] の順に続く。
// CPU 用は行、群の順。NVIDIA GPU 用は 32 行を 1 組にし、組、群、(16 バイトごとの)行の順に並べる。
//
// ggml の Q4_K と Q6_K も使う。CPU 用は ggml と同じ並びで、codes だけがその先頭を指す。計算できるのは Q4_K だけ。
// GPU 用の並びは INT4 と同じ組の順で、1 群につき次を持つ。
//   Q4_K: 符号 128、{d, dmin, 6 ビットの係数 16 個} 16
//   Q6_K: 下位 4 ビット 128 と上位 2 ビット 64、係数 16、d 2
enum class Enc : uint32_t { Int4 = DENSIL_ENC_INT4_GROUP, Q4K = DENSIL_ENC_Q4_K, Q6K = DENSIL_ENC_Q6_K };
struct Mat {
  uint8_t *codes, *aux, *mul;
  int rows, cols;
  Enc enc = Enc::Int4;
  struct Parts {
    size_t codes, aux, mul;  // 1 群あたりのバイト数
    constexpr size_t all() const { return codes + aux + mul; }
  };
  static constexpr Parts parts(Enc e) { return e == Enc::Int4 ? Parts{128, 4, 1} : e == Enc::Q4K ? Parts{128, 16, 0} : Parts{192, 16, 2}; }
  int groups() const { return cols / GROUP; }
  static constexpr size_t bytes(int rows, int cols, Enc e = Enc::Int4) { return size_t(rows) * (cols / GROUP) * parts(e).all(); }
  static Mat at(void* p, int rows, int cols, Enc e = Enc::Int4) {
    auto* b = static_cast<uint8_t*>(p);
    const size_t n = size_t(rows) * (cols / GROUP);
    const Parts s = parts(e);
    return {b, b + n * s.codes, b + n * (s.codes + s.aux), rows, cols, e};
  }
  size_t bytes() const { return bytes(rows, cols, enc); }
  // 行 [r, r + n)。GPU 用の並びでは、どちらも 32 の倍数にする。
  Mat slice(int r, int n) const {
    const size_t o = size_t(r) * groups();
    const Parts s = parts(enc);
    return {codes + o * s.codes, aux + o * s.aux, mul + o * s.mul, n, cols, enc};
  }
};

// INT8 化した活性値。q は [群][トークン][256]、sum と scale は [群][トークン]。
// 256 要素の群ごとに係数を持ち、sum には係数を掛けてある。
struct Act {
  int8_t* q;
  float *sum, *scale;
  int* sub = nullptr;  // 32 要素ごとの和 [群][トークン][8]。Q4_K だけが使う
};

using Clock = std::chrono::steady_clock;
inline uint64_t ns(Clock::time_point a, Clock::time_point b) {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

}  // namespace densil

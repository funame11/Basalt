#pragma once
#include "basalt_abi.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt {

struct Error {
  basalt_status status;
  std::string what;
};
[[noreturn]] inline void fail(basalt_status s, std::string what) { throw Error{s, std::move(what)}; }

constexpr int GROUP = 256, HEAD_DIM = 128, KV_BLOCK = BASALT_KV_BLOCK, MAX_BATCH = 64;
constexpr size_t PAGE = 4096;
constexpr size_t pages(size_t n) { return (n + PAGE - 1) / PAGE * PAGE; }

// INT4 行列。1 群 = 256 要素。値 = scale * code - min_base * min_mul(docs/FORMAT.md)。
// 領域は 符号[rows * groups * 128]、{scale, min_base}[rows * groups * 4]、min_mul[rows * groups] の順に続く。
// CPU 用は行、群の順。NVIDIA GPU 用は 32 行を 1 組にし、組、群、(16 バイトごとの)行の順に並べる。
struct Mat {
  uint8_t *codes, *aux, *mul;
  int rows, cols;
  int groups() const { return cols / GROUP; }
  static constexpr size_t bytes(int rows, int cols) { return size_t(rows) * (cols / GROUP) * 133; }
  static Mat at(void* p, int rows, int cols) {
    auto* b = static_cast<uint8_t*>(p);
    const size_t n = size_t(rows) * (cols / GROUP);
    return {b, b + n * 128, b + n * 132, rows, cols};
  }
  size_t bytes() const { return bytes(rows, cols); }
  // 行 [r, r + n)。GPU 用の並びでは、どちらも 32 の倍数にする。
  Mat slice(int r, int n) const {
    const size_t o = size_t(r) * groups();
    return {codes + o * 128, aux + o * 4, mul + o, n, cols};
  }
};

// INT8 化した活性値。q は [群][トークン][256]、sum と scale は [群][トークン]。
// 256 要素の群ごとに係数を持ち、sum には係数を掛けてある。
struct Act {
  int8_t* q;
  float *sum, *scale;
};

using Clock = std::chrono::steady_clock;
inline uint64_t ns(Clock::time_point a, Clock::time_point b) {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

}  // namespace basalt

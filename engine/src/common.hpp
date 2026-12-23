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

// 行列の形式。1 群 = 256 要素で、どの形式も 1 群のバイト数が決まっている。並びは docs/FORMAT.md。
//
// 置き場所によって、並びが 3 通りある。
//   ファイル: INT4_GROUP は符号、{scale, min_base}、min_mul の順に全行分が続く。ほかは ggml のブロックの列で、codes だけがその先頭を指す。
//   GPU(VRAM と固定メモリ): 1 群を codes、aux、mul に分ける。どれも 32 行を 1 組にし、組、群、(codes は 16 バイトごとの)行の順に並べる。
//   RAM: ram_form() の形式に開く。CPU と内蔵 GPU が計算する。開く必要がなければファイルと同じ並び。
enum class Enc : uint32_t {
  Int4 = DENSIL_ENC_INT4_GROUP,
  Bf16 = DENSIL_ENC_BF16,
  Q4K = DENSIL_ENC_Q4_K,
  Q6K = DENSIL_ENC_Q6_K,
  F16 = DENSIL_ENC_F16,
  Q2K = DENSIL_ENC_Q2_K,
  Q3K = DENSIL_ENC_Q3_K,
  Q5K = DENSIL_ENC_Q5_K,
  Q80 = DENSIL_ENC_Q8_0,
  Iq1S = DENSIL_ENC_IQ1_S,
  Iq1M = DENSIL_ENC_IQ1_M,
  Iq2Xxs = DENSIL_ENC_IQ2_XXS,
  Iq2Xs = DENSIL_ENC_IQ2_XS,
  Iq2S = DENSIL_ENC_IQ2_S,
  Iq3Xxs = DENSIL_ENC_IQ3_XXS,
  Iq3S = DENSIL_ENC_IQ3_S,
  Iq4Xs = DENSIL_ENC_IQ4_XS,
  Iq4Nl = DENSIL_ENC_IQ4_NL,
  Q20 = DENSIL_ENC_Q2_0,
  // RAM だけで使う共通形式。値 = d * scale[i / 16] * value[i]。1 群は {d 単精度, scale 符号付き 8 ビット[16], value 符号付き 8 ビット[256]}
  W8 = 256,
};
struct Mat {
  uint8_t *codes, *aux, *mul;
  int rows, cols;
  Enc enc = Enc::Int4;
  struct Parts {
    size_t codes, aux, mul;  // 1 群あたりのバイト数
    constexpr size_t all() const { return codes + aux + mul; }
  };
  static constexpr Parts parts(Enc e) {
    switch (e) {
      case Enc::Int4: return {128, 4, 1};
      case Enc::Q4K: return {128, 16, 0};  // aux は {d, dmin, 6 ビットの係数 16 個}
      case Enc::Q6K: return {192, 16, 2};  // codes は下位 4 ビット 128 と上位 2 ビット 64
      case Enc::Bf16:
      case Enc::F16: return {512, 0, 0};
      case Enc::Q2K: return {64, 16, 4};
      case Enc::Q3K: return {96, 12, 2};
      case Enc::Q5K: return {160, 16, 0};
      case Enc::Q80: return {256, 16, 0};
      case Enc::Iq1S: return {32, 16, 2};
      case Enc::Iq1M: return {32, 16, 8};
      case Enc::Iq2Xxs: return {64, 0, 2};
      case Enc::Iq2Xs: return {64, 8, 2};
      case Enc::Iq2S: return {64, 16, 2};
      case Enc::Iq3Xxs: return {96, 0, 2};
      case Enc::Iq3S: return {96, 12, 2};
      case Enc::Iq4Xs: return {128, 8, 0};
      case Enc::Iq4Nl: return {128, 16, 0};
      case Enc::Q20: return {64, 8, 0};
      case Enc::W8: return {276, 0, 0};
    }
    return {};
  }
  int groups() const { return cols / GROUP; }
  static constexpr size_t bytes(int rows, int cols, Enc e = Enc::Int4) { return size_t(rows) * (cols / GROUP) * parts(e).all(); }
  static Mat at(void* p, int rows, int cols, Enc e = Enc::Int4) {
    auto* b = static_cast<uint8_t*>(p);
    const size_t n = size_t(rows) * (cols / GROUP);
    const Parts s = parts(e);
    return {b, b + n * s.codes, b + n * (s.codes + s.aux), rows, cols, e};
  }
  size_t bytes() const { return bytes(rows, cols, enc); }
};
// 計算できる形式か。
constexpr bool known(uint32_t e) { return e == DENSIL_ENC_INT4_GROUP || e == DENSIL_ENC_Q4_K || e == DENSIL_ENC_Q6_K; }
// CPU と内蔵 GPU が計算するときの形式。復元が重い形式だけを開く。
constexpr Enc ram_form(Enc e) { return e == Enc::Q6K ? Enc::W8 : e; }
// 下限の項のために使う、活性値の和。Int4 は Act::sum、Q4K は Act::sub。
constexpr bool uses_sum(Enc e) { return e == Enc::Int4; }
constexpr bool uses_sub(Enc e) { return e == Enc::Q4K; }

// INT8 化した活性値。q は [群][トークン][256]、sum と scale は [群][トークン]。
// 256 要素の群ごとに係数を持ち、sum には係数を掛けてある。
struct Act {
  int8_t* q;
  float *sum, *scale;
  int* sub = nullptr;  // 32 要素ごとの和 [群][トークン][8]
};

using Clock = std::chrono::steady_clock;
inline uint64_t ns(Clock::time_point a, Clock::time_point b) {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

}  // namespace densil

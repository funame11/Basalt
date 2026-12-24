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
// GELU(tanh による近似)の 2z = √(8 / π) * (x + 0.044715 x³) の係数
constexpr float GELU_LINEAR = 1.5957691216f, GELU_CUBIC = 0.071354816272f;
constexpr size_t PAGE = 4096;
constexpr size_t pages(size_t n) { return (n + PAGE - 1) / PAGE * PAGE; }

// 行列の形式。1 群 = 256 要素で、どの形式も 1 群のバイト数が決まっている。並びは docs/FORMAT.md。
//
// 置き場所によって、並びが 3 通りある。
//   ファイル: INT4_GROUP は符号、{scale, min_base}、min_mul の順に全行分が続く。ほかは ggml のブロックの列で、codes だけがその先頭を指す。
//   GPU(VRAM と固定メモリ): 1 群を codes、aux、mul に分ける。どれも 32 行を 1 組にし、組、群、(codes は 16 バイトごとの)行の順に並べる。
//   RAM: ram_form() の並びに開く(下の Form)。CPU と内蔵 GPU が計算する。開く必要がなければファイルと同じ並び。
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
  Q40 = DENSIL_ENC_Q4_0,
  Q41 = DENSIL_ENC_Q4_1,
  Q50 = DENSIL_ENC_Q5_0,
  Q51 = DENSIL_ENC_Q5_1,
  Mxfp4 = DENSIL_ENC_MXFP4,
  Nvfp4 = DENSIL_ENC_NVFP4,
};
// 開いた並びの形式は、元の形式の番号にこれを足して表す。
constexpr uint32_t OPENED = 256;
constexpr bool opened(Enc e) { return uint32_t(e) & OPENED; }
constexpr Enc original(Enc e) { return Enc(uint32_t(e) & ~OPENED); }

// RAM での開き方。値は変えない(docs/NUMERICS.md)。全行分の塊(codes)の後ろに、全行分の単精度の係数(aux)が続く。
//   塊: {scale 符号付き 8 ビット[16], (Min だけ)min 符号付き 8 ビット[16], 値}。F には scale も min もない。
//       値は、8 なら符号付き 8 ビット[256]。4 なら 4 ビットの番号 128 バイトで、level() で値に直す。番号は 32 バイトごとに 64 要素で、
//       下位 4 ビットが前半の 32 要素、上位 4 ビットが後半の 32 要素。
//   係数: W は {d}、Min は {d, dmin}、F は {d[8](32 要素ごと)}、F の Low は {d[8], low[8](32 要素ごとに足す値)}。
//         F4Half は、16 要素ごとの d[16] を半精度で持つ
// 塊を 16 バイトの倍数にし、単精度を分けたのは、内蔵 GPU が読む回数を減らすためである(T = 1 で 4 割ほど速い)。
enum class Form { Same, W4, W4Min, W8, W8Min, F4, F8, F4Low, F8Low, F4Half };
constexpr bool nibbles(Form f) { return f == Form::W4 || f == Form::W4Min || f == Form::F4 || f == Form::F4Low || f == Form::F4Half; }
constexpr bool has_min(Form f) { return f == Form::W4Min || f == Form::W8Min; }
constexpr bool has_low(Form f) { return f == Form::F4Low || f == Form::F8Low; }
constexpr bool many_floats(Form f) { return f == Form::F4 || f == Form::F8 || f == Form::F4Half || has_low(f); }
constexpr Form form(Enc e) {
  switch (original(e)) {
    case Enc::Int4:
    case Enc::Q4K:
    case Enc::F16:
    case Enc::Bf16: return Form::Same;
    case Enc::Q2K: return Form::W4Min;
    case Enc::Q5K: return Form::W8Min;
    case Enc::Q6K: return Form::W8;
    case Enc::Q50:
    case Enc::Q80: return Form::F8;
    case Enc::Q51: return Form::F8Low;
    case Enc::Q41: return Form::F4Low;
    case Enc::Nvfp4: return Form::F4Half;
    case Enc::Q20:
    case Enc::Q40:
    case Enc::Mxfp4:
    case Enc::Iq4Nl: return Form::F4;
    default: return Form::W4;
  }
}
constexpr int IQ4_LEVELS[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// 同じ 16 個の値の並べ替え。番号のビットの AND と XOR で値を作るときに、項がいちばん少ない(焼きなましで探した)。
constexpr int IQ4_OPENED[16] = {-65, 38, -49, -22, -35, 25, -83, 13, 1, -104, 113, -10, 69, -127, 53, 89};
// 4 ビットの番号が表す値。内蔵 GPU が表を引かずに計算できる式になるよう、番号の割り当てを選んである。使わない番号は 0。
constexpr int level(Enc e, int i) {
  switch (original(e)) {
    case Enc::Q2K: return i < 4 ? i : 0;
    case Enc::Q3K: return i < 8 ? i - 4 : 0;
    case Enc::Q20: return i < 4 ? i - 1 : 0;
    case Enc::Q40: return i - 8;
    case Enc::Q41: return i;
    case Enc::Mxfp4:
    case Enc::Nvfp4: return (i < 8 ? 1 : -1) * (i % 8 < 5 ? i % 8 : i % 8 == 5 ? 6 : 4 * (i % 8) - 16);  // ±(0、1、2、3、4、6、8、12)
    case Enc::Iq1S:
    case Enc::Iq1M: return i < 8 && i % 4 < 3 ? 8 * (i % 4) + 2 * (i / 4) - 9 : 0;  // ±1、±7、±9
    case Enc::Iq2Xxs:
    case Enc::Iq2Xs:
    case Enc::Iq2S: return i % 8 < 6 ? 17 * (i % 8) + i / 8 - 43 : 0;  // ±8、±25、±43 と、使わない値
    case Enc::Iq3Xxs: return 8 * i - 60 + (i == 15 ? 2 : i == 0 ? -2 : 0);
    case Enc::Iq3S: return 2 * i - 15;
    case Enc::Iq4Xs:
    case Enc::Iq4Nl: return IQ4_OPENED[i];
    default: return 0;
  }
}
struct Mat {
  uint8_t *codes, *aux, *mul;
  int rows, cols;
  Enc enc = Enc::Int4;
  float factor = 1;  // 行列積の結果に掛ける数
  struct Parts {
    size_t codes, aux, mul;  // 1 群あたりのバイト数
    constexpr size_t all() const { return codes + aux + mul; }
  };
  static constexpr Parts parts(Enc e) {
    if (opened(e)) {
      constexpr Parts OPEN[] = {{0, 0, 0}, {144, 4, 0}, {160, 8, 0}, {272, 4, 0}, {288, 8, 0}, {128, 32, 0}, {256, 32, 0}, {128, 64, 0}, {256, 64, 0}, {128, 32, 0}};
      return OPEN[int(form(e))];
    }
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
      case Enc::Q40: return {128, 16, 0};
      case Enc::Q41: return {128, 32, 0};
      case Enc::Q50: return {160, 16, 0};
      case Enc::Q51: return {160, 32, 0};
      case Enc::Mxfp4: return {128, 8, 0};
      case Enc::Nvfp4: return {128, 16, 0};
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
constexpr bool known(uint32_t e) { return Mat::parts(Enc(e)).codes && !opened(Enc(e)); }
// CPU と内蔵 GPU が計算するときの並び。
constexpr Enc ram_form(Enc e) { return form(e) == Form::Same ? e : Enc(uint32_t(e) | OPENED); }
// 下限の項や、値のずれを直すために使う、活性値の和。Int4 は Act::sum、ほかは Act::sub。
constexpr bool uses_sum(Enc e) { return e == Enc::Int4; }
constexpr bool uses_sub(Enc e) { return e == Enc::Q4K || e == Enc::Q5K || e == Enc::Q20 || e == Enc::Iq1S || (e >= Enc::Q40 && e <= Enc::Q51); }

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

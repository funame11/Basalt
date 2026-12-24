// 行列積のカーネルの共通部分。matmul.cu、matmul_iq.cu、matmul_block.cu だけが読み込む。
// 形式が多く、翻訳に時間がかかるので、3 つのファイルに分けている。計算の順序は docs/NUMERICS.md で決めている。
#pragma once
#include "matmul.hpp"

#include <algorithm>
#include <bit>
#include <cuda_fp16.h>
#include <sm_61_intrinsics.h>
#include <type_traits>

namespace densil {
namespace {

// 1 スレッドが 1 行を受け持つ。32 スレッドの読み出しが連続した 512 バイトになるよう、行を並べてある。
// x は 2 群ずつ共有メモリへ読む。N はまとめて計算するトークン数で、そのうち valid 個を使う。
constexpr int MB = 256;
__device__ int byte_of(unsigned w, int i) { return w >> i * 8 & 255; }
template <int N>
__device__ void load_groups(const int8_t* x, const float* xs, int g, int T, int t0, int valid, int* sx, float* sc) {
  const int tid = threadIdx.x;
  const int* xw = reinterpret_cast<const int*>(x);
  for (int i = tid; i < 2 * N * 64; i += MB) {
    const int h = i / (N * 64), j = i / 64 % N;
    sx[i] = j < valid ? xw[(size_t(g + h) * T + t0 + j) * 64 + i % 64] : 0;
  }
  if (tid < 2 * N) sc[tid] = tid % N < valid ? xs[(g + tid / N) * T + t0 + tid % N] : 0;
}

// ---- そのほかの ggml の形式 × INT8 の行列積 ----
// 32 要素ずつ、4 要素を 1 語に詰めた値に直してから、N 個のトークンに使い回す。
// IQ1〜IQ3 の形の表は、ブロックごとに共有メモリへ写す。スレッドごとに違う番地を読むので、定数メモリでは直列になる。
namespace grids {
#define DENSIL_TABLE constexpr
#include "grids.inc"
#undef DENSIL_TABLE
}  // namespace grids
template <class T, int COUNT>
struct Table {
  T v[COUNT];
};
// 段階の番号を BITS ビットずつ詰めた grid を、値のバイトに開く。W 語 × 4 要素
template <int W, int BITS, int COUNT, int L>
constexpr auto expand(const uint16_t (&grid)[COUNT], const int (&levels)[L]) {
  Table<unsigned, COUNT * W> t{};
  for (int i = 0; i < COUNT * W; ++i)
    for (int k = 0; k < 4; ++k) t.v[i] |= unsigned(levels[grid[i / W] >> (i % W * 4 + k) * BITS & ((1 << BITS) - 1)]) << 8 * k;
  return t;
}
constexpr int IQ1_LEVELS[4] = {0, 8, 16, 0};  // 8 * (値 + 1)
constexpr int IQ2_LEVELS[4] = {8, 25, 43, 0}, IQ3XXS_LEVELS[8] = {4, 12, 20, 28, 36, 44, 52, 62}, IQ3S_LEVELS[8] = {1, 3, 5, 7, 9, 11, 13, 15};
__device__ constexpr auto IQ1_GRID = expand<2, 2>(grids::iq1s_grid, IQ1_LEVELS);
__device__ constexpr auto IQ2XXS_GRID = expand<2, 2>(grids::iq2xxs_grid, IQ2_LEVELS);
__device__ constexpr auto IQ2XS_GRID = expand<2, 2>(grids::iq2xs_grid, IQ2_LEVELS);
__device__ constexpr auto IQ2S_GRID = expand<2, 2>(grids::iq2s_grid, IQ2_LEVELS);
__device__ constexpr auto IQ3XXS_GRID = expand<1, 3>(grids::iq3xxs_grid, IQ3XXS_LEVELS);
__device__ constexpr auto IQ3S_GRID = expand<1, 3>(grids::iq3s_grid, IQ3S_LEVELS);

template <Enc E>
constexpr int GRID_WORDS = E == Enc::Iq1S || E == Enc::Iq1M ? 4096 : E == Enc::Iq2Xxs ? 512 : E == Enc::Iq2Xs ? 1024 : E == Enc::Iq2S ? 2048 : E == Enc::Iq3Xxs ? 256 : E == Enc::Iq3S ? 512 : 0;
template <Enc E>
__device__ const unsigned* grid_of() {
  if constexpr (E == Enc::Iq1S || E == Enc::Iq1M) return IQ1_GRID.v;
  else if constexpr (E == Enc::Iq2Xxs) return IQ2XXS_GRID.v;
  else if constexpr (E == Enc::Iq2Xs) return IQ2XS_GRID.v;
  else if constexpr (E == Enc::Iq2S) return IQ2S_GRID.v;
  else if constexpr (E == Enc::Iq3Xxs) return IQ3XXS_GRID.v;
  else return IQ3S_GRID.v;
}

__device__ unsigned minus(unsigned v, unsigned by) { return ((v | 0x80808080) - by) ^ 0x80808080; }  // バイトごとの引き算。v は 127 以下
// 下位 4 ビットが立っている要素の符号を変える。値は 1 以上なので、桁はあふれない
__device__ unsigned negate(unsigned v, unsigned bits) {
  const unsigned one = ((bits & 15) * 0x00204081) & 0x01010101;
  return (v ^ one * 255) + one;
}
__device__ unsigned signs8(unsigned bits) { return bits | (__popc(bits) & 1) << 7; }
__device__ unsigned spread2(unsigned b) {  // 1 バイトの 2 ビット × 4 を、4 バイトに分ける
  b = (b | b << 12) & 0x000F000F;
  return (b | b << 6) & 0x03030303;
}
// common.hpp の IQ4_OPENED。番号は to_gpu_layout が付け替える
__device__ unsigned iq4_levels(unsigned x) {
  const unsigned a = (x & 0x01010101) * 255, b = (x >> 1 & 0x01010101) * 255, c = (x >> 2 & 0x01010101) * 255, d = (x >> 3 & 0x01010101) * 255;
  return 0xBFBFBFBF ^ (b & 0x70707070) ^ (c & 0x62626262) ^ (d & (0xBEBEBEBE ^ (c & 0x26262626))) ^
         (a & (0x99999999 ^ (c & 0x5D5D5D5D) ^ (b & (0xBCBCBCBC ^ (c & 0xD8D8D8D8) ^ (d & (0xA2A2A2A2 ^ (c & 0x6E6E6E6E)))))));
}

// 4 ビットの小数を 2 倍した値 ±(0、1、2、3、4、6、8、12)。-0 の番号は、to_gpu_layout が 0 に付け替える
__device__ unsigned fp4_levels(unsigned x) {
  const unsigned a = x & 0x01010101, b = x >> 1 & 0x01010101, c = x >> 2 & 0x01010101, s = x >> 3 & 0x01010101;
  const unsigned v = (a & ~c) | ((b & ~c) | (a & c & ~b)) << 1 | (c & (a | ~b)) << 2 | (b & c) << 3;
  return (v ^ s * 255) + s;
}

// 1 行の 1 群。words(k) で、32 要素の値 v[8] と、前半と後半の係数 s[2] を求める。
template <Enc E>
struct Row {
  static constexpr Mat::Parts Z = Mat::parts(E);
  static constexpr bool LOW = E == Enc::Q41 || E == Enc::Q51;    // 32 要素ごとに足す値を持つ
  static constexpr bool FIVE = E == Enc::Q50 || E == Enc::Q51;   // 5 ビット目が別にある
  static constexpr bool FLOATS = E == Enc::Q80 || E == Enc::Iq4Nl || E == Enc::Q20 || E == Enc::Q40 || E == Enc::Q50 || E == Enc::Mxfp4 || LOW;  // 係数 d を 32 要素ごとに持つ
  static constexpr bool TREE = E == Enc::Nvfp4;                  // 係数 d を 16 要素ごとに持ち、群の中を木の形で足す
  static constexpr bool HALVES = E == Enc::Q2K || E == Enc::Q3K || E == Enc::Iq1M || E == Enc::Iq2Xs || E == Enc::Iq2S || TREE;  // 係数が 16 要素ごと
  static constexpr bool MIN = E == Enc::Q2K || E == Enc::Q5K;
  static constexpr bool SUB = E == Enc::Q5K || E == Enc::Q20 || E == Enc::Iq1S || E == Enc::Q40 || E == Enc::Q50 || LOW;  // 32 要素ごとの和を使う
  static constexpr bool PAIRS = E == Enc::Q2K || E == Enc::Q3K;                      // 16 要素ごとの和を使う
  const uint4* w;        // 群の先頭。16 バイトごとに 32 行分が並ぶ
  const unsigned* grid;
  unsigned a[Z.aux > 16 ? 8 : 4]{}, m[2]{};  // 係数
  unsigned c[8], h[8];      // 続けて使う語
  float d, dmin;

  __device__ unsigned byte(int i) const { return a[i / 4] >> i % 4 * 8 & 255; }
  __device__ unsigned nib(int from, int i) const { return a[from / 4 + i / 8] >> i % 8 * 4 & 15; }
  __device__ static float half(unsigned v) { return __half2float(*reinterpret_cast<const ::half*>(&v)); }

  __device__ Row(const uint8_t* codes, const uint8_t* aux, const uint8_t* mul, size_t at, int lane, const unsigned* grid)
      : w(reinterpret_cast<const uint4*>(codes) + at * 32 * (Z.codes / 16) + lane), grid(grid) {
    const size_t i = at * 32 + lane;
    if constexpr (Z.aux % 16 == 0 && Z.aux) {
#pragma unroll
      for (int k = 0; k < int(Z.aux / 16); ++k) {
        const uint4 v = reinterpret_cast<const uint4*>(aux)[i * (Z.aux / 16) + k];
        a[4 * k] = v.x, a[4 * k + 1] = v.y, a[4 * k + 2] = v.z, a[4 * k + 3] = v.w;
      }
    } else if constexpr (Z.aux) {
      const unsigned* p = reinterpret_cast<const unsigned*>(aux) + i * (Z.aux / 4);
#pragma unroll
      for (int k = 0; k < int(Z.aux / 4); ++k) a[k] = p[k];
    }
    if constexpr (Z.mul == 2) m[0] = reinterpret_cast<const uint16_t*>(mul)[i];
    if constexpr (Z.mul == 4) m[0] = reinterpret_cast<const unsigned*>(mul)[i];
    if constexpr (Z.mul == 8) {
      const uint2 v = reinterpret_cast<const uint2*>(mul)[i];
      m[0] = v.x, m[1] = v.y;
    }
    dmin = 0;
    if constexpr (E == Enc::Q2K) d = half(m[0] & 0xFFFF), dmin = half(m[0] >> 16);
    else if constexpr (E == Enc::Q5K) d = half(a[0] & 0xFFFF), dmin = half(a[0] >> 16);
    else if constexpr (E == Enc::Iq4Xs) d = half(a[0] & 0xFFFF);
    else if constexpr (E == Enc::Iq1M) d = half((m[0] >> 12 & 15) | (m[0] >> 28) << 4 | (m[1] >> 12 & 15) << 8 | (m[1] >> 28) << 12) * .125f;
    else if constexpr (E == Enc::Iq1S || E == Enc::Iq2Xxs || E == Enc::Iq2Xs || E == Enc::Iq2S) d = half(m[0]) * .125f;
    else if constexpr (E == Enc::Iq3Xxs) d = half(m[0]) * .25f;
    else d = half(m[0]);
  }
  __device__ void load(int u, unsigned* v) const {
    const uint4 x = w[u * 32];
    v[0] = x.x, v[1] = x.y, v[2] = x.z, v[3] = x.w;
  }
  __device__ float scale32(int k) const {  // FLOATS の d
    if constexpr (LOW) return half(a[k] & 0xFFFF);
    if constexpr (E == Enc::Mxfp4) {
      const unsigned e = byte(k);
      return __uint_as_float(e < 2 ? 0x200000u << e : (e - 1) << 23);
    }
    const int i = E == Enc::Q20 ? k / 2 : k;
    return half(a[i / 2] >> i % 2 * 16 & 0xFFFF);
  }
  __device__ float low32(int k) const { return half(a[k] >> 16); }  // LOW の、足す値
  __device__ float scale16(int i) const {                             // TREE の d
    const unsigned x = byte(i), e = x >> 3 & 15, f = x & 7;
    return x == 127 ? 0.f : e ? __uint_as_float((e + 119) << 23 | f << 20) : float(f) * 0x1p-10f;
  }
  // Q5_K の 6 ビットの係数。a[1] が scale、a[2] が min、a[3] がそれぞれの残り
  __device__ int six(int which, int k) const {
    const unsigned b = a[1 + which] >> k % 4 * 8;
    return k < 4 ? b & 63 : (a[3] >> k % 4 * 8 + which * 4 & 15) | (b >> 6 & 3) << 4;
  }

  // k は 0 から順に呼ぶ。戻り値は、値から引く数(SUB か PAIRS で、引き算を和でまとめて済ませる形式だけ)
  __device__ int words(int k, unsigned* v, int* s) {
    s[0] = s[1] = 1;
    if constexpr (E == Enc::Q2K || E == Enc::Q3K) {
      constexpr int AT = E == Enc::Q3K ? 2 : 0;
      if (E == Enc::Q3K && k == 0) load(0, h), load(1, h + 4);
      if (k % 4 == 0) load(AT + k / 2, c), load(AT + k / 2 + 1, c + 4);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = c[i] >> k % 4 * 2 & 0x03030303;
        if constexpr (E == Enc::Q3K) v[i] |= (h[i] >> k & 0x01010101) << 2;
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = 2 * k + j;
        s[j] = E == Enc::Q2K ? int(byte(i) & 15) : int((byte(i % 8) >> i / 8 * 4 & 15) | (byte(8 + i % 4) >> i / 4 * 2 & 3) << 4) - 32;
      }
      return E == Enc::Q3K ? 4 : 0;
    } else if constexpr (E == Enc::Q5K) {
      if (k == 0) load(0, h), load(1, h + 4);
      if (k % 2 == 0) load(2 + k, c), load(3 + k, c + 4);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = (c[i] >> k % 2 * 4 & 0x0F0F0F0F) | (h[i] >> k & 0x01010101) << 4;
      s[0] = six(0, k);
      return 0;
    } else if constexpr (E == Enc::Q80) {
      load(2 * k, v), load(2 * k + 1, v + 4);
      return 0;
    } else if constexpr (E == Enc::Q20) {
      if (k % 2 == 0) load(k / 2, c);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = spread2(c[k % 2 * 2 + i / 4] >> i % 4 * 8 & 255);
      return 1;
    } else if constexpr (E == Enc::Q40 || E == Enc::Q41 || E == Enc::Mxfp4 || FIVE) {
      load(k, c);
      if (FIVE && k % 4 == 0) load(8 + k / 4, h);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = c[i % 4] >> i / 4 * 4 & 0x0F0F0F0F;
        if constexpr (FIVE) v[i] |= ((h[k % 4] >> 4 * i & 15) * 0x00204081 & 0x01010101) << 4;
        if constexpr (E == Enc::Mxfp4) v[i] = fp4_levels(v[i]);
      }
      return E == Enc::Q40 ? 8 : E == Enc::Q50 ? 16 : 0;
    } else if constexpr (TREE) {
      load(k, c);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = fp4_levels(c[i / 4 * 2 + i % 2] >> i / 2 % 2 * 4);
      return 0;
    } else if constexpr (E == Enc::Iq4Nl || E == Enc::Iq4Xs) {
      load(k, c);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = iq4_levels(c[i % 4] >> i / 4 * 4);
      if constexpr (E == Enc::Iq4Xs) s[0] = int((a[1] >> k * 4 & 15) | (a[0] >> 16 + 2 * k & 3) << 4) - 32;
      return 0;
    } else if constexpr (E == Enc::Iq1S || E == Enc::Iq1M) {
      if (k % 4 == 0) load(k / 4, c);
      const unsigned x = a[k / 2] >> k % 2 * 16 & 0xFFFF;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const unsigned n = E == Enc::Iq1S ? x >> 3 * l : x >> 4 * l;
        const unsigned* p = grid + 2 * ((c[k % 4] >> 8 * l & 255) | (n & 7) << 8);
        v[2 * l] = p[0], v[2 * l + 1] = p[1];
        if constexpr (E == Enc::Iq1M) {
          const unsigned by = 0x07070707 + (n >> 3 & 1) * 0x02020202;
          v[2 * l] = minus(v[2 * l], by), v[2 * l + 1] = minus(v[2 * l + 1], by);
        }
      }
      if constexpr (E == Enc::Iq1S) {
        s[0] = 2 * int(x >> 12 & 7) + 1;
        return 7 + 2 * int(x >> 15);
      } else {
#pragma unroll
        for (int j = 0; j < 2; ++j) s[j] = 2 * int(m[k / 4] >> (k / 2 % 2 * 16 + (2 * k + j) % 4 * 3) & 7) + 1;
        return 0;
      }
    } else if constexpr (E == Enc::Iq2Xxs || E == Enc::Iq2Xs || E == Enc::Iq2S) {
      if (E != Enc::Iq2S && k % 2 == 0) load(k / 2, c);
      if (E == Enc::Iq2S && k % 4 == 0) load(k / 4, c), load(2 + k / 4, h);
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        unsigned i, sign;
        if constexpr (E == Enc::Iq2Xxs) i = c[k % 2 * 2] >> 8 * l & 255, sign = signs8(c[k % 2 * 2 + 1] >> 7 * l & 127);
        else if constexpr (E == Enc::Iq2Xs) {
          const unsigned x = c[k % 2 * 2 + l / 2] >> l % 2 * 16 & 0xFFFF;
          i = x & 511, sign = signs8(x >> 9);
        } else i = (c[k % 4] >> 8 * l & 255) | (byte(k) >> 2 * l & 3) << 8, sign = h[k % 4] >> 8 * l & 255;
        v[2 * l] = negate(grid[2 * i], sign), v[2 * l + 1] = negate(grid[2 * i + 1], sign >> 4);
      }
      if constexpr (E == Enc::Iq2Xxs) s[0] = 2 * int(c[k % 2 * 2 + 1] >> 28) + 1;
      else s[0] = 2 * int(nib(E == Enc::Iq2S ? 8 : 0, 2 * k)) + 1, s[1] = 2 * int(nib(E == Enc::Iq2S ? 8 : 0, 2 * k + 1)) + 1;
      return 0;
    } else {
      static_assert(E == Enc::Iq3Xxs || E == Enc::Iq3S);
      if (k % 2 == 0) load(k / 2, c);
      if (k % 4 == 0) load(4 + k / 4, h);
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        unsigned i = c[k % 2 * 2 + l / 4] >> l % 4 * 8 & 255, sign = h[k % 4] >> 4 * l;
        if constexpr (E == Enc::Iq3S) i |= (byte(k) >> l & 1) << 8;
        else sign = signs8(h[k % 4] >> 7 * (l / 2) & 127) >> l % 2 * 4;
        v[l] = negate(grid[i], sign);
      }
      s[0] = 2 * int(E == Enc::Iq3S ? nib(8, k) : h[k % 4] >> 28) + 1;
      return 0;
    }
  }
};

template <int N, Enc E>
__global__ void k_matmul_ggml(const uint8_t* codes, const uint8_t* aux, const uint8_t* mul, int rows, int G, int T, int t0, int valid,
                              const int8_t* x, const int* xsub, const float* xs, float factor, float* out) {
  using R = Row<E>;
  __shared__ int sx[2 * N * 64], sb[R::SUB ? 2 * N * 8 : 1], sp[R::PAIRS ? 2 * N * 16 : 1];
  __shared__ float sc[2 * N];
  __shared__ unsigned table[GRID_WORDS<E> + 1];
  const int tid = threadIdx.x, row = blockIdx.x * MB + tid, lane = row % 32;
  const bool on = row < rows;
  const size_t base = size_t(row / 32) * G;
  if constexpr (GRID_WORDS<E> > 0)
    for (int i = tid; i < GRID_WORDS<E>; i += MB) table[i] = grid_of<E>()[i];
  float acc[N];
  for (int j = 0; j < N; ++j) acc[j] = 0;
  for (int g = 0; g < G; ++g) {
    const int h = g % 2;
    if (!h) {
      __syncthreads();
      load_groups<N>(x, xs, g, T, t0, valid, sx, sc);
      if constexpr (R::SUB)
        for (int i = tid; i < 2 * N * 8; i += MB) {
          const int j = i / 8 % N;
          sb[i] = j < valid ? xsub[(size_t(g + i / (N * 8)) * T + t0 + j) * 8 + i % 8] : 0;
        }
      if constexpr (R::PAIRS)
        for (int i = tid; i < 2 * N * 16; i += MB) {
          const int j = i / 16 % N;
          const int* p = reinterpret_cast<const int*>(x) + (size_t(g + i / (N * 16)) * T + t0 + j) * 64 + i % 16 * 4;
          sp[i] = j < valid ? __dp4a(0x01010101, p[0], __dp4a(0x01010101, p[1], __dp4a(0x01010101, p[2], __dp4a(0x01010101, p[3], 0)))) : 0;
        }
      __syncthreads();
    }
    if (!on) continue;
    R r(codes, aux, mul, base + g, lane, table);
    int s[N], m[N];
    float tree[R::TREE ? 4 : 1][N];  // TREE の、足し終わっていない部分和
#pragma unroll
    for (int j = 0; j < N; ++j) s[j] = m[j] = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      unsigned v[8];
      int f[2], part[N];
      const int by = r.words(k, v, f);
#pragma unroll
      for (int j = 0; j < N; ++j) part[j] = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < N; ++j) part[j] = __dp4a(int(v[i]), sx[(h * N + j) * 64 + k * 8 + i], part[j]);
        if (R::HALVES && i % 4 == 3) {
          const int half = i / 4;
          if constexpr (R::TREE) {
            const float d = r.scale16(2 * k + half);
#pragma unroll
            for (int j = 0; j < N; ++j) tree[0][j] = half ? fmaf(float(part[j]), d, tree[0][j]) : float(part[j]) * d, part[j] = 0;
          } else {
#pragma unroll
            for (int j = 0; j < N; ++j) {
              int p = part[j];
              if constexpr (R::PAIRS) {
                const int sum = sp[(h * N + j) * 16 + 2 * k + half];
                if (E == Enc::Q3K) p -= by * sum;
                if (E == Enc::Q2K) m[j] += int(r.byte(2 * k + half) >> 4) * sum;
              }
              s[j] += f[half] * p, part[j] = 0;
            }
          }
        }
      }
      if constexpr (R::TREE)
#pragma unroll
        for (int j = 0; j < N; ++j) {
          float t = tree[0][j];
          if (k % 2 == 1) t = tree[1][j] + t;
          if (k % 4 == 3) t = tree[2][j] + t;
          if (k == 7) t = tree[3][j] + t;
          (k == 7 ? tree[0][j] : k % 4 == 3 ? tree[3][j] : k % 2 == 1 ? tree[2][j] : tree[1][j]) = t;
        }
      if constexpr (!R::HALVES) {
        const float d = R::FLOATS ? r.scale32(k) : 0;
        const int low = E == Enc::Q5K ? r.six(1, k) : 0;
        const float add = R::LOW ? r.low32(k) : 0;
#pragma unroll
        for (int j = 0; j < N; ++j) {
          int p = part[j];
          if constexpr (E == Enc::Q20 || E == Enc::Iq1S || E == Enc::Q40 || E == Enc::Q50) p -= by * sb[(h * N + j) * 8 + k];
          if constexpr (E == Enc::Q5K) m[j] += low * sb[(h * N + j) * 8 + k];
          if constexpr (R::FLOATS) acc[j] = fmaf(float(p) * sc[h * N + j], d, acc[j]);
          if constexpr (R::LOW) acc[j] = fmaf(float(sb[(h * N + j) * 8 + k]) * sc[h * N + j], add, acc[j]);
          if constexpr (!R::FLOATS) s[j] += f[0] * p;
        }
      }
    }
    if constexpr (R::TREE)
#pragma unroll
      for (int j = 0; j < N; ++j) acc[j] = fmaf(tree[0][j], sc[h * N + j], acc[j]);
    else if constexpr (!R::FLOATS)
#pragma unroll
      for (int j = 0; j < N; ++j) {
        const float f = sc[h * N + j];
        acc[j] = fmaf(float(s[j]) * f, r.d, acc[j]);
        if constexpr (R::MIN) acc[j] = fmaf(-(float(m[j]) * f), r.dmin, acc[j]);
      }
  }
  if (on)
    for (int j = 0; j < valid; ++j) out[size_t(row) * T + t0 + j] = acc[j] * factor;
}


// カーネルを、16 トークンずつ投入する。pick(N) は、N トークン用のカーネルを返す
template <class F>
void launch(cudaStream_t s, const Mat& m, const Act& x, int T, float* out, F pick) {
  const int blocks = (m.rows + MB - 1) / MB;
  for (int t = 0; t < T; t += 16) {
    const int valid = std::min(16, T - t);
    const auto run = [&](auto n) { pick(n)<<<blocks, MB, 0, s>>>(m.codes, m.aux, m.mul, m.rows, m.groups(), T, t, valid, x.q, x.sub, x.scale, m.factor, out); };
    switch (std::bit_ceil(unsigned(valid))) {
      case 1: run(std::integral_constant<int, 1>{}); break;
      case 2: run(std::integral_constant<int, 2>{}); break;
      case 4: run(std::integral_constant<int, 4>{}); break;
      case 8: run(std::integral_constant<int, 8>{}); break;
      default: run(std::integral_constant<int, 16>{}); break;
    }
  }
}
#define LAUNCH(e, kernel) case e: launch(s, m, x, T, out, [](auto n) { return kernel; }); return true

}  // namespace
}  // namespace densil

#pragma once
#include "common.hpp"

namespace basalt {

// AVX2、FMA、F16C を使えるか。使えなければ計算できない。
bool cpu_supported();
bool cpu_has_vnni();

// 行 [r0, r1) と T 本の活性値の積。out は [行][T]。vnni が偽なら AVX2 だけを使う。結果は同じになる。
// x.sum と x.scale の後ろには、8 個分の読める領域が要る。
void cpu_matmul(const Mat& m, int r0, int r1, int T, const Act& x, float* out, bool vnni);
// n は 8 の倍数。
void cpu_swiglu(size_t n, const float* g, const float* u, float* p);
// p は [要素][T]。群 [g0, g1) を INT8 にする。
void cpu_quantize(int g0, int g1, int T, const float* p, const Act& x);
// 1 行を単精度へ戻して(Q4_K と Q6_K では、codes が ggml と同じ並びの先頭を指す)、間隔 stride で書く。eps があれば、二乗平均が 1 になるよう正規化する。
void cpu_embed(const Mat& m, int row, const float* eps, float* out, int stride);
// ドラフターの候補の相性。out[c] = bias[c] + Σ before[i] * gate[i] * after[c][i]。表は BF16 で、rank は 8 の倍数。
void cpu_pair_scores(const uint16_t* before, const uint16_t* const* after, int n, const float* gate, int rank, const float* bias, float* out);
// CPU 用の並びの行 [r0, r1)(32 の倍数)を、GPU 用の並びの行 at から先へ書く。
void to_gpu_layout(const Mat& src, int r0, int r1, const Mat& dst, int at);
// ggml と同じ並びの Q4_K か Q6_K の行 [r0, r1)(32 の倍数)を、GPU 用の並びの同じ行へ書く。
void blocks_to_gpu_layout(const uint8_t* src, int r0, int r1, const Mat& dst);

}  // namespace basalt

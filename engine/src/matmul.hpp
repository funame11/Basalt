#pragma once
#include "common.hpp"

#include <cuda_runtime.h>

namespace densil {

// 行列積を投入して、すぐ戻る。計算できない形式なら false。投入の失敗は、呼び出し側が cudaGetLastError で調べる。
bool matmul(cudaStream_t s, const Mat& m, const Act& x, int T, float* out);
bool matmul_iq(cudaStream_t s, const Mat& m, const Act& x, int T, float* out);  // IQ 系だけ
bool matmul_block(cudaStream_t s, const Mat& m, const Act& x, int T, float* out);  // 短いブロックの形式だけ

}  // namespace densil

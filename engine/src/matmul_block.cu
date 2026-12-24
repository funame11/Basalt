// 行列積: 係数を 16〜64 要素ごとに持つ、短いブロックの形式。
#include "matmul.cuh"

namespace densil {

bool matmul_block(cudaStream_t s, const Mat& m, const Act& x, int T, float* out) {
  switch (m.enc) {
    LAUNCH(Enc::Q80, (k_matmul_ggml<n(), Enc::Q80>));
    LAUNCH(Enc::Q20, (k_matmul_ggml<n(), Enc::Q20>));
    LAUNCH(Enc::Q40, (k_matmul_ggml<n(), Enc::Q40>));
    LAUNCH(Enc::Q41, (k_matmul_ggml<n(), Enc::Q41>));
    LAUNCH(Enc::Q50, (k_matmul_ggml<n(), Enc::Q50>));
    LAUNCH(Enc::Q51, (k_matmul_ggml<n(), Enc::Q51>));
    LAUNCH(Enc::Mxfp4, (k_matmul_ggml<n(), Enc::Mxfp4>));
    LAUNCH(Enc::Nvfp4, (k_matmul_ggml<n(), Enc::Nvfp4>));
    default: return false;
  }
}

}  // namespace densil

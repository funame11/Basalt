// 行列積: ggml の IQ 系。形の表を引いて値に直す。
#include "matmul.cuh"

namespace densil {

bool matmul_iq(cudaStream_t s, const Mat& m, const Act& x, int T, float* out) {
  switch (m.enc) {
    LAUNCH(Enc::Iq1S, (k_matmul_ggml<n(), Enc::Iq1S>));
    LAUNCH(Enc::Iq1M, (k_matmul_ggml<n(), Enc::Iq1M>));
    LAUNCH(Enc::Iq2Xxs, (k_matmul_ggml<n(), Enc::Iq2Xxs>));
    LAUNCH(Enc::Iq2Xs, (k_matmul_ggml<n(), Enc::Iq2Xs>));
    LAUNCH(Enc::Iq2S, (k_matmul_ggml<n(), Enc::Iq2S>));
    LAUNCH(Enc::Iq3Xxs, (k_matmul_ggml<n(), Enc::Iq3Xxs>));
    LAUNCH(Enc::Iq3S, (k_matmul_ggml<n(), Enc::Iq3S>));
    LAUNCH(Enc::Iq4Xs, (k_matmul_ggml<n(), Enc::Iq4Xs>));
    LAUNCH(Enc::Iq4Nl, (k_matmul_ggml<n(), Enc::Iq4Nl>));
    default: return false;
  }
}

}  // namespace densil

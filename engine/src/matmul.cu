// 行列積: INT4、ggml の Q2〜Q8、F16、BF16。IQ 系は matmul_iq.cu にある。
#include "matmul.cuh"

namespace densil {
namespace {

// ---- INT4 × INT8 の行列積 ----
template <int N>
__global__ void k_matmul(const uint8_t* codes, const uint8_t* aux, const uint8_t* mul, int rows, int G, int T, int t0, int valid,
                         const int8_t* x, const int* sums, const float* xs, float factor, float* out) {
  const float* xsum = reinterpret_cast<const float*>(sums);
  __shared__ int sx[2 * N * 64];
  __shared__ float ss[2 * N], sc[2 * N];
  const int tid = threadIdx.x, row = blockIdx.x * MB + tid, lane = row % 32;
  const bool on = row < rows;
  const int* xw = reinterpret_cast<const int*>(x);
  const size_t base = size_t(row / 32) * G * 32 + lane;
  const uint4* w = reinterpret_cast<const uint4*>(codes) + size_t(row / 32) * G * 256 + lane;
  const half2* a = reinterpret_cast<const half2*>(aux) + base;
  const uint8_t* b = mul + base;
  float acc[N];
  for (int j = 0; j < N; ++j) acc[j] = 0;
  for (int g = 0; g < G; g += 2) {
    __syncthreads();
    for (int i = tid; i < 2 * N * 64; i += MB) {
      const int h = i / (N * 64), j = i / 64 % N;
      sx[i] = j < valid ? xw[(size_t(g + h) * T + t0 + j) * 64 + i % 64] : 0;
    }
    if (tid < 2 * N) {
      const int j = tid % N, o = (g + tid / N) * T + t0 + j;
      ss[tid] = j < valid ? xsum[o] : 0;
      sc[tid] = j < valid ? xs[o] : 0;
    }
    __syncthreads();
    if (!on) continue;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int s[N];
#pragma unroll
      for (int j = 0; j < N; ++j) s[j] = 0;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint4 v = w[((g + h) * 8 + u) * 32];
        const unsigned ww[4] = {v.x, v.y, v.z, v.w};
        // 符号は 32 バイトごとに 64 要素。下位 4 ビットが前半、上位が後半
        const int e = (u >> 1) * 16 + (u & 1) * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int lo = ww[k] & 0x0F0F0F0F, hi = (ww[k] >> 4) & 0x0F0F0F0F;
#pragma unroll
          for (int j = 0; j < N; ++j) {
            const int* p = sx + (h * N + j) * 64 + e + k;
            s[j] = __dp4a(lo, p[0], s[j]);
            s[j] = __dp4a(hi, p[8], s[j]);
          }
        }
      }
      const float2 c = __half22float2(a[(g + h) * 32]);
      const float m = c.y * float(b[(g + h) * 32]);
#pragma unroll
      for (int j = 0; j < N; ++j) acc[j] = fmaf(-ss[h * N + j], m, fmaf(float(s[j]) * sc[h * N + j], c.x, acc[j]));
    }
  }
  if (on)
    for (int j = 0; j < valid; ++j) out[size_t(row) * T + t0 + j] = acc[j] * factor;
}

// ---- ggml の Q4_K と Q6_K × INT8 の行列積 ----
// 分担と読む順序は k_matmul と同じ。小ブロックごとの内積に 6 ビットか 8 ビットの係数を掛け、整数のまま 1 群分を足す。
template <int N>
__global__ void k_matmul_q4k(const uint8_t* codes, const uint8_t* aux, const uint8_t*, int rows, int G, int T, int t0, int valid,
                             const int8_t* x, const int* xsub, const float* xs, float factor, float* out) {
  __shared__ int sx[2 * N * 64], sb[2 * N * 8];
  __shared__ float sc[2 * N];
  const int tid = threadIdx.x, row = blockIdx.x * MB + tid, lane = row % 32;
  const bool on = row < rows;
  const uint4* w = reinterpret_cast<const uint4*>(codes) + size_t(row / 32) * G * 256 + lane;
  const uint4* a = reinterpret_cast<const uint4*>(aux) + size_t(row / 32) * G * 32 + lane;
  float acc[N];
  for (int j = 0; j < N; ++j) acc[j] = 0;
  for (int g = 0; g < G; ++g) {
    const int h = g % 2;
    if (!h) {
      __syncthreads();
      load_groups<N>(x, xs, g, T, t0, valid, sx, sc);
      for (int i = tid; i < 2 * N * 8; i += MB) {
        const int j = i / 8 % N;
        sb[i] = j < valid ? xsub[(size_t(g + i / (N * 8)) * T + t0 + j) * 8 + i % 8] : 0;
      }
      __syncthreads();
    }
    if (!on) continue;
    const uint4 c = a[g * 32];
    const unsigned ls[2] = {c.y & 0x3F3F3F3F, (c.w & 0x0F0F0F0F) | (c.y >> 2 & 0x30303030)};
    const unsigned lm[2] = {c.z & 0x3F3F3F3F, (c.w >> 4 & 0x0F0F0F0F) | (c.z >> 2 & 0x30303030)};
    int s[N], m[N];
#pragma unroll
    for (int j = 0; j < N; ++j) s[j] = m[j] = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      int lo[N], hi[N];
#pragma unroll
      for (int j = 0; j < N; ++j) lo[j] = hi[j] = 0;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint4 v = w[(g * 8 + p * 2 + u) * 32];
        const unsigned ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int l4 = ww[k] & 0x0F0F0F0F, h4 = (ww[k] >> 4) & 0x0F0F0F0F;
#pragma unroll
          for (int j = 0; j < N; ++j) {
            const int* q = sx + (h * N + j) * 64 + p * 16 + u * 4 + k;
            lo[j] = __dp4a(l4, q[0], lo[j]);
            hi[j] = __dp4a(h4, q[8], hi[j]);
          }
        }
      }
      const int sl = byte_of(ls[p / 2], p % 2 * 2), sh = byte_of(ls[p / 2], p % 2 * 2 + 1);
      const int ml = byte_of(lm[p / 2], p % 2 * 2), mh = byte_of(lm[p / 2], p % 2 * 2 + 1);
#pragma unroll
      for (int j = 0; j < N; ++j) {
        const int* b = sb + (h * N + j) * 8 + p * 2;
        s[j] += sl * lo[j] + sh * hi[j];
        m[j] += ml * b[0] + mh * b[1];
      }
    }
    const float2 d = __half22float2(*reinterpret_cast<const half2*>(&c.x));
#pragma unroll
    for (int j = 0; j < N; ++j) {
      const float f = sc[h * N + j];
      acc[j] = fmaf(-(float(m[j]) * f), d.y, fmaf(float(s[j]) * f, d.x, acc[j]));
    }
  }
  if (on)
    for (int j = 0; j < valid; ++j) out[size_t(row) * T + t0 + j] = acc[j] * factor;
}
template <int N>
__global__ void k_matmul_q6k(const uint8_t* codes, const uint8_t* aux, const uint8_t* mul, int rows, int G, int T, int t0, int valid,
                             const int8_t* x, const int*, const float* xs, float factor, float* out) {
  __shared__ int sx[2 * N * 64];
  __shared__ float sc[2 * N];
  const int tid = threadIdx.x, row = blockIdx.x * MB + tid, lane = row % 32;
  const bool on = row < rows;
  const size_t base = size_t(row / 32) * G * 32 + lane;
  const uint4* w = reinterpret_cast<const uint4*>(codes) + size_t(row / 32) * G * 384 + lane;
  const uint4* a = reinterpret_cast<const uint4*>(aux) + base;
  const half* d = reinterpret_cast<const half*>(mul) + base;
  float acc[N];
  for (int j = 0; j < N; ++j) acc[j] = 0;
  for (int g = 0; g < G; ++g) {
    const int h = g % 2;
    if (!h) {
      __syncthreads();
      load_groups<N>(x, xs, g, T, t0, valid, sx, sc);
      __syncthreads();
    }
    if (!on) continue;
    const uint4 c = a[g * 32];
    const unsigned scale[4] = {c.x, c.y, c.z, c.w};
    int s[N];
#pragma unroll
    for (int j = 0; j < N; ++j) s[j] = 0;
    // 128 要素 × 2。下位 4 ビットの 16 バイトは、前半と 64 個あとの 16 要素を持つ
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint4 v0 = w[(g * 12 + e * 4 + p) * 32], v1 = w[(g * 12 + e * 4 + 2 + p) * 32], v2 = w[(g * 12 + 8 + e * 2 + p) * 32];
        const unsigned lo[4] = {v0.x, v0.y, v0.z, v0.w}, up[4] = {v1.x, v1.y, v1.z, v1.w}, top[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
        for (int b = 0; b < 4; ++b) {  // 32 要素おきの 4 つの小ブロック
          int part[N];
#pragma unroll
          for (int j = 0; j < N; ++j) part[j] = 0;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const unsigned code = ((b % 2 ? up[k] : lo[k]) >> b / 2 * 4 & 0x0F0F0F0F) | (top[k] >> b * 2 & 0x03030303) << 4;
            const int y = int(((code | 0x80808080) - 0x20202020) ^ 0x80808080);  // バイトごとに 32 を引く
#pragma unroll
            for (int j = 0; j < N; ++j) part[j] = __dp4a(y, sx[(h * N + j) * 64 + e * 32 + b * 8 + p * 4 + k], part[j]);
          }
          const int f = int8_t(byte_of(scale[e * 2 + b / 2], b % 2 * 2 + p));
#pragma unroll
          for (int j = 0; j < N; ++j) s[j] += f * part[j];
        }
      }
    const float f = __half2float(d[g * 32]);
#pragma unroll
    for (int j = 0; j < N; ++j) acc[j] = fmaf(float(s[j]) * sc[h * N + j], f, acc[j]);
  }
  if (on)
    for (int j = 0; j < valid; ++j) out[size_t(row) * T + t0 + j] = acc[j] * factor;
}

// ---- F16 と BF16 × INT8 の行列積。要素の番号を 8 で割った余りごとに足す ----
template <int N, Enc E>
__global__ void k_matmul_half(const uint8_t* codes, const uint8_t*, const uint8_t*, int rows, int G, int T, int t0, int valid,
                              const int8_t* x, const int*, const float* xs, float factor, float* out) {
  __shared__ int sx[2 * N * 64];
  __shared__ float sc[2 * N];
  const int tid = threadIdx.x, row = blockIdx.x * MB + tid, lane = row % 32;
  const bool on = row < rows;
  const uint4* w = reinterpret_cast<const uint4*>(codes) + size_t(row / 32) * G * 1024 + lane;
  float acc[N];
  for (int j = 0; j < N; ++j) acc[j] = 0;
  for (int g = 0; g < G; ++g) {
    const int h = g % 2;
    if (!h) {
      __syncthreads();
      load_groups<N>(x, xs, g, T, t0, valid, sx, sc);
      __syncthreads();
    }
    if (!on) continue;
    float s[N][8];
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) s[j][i] = 0;
    for (int u = 0; u < 32; ++u) {
      const uint4 v = w[(g * 32 + u) * 32];
      const unsigned c[4] = {v.x, v.y, v.z, v.w};
      float f[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const unsigned b = c[i / 2] >> i % 2 * 16 & 0xFFFF;
        f[i] = E == Enc::Bf16 ? __uint_as_float(b << 16) : Row<Enc::Iq2Xxs>::half(b);
      }
#pragma unroll
      for (int j = 0; j < N; ++j) {
        const int* q = sx + (h * N + j) * 64 + u * 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) s[j][i] = fmaf(f[i], float(int8_t(q[i / 4] >> i % 4 * 8)), s[j][i]);
      }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
      const float* l = s[j];
      acc[j] = fmaf(((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7])), sc[h * N + j], acc[j]);
    }
  }
  if (on)
    for (int j = 0; j < valid; ++j) out[size_t(row) * T + t0 + j] = acc[j] * factor;
}

}  // namespace

bool matmul(cudaStream_t s, const Mat& m, const Act& x, int T, float* out) {
  switch (m.enc) {
    case Enc::Int4: {
      Act y = x;
      y.sub = reinterpret_cast<int*>(x.sum);  // この形式だけは、係数を掛けた和を使う
      launch(s, m, y, T, out, [](auto n) { return k_matmul<n()>; });
      return true;
    }
    LAUNCH(Enc::Q4K, k_matmul_q4k<n()>);
    LAUNCH(Enc::Q6K, k_matmul_q6k<n()>);
    LAUNCH(Enc::Q2K, (k_matmul_ggml<n(), Enc::Q2K>));
    LAUNCH(Enc::Q3K, (k_matmul_ggml<n(), Enc::Q3K>));
    LAUNCH(Enc::Q5K, (k_matmul_ggml<n(), Enc::Q5K>));
    LAUNCH(Enc::F16, (k_matmul_half<n(), Enc::F16>));
    LAUNCH(Enc::Bf16, (k_matmul_half<n(), Enc::Bf16>));
    default: return matmul_iq(s, m, x, T, out) || matmul_block(s, m, x, T, out);
  }
}

}  // namespace densil

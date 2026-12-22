// NVIDIA GPU のカーネルと、その投入。計算の順序は docs/NUMERICS.md で決めている。
//
// 参照した資料(CUDA 13.5):
// - __dp4a(int, int, int): 符号付き 8 ビット 4 組の内積を、32 ビットに足す。
//   https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html
// - fmaf と四則演算は最近接偶数への丸めで誤差 0 ULP。expf、tanhf などは 2 ULP なので、担当によらず
//   一致させる計算には使わない。
//   https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html
// - --fmad=false で自動の縮約を止める。--ftz と --prec-div は既定のまま(非正規化数を保ち、除算は正確)。
//   https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html
// - DeviceRadixSort は安定で、+0 と -0 を同じ値として扱う(cub/device/device_radix_sort.cuh の Stability)。
#include "gpu.hpp"

#include "cpu.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sm_61_intrinsics.h>

#include <algorithm>
#include <bit>
#include <deque>
#include <immintrin.h>
#include <type_traits>

namespace basalt {
namespace {

void check(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  const auto s = e == cudaErrorMemoryAllocation ? BASALT_NO_MEMORY : BASALT_DEVICE;
  fail(s, std::string(what) + ": " + cudaGetErrorString(e));
}
#define CK(x) check((x), #x)

// ---- INT4 × INT8 の行列積 ----
// 1 スレッドが 1 行を受け持つ。32 スレッドの読み出しが連続した 512 バイトになるよう、行を並べてある。
// x は 2 群ずつ共有メモリへ読む。N はまとめて計算するトークン数で、そのうち valid 個を使う。
constexpr int MB = 256;
template <int N>
__global__ void k_matmul(const uint8_t* codes, const uint8_t* aux, const uint8_t* mul, int rows, int G, int T, int t0, int valid,
                         const int8_t* x, const float* xsum, const float* xs, float* out) {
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
    for (int j = 0; j < valid; ++j) out[size_t(row) * T + t0 + j] = acc[j];
}

// ---- ggml の Q4_K と Q6_K × INT8 の行列積 ----
// 分担と読む順序は k_matmul と同じ。小ブロックごとの内積に 6 ビットか 8 ビットの係数を掛け、整数のまま 1 群分を足す。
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
template <int N>
__global__ void k_matmul_q4k(const uint8_t* codes, const uint8_t* aux, const uint8_t*, int rows, int G, int T, int t0, int valid,
                             const int8_t* x, const int* xsub, const float* xs, float* out) {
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
    for (int j = 0; j < valid; ++j) out[size_t(row) * T + t0 + j] = acc[j];
}
template <int N>
__global__ void k_matmul_q6k(const uint8_t* codes, const uint8_t* aux, const uint8_t* mul, int rows, int G, int T, int t0, int valid,
                             const int8_t* x, const int*, const float* xs, float* out) {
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
    for (int j = 0; j < valid; ++j) out[size_t(row) * T + t0 + j] = acc[j];
}

// ---- 正規化、残差、INT8 化。1 ブロックが 1 トークンを受け持つ ----
constexpr int VB = 512;
__device__ float block_sum(float v, float* sh) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
  __syncthreads();
  v = 0;
  for (int i = 0; i < VB / 32; ++i) v += sh[i];
  __syncthreads();
  return v;
}
__global__ void k_add(const float* add, const float* post, float eps, float* tmp, float* h, int n, int T) {
  __shared__ float sh[VB / 32];
  const int t = blockIdx.x, tid = threadIdx.x;
  if (!post) {
    for (int i = tid; i < n; i += VB) h[size_t(i) * T + t] += add[size_t(i) * T + t];
    return;
  }
  float s = 0;
  for (int i = tid; i < n; i += VB) {
    const float v = add[size_t(i) * T + t];
    tmp[size_t(i) * T + t] = v;
    s += v * v;
  }
  const float r = rsqrtf(block_sum(s, sh) / n + eps);
  for (int i = tid; i < n; i += VB) h[size_t(i) * T + t] += tmp[size_t(i) * T + t] * r * post[i];
}
__global__ void k_quantize(const float* h, const float* w, float eps, int n, int T, const uint32_t* map, int O, int8_t* q, float* xsum, float* xs, int* sub) {
  __shared__ float sh[VB / 32];
  const int o = blockIdx.x, t = map ? map[o] : o, tid = threadIdx.x;
  float r = 1;
  if (w) {
    float s = 0;
    for (int i = tid; i < n; i += VB) {
      const float v = h[size_t(i) * T + t];
      s += v * v;
    }
    r = rsqrtf(block_sum(s, sh) / n + eps);
  }
  const int half = tid / 256 * 8;  // 1 ブロックが 2 群を同時に進める
  for (int i = tid; i < n; i += VB) {
    const float v = h[size_t(i) * T + t] * r * (w ? w[i] : 1.f);
    const size_t dst = size_t(i / 256) * O + o;
    float m = fabsf(v);
    for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
    if (tid % 32 == 0) sh[tid / 32] = m;
    __syncthreads();
    m = 1e-20f;
    for (int k = 0; k < 8; ++k) m = fmaxf(m, sh[half + k]);
    __syncthreads();
    int s = __float2int_rn(v * (127.f / m));
    q[dst * 256 + i % 256] = int8_t(s);
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
    if (tid % 32 == 0) sh[tid / 32] = float(s);
    if (sub && tid % 32 == 0) sub[dst * 8 + tid / 32 % 8] = s;
    __syncthreads();
    if (tid % 256 == 0) {
      float a = 0;
      for (int k = 0; k < 8; ++k) a += sh[half + k];
      const float c = m / 127.f;
      xs[dst] = c;
      xsum[dst] = a * c;
    }
    __syncthreads();
  }
}

__device__ float exp_poly(float x) {
  x = fminf(fmaxf(x, -87.f), 87.f);
  const float n = rintf(x * 1.44269504f);
  const float r = fmaf(-n, 1.42860677e-6f, fmaf(-n, 0.693145752f, x));
  float p = 1.f / 720;
  p = fmaf(p, r, 1.f / 120);
  p = fmaf(p, r, 1.f / 24);
  p = fmaf(p, r, 1.f / 6);
  p = fmaf(p, r, .5f);
  p = fmaf(p, r, 1.f);
  p = fmaf(p, r, 1.f);
  return p * __int_as_float((int(n) + 127) << 23);
}
__global__ void k_swiglu(const float* g, const float* u, float* p, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = g[i] / (1.f + exp_poly(-g[i])) * u[i];
}
__global__ void k_copy(const int* a, int* b, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) b[i] = a[i];
}
__global__ void k_signal(volatile int* f, int v) { *f = v; }

// ---- Attention ----
// 1 ブロック = 1 ヘッド × 1 トークン。QK-norm、RoPE(ローカル層だけ)、KV への書き込みを行う。
constexpr int HD = HEAD_DIM;
struct KvArgs {
  uint8_t *k, *v, *tk, *tv;
  float *ks, *vs, *tks, *tvs;
  int kv_heads, window;
};
__device__ void store_q8(float x, int8_t* q, float* scale, float* sh) {
  float m = fabsf(x);
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = m;
  __syncthreads();
  m = fmaxf(fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3])), 1e-20f);
  __syncthreads();
  q[threadIdx.x] = int8_t(__float2int_rn(x * (127.f / m)));
  if (threadIdx.x == 0) *scale = m / 127.f;
}
template <bool Q8>
__global__ void k_qkv(const float* in, const float* qn, const float* kn, float eps, const float2* rope, bool halves, KvArgs c, int heads, int T, float* q) {
  __shared__ float s[HD], sh[4];
  const int d = threadIdx.x, t = blockIdx.x % T, h = blockIdx.x / T;
  const bool isq = h < heads;
  // Q、K、V は縦に並ぶので、K のヘッドは Q の続きの番号になる
  float x = in[size_t(h * HD + d) * T + t], e = x * x;
  for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(~0u, e, o);
  if (d % 32 == 0) sh[d / 32] = e;
  __syncthreads();
  if (qn || kn) x *= rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / HD + eps) * (isq ? qn[d] : kn[d]);
  s[d] = x;
  __syncthreads();
  if (rope) {
    const int gap = halves ? HD / 2 : 1;  // 組になる要素までの間隔
    const float2 r = rope[t * (HD / 2) + (halves ? d % (HD / 2) : d / 2)];
    x = d & gap ? s[d - gap] * r.y + x * r.x : x * r.x - s[d + gap] * r.y;
  }
  if (isq) {
    q[(size_t(t) * heads + h) * HD + d] = x;
    return;
  }
  const int kh = h - heads;
  const float v = in[size_t((h + c.kv_heads) * HD + d) * T + t];
  const size_t at = size_t(kh) * MAX_BATCH + t;
  if constexpr (Q8) {
    store_q8(x, reinterpret_cast<int8_t*>(c.tk) + at * HD, c.tks + at, sh);
    __syncthreads();
    store_q8(v, reinterpret_cast<int8_t*>(c.tv) + at * HD, c.tvs + at, sh);
  } else {
    reinterpret_cast<half*>(c.tk)[at * HD + d] = __float2half(x);
    reinterpret_cast<half*>(c.tv)[at * HD + d] = __float2half(v);
  }
}
// 1 ブロック = 層 × KV ヘッド × トークン。
template <bool Q8>
__global__ void k_kv_store(KvArgs c, size_t layer_rows, const TokenRef* token, const uint32_t* table, int stride, const uint32_t* src, int n) {
  const int d = threadIdx.x, i = blockIdx.x % n, h = blockIdx.x / n % c.kv_heads, l = blockIdx.x / n / c.kv_heads;
  const int p = token[i].pos;
  const uint32_t b = table[size_t(token[i].seq) * stride + p / KV_BLOCK];
  if (b == BASALT_NONE) return;
  const size_t from = (size_t(l) * c.kv_heads + h) * MAX_BATCH + src[i], to = l * layer_rows + (size_t(b) * c.kv_heads + h) * KV_BLOCK + p % KV_BLOCK;
  using E = std::conditional_t<Q8, int, int2>;  // 1 スレッドが 4 要素
  reinterpret_cast<E*>(c.k + to * HD * (Q8 ? 1 : 2))[d] = reinterpret_cast<const E*>(c.tk + from * HD * (Q8 ? 1 : 2))[d];
  reinterpret_cast<E*>(c.v + to * HD * (Q8 ? 1 : 2))[d] = reinterpret_cast<const E*>(c.tv + from * HD * (Q8 ? 1 : 2))[d];
  if (Q8 && !d) c.ks[to] = c.tks[from], c.vs[to] = c.tvs[from];
}

// 1 ブロック = 同じ KV を使う NQ ヘッド × 1 トークン。256 位置ずつ読み、softmax は途中の最大値で補正しながら進める。
// 確定した位置はブロックから、同じステップの祖先は scratch から読む。順序はどちらにあっても変わらない。
template <bool Q8, int NQ>
__global__ void k_attend(const float* qo, KvArgs c, const Batch* batch, const uint32_t* tables, int stride, const float* gate, int heads, int per_kv, int T, float* out) {
  alignas(16) __shared__ float q[NQ][HD];
  __shared__ float sc[NQ][256], rd[NQ][8];
  const int t = blockIdx.x % T, h0 = blockIdx.x / T * NQ, tid = threadIdx.x, wi = tid / 32, lane = tid % 32;
  const TokenRef ref = batch->token[t];
  const int lo = c.window ? max(0, ref.pos - c.window + 1) : 0, kept = max(0, ref.length - lo), n = kept + ref.visible, kh = h0 / per_kv;
  const uint32_t* table = tables + size_t(ref.seq) * stride;
  // i 番目に見える行。scratch の行には印を付ける
  constexpr size_t SCRATCH = size_t(1) << 63;
  const auto row_of = [&](int i) {
    if (i >= kept) return SCRATCH | (size_t(kh) * MAX_BATCH + batch->path[t][i - kept]);
    return (size_t(table[(lo + i) / KV_BLOCK]) * c.kv_heads + kh) * KV_BLOCK + (lo + i) % KV_BLOCK;
  };
  for (int i = tid; i < NQ * HD; i += 256) q[i / HD][i % HD] = qo[(size_t(t) * heads + h0 + i / HD) * HD + i % HD] * 0.08838834764f;  // 1 / sqrt(128)
  __syncthreads();
  float M[NQ], Z[NQ];
  float4 acc[NQ];  // 1 スレッドが 4 要素を受け持つ
#pragma unroll
  for (int h = 0; h < NQ; ++h) {
    M[h] = -1e30f;
    Z[h] = 0;
    acc[h] = make_float4(0, 0, 0, 0);
  }
  for (int b = 0; b < n; b += 256) {
    const int m = min(256, n - b);
    float s[NQ];
#pragma unroll
    for (int h = 0; h < NQ; ++h) s[h] = tid < m ? 0 : -1e30f;
    if (tid < m) {
      size_t at = row_of(b + tid);
      const bool fresh = at & SCRATCH;
      at &= ~SCRATCH;
      const uint8_t* keys = fresh ? c.tk : c.k;
      if constexpr (Q8) {
        const int4* row = reinterpret_cast<const int4*>(keys + at * HD);
        for (int e = 0; e < HD / 16; ++e) {
          const int4 v = row[e];
          const int vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int k = 0; k < 16; ++k) {
            const float f = float(int8_t(vv[k / 4] >> (k % 4 * 8)));
#pragma unroll
            for (int h = 0; h < NQ; ++h) s[h] = fmaf(f, q[h][e * 16 + k], s[h]);
          }
        }
        const float ks = (fresh ? c.tks : c.ks)[at];
#pragma unroll
        for (int h = 0; h < NQ; ++h) s[h] *= ks;
      } else {
        const uint4* row = reinterpret_cast<const uint4*>(keys + at * HD * 2);
        for (int e = 0; e < HD / 8; ++e) {
          const uint4 v = row[e];
          const half2* hv = reinterpret_cast<const half2*>(&v);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 f = __half22float2(hv[k]);
#pragma unroll
            for (int h = 0; h < NQ; ++h) {
              const float2 a = *reinterpret_cast<const float2*>(&q[h][e * 8 + k * 2]);
              s[h] = fmaf(f.y, a.y, fmaf(f.x, a.x, s[h]));
            }
          }
        }
      }
    }
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
      float x = s[h];
      for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, o));
      if (!lane) rd[h][wi] = x;
    }
    __syncthreads();
    float e[NQ];
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
      float x = M[h];
      for (int i = 0; i < 8; ++i) x = fmaxf(x, rd[h][i]);
      const float f = expf(M[h] - x);
      M[h] = x;
      Z[h] *= f;
      acc[h].x *= f;
      acc[h].y *= f;
      acc[h].z *= f;
      acc[h].w *= f;
      e[h] = expf(s[h] - x);
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
      sc[h][tid] = e[h];
      float x = e[h];
      for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o);
      if (!lane) rd[h][wi] = x;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NQ; ++h)
      for (int i = 0; i < 8; ++i) Z[h] += rd[h][i];
    for (int i = wi; i < m; i += 8) {
      size_t at = row_of(b + i);
      const bool fresh = at & SCRATCH;
      at &= ~SCRATCH;
      const uint8_t* values = fresh ? c.tv : c.v;
      float4 v;
      float vs = 1;
      if constexpr (Q8) {
        const int w = reinterpret_cast<const int*>(values + at * HD)[lane];
        v = make_float4(int8_t(w), int8_t(w >> 8), int8_t(w >> 16), int8_t(w >> 24));
        vs = (fresh ? c.tvs : c.vs)[at];
      } else {
        const uint2 w = reinterpret_cast<const uint2*>(values + at * HD * 2)[lane];
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&w.x)), b2 = __half22float2(*reinterpret_cast<const half2*>(&w.y));
        v = make_float4(a.x, a.y, b2.x, b2.y);
      }
#pragma unroll
      for (int h = 0; h < NQ; ++h) {
        const float w = sc[h][i] * vs;
        acc[h].x = fmaf(w, v.x, acc[h].x);
        acc[h].y = fmaf(w, v.y, acc[h].y);
        acc[h].z = fmaf(w, v.z, acc[h].z);
        acc[h].w = fmaf(w, v.w, acc[h].w);
      }
    }
    __syncthreads();
  }
  for (int k = 0; k < 8; ++k) {  // 8 組の部分和を順に足す
    if (k == wi)
#pragma unroll
      for (int h = 0; h < NQ; ++h) {
        float4& r = *reinterpret_cast<float4*>(&q[h][lane * 4]);
        if (!k) {
          r = acc[h];
        } else {
          r.x += acc[h].x;
          r.y += acc[h].y;
          r.z += acc[h].z;
          r.w += acc[h].w;
        }
      }
    __syncthreads();
  }
  if (tid < HD)
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
      const size_t o = size_t((h0 + h) * HD + tid) * T + t;
      const float v = q[h][tid] / Z[h];
      out[o] = gate ? v / (1.f + expf(-gate[o])) : v;
    }
}

// ---- ドラフター ----
__global__ void k_normalize(const float* x, const float* w, float eps, int n, int T, float* out) {
  __shared__ float sh[VB / 32];
  const int t = blockIdx.x, tid = threadIdx.x;
  float s = 0;
  for (int i = tid; i < n; i += VB) {
    const float v = x[size_t(i) * T + t];
    s += v * v;
  }
  const float r = rsqrtf(block_sum(s, sh) / n + eps);
  for (int i = tid; i < n; i += VB) out[size_t(i) * T + t] = x[size_t(i) * T + t] * r * w[i];
}
// 1 ブロックが 4 行 × 16 トークンを受け持ち、列を 256 スレッドで分ける。
constexpr int BR = 4, BT = 16;
__global__ void k_bf16(const uint16_t* m, int rows, int cols, const float* x, int T, float* out) {
  __shared__ float sh[8];
  const int tid = threadIdx.x, r0 = blockIdx.x / ((T + BT - 1) / BT) * BR, t0 = blockIdx.x % ((T + BT - 1) / BT) * BT;
  float acc[BR][BT];
#pragma unroll
  for (int r = 0; r < BR; ++r)
#pragma unroll
    for (int j = 0; j < BT; ++j) acc[r][j] = 0;
  const int valid = min(BT, T - t0);
  for (int i = tid; i < cols; i += 256) {
    float w[BR];
#pragma unroll
    for (int r = 0; r < BR; ++r) w[r] = r0 + r < rows ? __uint_as_float(unsigned(m[size_t(r0 + r) * cols + i]) << 16) : 0;
#pragma unroll
    for (int j = 0; j < BT; ++j) {
      const float v = j < valid ? x[size_t(i) * T + t0 + j] : 0;
#pragma unroll
      for (int r = 0; r < BR; ++r) acc[r][j] = fmaf(w[r], v, acc[r][j]);
    }
  }
  for (int r = 0; r < BR && r0 + r < rows; ++r)
    for (int j = 0; j < valid; ++j) {
      float v = acc[r][j];
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      if (tid % 32 == 0) sh[tid / 32] = v;
      __syncthreads();
      if (!tid) out[size_t(r0 + r) * T + t0 + j] = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
      __syncthreads();
    }
}
__global__ void k_convolve(const float* x, const float* dyn, const float* base, int kernel, int group, int block, int n, int T, float* out, bool add) {
  for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n * T; e += gridDim.x * blockDim.x) {
    const int i = e / T, t = e % T;
    float s = 0;
    for (int tap = 0; tap < kernel && tap <= t % block; ++tap) s = fmaf(base[size_t(tap) * n + i] + dyn[size_t(tap * (n / group) + i / group) * T + t], x[e - tap], s);
    out[e] = add ? out[e] + s : s;
  }
}

// ---- 上位 k 個 ----
// 値と番号を、大きいほど順位が高い 1 つの整数にまとめる。同じ値なら番号の小さいほうが上。0 は候補がない印。
using Key = unsigned long long;
__device__ Key make_key(float v, int id) {
  const unsigned u = __float_as_uint(v + 0.f);
  return Key(u >> 31 ? ~u : u | 0x80000000u) << 32 | (0xFFFFFFFFu - unsigned(id));
}
__device__ float key_value(Key k) {
  const unsigned u = unsigned(k >> 32);
  return __uint_as_float(u >> 31 ? u ^ 0x80000000u : ~u);
}
__device__ uint32_t key_id(Key k) { return 0xFFFFFFFFu - unsigned(k); }
constexpr int TOP_SEG = 4096, TOP_MAX = 64;
__host__ __device__ int top_segments(int V) { return (V + TOP_SEG - 1) / TOP_SEG; }
// 256 スレッドで、get(0) から get(n - 1) の上位 k 個を順に取り出す。
template <class F>
__device__ void take_top(F get, int n, int k, Key* sh, Key* out) {
  const int tid = threadIdx.x;
  Key last = ~Key(0), mine = ~Key(0);
  for (int r = 0; r < k; ++r) {
    if (mine >= last) {  // 自分の候補が選ばれたときだけ、次を探す
      mine = 0;
      for (int i = tid; i < n; i += 256) {
        const Key c = get(i);
        if (c < last && c > mine) mine = c;
      }
    }
    Key m = mine;
    for (int o = 16; o; o >>= 1) {
      const Key c = __shfl_xor_sync(~0u, m, o);
      if (c > m) m = c;
    }
    if (tid % 32 == 0) sh[tid / 32] = m;
    __syncthreads();
    for (int i = 0; i < 8; ++i)
      if (sh[i] > m) m = sh[i];
    __syncthreads();
    if (!tid) out[r] = m;
    last = m;
    if (!m) {
      if (!tid)
        for (int i = r + 1; i < k; ++i) out[i] = 0;
      return;
    }
  }
}

// ---- 出力ヘッドの後処理とサンプリング ----
struct Pick {
  float top;                // マスク適用前の最大のロジット
  float best;               // 許可された中での最大
  int id;                   // その番号。なければ -1
  unsigned long long sum;   // Σ fixed(exp(l - top))
};
constexpr int SEG = 64;
__device__ unsigned long long fixed(float x) { return static_cast<unsigned long long>(double(expf(x)) * 1099511627776.0); }
__device__ bool allowed(const uint32_t* mask, int i) { return !mask || (mask[i / 32] >> (i % 32) & 1); }
__device__ const uint32_t* mask_of(const uint32_t* masks, const Draw* d, int V) { return d->mask == BASALT_NONE ? nullptr : masks + size_t(d->mask) * (V / 32); }

__global__ void k_top_segment(const float* logits, int V, int k, const uint32_t* masks, const Draw* draws, Key* out) {
  __shared__ float v[TOP_SEG];
  __shared__ Key sh[8];
  const int S = top_segments(V), o = blockIdx.x / S, r0 = blockIdx.x % S * TOP_SEG, n = min(TOP_SEG, V - r0);
  const uint32_t* mask = draws ? mask_of(masks, draws + o, V) : nullptr;
  for (int i = threadIdx.x; i < n; i += 256) v[i] = allowed(mask, r0 + i) ? logits[size_t(o) * V + r0 + i] : NAN;
  __syncthreads();
  take_top([&](int i) { return v[i] != v[i] ? 0 : make_key(v[i], r0 + i); }, n, k, sh, out + size_t(blockIdx.x) * k);
}
__global__ void k_top_merge(const Key* in, int S, int k, Key* out) {
  __shared__ Key v[TOP_SEG], sh[8];
  const int n = S * k;
  for (int i = threadIdx.x; i < n; i += 256) v[i] = in[size_t(blockIdx.x) * n + i];
  __syncthreads();
  take_top([&](int i) { return v[i]; }, n, k, sh, out + size_t(blockIdx.x) * k);
}
__global__ void k_top_split(const Key* in, int n, uint32_t* ids, float* values) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) ids[i] = key_id(in[i]), values[i] = key_value(in[i]);
}

__global__ void k_logits(const float* raw, int V, int O, float scale, float cap, float* out) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
    for (int o = 0; o < O; ++o) {
      const float v = raw[size_t(i) * O + o] * scale;
      out[size_t(o) * V + i] = cap > 0 ? cap * tanhf(v / cap) : v;
    }
}
// 1 ブロック = 1 出力 × 語彙の 1/64。
__global__ void k_best(const float* logits, int V, const uint32_t* masks, const Draw* draws, float* top, float* best, int* id) {
  __shared__ float sb[256], st[256];
  __shared__ int si[256];
  const int o = blockIdx.x / SEG, seg = (V + SEG - 1) / SEG, r0 = blockIdx.x % SEG * seg, r1 = min(V, r0 + seg), tid = threadIdx.x;
  const uint32_t* mask = mask_of(masks, draws + o, V);
  float t = -INFINITY, b = -INFINITY;
  int a = -1;
  for (int i = r0 + tid; i < r1; i += 256) {
    const float l = logits[size_t(o) * V + i];
    t = fmaxf(t, l);
    if (allowed(mask, i) && (a < 0 || l > b)) b = l, a = i;
  }
  st[tid] = t;
  sb[tid] = b;
  si[tid] = a;
  __syncthreads();
  if (tid) return;
  for (int i = 1; i < 256; ++i) {
    t = fmaxf(t, st[i]);
    if (si[i] >= 0 && (a < 0 || sb[i] > b || (sb[i] == b && si[i] < a))) b = sb[i], a = si[i];
  }
  top[blockIdx.x] = t;
  best[blockIdx.x] = b;
  id[blockIdx.x] = a;
}
__global__ void k_pick(const float* top, const float* best, const int* id, Pick* p) {
  const int o = blockIdx.x * SEG;
  float t = -INFINITY, b = -INFINITY;
  int a = -1;
  for (int i = o; i < o + SEG; ++i) {
    t = fmaxf(t, top[i]);
    if (id[i] >= 0 && (a < 0 || best[i] > b)) b = best[i], a = id[i];
  }
  p[blockIdx.x] = {t, b, a, 0};
}
__global__ void k_sum(const float* logits, int V, Pick* p) {
  const int o = blockIdx.x / SEG, seg = (V + SEG - 1) / SEG, r0 = blockIdx.x % SEG * seg, r1 = min(V, r0 + seg);
  unsigned long long s = 0;
  for (int i = r0 + threadIdx.x; i < r1; i += blockDim.x) s += fixed(logits[size_t(o) * V + i] - p[o].top);
  atomicAdd(&p[o].sum, s);
}
__global__ void k_emit(const float* logits, int V, const Pick* p, const int* token, basalt_output* out) {
  const int o = blockIdx.x, id = token[o];
  out[o].token = uint32_t(id);
  out[o].logprob = id < 0 ? 0.f : float(double(logits[size_t(o) * V + id]) - p[o].top - log(double(p[o].sum) / 1099511627776.0));
}
__global__ void k_keys(const float* logits, int V, const uint32_t* mask, float* key, int* id) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
    key[i] = allowed(mask, i) ? logits[i] : -INFINITY;
    id[i] = i;
  }
}
// 整列した候補の先頭 n 個の重み。n は GPU 上で決まる。
__global__ void k_weights(const float* key, int V, const int* n, float temperature, unsigned long long* w) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
    w[i] = i < *n && key[i] > -INFINITY ? fixed((key[i] - key[0]) / temperature) : 0;
}
// pred が初めて真になる位置。pred は途中から真になり続けること。
template <class F>
__device__ int first(int n, F pred) {
  int lo = 0;
  while (lo < n) {
    const int m = lo + (n - lo) / 2;
    if (pred(m)) n = m;
    else lo = m + 1;
  }
  return lo;
}
__global__ void k_cut(const float* key, const unsigned long long* cum, float top_p, float min_p, int* n) {
  int k = *n;
  if (top_p < 1) {
    const double need = double(top_p) * double(cum[k - 1]);
    k = min(k, first(k, [&](int i) { return double(cum[i]) >= need; }) + 1);
  }
  if (min_p > 0) {
    const float low = key[0] + logf(min_p);
    k = max(1, min(k, first(k, [&](int i) { return key[i] < low; })));
  }
  *n = k;
}
__device__ unsigned long long mix(unsigned long long z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__global__ void k_draw(const unsigned long long* cum, const int* id, const int* n, unsigned long long seed, unsigned position, const Pick* p, int* token) {
  const unsigned long long c = 0x9E3779B97F4A7C15ull, r = mix(mix(seed + c) + (position + 1ull) * c), at = __umul64hi(r, cum[*n - 1]);
  *token = p->id < 0 ? -1 : id[first(*n - 1, [&](int i) { return cum[i] > at; })];
}
__global__ void k_set(int* p, int v) { *p = v; }
// 上位 TOP_MAX 個以内に絞る抽選と greedy。計算は k_weights、k_cut、k_draw と同じ整数で行い、結果も同じになる。
__global__ void k_choose(const Key* keys, int K, const Pick* p, const Draw* draws, int* token) {
  const int o = blockIdx.x;
  const Draw d = draws[o];
  const basalt_sampling s = d.sampling;
  token[o] = p[o].id;
  if (s.temperature == 0 || p[o].id < 0 || !s.top_k || s.top_k > TOP_MAX) return;
  float key[TOP_MAX];
  unsigned long long cum[TOP_MAX];
  int n = int(s.top_k);
  for (int i = 0; i < n; ++i) {
    const Key k = i < K ? keys[size_t(o) * K + i] : 0;
    key[i] = k ? key_value(k) : -INFINITY;
  }
  const auto cumulate = [&](float temperature) {
    unsigned long long c = 0;
    for (int i = 0; i < n; ++i) cum[i] = c += key[i] > -INFINITY ? fixed((key[i] - key[0]) / temperature) : 0;
  };
  if (s.top_p < 1) {
    cumulate(1);
    const double need = double(s.top_p) * double(cum[n - 1]);
    n = min(n, first(n, [&](int i) { return double(cum[i]) >= need; }) + 1);
  }
  if (s.min_p > 0) {
    const float low = key[0] + logf(s.min_p);
    n = max(1, min(n, first(n, [&](int i) { return key[i] < low; })));
  }
  cumulate(s.temperature);
  const unsigned long long c = 0x9E3779B97F4A7C15ull, at = __umul64hi(mix(mix(s.seed + c) + (d.position + 1ull) * c), cum[n - 1]);
  token[o] = int(key_id(keys[size_t(o) * K + first(n - 1, [&](int i) { return cum[i] > at; })]));
}

}  // namespace

// 計算や転送の開始と終了の印。終わったものから時間を取り出す。
struct Timer {
  struct Span {
    cudaEvent_t a, b;
    uint64_t bytes;
  };
  std::deque<Span> live;
  std::vector<cudaEvent_t> idle;
  cudaEvent_t open = nullptr;

  cudaEvent_t mark(cudaStream_t s) {
    cudaEvent_t e;
    if (idle.empty()) CK(cudaEventCreate(&e));
    else e = idle.back(), idle.pop_back();
    CK(cudaEventRecord(e, s));
    return e;
  }
  void begin(cudaStream_t s) { open = mark(s); }
  void end(cudaStream_t s, uint64_t bytes = 0) {
    live.push_back({open, mark(s), bytes});
    open = nullptr;
  }
  void take(uint64_t& ns, uint64_t& bytes) {
    for (; !live.empty() && cudaEventQuery(live.front().b) == cudaSuccess; live.pop_front()) {
      const Span& s = live.front();
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, s.a, s.b));
      ns += uint64_t(ms * 1e6);
      bytes += s.bytes;
      idle.push_back(s.a);
      idle.push_back(s.b);
    }
  }
  ~Timer() {
    for (const Span& s : live) cudaEventDestroy(s.a), cudaEventDestroy(s.b);
    for (cudaEvent_t e : idle) cudaEventDestroy(e);
  }
};

struct Gpu::Impl {
  Device dev;
  cudaStream_t s = nullptr, c = nullptr;  // 計算と転送
  uint8_t* arena = nullptr;
  std::vector<uint8_t*> pinned, single;
  std::vector<HostMem> shared;
  uint8_t* stage[2]{};
  Shared<int> flag;
  int seq = 0;
  Timer busy, copy;
  // 重みの転送
  std::vector<Gpu::Item> items;
  uint8_t* slot[2]{};
  cudaEvent_t copied[2]{}, used[2]{};
  uint64_t cur = 0;

  void send(int i, uint64_t n) {
    const Gpu::Item& w = items[n % items.size()];
    copy.begin(c);
    CK(cudaMemcpyAsync(slot[i], w.p, w.bytes, cudaMemcpyHostToDevice, c));
    copy.end(c, w.bytes);
    CK(cudaEventRecord(copied[i], c));
    cudaStreamQuery(c);  // Windows では、問い合わせると溜まった命令がすぐ送り出される
  }
};
constexpr size_t STAGE = 16 << 20;

Gpu::Gpu() : d(new Impl) {
  int n = 0;
  if (const auto e = cudaGetDeviceCount(&n); e != cudaSuccess || !n)
    fail(BASALT_UNSUPPORTED, std::string("CUDA に対応した NVIDIA GPU が見つかりません(") + cudaGetErrorString(e) + ")");
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  if (p.major < 7) fail(BASALT_UNSUPPORTED, std::string(p.name) + " は対応していません(RTX 20 シリーズ以降が必要です)");
  d->dev = {p.name, p.totalGlobalMem};
  CK(cudaSetDevice(0));
  CK(cudaStreamCreate(&d->s));
  CK(cudaStreamCreate(&d->c));
  d->flag = share<int>(1);
  *d->flag.host = 0;
  for (auto& s : d->stage) CK(cudaHostAlloc(&s, STAGE, cudaHostAllocDefault));
  for (int i = 0; i < 2; ++i) {
    CK(cudaEventCreate(&d->copied[i]));
    CK(cudaEventCreate(&d->used[i]));
  }
}
Gpu::~Gpu() {
  cudaDeviceSynchronize();
  for (int i = 0; i < 2; ++i) {
    if (d->copied[i]) cudaEventDestroy(d->copied[i]);
    if (d->used[i]) cudaEventDestroy(d->used[i]);
    if (d->stage[i]) cudaFreeHost(d->stage[i]);
  }
  for (auto* p : d->pinned) cudaFreeHost(p);
  for (auto* p : d->single) cudaFree(p);
  for (auto& m : d->shared) cudaHostUnregister(m.data());
  if (d->arena) cudaFree(d->arena);
  if (d->s) cudaStreamDestroy(d->s);
  if (d->c) cudaStreamDestroy(d->c);
}
const Device& Gpu::device() const { return d->dev; }
size_t Gpu::free_bytes() const {
  size_t f, t;
  CK(cudaMemGetInfo(&f, &t));
  return f;
}

size_t Gpu::commit(size_t budget) {
  size_t total = 0;
  for (const Want& w : wants_) total += pages(w.n);
  if (total > budget)
    fail(BASALT_NO_MEMORY, "VRAM の予算を超えます(必要 " + std::to_string(total >> 20) + " MiB、予算 " + std::to_string(budget >> 20) + " MiB)");
  if (const auto e = cudaMalloc(&d->arena, total); e != cudaSuccess)
    fail(BASALT_NO_MEMORY, "VRAM を " + std::to_string(total >> 20) + " MiB 確保できません(" + cudaGetErrorString(e) + ")");
  uint8_t* p = d->arena;
  for (const Want& w : wants_) *w.p = p, p += pages(w.n);
  wants_.clear();
  return total;
}
uint8_t* Gpu::alloc(size_t n) {
  uint8_t* p;
  if (const auto e = cudaMalloc(&p, pages(n)); e != cudaSuccess) fail(BASALT_NO_MEMORY, "VRAM を " + std::to_string(n >> 20) + " MiB 確保できません(" + cudaGetErrorString(e) + ")");
  d->single.push_back(p);
  return p;
}
void Gpu::free(uint8_t* p) {
  CK(cudaStreamSynchronize(d->s));
  CK(cudaFree(p));
  std::erase(d->single, p);
}
uint8_t* Gpu::pinned(size_t n, size_t budget) {
  if (pinned_used_ + n > budget)
    fail(BASALT_NO_MEMORY, "固定メモリの上限を超えます(必要 " + std::to_string((pinned_used_ + n) >> 20) + " MiB、上限 " + std::to_string(budget >> 20) + " MiB)");
  uint8_t* p;
  if (cudaHostAlloc(&p, n, cudaHostAllocDefault) != cudaSuccess) fail(BASALT_NO_MEMORY, "固定メモリを " + std::to_string(n >> 20) + " MiB 確保できません");
  d->pinned.push_back(p);
  pinned_used_ += n;
  return p;
}
void* Gpu::share_bytes(size_t n) {
  HostMem m(n);
  CK(cudaHostRegister(m.data(), m.size(), cudaHostRegisterMapped));
  d->shared.push_back(std::move(m));
  return d->shared.back().data();
}
void* Gpu::dev(void* host) const {
  void* p;
  CK(cudaHostGetDevicePointer(&p, host, 0));
  return p;
}
void Gpu::upload(void* dst, const void* src, size_t n) { CK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); }
void Gpu::download(void* dst, const void* src, size_t n) { CK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost)); }

void Gpu::upload_matrix(const Mat& src, const Mat& dst, int at, Pool& pool) {
  const int G = src.groups(), chunk = int(STAGE / Mat::bytes(32, src.cols)) * 32;
  cudaEvent_t done[2];
  for (auto& e : done) CK(cudaEventCreate(&e));
  for (int r = 0, i = 0; r < src.rows; r += chunk, i ^= 1) {
    CK(cudaEventSynchronize(done[i]));
    const int n = std::min(chunk, src.rows - r);
    const Mat m = Mat::at(d->stage[i], n, src.cols);
    pool.each(n, 32, [&](int a, int b) {
      const Mat part{src.codes + size_t(r) * G * 128, src.aux + size_t(r) * G * 4, src.mul + size_t(r) * G, n, src.cols};
      to_gpu_layout(part, a, b, m, 0);
    });
    const size_t o = size_t(at + r) * G, k = size_t(n) * G;
    CK(cudaMemcpyAsync(dst.codes + o * 128, m.codes, k * 128, cudaMemcpyHostToDevice, d->c));
    CK(cudaMemcpyAsync(dst.aux + o * 4, m.aux, k * 4, cudaMemcpyHostToDevice, d->c));
    CK(cudaMemcpyAsync(dst.mul + o, m.mul, k, cudaMemcpyHostToDevice, d->c));
    CK(cudaEventRecord(done[i], d->c));
  }
  CK(cudaStreamSynchronize(d->c));
  for (auto e : done) cudaEventDestroy(e);
}

void Gpu::upload_blocks(const uint8_t* src, const Mat& dst, Pool& pool) {
  const Mat::Parts z = Mat::parts(dst.enc);
  const int G = dst.groups(), chunk = int(STAGE / Mat::bytes(32, dst.cols, dst.enc)) * 32;
  cudaEvent_t done[2];
  for (auto& e : done) CK(cudaEventCreate(&e));
  for (int r = 0, i = 0; r < dst.rows; r += chunk, i ^= 1) {
    CK(cudaEventSynchronize(done[i]));
    const int n = std::min(chunk, dst.rows - r);
    const Mat m = Mat::at(d->stage[i], n, dst.cols, dst.enc);
    pool.each(n, 32, [&](int a, int b) { blocks_to_gpu_layout(src + size_t(r) * G * z.all(), a, b, m); });
    const size_t o = size_t(r) * G, k = size_t(n) * G;
    CK(cudaMemcpyAsync(dst.codes + o * z.codes, m.codes, k * z.codes, cudaMemcpyHostToDevice, d->c));
    CK(cudaMemcpyAsync(dst.aux + o * z.aux, m.aux, k * z.aux, cudaMemcpyHostToDevice, d->c));
    if (z.mul) CK(cudaMemcpyAsync(dst.mul + o * z.mul, m.mul, k * z.mul, cudaMemcpyHostToDevice, d->c));
    CK(cudaEventRecord(done[i], d->c));
  }
  CK(cudaStreamSynchronize(d->c));
  for (auto e : done) cudaEventDestroy(e);
}

double Gpu::measure_pcie(void* scratch, size_t n) {
  n = std::min(n, STAGE);
  double best = 0;
  // 休んでいたリンクが全速に戻るまで繰り返し、最も速い区間を採る。0.5 秒続けて伸びなければ終える
  const auto start = Clock::now();
  auto grown = start;
  while (Clock::now() - grown < std::chrono::milliseconds(500) && Clock::now() - start < std::chrono::seconds(3)) {
    const auto t = Clock::now();
    for (int i = 0; i < 8; ++i) CK(cudaMemcpyAsync(scratch, d->stage[i % 2], n, cudaMemcpyHostToDevice, d->c));
    CK(cudaStreamSynchronize(d->c));
    const double rate = 8e9 * double(n) / double(ns(t, Clock::now()));
    if (rate > best * 1.02) grown = Clock::now();
    best = std::max(best, rate);
  }
  return best;
}

#define LAUNCHED() CK(cudaGetLastError())
void Gpu::copy_words(const void* src, void* dst, size_t n) {
  const int blocks = int(std::clamp<size_t>(n / 4096, 1, 32));
  k_copy<<<blocks, 512, 0, d->s>>>(static_cast<const int*>(src), static_cast<int*>(dst), int(n));
  LAUNCHED();
}

void Gpu::matmul(const Mat& m, const Act& x, int T, float* out) {
  const int blocks = (m.rows + MB - 1) / MB, G = m.groups();
  for (int t = 0; t < T; t += 16) {
    const int valid = std::min(16, T - t);
    const auto run = [&](auto kernel, auto sums) { kernel<<<blocks, MB, 0, d->s>>>(m.codes, m.aux, m.mul, m.rows, G, T, t, valid, x.q, sums, x.scale, out); };
    const auto pick = [&](auto n) {
      if (m.enc == Enc::Int4) run(k_matmul<n()>, x.sum);
      else if (m.enc == Enc::Q4K) run(k_matmul_q4k<n()>, x.sub);
      else run(k_matmul_q6k<n()>, x.sub);
    };
    switch (std::bit_ceil(unsigned(valid))) {
      case 1: pick(std::integral_constant<int, 1>{}); break;
      case 2: pick(std::integral_constant<int, 2>{}); break;
      case 4: pick(std::integral_constant<int, 4>{}); break;
      case 8: pick(std::integral_constant<int, 8>{}); break;
      default: pick(std::integral_constant<int, 16>{}); break;
    }
    LAUNCHED();
  }
}
void Gpu::vec(const Vec& v, const Act& x, float* tmp) {
  if (v.add) k_add<<<v.T, VB, 0, d->s>>>(v.add, v.post, v.post_eps, tmp, v.h, v.n, v.T);
  const int O = v.map ? v.outputs : v.T;
  if (O) k_quantize<<<O, VB, 0, d->s>>>(v.h, v.norm, v.eps, v.n, v.T, v.map, O, x.q, x.sum, x.scale, x.sub);
  LAUNCHED();
}
void Gpu::swiglu(const float* gate_up, float* p, int ff, int T) {
  k_swiglu<<<64, 256, 0, d->s>>>(gate_up, gate_up + size_t(ff) * T, p, ff * T);
  LAUNCHED();
}
void Gpu::reserve_kv(KvPool& p) {
  const size_t rows = p.layer_rows() * p.layers, scratch = size_t(p.layers) * p.heads * MAX_BATCH;
  reserve(&p.k, rows * p.row()), reserve(&p.v, rows * p.row());
  reserve(&p.tk, scratch * p.row()), reserve(&p.tv, scratch * p.row());
  if (!p.q8) return;
  reserve(&p.ks, rows * 4), reserve(&p.vs, rows * 4);
  reserve(&p.tks, scratch * 4), reserve(&p.tvs, scratch * 4);
}
static KvArgs args(const KvPool& p, int layer, int window) {
  const size_t rows = p.layer_rows() * layer, scratch = size_t(layer) * p.heads * MAX_BATCH;
  return {p.k + rows * p.row(), p.v + rows * p.row(), p.tk + scratch * p.row(), p.tv + scratch * p.row(), p.ks + rows, p.vs + rows, p.tks + scratch, p.tvs + scratch, p.heads, window};
}
void Gpu::qkv(const Attn& a, const float* in, int T, float* q) {
  const auto run = [&](auto kernel) {
    kernel<<<(a.heads + a.kv->heads) * T, HD, 0, d->s>>>(in, a.q_norm, a.k_norm, a.eps, reinterpret_cast<const float2*>(a.rope), a.halves, args(*a.kv, a.layer, a.window), a.heads, T, q);
  };
  if (a.kv->q8) run(k_qkv<true>);
  else run(k_qkv<false>);
  LAUNCHED();
}
void Gpu::attend(const Attn& a, const Refs& r, const float* q, const float* gate, int T, float* out) {
  const int per = a.heads / a.kv->heads, nq = !(per % 8) ? 8 : !(per % 4) ? 4 : 1;
  const auto run = [&](auto kernel) {
    kernel<<<a.heads / nq * T, 256, 0, d->s>>>(q, args(*a.kv, a.layer, a.window), r.batch, a.kv->q8 ? r.global : r.local, r.stride, gate, a.heads, per, T, out);
  };
  const auto pick = [&](auto q8) {
    if (nq == 8) run(k_attend<q8(), 8>);
    else if (nq == 4) run(k_attend<q8(), 4>);
    else run(k_attend<q8(), 1>);
  };
  if (a.kv->q8) pick(std::true_type{});
  else pick(std::false_type{});
  LAUNCHED();
}
void Gpu::kv_store(const KvPool& p, const Refs& r, const uint32_t* src, int n) {
  const int blocks = p.layers * p.heads * n;
  if (!blocks) return;
  if (p.q8) k_kv_store<true><<<blocks, HD / 4, 0, d->s>>>(args(p, 0, 0), p.layer_rows(), r.batch->token, r.global, r.stride, src, n);
  else k_kv_store<false><<<blocks, HD / 4, 0, d->s>>>(args(p, 0, 0), p.layer_rows(), r.batch->token, r.local, r.stride, src, n);
  LAUNCHED();
}
void Gpu::kv_copy(const KvPool& p, uint32_t from, uint32_t to) {
  const auto copy = [&](uint8_t* base, size_t row) {
    if (!base || !p.layers) return;
    const size_t block = p.block_rows() * row;
    CK(cudaMemcpy2DAsync(base + to * block, p.layer_rows() * row, base + from * block, p.layer_rows() * row, block, p.layers, cudaMemcpyDeviceToDevice, d->s));
  };
  copy(p.k, p.row()), copy(p.v, p.row());
  copy(reinterpret_cast<uint8_t*>(p.ks), 4), copy(reinterpret_cast<uint8_t*>(p.vs), 4);
}

void Gpu::normalize(const float* x, const float* w, float eps, int n, int T, float* out) {
  k_normalize<<<T, VB, 0, d->s>>>(x, w, eps, n, T, out);
  LAUNCHED();
}
void Gpu::matmul_bf16(const uint8_t* m, int rows, int cols, const float* x, int T, float* out) {
  k_bf16<<<(rows + BR - 1) / BR * ((T + BT - 1) / BT), 256, 0, d->s>>>(reinterpret_cast<const uint16_t*>(m), rows, cols, x, T, out);
  LAUNCHED();
}
void Gpu::convolve(const float* x, const float* dynamic, const float* base, int kernel, int group, int block, int n, int T, float* out, bool add) {
  k_convolve<<<64, 256, 0, d->s>>>(x, dynamic, base, kernel, group, block, n, T, out, add);
  LAUNCHED();
}
size_t Gpu::top_k_bytes(int O, int k) { return size_t(O) * (TOP_SEG + k) * sizeof(Key); }
void Gpu::top_k(const float* logits, int V, int O, int k, uint8_t* work, uint32_t* ids, float* values) {
  const int S = top_segments(V);
  if (k > TOP_MAX || S * k > TOP_SEG) fail(BASALT_UNSUPPORTED, "候補の数");
  auto* keys = reinterpret_cast<Key*>(work);
  auto* top = keys + size_t(O) * TOP_SEG;
  k_top_segment<<<O * S, 256, 0, d->s>>>(logits, V, k, nullptr, nullptr, keys);
  k_top_merge<<<O, 256, 0, d->s>>>(keys, S, k, top);
  k_top_split<<<1, 256, 0, d->s>>>(top, O * k, ids, values);
  LAUNCHED();
}

void Gpu::logits(const float* raw, const Head& h, float* out) {
  k_logits<<<256, 256, 0, d->s>>>(raw, h.vocab, h.outputs, h.scale, h.softcap, out);
  LAUNCHED();
}

namespace {
// サンプリングの作業領域。整列と累積和は、語彙全体を 1 出力ずつ処理する。
struct Work {
  Pick* pick;
  float *top, *best;
  int *id, *n, *token;
  float* key[2];
  int* ids[2];
  unsigned long long *w, *cum;
  Key *segment, *few;
  uint8_t* tmp;
  size_t tmp_bytes, total;

  Work(uint8_t* p, int V, int O) {
    size_t at = 0;
    const auto take = [&](auto*& q, size_t n) {
      q = reinterpret_cast<std::remove_reference_t<decltype(q)>>(p + at);
      at += (n * sizeof(*q) + 255) / 256 * 256;
    };
    take(pick, O), take(top, O * SEG), take(best, O * SEG), take(id, O * SEG), take(n, 1), take(token, O);
    take(segment, size_t(O) * TOP_SEG), take(few, size_t(O) * TOP_MAX);
    for (int i = 0; i < 2; ++i) take(key[i], V), take(ids[i], V);
    take(w, V), take(cum, V);
    size_t sort = 0, scan = 0;
    CK(cub::DeviceRadixSort::SortPairsDescending(nullptr, sort, key[0], key[1], ids[0], ids[1], V));
    CK(cub::DeviceScan::InclusiveSum(nullptr, scan, w, cum, V));
    tmp_bytes = std::max(sort, scan);
    take(tmp, tmp_bytes);
    total = at;
  }
};
}  // namespace
size_t Gpu::sampler_bytes(int V, int O) { return Work(nullptr, V, O).total; }

void Gpu::sample(const Head& h, const float* logits, uint8_t* work, basalt_output* out) {
  const int V = h.vocab, O = h.outputs, S = top_segments(V);
  auto s = d->s;
  Work k(work, V, O);
  k_best<<<O * SEG, 256, 0, s>>>(logits, V, h.masks, h.draws.dev, k.top, k.best, k.id);
  k_pick<<<O, 1, 0, s>>>(k.top, k.best, k.id, k.pick);
  k_sum<<<O * SEG, 256, 0, s>>>(logits, V, k.pick);
  // 候補が少ない抽選は、語彙全体を整列せずに済ませる
  int few = 0;
  const auto is_few = [&](const basalt_sampling& p) { return p.top_k && p.top_k <= TOP_MAX && int(p.top_k) * S <= TOP_SEG; };
  for (int o = 0; o < O; ++o)
    if (const auto& p = h.draws.host[o].sampling; p.temperature != 0 && is_few(p)) few = std::max(few, int(p.top_k));
  if (few) {
    k_top_segment<<<O * S, 256, 0, s>>>(logits, V, few, h.masks, h.draws.dev, k.segment);
    k_top_merge<<<O, 256, 0, s>>>(k.segment, S, few, k.few);
  }
  k_choose<<<O, 1, 0, s>>>(k.few, few, k.pick, h.draws.dev, k.token);
  LAUNCHED();
  for (int o = 0; o < O; ++o) {
    const Draw& w = h.draws.host[o];
    const auto& p = w.sampling;
    if (p.temperature == 0 || is_few(p)) continue;
    const float* l = logits + size_t(o) * V;
    const auto cumulate = [&](float temperature) {
      k_weights<<<128, 256, 0, s>>>(k.key[1], V, k.n, temperature, k.w);
      size_t n = k.tmp_bytes;
      CK(cub::DeviceScan::InclusiveSum(k.tmp, n, k.w, k.cum, V, s));
    };
    k_keys<<<128, 256, 0, s>>>(l, V, w.mask == BASALT_NONE ? nullptr : h.masks + size_t(w.mask) * (V / 32), k.key[0], k.ids[0]);
    k_set<<<1, 1, 0, s>>>(k.n, p.top_k ? int(std::min<uint32_t>(p.top_k, V)) : V);
    size_t n = k.tmp_bytes;
    CK(cub::DeviceRadixSort::SortPairsDescending(k.tmp, n, k.key[0], k.key[1], k.ids[0], k.ids[1], V, 0, 32, s));
    if (p.top_p < 1) cumulate(1);
    if (p.top_p < 1 || p.min_p > 0) k_cut<<<1, 1, 0, s>>>(k.key[1], k.cum, p.top_p, p.min_p, k.n);
    cumulate(p.temperature);
    k_draw<<<1, 1, 0, s>>>(k.cum, k.ids[1], k.n, p.seed, w.position, k.pick + o, k.token + o);
    LAUNCHED();
  }
  k_emit<<<O, 1, 0, s>>>(logits, V, k.pick, k.token, out);
  LAUNCHED();
}

void Gpu::begin_span() { d->busy.begin(d->s); }
void Gpu::end_span() { d->busy.end(d->s); }
void Gpu::signal() {
  k_signal<<<1, 1, 0, d->s>>>(d->flag.dev, ++d->seq);
  LAUNCHED();
  cudaStreamQuery(d->s);
}
void Gpu::wait() {
  const volatile int* f = d->flag.host;
  const auto t = Clock::now();
  for (uint64_t n = 1; *f != d->seq; ++n) {
    _mm_pause();
    if (n % (1 << 20)) continue;  // 応答がなければ、GPU 側のエラーを確かめる
    const auto e = cudaStreamQuery(d->s);
    if (e != cudaErrorNotReady) CK(e);
    if (ns(t, Clock::now()) > 30'000'000'000ull) fail(BASALT_DEVICE, "GPU が 30 秒間応答しません");
  }
  std::atomic_thread_fence(std::memory_order_acquire);
}
void Gpu::sync() { CK(cudaStreamSynchronize(d->s)); }
void Gpu::flush() { cudaStreamQuery(d->s); }
void Gpu::abort() {
  sync();
  if (d->busy.open) d->busy.idle.push_back(d->busy.open), d->busy.open = nullptr;
}
uint64_t Gpu::take_busy_ns() {
  uint64_t t = 0, b = 0;
  d->busy.take(t, b);
  return t;
}

void Gpu::stream_start(std::vector<Item> items, uint8_t* const slot[2]) {
  CK(cudaStreamSynchronize(d->s));
  CK(cudaStreamSynchronize(d->c));
  d->items = std::move(items);
  d->cur = 0;
  if (d->items.empty()) return;
  for (int i = 0; i < 2; ++i) {
    d->slot[i] = slot[i];
    d->send(i, i);
  }
}
uint8_t* Gpu::stream_acquire() {
  const int i = int(d->cur % 2);
  CK(cudaStreamWaitEvent(d->s, d->copied[i]));
  return d->slot[i];
}
void Gpu::stream_release() {
  const int i = int(d->cur % 2);
  CK(cudaEventRecord(d->used[i], d->s));
  cudaStreamQuery(d->s);
  CK(cudaStreamWaitEvent(d->c, d->used[i]));
  d->send(i, d->cur + 2);
  ++d->cur;
}
void Gpu::take_copied(uint64_t& t, uint64_t& b) { d->copy.take(t, b); }

}  // namespace basalt

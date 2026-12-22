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
  float s = 0;
  for (int i = tid; i < n; i += VB) {
    const float v = add[size_t(i) * T + t];
    tmp[size_t(i) * T + t] = v;
    s += v * v;
  }
  const float r = rsqrtf(block_sum(s, sh) / n + eps);
  for (int i = tid; i < n; i += VB) h[size_t(i) * T + t] += tmp[size_t(i) * T + t] * r * post[i];
}
__global__ void k_quantize(const float* h, const float* w, float eps, int n, int T, const uint32_t* map, int O, int8_t* q, float* xsum, float* xs) {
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
  uint8_t *k, *v;
  float *ks, *vs;
  int window, cap;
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
__global__ void k_qkv(const float* in, const float* qn, const float* kn, float eps, const float2* rope, KvArgs c, int heads, int kv_heads, int p0, int T, float* q) {
  __shared__ float s[HD], sh[4];
  const int d = threadIdx.x, t = blockIdx.x % T, h = blockIdx.x / T;
  const bool isq = h < heads;
  // Q、K、V は縦に並ぶので、K のヘッドは Q の続きの番号になる
  float x = in[size_t(h * HD + d) * T + t], e = x * x;
  for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(~0u, e, o);
  if (d % 32 == 0) sh[d / 32] = e;
  __syncthreads();
  x *= rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / HD + eps) * (isq ? qn[d] : kn[d]);
  s[d] = x;
  __syncthreads();
  if (rope) {
    const float2 r = rope[t * (HD / 2) + d / 2];
    x = d & 1 ? s[d - 1] * r.y + x * r.x : x * r.x - s[d + 1] * r.y;
  }
  if (isq) {
    q[(size_t(t) * heads + h) * HD + d] = x;
    return;
  }
  const int kh = h - heads;
  const float v = in[size_t((h + kv_heads) * HD + d) * T + t];
  const size_t at = size_t(kh) * c.cap + (p0 + t) % c.cap;
  if (c.window) {
    reinterpret_cast<half*>(c.k)[at * HD + d] = __float2half(x);
    reinterpret_cast<half*>(c.v)[at * HD + d] = __float2half(v);
  } else {
    store_q8(x, reinterpret_cast<int8_t*>(c.k) + at * HD, c.ks + at, sh);
    __syncthreads();
    store_q8(v, reinterpret_cast<int8_t*>(c.v) + at * HD, c.vs + at, sh);
  }
}

// 1 ブロック = 同じ KV を使う 8 ヘッド × 1 トークン。256 位置ずつ読み、softmax は途中の最大値で補正しながら進める。
constexpr int NQ = 8;
template <bool Q8>
__global__ void k_attend(const float* qo, KvArgs c, const float* gate, int heads, int per_kv, int p0, int T, float* out) {
  alignas(16) __shared__ float q[NQ][HD];
  __shared__ float sc[NQ][256], rd[NQ][8];
  const int t = blockIdx.x % T, h0 = blockIdx.x / T * NQ, tid = threadIdx.x, wi = tid / 32, lane = tid % 32;
  const int p = p0 + t, lo = c.window ? max(0, p - c.window + 1) : 0, n = p - lo + 1;
  const size_t first = size_t(h0 / per_kv) * c.cap;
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
      const size_t at = first + (lo + b + tid) % c.cap;
      if constexpr (Q8) {
        const int4* row = reinterpret_cast<const int4*>(c.k + at * HD);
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
        const float ks = c.ks[at];
#pragma unroll
        for (int h = 0; h < NQ; ++h) s[h] *= ks;
      } else {
        const uint4* row = reinterpret_cast<const uint4*>(c.k + at * HD * 2);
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
      const size_t at = first + (lo + b + i) % c.cap;
      float4 v;
      float vs = 1;
      if constexpr (Q8) {
        const int w = reinterpret_cast<const int*>(c.v + at * HD)[lane];
        v = make_float4(int8_t(w), int8_t(w >> 8), int8_t(w >> 16), int8_t(w >> 24));
        vs = c.vs[at];
      } else {
        const uint2 w = reinterpret_cast<const uint2*>(c.v + at * HD * 2)[lane];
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
      out[o] = q[h][tid] / Z[h] / (1.f + expf(-gate[o]));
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

__global__ void k_logits(const float* raw, int V, int O, float scale, float cap, float* out) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x)
    for (int o = 0; o < O; ++o) {
      const float v = raw[size_t(i) * O + o] * scale;
      out[size_t(o) * V + i] = cap > 0 ? cap * tanhf(v / cap) : v;
    }
}
// 1 ブロック = 1 出力 × 語彙の 1/64。
__global__ void k_best(const float* logits, int V, const uint32_t* mask, float* top, float* best, int* id) {
  __shared__ float sb[256], st[256];
  __shared__ int si[256];
  const int o = blockIdx.x / SEG, seg = (V + SEG - 1) / SEG, r0 = blockIdx.x % SEG * seg, r1 = min(V, r0 + seg), tid = threadIdx.x;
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
  const int o = blockIdx.x, id = token ? *token : p[o].id;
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
  std::vector<uint8_t*> pinned;
  std::vector<HostMem> shared;
  uint8_t* stage[2]{};
  Shared<int> flag;
  int seq = 0;
  Timer busy, copy;
  // 重みの転送
  std::vector<const uint8_t*> layers;
  uint8_t* slot[2]{};
  size_t layer_bytes = 0;
  cudaEvent_t copied[2]{}, used[2]{};
  uint64_t cur = 0;

  void send(int i, uint64_t n) {
    copy.begin(c);
    CK(cudaMemcpyAsync(slot[i], layers[n % layers.size()], layer_bytes, cudaMemcpyHostToDevice, c));
    copy.end(c, layer_bytes);
    CK(cudaEventRecord(copied[i], c));
    cudaStreamQuery(c);  // Windows では、問い合わせると溜まった命令がすぐ送り出される
  }
};
constexpr size_t STAGE = 16 << 20;

Kv Kv::shape(int window, int context, int max_batch) {
  Kv k;
  k.window = window;
  k.cap = window ? std::min(window, context) + max_batch : (context + KV_BLOCK - 1) / KV_BLOCK * KV_BLOCK;
  return k;
}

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

double Gpu::measure_pcie(void* scratch, size_t n) {
  n = std::min(n, STAGE);
  double best = 0;
  // 休んでいたリンクが全速に戻るまで繰り返し、最も速い区間を採る
  for (int k = 0; k < 12; ++k) {
    const auto t = Clock::now();
    for (int i = 0; i < 8; ++i) CK(cudaMemcpyAsync(scratch, d->stage[i % 2], n, cudaMemcpyHostToDevice, d->c));
    CK(cudaStreamSynchronize(d->c));
    best = std::max(best, 8e9 * double(n) / double(ns(t, Clock::now())));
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
    const auto run = [&](auto kernel) { kernel<<<blocks, MB, 0, d->s>>>(m.codes, m.aux, m.mul, m.rows, G, T, t, valid, x.q, x.sum, x.scale, out); };
    switch (std::bit_ceil(unsigned(valid))) {
      case 1: run(k_matmul<1>); break;
      case 2: run(k_matmul<2>); break;
      case 4: run(k_matmul<4>); break;
      case 8: run(k_matmul<8>); break;
      default: run(k_matmul<16>); break;
    }
    LAUNCHED();
  }
}
void Gpu::vec(const Vec& v, const Act& x, float* tmp) {
  if (v.add) k_add<<<v.T, VB, 0, d->s>>>(v.add, v.post, v.post_eps, tmp, v.h, v.n, v.T);
  const int O = v.map ? v.outputs : v.T;
  if (O) k_quantize<<<O, VB, 0, d->s>>>(v.h, v.norm, v.eps, v.n, v.T, v.map, O, x.q, x.sum, x.scale);
  LAUNCHED();
}
void Gpu::swiglu(const float* gate_up, float* p, int ff, int T) {
  k_swiglu<<<64, 256, 0, d->s>>>(gate_up, gate_up + size_t(ff) * T, p, ff * T);
  LAUNCHED();
}
static KvArgs args(const Kv& c) { return {c.k, c.v, c.k_scale, c.v_scale, c.window, c.cap}; }
void Gpu::qkv(const float* in, const float* qn, const float* kn, float eps, const float* rope, const Kv& kv, int heads, int kv_heads, int p0, int T, float* q) {
  k_qkv<<<(heads + kv_heads) * T, HD, 0, d->s>>>(in, qn, kn, eps, reinterpret_cast<const float2*>(rope), args(kv), heads, kv_heads, p0, T, q);
  LAUNCHED();
}
void Gpu::attend(const float* q, const Kv& kv, const float* gate, int heads, int kv_heads, int p0, int T, float* out) {
  const int blocks = heads / NQ * T, per = heads / kv_heads;
  if (kv.window) k_attend<false><<<blocks, 256, 0, d->s>>>(q, args(kv), gate, heads, per, p0, T, out);
  else k_attend<true><<<blocks, 256, 0, d->s>>>(q, args(kv), gate, heads, per, p0, T, out);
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
  uint8_t* tmp;
  size_t tmp_bytes, total;

  Work(uint8_t* p, int V, int O) {
    size_t at = 0;
    const auto take = [&](auto*& q, size_t n) {
      q = reinterpret_cast<std::remove_reference_t<decltype(q)>>(p + at);
      at += (n * sizeof(*q) + 255) / 256 * 256;
    };
    take(pick, O), take(top, O * SEG), take(best, O * SEG), take(id, O * SEG), take(n, 1), take(token, 1);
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
  const int V = h.vocab, O = h.outputs;
  auto s = d->s;
  Work k(work, V, O);
  k_best<<<O * SEG, 256, 0, s>>>(logits, V, h.mask, k.top, k.best, k.id);
  k_pick<<<O, 1, 0, s>>>(k.top, k.best, k.id, k.pick);
  k_sum<<<O * SEG, 256, 0, s>>>(logits, V, k.pick);
  LAUNCHED();
  const auto& p = h.sampling;
  if (p.temperature == 0) {
    k_emit<<<O, 1, 0, s>>>(logits, V, k.pick, nullptr, out);
    LAUNCHED();
    return;
  }
  const int limit = p.top_k ? int(std::min<uint32_t>(p.top_k, V)) : V;
  for (int o = 0; o < O; ++o) {
    const float* l = logits + size_t(o) * V;
    const auto cumulate = [&](float temperature) {
      k_weights<<<128, 256, 0, s>>>(k.key[1], V, k.n, temperature, k.w);
      size_t n = k.tmp_bytes;
      CK(cub::DeviceScan::InclusiveSum(k.tmp, n, k.w, k.cum, V, s));
    };
    k_keys<<<128, 256, 0, s>>>(l, V, h.mask, k.key[0], k.ids[0]);
    k_set<<<1, 1, 0, s>>>(k.n, limit);
    size_t n = k.tmp_bytes;
    CK(cub::DeviceRadixSort::SortPairsDescending(k.tmp, n, k.key[0], k.key[1], k.ids[0], k.ids[1], V, 0, 32, s));
    if (p.top_p < 1) cumulate(1);
    if (p.top_p < 1 || p.min_p > 0) k_cut<<<1, 1, 0, s>>>(k.key[1], k.cum, p.top_p, p.min_p, k.n);
    cumulate(p.temperature);
    const uint32_t position = h.position + h.map[o] + 1;
    k_draw<<<1, 1, 0, s>>>(k.cum, k.ids[1], k.n, p.seed, position, k.pick + o, k.token);
    k_emit<<<1, 1, 0, s>>>(l, V, k.pick + o, k.token, out + o);
    LAUNCHED();
  }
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
uint64_t Gpu::take_busy_ns() {
  uint64_t t = 0, b = 0;
  d->busy.take(t, b);
  return t;
}

void Gpu::stream_start(std::vector<const uint8_t*> layers, uint8_t* const slot[2], size_t bytes) {
  d->layers = std::move(layers);
  d->layer_bytes = bytes;
  for (int i = 0; i < 2; ++i) {
    d->slot[i] = slot[i];
    d->send(i, i);
  }
}
const uint8_t* Gpu::stream_acquire() {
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

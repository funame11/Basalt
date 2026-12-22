#include "proto.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <sm_61_intrinsics.h>
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

// ---- INT4 x INT8 の行列積。1 スレッドが 1 行を担当し、x を 2 群ずつ共有メモリへ読み込む ----
constexpr int MB = 256;
template <int T> __global__ void k_matmul(const uint8_t* codes, const float* aux, int rows, int G, const int8_t* x, const float* xsum, const float* xs, float* out) {
  __shared__ int sx[2 * T * 64]; __shared__ float ss[2 * T], sc[2 * T];
  const int tid = threadIdx.x, row = blockIdx.x * MB + tid, lane = row % 32; const bool on = row < rows;
  const int* xw = reinterpret_cast<const int*>(x);
  const uint4* w = reinterpret_cast<const uint4*>(codes) + size_t(row / 32) * G * 256 + lane;
  const float2* a = reinterpret_cast<const float2*>(aux) + size_t(row / 32) * G * 32 + lane;
  float acc[T]; for (int j = 0; j < T; ++j) acc[j] = 0;
  for (int g = 0; g < G; g += 2) {
    __syncthreads();
    for (int i = tid; i < 2 * T * 64; i += MB) sx[i] = xw[size_t(g) * T * 64 + i];
    if (tid < 2 * T) { ss[tid] = xsum[g * T + tid]; sc[tid] = xs[g * T + tid]; }
    __syncthreads();
    if (!on) continue;
    for (int h = 0; h < 2; ++h) {
      int s[T];
#pragma unroll
      for (int j = 0; j < T; ++j) s[j] = 0;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint4 v = w[((g + h) * 8 + u) * 32]; const unsigned ww[4] = {v.x, v.y, v.z, v.w}; const int e = (u >> 1) * 16 + (u & 1) * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int lo = ww[k] & 0x0F0F0F0F, hi = (ww[k] >> 4) & 0x0F0F0F0F;
#pragma unroll
          for (int j = 0; j < T; ++j) { const int* p = sx + (h * T + j) * 64 + e + k; s[j] = __dp4a(lo, p[0], s[j]); s[j] = __dp4a(hi, p[8], s[j]); }
        }
      }
      const float2 c = a[(g + h) * 32];
#pragma unroll
      for (int j = 0; j < T; ++j) acc[j] = fmaf(-ss[h * T + j], c.y, fmaf(float(s[j]) * sc[h * T + j], c.x, acc[j]));
    }
  }
  if (on) for (int j = 0; j < T; ++j) out[size_t(row) * T + j] = acc[j];
}

// ---- 正規化、残差、INT8 化 ----
constexpr int VB = 512;
template <class F> __device__ float breduce(float v, F f, float* sh) {
  for (int o = 16; o; o >>= 1) v = f(v, __shfl_xor_sync(~0u, v, o));
  if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
  __syncthreads(); v = sh[0]; for (int i = 1; i < VB / 32; ++i) v = f(v, sh[i]); __syncthreads();
  return v;
}
template <int T> __global__ void k_vec(const float* add, const float* wpost, float* tmp, float* h, const float* w, int n, int8_t* x, float* xsum, float* xs) {
  __shared__ float sh[VB / 32]; const int t = blockIdx.x, tid = threadIdx.x;
  auto sum = [](float a, float b) { return a + b; };
  if (add) {
    float s = 0; for (int i = tid; i < n; i += VB) { float v = add[i * T + t]; tmp[i * T + t] = v; s += v * v; }
    const float r = rsqrtf(breduce(s, sum, sh) / n + POST_EPS);
    for (int i = tid; i < n; i += VB) h[i * T + t] += tmp[i * T + t] * r * wpost[i];
  }
  if (!x) return;
  float r = 1;
  if (w) { float s = 0; for (int i = tid; i < n; i += VB) { float v = h[i * T + t]; s += v * v; } r = rsqrtf(breduce(s, sum, sh) / n + EPS); }
  // 256 要素の群ごとに係数を決める。xsum には係数を掛けておく
  for (int i = tid; i < n; i += VB) {
    const float v = h[i * T + t] * r * (w ? w[i] : 1.f); const int o = tid / 256 * 8, dst = i / 256 * T + t;
    float m = fabsf(v); for (int k = 16; k; k >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
    if (tid % 32 == 0) sh[tid / 32] = m;
    __syncthreads(); m = 1e-20f; for (int k = 0; k < 8; ++k) m = fmaxf(m, sh[o + k]); __syncthreads();
    const int q = __float2int_rn(v * (127.f / m)); x[size_t(dst) * 256 + i % 256] = int8_t(q);
    int s = q; for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
    if (tid % 32 == 0) sh[tid / 32] = float(s);
    __syncthreads();
    if (tid % 256 == 0) { float a = 0; for (int k = 0; k < 8; ++k) a += sh[o + k]; xs[dst] = m / 127.f; xsum[dst] = a * (m / 127.f); }
    __syncthreads();
  }
}
template <int T> __global__ void k_act(const float* g, const float* u, float* p, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * T; i += gridDim.x * blockDim.x) p[i] = g[i] / (1.f + expf(-g[i])) * u[i];
}
__global__ void k_copy(const float* a, float* b, int n) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) b[i] = a[i]; }
__global__ void k_flag(volatile int* f, int v) { *f = v; }

// ---- Attention ----
// 1 ブロック = 1 ヘッド x 1 トークン。QK-norm、RoPE(ローカル層だけ)、KV への書き込み。
template <int T> __global__ void k_qkv(const float* q, const float* k, const float* v, const float* qn, const float* kn, int p0, bool local, int cap, float* qo, half* K, half* V) {
  const int d = threadIdx.x, b = blockIdx.x, t = b % T, h = b / T; const bool isq = h < HEADS; const int kh = h - HEADS;
  __shared__ float s[HD]; const float* src = isq ? q + size_t(h * HD) * T : k + size_t(kh * HD) * T;
  float x = src[d * T + t], e = x * x; for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(~0u, e, o);
  __shared__ float r4[4]; if (d % 32 == 0) r4[d / 32] = e; __syncthreads();
  x *= rsqrtf((r4[0] + r4[1] + r4[2] + r4[3]) / HD + EPS) * (isq ? qn[d] : kn[d]);
  s[d] = x; __syncthreads();
  if (local) { const float a = (p0 + t) * powf(ROPE_BASE, -float(d & ~1) / HD); const float c = cosf(a), n = sinf(a); x = d & 1 ? s[d - 1] * n + x * c : x * c - s[d + 1] * n; }
  if (isq) qo[(t * HEADS + h) * HD + d] = x;
  else { const size_t o = (size_t(kh) * cap + (p0 + t) % cap) * HD + d; K[o] = __float2half(x); V[o] = __float2half(v[(kh * HD + d) * T + t]); }
}
// 1 ブロック = 同じ KV を使う 8 ヘッド x 1 トークン。KV を 256 位置ずつ読み、softmax は途中の最大値で補正しながら進める。
constexpr int NQ = 8;
template <int T> __global__ void k_attn(const float* qo, const half* K, const half* V, const float* gate, int p0, bool local, int cap, float* out) {
  alignas(16) __shared__ float q[NQ][HD]; __shared__ float sc[NQ][256], rd[NQ][8];
  const int t = blockIdx.x % T, h0 = blockIdx.x / T * NQ, kh = h0 / (HEADS / KV_HEADS), tid = threadIdx.x, wi = tid / 32, lane = tid % 32;
  const int p = p0 + t, lo = local ? max(0, p - SWA + 1) : 0, n = p - lo + 1;
  const half *kb = K + size_t(kh) * cap * HD, *vb = V + size_t(kh) * cap * HD;
  for (int i = tid; i < NQ * HD; i += 256) q[i / HD][i % HD] = qo[(t * HEADS + h0 + i / HD) * HD + i % HD] * 0.08838834764f;
  __syncthreads();
  float M[NQ], Z[NQ]; float4 acc[NQ];  // 1 スレッドが 4 次元を受け持つ
#pragma unroll
  for (int h = 0; h < NQ; ++h) { M[h] = -1e30f; Z[h] = 0; acc[h] = make_float4(0, 0, 0, 0); }
  for (int c = 0; c < n; c += 256) {
    const int m = min(256, n - c); float s[NQ];
#pragma unroll
    for (int h = 0; h < NQ; ++h) s[h] = 0;
    if (tid < m) {
      const uint4* row = reinterpret_cast<const uint4*>(kb + size_t((lo + c + tid) % cap) * HD);
      for (int e = 0; e < HD / 8; ++e) {
        const uint4 v = row[e]; const half2* hv = reinterpret_cast<const half2*>(&v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __half22float2(hv[k]);
#pragma unroll
          for (int h = 0; h < NQ; ++h) { const float2 a = *reinterpret_cast<const float2*>(&q[h][e * 8 + k * 2]); s[h] += f.x * a.x + f.y * a.y; }
        }
      }
    } else
#pragma unroll
      for (int h = 0; h < NQ; ++h) s[h] = -1e30f;
#pragma unroll
    for (int h = 0; h < NQ; ++h) { float x = s[h]; for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, o)); if (!lane) rd[h][wi] = x; }
    __syncthreads();
    float e[NQ];
#pragma unroll
    for (int h = 0; h < NQ; ++h) {
      float x = M[h]; for (int i = 0; i < 8; ++i) x = fmaxf(x, rd[h][i]);
      const float f = expf(M[h] - x); M[h] = x; Z[h] *= f; acc[h].x *= f; acc[h].y *= f; acc[h].z *= f; acc[h].w *= f; e[h] = expf(s[h] - x); sc[h][tid] = e[h];
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NQ; ++h) { float x = e[h]; for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(~0u, x, o); if (!lane) rd[h][wi] = x; }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NQ; ++h) for (int i = 0; i < 8; ++i) Z[h] += rd[h][i];
    for (int i = wi; i < m; i += 8) {
      const uint2 v = reinterpret_cast<const uint2*>(vb + size_t((lo + c + i) % cap) * HD)[lane];
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x)), b = __half22float2(*reinterpret_cast<const half2*>(&v.y));
#pragma unroll
      for (int h = 0; h < NQ; ++h) { const float w = sc[h][i]; acc[h].x += w * a.x; acc[h].y += w * a.y; acc[h].z += w * b.x; acc[h].w += w * b.y; }
    }
    __syncthreads();
  }
  for (int k = 0; k < 8; ++k) {  // 8 グループの部分和を順に足す
    if (k == wi)
#pragma unroll
      for (int h = 0; h < NQ; ++h) { float4& r = *reinterpret_cast<float4*>(&q[h][lane * 4]); if (!k) r = acc[h]; else { r.x += acc[h].x; r.y += acc[h].y; r.z += acc[h].z; r.w += acc[h].w; } }
    __syncthreads();
  }
  if (tid < HD)
#pragma unroll
    for (int h = 0; h < NQ; ++h) { const int o = ((h0 + h) * HD + tid) * T + t; out[o] = q[h][tid] / Z[h] / (1.f + expf(-gate[o])); }
}
template <int T> __global__ void k_argmax(const float* l, float* best, int* idx) {  // 1 ブロック = 1 トークン x 1/64 の範囲
  const int t = blockIdx.x % T, s = blockIdx.x / T, seg = VOCAB / 64 + 1, r0 = s * seg, r1 = min(VOCAB, r0 + seg); float m = -1e30f; int a = 0;
  for (int i = r0 + threadIdx.x; i < r1; i += blockDim.x) if (l[size_t(i) * T + t] > m) { m = l[size_t(i) * T + t]; a = i; }
  __shared__ float sm[256]; __shared__ int si[256]; sm[threadIdx.x] = m; si[threadIdx.x] = a; __syncthreads();
  if (threadIdx.x == 0) { for (int i = 1; i < 256; ++i) if (sm[i] > m) { m = sm[i]; a = si[i]; } best[blockIdx.x] = m; idx[blockIdx.x] = a; }
}

struct Impl_Attn { Mat qkvg, o;  // qkvg は q, k, v, gate を縦につないだ行列
  float *nq, *nk, *nattn, *npost, *nffn, *npostf; half *K, *V; bool local; int cap; };
struct Gpu::Impl {
  cudaStream_t s, c; HostBufs hb, dv;  // dv は GPU から見たアドレス
  std::vector<Impl_Attn> at; Mat head; float* nout; int8_t* x; float *xsum, *xs;
  float *h, *tmp, *q, *k, *v, *gate, *qo, *att, *f, *g, *u, *p; float* logits; float* best; int* idx;
  std::vector<Mat> dr; int8_t* dx; float *dsum, *dxs, *dout;
  uint8_t* slot[2]{}; cudaEvent_t copied[2], used[2]; std::vector<const uint8_t*> seq; uint64_t cur = 0;
};
#define DISPATCH(call8, call16) do { if (T == 8) { call8; } else { call16; } CK(cudaGetLastError()); } while (0)
static void matmul(int T, const Mat& m, const int8_t* x, const float* xsum, const float* xs, float* out, cudaStream_t s) {
  const int b = (m.rows + MB - 1) / MB;
  DISPATCH((k_matmul<8><<<b, MB, 0, s>>>(m.codes, m.aux, m.rows, m.groups(), x, xsum, xs, out)), (k_matmul<16><<<b, MB, 0, s>>>(m.codes, m.aux, m.rows, m.groups(), x, xsum, xs, out)));
}

void* host_alloc_pinned(size_t n) { void* p; CK(cudaHostAlloc(&p, n, cudaHostAllocDefault)); return p; }
void host_register(void* p, size_t n) { CK(cudaHostRegister(p, n, cudaHostRegisterMapped)); }
template <class X> static X* dev(X* p) { void* d; CK(cudaHostGetDevicePointer(&d, const_cast<std::remove_volatile_t<X>*>(p), 0)); return static_cast<X*>(d); }
void Gpu::wait_flag() {
  for (long n = 1; *d->hb.flag != flag_value; ++n) {
    YieldProcessor();
    if (n % (1 << 22)) continue;  // 応答がなければ、GPU 側のエラーを確認する
    const cudaError_t e = cudaStreamQuery(d->s); if (e != cudaErrorNotReady) CK(e);
    if (n > (1l << 28)) { std::printf("GPU did not answer (flag %d, expected %d)\n", *d->hb.flag, flag_value); std::exit(1); }
  }
}
uint8_t* Gpu::alloc(size_t n) {
  if (used + n > budget) { std::printf("VRAM budget exceeded: %zu + %zu > %zu MiB\n", used >> 20, n >> 20, budget >> 20); std::exit(1); }
  void* p; CK(cudaMalloc(&p, n)); used += n; return static_cast<uint8_t*>(p);
}
void Gpu::upload(uint8_t* dst, const uint8_t* src, size_t n) { CK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice)); }
void Gpu::sync() { CK(cudaDeviceSynchronize()); }

Gpu::Gpu(int T_, size_t vram, const Gguf& gg, Pool& pool, HostBufs& hb) : d(new Impl), T(T_), budget(vram) {
  CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost)); CK(cudaStreamCreate(&d->s)); CK(cudaStreamCreate(&d->c)); d->hb = hb;
  d->dv = hb; d->dv.h0 = dev(hb.h0); d->dv.x1 = dev(hb.x1); d->dv.xsum1 = dev(hb.xsum1); d->dv.xs1 = dev(hb.xs1); d->dv.y = dev(hb.y); d->dv.flag = dev(hb.flag);
  std::vector<uint8_t> tmpb(mat_bytes(VOCAB, D)), tmpg(mat_bytes(VOCAB, D));
  auto mat = [&](const std::vector<std::string>& names) {  // 同じ入力を使う行列を縦につなぐ
    int r = 0, c = 0, at = 0; for (auto& n : names) { r += int(gg[n].dims[1]); c = int(gg[n].dims[0]); }
    auto* aux = reinterpret_cast<float*>(tmpg.data() + code_bytes(r, c));
    for (auto& n : names) { const Tensor& t = gg[n]; const int k = int(t.dims[1]); repack(t, tmpb.data(), pool); to_gpu_layout(Mat{tmpb.data(), reinterpret_cast<const float*>(tmpb.data() + code_bytes(k, c)), k, c}, tmpg.data() + code_bytes(at, c), aux + aux_bytes(at, c) / 4, pool); at += k; }
    auto* p = alloc(mat_bytes(r, c)); upload(p, tmpg.data(), mat_bytes(r, c)); return Mat{p, reinterpret_cast<const float*>(p + code_bytes(r, c)), r, c};
  };
  auto vec = [&](const std::string& n) { const Tensor& t = gg[n]; auto* p = alloc(t.dims[0] * 4); upload(p, t.data, t.dims[0] * 4); return reinterpret_cast<float*>(p); };
  auto fl = [&](size_t n) { auto* p = alloc(n * 4); CK(cudaMemset(p, 0, n * 4)); return reinterpret_cast<float*>(p); };
  for (int l = 0; l < N_LAYER; ++l) {
    const std::string b = "blk." + std::to_string(l) + "."; Impl_Attn a{}; a.local = l % 4 != 3; a.cap = a.local ? LOCAL_CAP : GLOBAL_CTX;
    a.qkvg = mat({b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight", b + "attn_gate.weight"}); a.o = mat({b + "attn_output.weight"});
    a.nq = vec(b + "attn_q_norm.weight"); a.nk = vec(b + "attn_k_norm.weight"); a.nattn = vec(b + "attn_norm.weight"); a.npost = vec(b + "post_attention_norm.weight"); a.nffn = vec(b + "ffn_norm.weight"); a.npostf = vec(b + "post_ffw_norm.weight");
    a.K = reinterpret_cast<half*>(fl(size_t(a.cap) * KD / 2)); a.V = reinterpret_cast<half*>(fl(size_t(a.cap) * KD / 2)); d->at.push_back(a);
  }
  d->head = mat({"output.weight"}); d->nout = vec("output_norm.weight");
  d->x = reinterpret_cast<int8_t*>(alloc(FF * T)); d->xsum = fl(78 * T); d->xs = fl(78 * T); d->h = fl(D * T); d->tmp = fl(D * T); d->q = fl((2 * QD + 2 * KD) * T); d->k = d->q + QD * T; d->v = d->k + KD * T; d->gate = d->v + KD * T;
  d->qo = fl(QD * T); d->att = fl(QD * T); d->f = fl(D * T); d->g = fl(size_t(2 * FF) * T); d->u = d->g + size_t(FF) * T; d->p = fl(size_t(FF) * T); d->logits = fl(size_t(VOCAB) * 16);
  d->best = static_cast<float*>(host_alloc_pinned(64 * T * 4)); d->idx = static_cast<int*>(host_alloc_pinned(64 * T * 4));
  // ドラフターは同じ寸法の行列を確保し、同じ量の計算だけを行う(値は使わない)
  auto fake = [&](int r, int c) { auto* p = alloc(mat_bytes(r, c)); CK(cudaMemset(p, 0, mat_bytes(r, c))); d->dr.push_back(Mat{p, reinterpret_cast<const float*>(p + code_bytes(r, c)), r, c}); };
  for (int l = 0; l < 5; ++l) { fake(2 * FF, D); fake(D, FF); fake(QD + 2048, D); fake(D, QD); fake(12800, D); }
  fake(D, 33280);
  d->dx = reinterpret_cast<int8_t*>(alloc(33280 * 16)); CK(cudaMemset(d->dx, 1, 33280 * 16)); d->dsum = fl(130 * 16); d->dxs = fl(130 * 16); d->dout = fl(size_t(2 * FF) * 16);
  for (auto& e : d->copied) CK(cudaEventCreate(&e)); for (auto& e : d->used) CK(cudaEventCreate(&e));
}
void Gpu::draft() {
  for (auto& m : d->dr) matmul(16, m, d->dx, d->dsum, d->dxs, d->dout, d->s);
  matmul(16, d->head, d->dx, d->dsum, d->dxs, d->logits, d->s);
}
void Gpu::begin() { k_copy<<<8, 512, 0, d->s>>>(d->dv.h0, d->h, D * T); CK(cudaGetLastError()); }
void Gpu::attention(int l, int p0, bool host) {
  auto& a = d->at[l]; auto s = d->s; const float* add = l ? (host ? d->dv.y : d->f) : nullptr; const float* wp = l ? d->at[l - 1].npostf : nullptr;
  DISPATCH((k_vec<8><<<T, VB, 0, s>>>(add, wp, d->tmp, d->h, a.nattn, D, d->x, d->xsum, d->xs)), (k_vec<16><<<T, VB, 0, s>>>(add, wp, d->tmp, d->h, a.nattn, D, d->x, d->xsum, d->xs)));
  matmul(T, a.qkvg, d->x, d->xsum, d->xs, d->q, s);
  const int nb = (HEADS + KV_HEADS) * T;
  DISPATCH((k_qkv<8><<<nb, HD, 0, s>>>(d->q, d->k, d->v, a.nq, a.nk, p0, a.local, a.cap, d->qo, a.K, a.V)), (k_qkv<16><<<nb, HD, 0, s>>>(d->q, d->k, d->v, a.nq, a.nk, p0, a.local, a.cap, d->qo, a.K, a.V)));
  DISPATCH((k_attn<8><<<HEADS / NQ * T, 256, 0, s>>>(d->qo, a.K, a.V, d->gate, p0, a.local, a.cap, d->att)), (k_attn<16><<<HEADS / NQ * T, 256, 0, s>>>(d->qo, a.K, a.V, d->gate, p0, a.local, a.cap, d->att)));
  DISPATCH((k_vec<8><<<T, VB, 0, s>>>(nullptr, nullptr, nullptr, d->att, nullptr, QD, d->x, d->xsum, d->xs)), (k_vec<16><<<T, VB, 0, s>>>(nullptr, nullptr, nullptr, d->att, nullptr, QD, d->x, d->xsum, d->xs)));
  matmul(T, a.o, d->x, d->xsum, d->xs, d->f, s);
  DISPATCH((k_vec<8><<<T, VB, 0, s>>>(d->f, a.npost, d->tmp, d->h, a.nffn, D, d->x, d->xsum, d->xs)), (k_vec<16><<<T, VB, 0, s>>>(d->f, a.npost, d->tmp, d->h, a.nffn, D, d->x, d->xsum, d->xs)));
}
void Gpu::ffn(const GpuFfn& f) {
  auto s = d->s; matmul(T, f.gate_up, d->x, d->xsum, d->xs, d->g, s);
  DISPATCH((k_act<8><<<64, 256, 0, s>>>(d->g, d->u, d->p, FF)), (k_act<16><<<64, 256, 0, s>>>(d->g, d->u, d->p, FF)));
  DISPATCH((k_vec<8><<<T, VB, 0, s>>>(nullptr, nullptr, nullptr, d->p, nullptr, FF, d->x, d->xsum, d->xs)), (k_vec<16><<<T, VB, 0, s>>>(nullptr, nullptr, nullptr, d->p, nullptr, FF, d->x, d->xsum, d->xs)));
  matmul(T, f.down, d->x, d->xsum, d->xs, d->f, s);
}
void Gpu::export_x() {
  auto s = d->s; auto& b = d->dv;  // 既に INT8 化した入力を、4 バイト単位で RAM へ書く
  k_copy<<<8, 512, 0, s>>>(reinterpret_cast<float*>(d->x), reinterpret_cast<float*>(b.x1), D * T / 4); k_copy<<<1, 256, 0, s>>>(d->xsum, b.xsum1, 26 * T); k_copy<<<1, 256, 0, s>>>(d->xs, b.xs1, 26 * T);
  k_flag<<<1, 1, 0, s>>>(b.flag, ++flag_value); CK(cudaGetLastError()); cudaStreamQuery(s);
}
void Gpu::finish(bool host, int* am) {
  auto s = d->s; const float* add = host ? d->dv.y : d->f; const float* wp = d->at[N_LAYER - 1].npostf;
  DISPATCH((k_vec<8><<<T, VB, 0, s>>>(add, wp, d->tmp, d->h, d->nout, D, d->x, d->xsum, d->xs)), (k_vec<16><<<T, VB, 0, s>>>(add, wp, d->tmp, d->h, d->nout, D, d->x, d->xsum, d->xs)));
  matmul(T, d->head, d->x, d->xsum, d->xs, d->logits, s);
  DISPATCH((k_argmax<8><<<64 * T, 256, 0, s>>>(d->logits, d->best, d->idx)), (k_argmax<16><<<64 * T, 256, 0, s>>>(d->logits, d->best, d->idx)));
  k_flag<<<1, 1, 0, s>>>(d->dv.flag, ++flag_value); CK(cudaGetLastError()); cudaStreamQuery(s);
  wait_flag();
  for (int t = 0; t < T; ++t) { int b = t; for (int i = 1; i < 64; ++i) if (d->best[i * T + t] > d->best[b]) b = i * T + t; am[t] = d->idx[b]; }
}
void Gpu::setup_stream(const std::vector<const uint8_t*>& l) {
  d->seq = l; if (l.empty()) return;
  for (int i = 0; i < 2; ++i) { d->slot[i] = alloc(FFN_BYTES); CK(cudaMemcpyAsync(d->slot[i], l[i % l.size()], FFN_BYTES, cudaMemcpyHostToDevice, d->c)); CK(cudaEventRecord(d->copied[i], d->c)); }
}
void Gpu::ffn_streamed() {
  const int i = int(d->cur % 2); CK(cudaStreamWaitEvent(d->s, d->copied[i])); ffn(GpuFfn::at(d->slot[i])); CK(cudaEventRecord(d->used[i], d->s)); cudaStreamQuery(d->s);
  CK(cudaStreamWaitEvent(d->c, d->used[i])); CK(cudaMemcpyAsync(d->slot[i], d->seq[(d->cur + 2) % d->seq.size()], FFN_BYTES, cudaMemcpyHostToDevice, d->c)); CK(cudaEventRecord(d->copied[i], d->c)); cudaStreamQuery(d->c);
  ++d->cur; stream_bytes += FFN_BYTES;
}

// GPU だけの処理を 1 つずつ測る。
void Gpu::profile() {
  LARGE_INTEGER f, a, b; QueryPerformanceFrequency(&f);
  auto time = [&](const char* n, double gb, const std::function<void()>& fn) {
    fn(); CK(cudaStreamSynchronize(d->s)); double best = 1e9;
    for (int i = 0; i < 12; ++i) { QueryPerformanceCounter(&a); fn(); CK(cudaStreamSynchronize(d->s)); QueryPerformanceCounter(&b); best = std::min(best, double(b.QuadPart - a.QuadPart) / f.QuadPart); }
    std::printf("  %-26s %7.3f ms", n, best * 1e3); if (gb > 0) std::printf("  %6.1f GB/s", gb / best); std::printf("\n");
  };
  auto gb = [](const Mat& m) { return mat_bytes(m.rows, m.cols) / 1e9; };
  auto& A = d->at[0]; auto& B = d->at[3]; auto s = d->s; double dg = gb(d->head); for (auto& m : d->dr) dg += gb(m);
  time("empty kernel", 0, [&] { k_flag<<<1, 1, 0, s>>>(d->dv.flag, flag_value); });
  const GpuFfn ff = GpuFfn::at(d->slot[0]);
  time("draft (T=16)", dg, [&] { draft(); });
  time("matmul head", gb(d->head), [&] { matmul(T, d->head, d->x, d->xsum, d->xs, d->logits, s); });
  time("matmul gate+up", gb(ff.gate_up), [&] { matmul(T, ff.gate_up, d->x, d->xsum, d->xs, d->g, s); });
  time("matmul down", gb(ff.down), [&] { matmul(T, ff.down, d->x, d->xsum, d->xs, d->f, s); });
  time("ffn, whole", FFN_BYTES / 1e9, [&] { ffn(ff); });
  time("matmul q+k+v+gate", gb(A.qkvg), [&] { matmul(T, A.qkvg, d->x, d->xsum, d->xs, d->q, s); });
  time("matmul attn_o", gb(A.o), [&] { matmul(T, A.o, d->x, d->xsum, d->xs, d->f, s); });
  time("k_attn", 0, [&] { if (T == 8) k_attn<8><<<HEADS / NQ * T, 256, 0, s>>>(d->qo, A.K, A.V, d->gate, 2000, true, A.cap, d->att); else k_attn<16><<<HEADS / NQ * T, 256, 0, s>>>(d->qo, A.K, A.V, d->gate, 2000, true, A.cap, d->att); });
  time("vec (norm+residual+int8)", 0, [&] { if (T == 8) k_vec<8><<<T, VB, 0, s>>>(d->f, A.npost, d->tmp, d->h, A.nffn, D, d->x, d->xsum, d->xs); else k_vec<16><<<T, VB, 0, s>>>(d->f, A.npost, d->tmp, d->h, A.nffn, D, d->x, d->xsum, d->xs); });
  time("attention local, whole", gb(A.qkvg) + gb(A.o), [&] { attention(1, 2000, false); });
  time("attention global, whole", gb(B.qkvg) + gb(B.o), [&] { attention(3, 2000, false); });
  time("export", 0, [&] { export_x(); });
}

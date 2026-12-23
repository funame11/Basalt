#include "igpu.hpp"

#include "host.hpp"

#include <CL/cl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <immintrin.h>
#ifdef _WIN32
#  include <windows.h>
#endif

namespace densil {
namespace {

// N はまとめて計算するトークン数。計算の順序は docs/NUMERICS.md で決めている。
// dot_4x8packed_us_int は、符号なし 8 ビットと符号付き 8 ビットの 4 組の内積
// (OpenCL C 3.0 の 6.15.3。符号の向きは起動時の照合で確かめる)。
const char* SOURCE = R"(
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#pragma OPENCL FP_CONTRACT OFF
#define DOT(a, b) (dot_4x8packed_us_int(a.s0, b.s0) + dot_4x8packed_us_int(a.s1, b.s1) + dot_4x8packed_us_int(a.s2, b.s2) + dot_4x8packed_us_int(a.s3, b.s3))
#define DOTS(a, b) (dot_4x8packed_ss_int(a.s0, b.s0) + dot_4x8packed_ss_int(a.s1, b.s1) + dot_4x8packed_ss_int(a.s2, b.s2) + dot_4x8packed_ss_int(a.s3, b.s3))
__attribute__((intel_reqd_sub_group_size(16))) __kernel void matmul(__global const uchar* w, ulong offset, int rows, int G,
    __global const uint4* x, __global const float* xsum, __global const float* xs, int T, int t0, int valid, __global float* out) {
  size_t r = get_global_id(0), n = (size_t)rows * G;
  __global const uint4* p = (__global const uint4*)(w + offset) + r * G * 8;
  __global const half* aux = (__global const half*)(w + offset + n * 128) + r * G * 2;
  __global const uchar* mul = w + offset + n * 132 + r * G;
  float acc[N];
  for (int j = 0; j < N; j++) acc[j] = 0;
  for (int g = 0; g < G; g++) {
    int s[N];
    for (int j = 0; j < N; j++) s[j] = 0;
    for (int u = 0; u < 8; u++) {
      uint4 v = p[g * 8 + u], l = v & 0x0F0F0F0Fu, h = (v >> 4) & 0x0F0F0F0Fu;
      __attribute__((opencl_unroll_hint(N))) for (int j = 0; j < N; j++) {
        uint4 y = x[((g * 8 + u) * 2) * N + j], z = x[((g * 8 + u) * 2 + 1) * N + j];
        s[j] += DOT(l, y) + DOT(h, z);
      }
    }
    float2 c = vload_half2(g, aux);
    float m = c.y * (float)mul[g];
    for (int j = 0; j < valid; j++) {
      acc[j] = fma((float)s[j] * xs[g * T + t0 + j], c.x, acc[j]);
      acc[j] = fma(-xsum[g * T + t0 + j], m, acc[j]);
    }
  }
  for (int j = 0; j < valid; j++) out[r * T + t0 + j] = acc[j];
}
// ggml と同じ並びの Q4_K。1 群は、係数 16 バイトと符号 128 バイト。sub は 32 要素ごとの和 [群][トークン][8]
__attribute__((intel_reqd_sub_group_size(16))) __kernel void matmul_q4k(__global const uchar* w, ulong offset, int rows, int G,
    __global const uint4* x, __global const int* sub, __global const float* xs, int T, int t0, int valid, __global float* out) {
  size_t r = get_global_id(0);
  __global const uint4* p = (__global const uint4*)(w + offset) + r * G * 9;
  float acc[N];
  for (int j = 0; j < N; j++) acc[j] = 0;
  for (int g = 0; g < G; g++, p += 9) {
    uint4 c = p[0];
    int8 ls = convert_int8(as_uchar8((uint2)(c.y & 0x3F3F3F3Fu, (c.w & 0x0F0F0F0Fu) | ((c.y >> 2) & 0x30303030u))));
    int8 lm = convert_int8(as_uchar8((uint2)(c.z & 0x3F3F3F3Fu, ((c.w >> 4) & 0x0F0F0F0Fu) | ((c.z >> 2) & 0x30303030u))));
    int a[8];
    vstore8(ls, 0, a);
    int s[N];
    for (int j = 0; j < N; j++) s[j] = 0;
    __attribute__((opencl_unroll_hint(8))) for (int u = 0; u < 8; u++) {
      uint4 v = p[1 + u], l = v & 0x0F0F0F0Fu, h = (v >> 4) & 0x0F0F0F0Fu;
      int sl = a[u / 2 * 2], sh = a[u / 2 * 2 + 1];
      __attribute__((opencl_unroll_hint(N))) for (int j = 0; j < N; j++) {
        uint4 y = x[((g * 8 + u) * 2) * N + j], z = x[((g * 8 + u) * 2 + 1) * N + j];
        s[j] += sl * DOT(l, y) + sh * DOT(h, z);
      }
    }
    float2 d = vload_half2(0, (__global const half*)p);
    for (int j = 0; j < valid; j++) {
      int8 m8 = lm * vload8(g * T + t0 + j, sub);
      int4 m4 = m8.lo + m8.hi;
      int m = m4.x + m4.y + m4.z + m4.w;
      float f = xs[g * T + t0 + j];
      acc[j] = fma((float)s[j] * f, d.x, acc[j]);
      acc[j] = fma(-((float)m * f), d.y, acc[j]);
    }
  }
  for (int j = 0; j < valid; j++) out[r * T + t0 + j] = acc[j];
}
// 値 1 つに 1 バイトの共通形式。1 群は {d, 係数 16 バイト, 値 256 バイト} で、4 バイト境界から始まる
__attribute__((intel_reqd_sub_group_size(16))) __kernel void matmul_w8(__global const uchar* w, ulong offset, int rows, int G,
    __global const uint4* x, __global const int* unused, __global const float* xs, int T, int t0, int valid, __global float* out) {
  size_t r = get_global_id(0);
  __global const uint* p = (__global const uint*)(w + offset) + r * G * 69;
  float acc[N];
  for (int j = 0; j < N; j++) acc[j] = 0;
  for (int g = 0; g < G; g++, p += 69) {
    int c[16];
    vstore16(convert_int16(as_char16(vload4(0, p + 1))), 0, c);
    int s[N];
    for (int j = 0; j < N; j++) s[j] = 0;
    __attribute__((opencl_unroll_hint(16))) for (int u = 0; u < 16; u++) {
      int e = (u >> 2) * 4 + (u & 1) * 2 + ((u >> 1) & 1);
      uint4 v = vload4(e, p + 5);
      __attribute__((opencl_unroll_hint(N))) for (int j = 0; j < N; j++) {
        uint4 y = x[(g * 16 + u) * N + j];
        s[j] += c[e] * DOTS(v, y);
      }
    }
    float d = as_float(p[0]);
    for (int j = 0; j < valid; j++) acc[j] = fma((float)s[j] * xs[g * T + t0 + j], d, acc[j]);
  }
  for (int j = 0; j < valid; j++) out[r * T + t0 + j] = acc[j];
}
// [群][トークン][256] を [群][16 要素 x 16][トークン] へ並べ替える。同時に使う値が連続し、キャッシュを無駄なく使える
__kernel void arrange(__global const uint4* x, __global uint4* o, int T, int t0, int valid) {
  size_t i = get_global_id(0), g = i / N / 16;
  int j = i % N, e = i / N % 16, u = (e >> 2) * 2 + (e & 1), h = (e >> 1) & 1;
  o[((g * 8 + u) * 2 + h) * N + j] = j < valid ? x[(g * T + t0 + j) * 16 + e] : (uint4)(0);
}
)";

void check(cl_int e, const char* what) {
  if (e) fail(DENSIL_DEVICE, std::string(tr("integrated GPU: ", "内蔵 GPU: ")) + what + tr(" returned error ", " がエラー ") + std::to_string(e) + tr("", " を返しました"));
}
#define CL(x) check((x), #x)

template <class T>
void arg(cl_kernel k, cl_uint i, const T& v) {
  CL(clSetKernelArg(k, i, sizeof v, &v));
}

}  // namespace

struct Igpu::Impl {
  std::string name;
  cl_context ctx = nullptr;
  cl_command_queue q = nullptr;
  cl_program program[5]{};
  cl_kernel matmul[5]{}, matmul_q4k[5]{}, matmul_w8[5]{}, arrange[5]{};
  struct Buf {
    cl_mem mem;
    size_t size;
    void* map;  // CPU が使える間だけ、その位置
  };
  std::vector<Buf> bufs;

  // CPU と内蔵 GPU は同じメモリを使うが、キャッシュは別なので、受け渡しのたびに map と unmap で整合を取る。
  // これを省いて、カーネルが書く旗だけで完了を知ると、結果の一部が古い値に見えることがある(実測)。
  void to_cpu(int id, cl_event* done = nullptr) {
    Buf& b = bufs[size_t(id)];
    if (b.map) return;
    cl_int e;
    b.map = clEnqueueMapBuffer(q, b.mem, CL_FALSE, CL_MAP_READ | CL_MAP_WRITE, 0, b.size, 0, nullptr, done, &e);
    CL(e);
  }
  void to_igpu(int id) {
    Buf& b = bufs[size_t(id)];
    if (b.map) CL(clEnqueueUnmapMemObject(q, b.mem, b.map, 0, nullptr, nullptr));
    b.map = nullptr;
  }
  cl_mem x = nullptr;
  cl_event last = nullptr;  // 投入した計算がすべて終わり、結果を CPU から読める印

  ~Impl() {
    if (q) clFinish(q);
    if (last) clReleaseEvent(last);
    for (int i = 0; i < 5; ++i) {
      if (matmul[i]) clReleaseKernel(matmul[i]);
      if (matmul_q4k[i]) clReleaseKernel(matmul_q4k[i]);
      if (matmul_w8[i]) clReleaseKernel(matmul_w8[i]);
      if (arrange[i]) clReleaseKernel(arrange[i]);
      if (program[i]) clReleaseProgram(program[i]);
    }
    if (x) clReleaseMemObject(x);
    for (const Buf& b : bufs) clReleaseMemObject(b.mem);
    if (q) clReleaseCommandQueue(q);
    if (ctx) clReleaseContext(ctx);
  }
};

Igpu::Igpu(std::unique_ptr<Impl> p) : d(std::move(p)) {}
Igpu::~Igpu() = default;
const std::string& Igpu::name() const { return d->name; }

static cl_device_id find(std::string& why) {
#ifdef _WIN32
  // OpenCL.dll は遅延読み込みにしてあるので、ない PC でも起動できる
  if (!LoadLibraryExA("OpenCL.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
    why = tr("OpenCL is not available", "OpenCL がありません");
    return nullptr;
  }
#endif
  std::array<cl_platform_id, 8> ps{};
  cl_uint n = 0;
  if (clGetPlatformIDs(8, ps.data(), &n)) n = 0;
  for (cl_uint i = 0; i < std::min(n, 8u); ++i) {
    char vendor[256]{};
    clGetPlatformInfo(ps[i], CL_PLATFORM_VENDOR, sizeof vendor - 1, vendor, nullptr);
    cl_device_id dev = nullptr;
    if (std::strstr(vendor, "Intel") && !clGetDeviceIDs(ps[i], CL_DEVICE_TYPE_GPU, 1, &dev, nullptr)) return dev;
  }
  why = tr("no Intel integrated GPU was found", "Intel の内蔵 GPU が見つかりません");
  return nullptr;
}

std::unique_ptr<Igpu> Igpu::open(size_t max_cols, std::string& why) {
  cl_device_id dev = find(why);
  if (!dev) return nullptr;
  auto p = std::make_unique<Impl>();
  char name[256]{};
  clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name - 1, name, nullptr);
  p->name = name;
  cl_bool unified = CL_FALSE;
  clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof unified, &unified, nullptr);
  cl_device_fp_config fp = 0;
  clGetDeviceInfo(dev, CL_DEVICE_SINGLE_FP_CONFIG, sizeof fp, &fp, nullptr);
  constexpr cl_device_fp_config need = CL_FP_ROUND_TO_NEAREST | CL_FP_FMA | CL_FP_DENORM;
  if (!unified) return why = p->name + tr(" does not share RAM", " は RAM を共有しません"), nullptr;
  if ((fp & need) != need) return why = p->name + tr(" does not support the required rounding", " は必要な丸めに対応していません"), nullptr;
  try {
    cl_int e;
    p->ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e);
    CL(e);
    p->q = clCreateCommandQueueWithProperties(p->ctx, dev, nullptr, &e);
    CL(e);
    for (int i = 0; i < 5; ++i) {
      p->program[i] = clCreateProgramWithSource(p->ctx, 1, &SOURCE, nullptr, &e);
      CL(e);
      const std::string o = "-cl-std=CL3.0 -DN=" + std::to_string(1 << i);
      if (clBuildProgram(p->program[i], 1, &dev, o.c_str(), nullptr, nullptr)) {
        std::string log(4096, 0);
        clGetProgramBuildInfo(p->program[i], dev, CL_PROGRAM_BUILD_LOG, log.size() - 1, log.data(), nullptr);
        return why = p->name + tr(": could not build the program: ", " のプログラムを作れません: ") + log.c_str(), nullptr;
      }
      p->matmul[i] = clCreateKernel(p->program[i], "matmul", &e);
      CL(e);
      p->matmul_q4k[i] = clCreateKernel(p->program[i], "matmul_q4k", &e);
      CL(e);
      p->matmul_w8[i] = clCreateKernel(p->program[i], "matmul_w8", &e);
      CL(e);
      p->arrange[i] = clCreateKernel(p->program[i], "arrange", &e);
      CL(e);
    }
    p->x = clCreateBuffer(p->ctx, CL_MEM_READ_WRITE, max_cols * 16, nullptr, &e);
    CL(e);
    return std::unique_ptr<Igpu>(new Igpu(std::move(p)));
  } catch (const Error& e) {
    return why = e.what, nullptr;
  }
}

int Igpu::share(void* p, size_t n) {
  cl_int e;
  const cl_mem m = clCreateBuffer(d->ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, pages(n), p, &e);
  CL(e);
  d->bufs.push_back({m, pages(n), nullptr});
  d->to_cpu(int(d->bufs.size()) - 1);
  return int(d->bufs.size()) - 1;
}

void Igpu::submit(const Input& in, const std::vector<Rows>& work) {
  const auto inputs = [&](auto f) {
    for (int id : {in.sum, in.sub, in.scale, in.q})
      if (id >= 0) f(id);
  };
  inputs([&](int id) { d->to_igpu(id); });
  for (const Rows& w : work) d->to_igpu(w.weights), d->to_igpu(w.out);
  for (int t = 0; t < in.T; t += 16) {
    const cl_int valid = std::min(16, in.T - t);
    const int i = std::countr_zero(std::bit_ceil(unsigned(valid)));
    cl_kernel k = d->arrange[i];
    arg(k, 0, d->bufs[in.q].mem), arg(k, 1, d->x), arg(k, 2, in.T), arg(k, 3, t), arg(k, 4, valid);
    const size_t items = size_t(in.groups) * 16 << i;
    CL(clEnqueueNDRangeKernel(d->q, k, 1, nullptr, &items, nullptr, 0, nullptr, nullptr));
    for (const Rows& w : work) {
      if (w.first >= w.rows) continue;
      k = (w.enc == Enc::Int4 ? d->matmul : w.enc == Enc::Q4K ? d->matmul_q4k : d->matmul_w8)[i];
      const int sums = uses_sum(w.enc) ? in.sum : uses_sub(w.enc) ? in.sub : in.scale;
      arg(k, 0, d->bufs[w.weights].mem), arg(k, 1, cl_ulong(w.offset)), arg(k, 2, w.rows), arg(k, 3, in.groups), arg(k, 4, d->x);
      arg(k, 5, d->bufs[sums].mem), arg(k, 6, d->bufs[in.scale].mem), arg(k, 7, in.T), arg(k, 8, t), arg(k, 9, valid), arg(k, 10, d->bufs[w.out].mem);
      const size_t first = size_t(w.first), count = size_t(w.rows - w.first), local = 64;
      CL(clEnqueueNDRangeKernel(d->q, k, 1, &first, &count, &local, 0, nullptr, nullptr));
    }
  }
  if (d->last) clReleaseEvent(d->last);
  d->last = nullptr;
  for (const Rows& w : work) d->to_cpu(w.out);
  inputs([&](int id) { d->to_cpu(id, id == in.q ? &d->last : nullptr); });
  CL(clFlush(d->q));
}

bool Igpu::done() const {
  cl_int s = 0;
  CL(clGetEventInfo(d->last, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof s, &s, nullptr));
  if (s < 0) check(s, tr("computation", "計算"));
  return s == CL_COMPLETE;
}
void Igpu::wait() const {
  const auto t = Clock::now();
  while (!done()) {
    for (int i = 0; i < 16; ++i) _mm_pause();
    if (ns(t, Clock::now()) > 10'000'000'000ull) fail(DENSIL_DEVICE, tr("the integrated GPU has not responded for 10 seconds", "内蔵 GPU が 10 秒間応答しません"));
  }
  std::atomic_thread_fence(std::memory_order_acquire);
}

}  // namespace densil

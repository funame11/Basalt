#include "igpu.hpp"

#include "host.hpp"

#include <CL/cl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <future>
#include <immintrin.h>
#include <map>
#ifdef _WIN32
#  include <windows.h>
#endif

namespace densil {
namespace {

// N はまとめて計算するトークン数、KIND は作るカーネル。計算の順序は docs/NUMERICS.md で決めている。
// dot_4x8packed_us_int は、符号なし 8 ビットと符号付き 8 ビットの 4 組の内積
// (OpenCL C 3.0 の 6.15.3。符号の向きは起動時の照合で確かめる)。
const char* SOURCE = R"(
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#pragma OPENCL FP_CONTRACT OFF
#define DOT(a, b) (dot_4x8packed_us_int(a.s0, b.s0) + dot_4x8packed_us_int(a.s1, b.s1) + dot_4x8packed_us_int(a.s2, b.s2) + dot_4x8packed_us_int(a.s3, b.s3))
#define DOTS(a, b) (dot_4x8packed_ss_int(a.s0, b.s0) + dot_4x8packed_ss_int(a.s1, b.s1) + dot_4x8packed_ss_int(a.s2, b.s2) + dot_4x8packed_ss_int(a.s3, b.s3))
// 4 ビットの小数の番号を、2 倍した値に 12 を足したものに直す
uint4 FP4(uint4 x) {
  uint4 a = x & 0x01010101u, b = (x >> 1) & 0x01010101u, c = (x >> 2) & 0x01010101u, s = ((x >> 3) & 0x01010101u) * 255u;
  uint4 v = (a & ~c) | (((b & ~c) | (a & c & ~b)) << 1) | ((c & (a | ~b)) << 2) | ((b & c) << 3);
  return 0x0C0C0C0Cu + v - ((v & s) << 1);
}
#if KIND == 0
__attribute__((intel_reqd_sub_group_size(16))) __kernel void matmul(__global const uchar* w, ulong offset, int rows, int G,
    __global const uint4* x, __global const float* xsum, __global const float* xs, int T, int t0, int valid, __global float* out, float factor) {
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
  for (int j = 0; j < valid; j++) out[r * T + t0 + j] = acc[j] * factor;
}
#elif KIND == 1
// ggml と同じ並びの Q4_K。1 群は、係数 16 バイトと符号 128 バイト。sub は 32 要素ごとの和 [群][トークン][8]
__attribute__((intel_reqd_sub_group_size(16))) __kernel void matmul(__global const uchar* w, ulong offset, int rows, int G,
    __global const uint4* x, __global const int* sub, __global const float* xs, int T, int t0, int valid, __global float* out, float factor) {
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
  for (int j = 0; j < valid; j++) out[r * T + t0 + j] = acc[j] * factor;
}
#elif KIND == 2
// 開いた並び(common.hpp の Form)。NIBBLES は 4 ビットの番号か、
// FLOATS は 32 要素ごとに単精度の係数を持つか、MIN は下限があるか、LOW は 32 要素ごとに足す値があるか、
// TREE は 16 要素ごとに半精度の係数を持ち、群の中を木の形で足すか。
// VALUE(x) は、4 個の番号を 0 以上 128 未満の 4 つの値に直す。それから OFFSET を引いたものが重みになる(common.hpp の level)。
#if NIBBLES
#define SIGNED(u) ((((u) | 0x80808080u) - OFFSET * 0x01010101u) ^ 0x80808080u)
#define LOAD0(m, q) uint4 raw = data[(m) * 2 + (q)], v0 = LEVEL(raw), v1 = LEVEL(raw >> 4)
#if TABLE
// common.hpp の IQ4_OPENED。表を引くより 3 倍速い
uint4 LEVEL(uint4 x) {
  uint4 a = (x & 0x01010101u) * 255u, b = ((x >> 1) & 0x01010101u) * 255u, c = ((x >> 2) & 0x01010101u) * 255u, d = ((x >> 3) & 0x01010101u) * 255u;
  uint4 e = c & d;
  return 0xBFBFBFBFu ^ (b & 0x70707070u) ^ (c & 0x62626262u) ^ (d & 0xBEBEBEBEu) ^ (e & 0x26262626u) ^
         (a & (0x99999999u ^ (c & 0x5D5D5D5Du) ^ (b & (0xBCBCBCBCu ^ (c & 0xD8D8D8D8u) ^ (d & 0xA2A2A2A2u) ^ (e & 0x6E6E6E6Eu)))));
}
#else
uint4 LEVEL(uint4 raw) {
  uint4 x = raw & 0x0F0F0F0Fu;
  return SIGNED(VALUE);
}
#endif
#else
#define LOAD0(m, q) uint4 v0 = data[(m) * 4 + (q)], v1 = data[(m) * 4 + (q) + 2]
#endif
__attribute__((intel_reqd_sub_group_size(16))) __kernel void matmul(__global const uchar* w, ulong offset, int rows, int G,
    __global const uint4* x, __global const short* pairs, __global const float* xs, int T, int t0, int valid, __global float* out, float factor) {
  size_t r = get_global_id(0);
  const int head = FLOATS ? 0 : MIN ? 2 : 1, units = head + (NIBBLES ? 8 : 16), coefs = LOW ? 16 : FLOATS ? 8 : MIN ? 2 : 1;
  __global const uint4* data = (__global const uint4*)(w + offset) + r * G * units;
  __global const uint* p = (__global const uint*)(w + offset + (size_t)rows * G * units * 16) + r * G * coefs;
  float4 ahead = 0;  // 先に読んだ、続く 4 群の d
  int left = 0;
  float acc[N];
  for (int j = 0; j < N; j++) acc[j] = 0;
  for (int g = 0; g < G; g++, data += units - head, p += coefs) {
#if TREE
    float4 d16[4];
    for (int m = 0; m < 4; m++) d16[m] = vload_half4(m, (__global const half*)p);
    float tree[3][N];
#elif FLOATS
    float8 d = as_float8(vload8(0, p));
#if LOW
    float8 low = as_float8(vload8(1, p));
#endif
#elif MIN
    float2 d = as_float2(vload2(0, p));
#else
    if (left == 0 && g + 4 <= G) ahead = as_float4(vload4(0, p)), left = 4;
    float d = left ? ahead.x : as_float(p[0]);
    if (left) ahead = ahead.yzww, left--;
#endif
#if !FLOATS
    short c[16];  // 16 ビットなら、掛け算が 1 命令で済む
    vstore16(convert_short16(as_char16(*data++)), 0, c);
    int s[N];
    for (int j = 0; j < N; j++) s[j] = 0;
#endif
#if MIN
    int8 low;
    int t[N];
    int16 low16 = convert_int16(as_char16(*data++));
    for (int j = 0; j < N; j++) {
      int16 a = low16 * convert_int16(vload16(g * N + j, pairs));
      low = a.lo + a.hi;
      int4 b = low.lo + low.hi;
      t[j] = b.x + b.y + b.z + b.w;
    }
#endif
    __attribute__((opencl_unroll_hint(4))) for (int m = 0; m < 4; m++) {
#if TREE
      float t[N];
      int a[2][N], b[2][N];
#elif FLOATS
      int a[N], b[N];
      for (int j = 0; j < N; j++) a[j] = b[j] = 0;
#endif
      __attribute__((opencl_unroll_hint(2))) for (int q = 0; q < 2; q++) {
        LOAD0(m, q);
        __attribute__((opencl_unroll_hint(N))) for (int j = 0; j < N; j++) {
          uint4 y = x[((g * 8 + m * 2 + q) * 2) * N + j], z = x[((g * 8 + m * 2 + q) * 2 + 1) * N + j];
#if TREE
          a[q][j] = DOTS(v0, y), b[q][j] = DOTS(v1, z);
#elif FLOATS
          a[j] += DOTS(v0, y), b[j] += DOTS(v1, z);
#else
          s[j] += c[m * 4 + q] * DOTS(v0, y) + c[m * 4 + q + 2] * DOTS(v1, z);
#endif
        }
      }
#if TREE
      for (int j = 0; j < N; j++) {
        float4 d = d16[m];
        t[j] = fma((float)a[1][j], d.y, (float)a[0][j] * d.x) + fma((float)b[1][j], d.w, (float)b[0][j] * d.z);
        if (m == 1) t[j] = tree[0][j] + t[j];
        if (m == 3) t[j] = tree[1][j] + (tree[2][j] + t[j]);
        tree[m == 3 ? 0 : m == 2 ? 2 : m][j] = t[j];
      }
#elif FLOATS
      float d0 = m == 0 ? d.s0 : m == 1 ? d.s2 : m == 2 ? d.s4 : d.s6, d1 = m == 0 ? d.s1 : m == 1 ? d.s3 : m == 2 ? d.s5 : d.s7;
      for (int j = 0; j < valid; j++) {
        float f = xs[g * T + t0 + j];
#if LOW
        __global const short* z = pairs + (g * N + j) * 16 + m * 4;
        float l0 = m == 0 ? low.s0 : m == 1 ? low.s2 : m == 2 ? low.s4 : low.s6, l1 = m == 0 ? low.s1 : m == 1 ? low.s3 : m == 2 ? low.s5 : low.s7;
        acc[j] = fma((float)(z[0] + z[1]) * f, l0, fma((float)a[j] * f, d0, acc[j]));
        acc[j] = fma((float)(z[2] + z[3]) * f, l1, fma((float)b[j] * f, d1, acc[j]));
#else
        acc[j] = fma((float)b[j] * f, d1, fma((float)a[j] * f, d0, acc[j]));
#endif
      }
#endif
    }
#if TREE
    for (int j = 0; j < valid; j++) acc[j] = fma(tree[0][j], xs[g * T + t0 + j], acc[j]);
#elif MIN
    for (int j = 0; j < valid; j++) {
      float f = xs[g * T + t0 + j];
      acc[j] = fma(-((float)t[j] * f), d.y, fma((float)s[j] * f, d.x, acc[j]));
    }
#elif !FLOATS
    for (int j = 0; j < valid; j++) acc[j] = fma((float)s[j] * xs[g * T + t0 + j], d, acc[j]);
#endif
  }
  for (int j = 0; j < valid; j++) out[r * T + t0 + j] = acc[j] * factor;
}
#else
// [群][トークン][256] を [群][16 要素 x 16][トークン] へ並べ替える。同時に使う値が連続し、キャッシュを無駄なく使える。
// pairs は、下限のある形式で使う 16 要素ごとの和 [群][トークン][16]
__kernel void arrange(__global const uint4* x, __global uint4* o, __global short* pairs, int T, int t0, int valid) {
  size_t i = get_global_id(0), g = i / N / 16;
  int j = i % N, e = i / N % 16, u = (e >> 2) * 2 + (e & 1), h = (e >> 1) & 1;
  uint4 v = j < valid ? x[(g * T + t0 + j) * 16 + e] : (uint4)(0), one = (uint4)(0x01010101u);
  o[((g * 8 + u) * 2 + h) * N + j] = v;
  pairs[(g * N + j) * 16 + e] = (short)DOTS(one, v);
}
#endif
)";

void check(cl_int e, const char* what) {
  if (e) fail(DENSIL_DEVICE, std::string(tr("integrated GPU: ", "内蔵 GPU: ")) + what + tr(" returned error ", " がエラー ") + std::to_string(e) + tr("", " を返しました"));
}
#define CL(x) check((x), #x)

template <class T>
void arg(cl_kernel k, cl_uint i, const T& v) {
  CL(clSetKernelArg(k, i, sizeof v, &v));
}

// 形式ごとの、カーネルの作り方。
std::string options(Enc e) {
  if (e == Enc::Int4) return "-DKIND=0";
  if (e == Enc::Q4K) return "-DKIND=1";
  const Form f = form(e);
  std::string s = "-DKIND=2 -DNIBBLES=" + std::to_string(nibbles(f)) + " -DFLOATS=" + std::to_string(many_floats(f)) + " -DMIN=" + std::to_string(has_min(f));
  s += " -DLOW=" + std::to_string(has_low(f)) + " -DTREE=" + std::to_string(f == Form::F4Half);
  if (!nibbles(f)) return s;
  // 番号の 4 つ組から値への式。どの値も 1 バイトに収まり、桁が隣にあふれない
  const auto value = [&](const char* v, int offset) { return s + " -DTABLE=0 -DVALUE=" + v + " -DOFFSET=" + std::to_string(offset) + "u"; };
  switch (original(e)) {
    case Enc::Iq1S:
    case Enc::Iq1M: return value("(((x&0x03030303u)<<3)|((x>>1)&0x02020202u))", 9);
    case Enc::Iq2Xxs:
    case Enc::Iq2Xs:
    case Enc::Iq2S: return value("((x&0x07070707u)*17u+((x>>3)&0x01010101u))", 43);
    case Enc::Iq3Xxs: return value("((x<<3)+((((x+0x01010101u)>>4)&0x01010101u)+(((x+0x0F0F0F0Fu)>>4)&0x01010101u))*2u)", 62);
    case Enc::Iq3S: return value("(x<<1)", 15);
    case Enc::Q3K: return value("x", 4);
    case Enc::Q20: return value("x", 1);
    case Enc::Q41:
    case Enc::Q2K: return value("x", 0);
    case Enc::Q40: return value("x", 8);
    // 番号の下の 3 ビットを ±(0、1、2、3、4、6、8、12) + 12 に直す。FP4 は SOURCE の先頭にある
    case Enc::Mxfp4:
    case Enc::Nvfp4: return value("FP4(x)", 12);
    default: return s + " -DTABLE=1";
  }
}

}  // namespace

struct Igpu::Impl {
  std::string name;
  cl_context ctx = nullptr;
  cl_command_queue q = nullptr;
  cl_device_id dev = nullptr;
  // まとめて計算するトークン数 1、2、4、8、16 のそれぞれのカーネル。matmul は作り方(options)ごとに持つ
  using Kernels = std::array<cl_kernel, 5>;
  std::map<std::string, Kernels> matmul;
  Kernels arrange{};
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
  cl_mem x = nullptr, pairs = nullptr;  // arrange の結果
  cl_event last = nullptr;  // 投入した計算がすべて終わり、結果を CPU から読める印

  ~Impl() {
    if (q) clFinish(q);
    if (last) clReleaseEvent(last);
    matmul["arrange"] = arrange;
    for (const auto& [_, ks] : matmul)
      for (cl_kernel k : ks)
        if (k) clReleaseKernel(k);
    if (x) clReleaseMemObject(x);
    if (pairs) clReleaseMemObject(pairs);
    for (const Buf& b : bufs) clReleaseMemObject(b.mem);
    if (q) clReleaseCommandQueue(q);
    if (ctx) clReleaseContext(ctx);
  }

  // 初回は 1 つ 0.5 秒ほどかかるので、並行して作る。2 回目からはドライバーが覚えている。
  Kernels build(const std::string& how, const char* kernel) {
    const auto one = [&](int i) {
      cl_int e;
      cl_program p = clCreateProgramWithSource(ctx, 1, &SOURCE, nullptr, &e);
      CL(e);
      const std::string o = "-cl-std=CL3.0 " + how + " -DN=" + std::to_string(1 << i);
      if (clBuildProgram(p, 1, &dev, o.c_str(), nullptr, nullptr)) {
        std::string log(4096, 0);
        clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, log.size() - 1, log.data(), nullptr);
        clReleaseProgram(p);
        fail(DENSIL_UNSUPPORTED, name + tr(": could not build the program: ", " のプログラムを作れません: ") + log.c_str());
      }
      cl_kernel k = clCreateKernel(p, kernel, &e);
      clReleaseProgram(p);  // カーネルが使っている間は残る
      CL(e);
      return k;
    };
    std::array<std::future<cl_kernel>, 5> f;
    for (int i = 0; i < 5; ++i) f[i] = std::async(std::launch::async, one, i);
    Kernels ks{};
    std::exception_ptr error;
    for (int i = 0; i < 5; ++i) try {
        ks[i] = f[i].get();
      } catch (...) {
        error = std::current_exception();
      }
    if (!error) return ks;
    for (cl_kernel k : ks)
      if (k) clReleaseKernel(k);
    std::rethrow_exception(error);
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
  p->name = name, p->dev = dev;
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
    p->arrange = p->build("-DKIND=3", "arrange");
    p->x = clCreateBuffer(p->ctx, CL_MEM_READ_WRITE, max_cols * 16, nullptr, &e);
    CL(e);
    p->pairs = clCreateBuffer(p->ctx, CL_MEM_READ_WRITE, max_cols * 2, nullptr, &e);
    CL(e);
    return std::unique_ptr<Igpu>(new Igpu(std::move(p)));
  } catch (const Error& e) {
    return why = e.what, nullptr;
  }
}

bool Igpu::prepare(Enc e) {
  if (e == Enc::F16 || e == Enc::Bf16) return false;
  const std::string how = options(e);
  if (!d->matmul.contains(how)) d->matmul[how] = d->build(how, "matmul");
  return true;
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
    arg(k, 0, d->bufs[in.q].mem), arg(k, 1, d->x), arg(k, 2, d->pairs), arg(k, 3, in.T), arg(k, 4, t), arg(k, 5, valid);
    const size_t items = size_t(in.groups) * 16 << i;
    CL(clEnqueueNDRangeKernel(d->q, k, 1, nullptr, &items, nullptr, 0, nullptr, nullptr));
    for (const Rows& w : work) {
      if (w.first >= w.rows) continue;
      k = d->matmul.at(options(w.enc))[i];
      const cl_mem sums = uses_sum(w.enc) ? d->bufs[in.sum].mem : uses_sub(w.enc) ? d->bufs[in.sub].mem : d->pairs;
      arg(k, 0, d->bufs[w.weights].mem), arg(k, 1, cl_ulong(w.offset)), arg(k, 2, w.rows), arg(k, 3, in.groups), arg(k, 4, d->x);
      arg(k, 5, sums), arg(k, 6, d->bufs[in.scale].mem), arg(k, 7, in.T), arg(k, 8, t), arg(k, 9, valid), arg(k, 10, d->bufs[w.out].mem), arg(k, 11, w.factor);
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

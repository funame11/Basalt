#include "proto.hpp"
#include <CL/cl.h>
#include <malloc.h>
#include <cstdio>
#include <cstring>

static const char* SRC = R"(
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable
#define DOT(a,b) (dot_4x8packed_us_int(a.s0,b.s0)+dot_4x8packed_us_int(a.s1,b.s1)+dot_4x8packed_us_int(a.s2,b.s2)+dot_4x8packed_us_int(a.s3,b.s3))
__attribute__((intel_reqd_sub_group_size(16))) __kernel void mm(__global const uchar* blob, ulong co, ulong ao, int G,
    __global const uint4* x, __global const float* xsum, __global const float* xs, __global float* out) {
  size_t r = get_global_id(0); float acc[T]; for (int j = 0; j < T; j++) acc[j] = 0;
  __global const uint4* p = (__global const uint4*)(blob + co) + r * G * 8;
  __global const float2* aux = (__global const float2*)(blob + ao) + r * G;
  for (int g = 0; g < G; g++) {
    int a[T]; for (int j = 0; j < T; j++) a[j] = 0;
    for (int u = 0; u < 8; u++) {
      uint4 v = p[g * 8 + u], l = v & 0x0F0F0F0Fu, h = (v >> 4) & 0x0F0F0F0Fu; 
      __attribute__((opencl_unroll_hint(T))) for (int j = 0; j < T; j++) { uint4 y = x[((g * 8 + u) * 2) * T + j], z = x[((g * 8 + u) * 2 + 1) * T + j]; a[j] += DOT(l, y) + DOT(h, z); }
    }
    float2 s = aux[g];
    for (int j = 0; j < T; j++) acc[j] += (float)a[j] * xs[g * T + j] * s.x - xsum[g * T + j] * s.y;
  }
  for (int j = 0; j < T; j++) out[r * T + j] = acc[j];
}
// x を [群][T][256] から [群][16 要素 x 16][T] へ並べ替える。全トークン分が連続し、キャッシュを無駄なく使える
__kernel void prep(__global const uint4* x, __global uint4* o) {
  size_t i = get_global_id(0); int j = i % T, e = i / T % 16; size_t g = i / T / 16; int u = (e >> 2) * 2 + (e & 1), h = (e >> 1) & 1;
  o[((g * 8 + u) * 2 + h) * T + j] = x[(g * T + j) * 16 + e];
}
__kernel void fl(__global volatile int* f, int v) { f[0] = v; }
)";
#define CK(e) do { cl_int e_ = (e); if (e_) { std::printf("OpenCL error %d at %s:%d\n", e_, __FILE__, __LINE__); std::exit(1); } } while (0)

bool Igpu::init(int T) {
  cl_platform_id ps[8]; cl_uint np = 0; if (clGetPlatformIDs(8, ps, &np) || !np) return false;
  cl_device_id dev = nullptr;
  for (cl_uint i = 0; i < np && !dev; ++i) {
    char v[256]{}; clGetPlatformInfo(ps[i], CL_PLATFORM_VENDOR, sizeof v, v, nullptr);
    if (strstr(v, "Intel")) clGetDeviceIDs(ps[i], CL_DEVICE_TYPE_GPU, 1, &dev, nullptr);
  }
  if (!dev) return false;
  char n[256]{}; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof n, n, nullptr); name = n;
  cl_int e; auto c = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e); CK(e); ctx = c;
  q = clCreateCommandQueueWithProperties(c, dev, nullptr, &e); CK(e);
  auto p = clCreateProgramWithSource(c, 1, &SRC, nullptr, &e); CK(e);
  std::string o = "-cl-std=CL3.0 -DT=" + std::to_string(T);
  if (clBuildProgram(p, 1, &dev, o.c_str(), nullptr, nullptr)) { static char l[8192]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof l, l, nullptr); std::printf("%s\n", l); return false; }
  k = clCreateKernel(p, "mm", &e); CK(e); kf = clCreateKernel(p, "fl", &e); CK(e); kp = clCreateKernel(p, "prep", &e); CK(e); tokens = T;
  xbuf = clCreateBuffer(c, CL_MEM_READ_WRITE, size_t(FF) * T, nullptr, &e); CK(e);
  flag = static_cast<int*>(_aligned_malloc(4096, 4096)); *flag = 0; flag_buf = add_shared(const_cast<int*>(flag), 4096);
  return true;
}
int Igpu::add_shared(void* p, size_t n) {
  cl_int e; bufs.push_back(clCreateBuffer(cl_context(ctx), CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, (n + 4095) / 4096 * 4096, p, &e)); CK(e);
  return int(bufs.size()) - 1;
}
void Igpu::load_x(int x, int G) {
  auto kk = cl_kernel(kp); CK(clSetKernelArg(kk, 0, sizeof(cl_mem), &bufs[x])); CK(clSetKernelArg(kk, 1, sizeof(cl_mem), &xbuf));
  size_t n = size_t(G) * 16 * tokens; CK(clEnqueueNDRangeKernel(cl_command_queue(q), kk, 1, nullptr, &n, nullptr, 0, nullptr, nullptr));
}
void Igpu::submit(int blob, size_t co, size_t ao, int G, int r0, int rows, int xsum, int xs, int out) {
  if (r0 >= rows) return;
  auto kk = cl_kernel(k); cl_ulong c = co, a = ao;
  auto m = [&](int i, int b) { CK(clSetKernelArg(kk, i, sizeof(cl_mem), &bufs[b])); };
  m(0, blob); CK(clSetKernelArg(kk, 1, 8, &c)); CK(clSetKernelArg(kk, 2, 8, &a)); CK(clSetKernelArg(kk, 3, 4, &G)); CK(clSetKernelArg(kk, 4, sizeof(cl_mem), &xbuf)); m(5, xsum); m(6, xs); m(7, out);
  size_t off = r0, gs = rows - r0, ls = 64;
  CK(clEnqueueNDRangeKernel(cl_command_queue(q), kk, 1, &off, &gs, &ls, 0, nullptr, nullptr));
}
void Igpu::mark() {
  ++seq; auto kk = cl_kernel(kf); size_t one = 1;
  CK(clSetKernelArg(kk, 0, sizeof(cl_mem), &bufs[flag_buf])); CK(clSetKernelArg(kk, 1, 4, &seq));
  CK(clEnqueueNDRangeKernel(cl_command_queue(q), kk, 1, nullptr, &one, nullptr, 0, nullptr, nullptr)); CK(clFlush(cl_command_queue(q)));
}
bool Igpu::done() const { return *flag == seq; }

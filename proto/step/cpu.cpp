#include "proto.hpp"
#include <immintrin.h>
#include <windows.h>
#include <cmath>
#include <cstring>
#include <stdexcept>

Gguf::Gguf(const std::string& path) {
  HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
  if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
  HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
  auto* b = static_cast<const uint8_t*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
  if (!b || memcmp(b, "GGUF", 4)) throw std::runtime_error("not a GGUF file");
  size_t o = 4;
  auto rd = [&]<class T>(T) { T v; memcpy(&v, b + o, sizeof v); o += sizeof v; return v; };
  auto str = [&] { auto n = rd(uint64_t{}); std::string s(reinterpret_cast<const char*>(b + o), n); o += n; return s; };
  static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  rd(uint32_t{});
  auto nt = rd(uint64_t{}), nk = rd(uint64_t{});
  for (uint64_t i = 0; i < nk; ++i) {
    str();
    auto ty = rd(uint32_t{});
    if (ty == 8) str();
    else if (ty == 9) {
      auto e = rd(uint32_t{}); auto n = rd(uint64_t{});
      if (e == 8) for (uint64_t j = 0; j < n; ++j) str(); else o += n * sz[e];
    } else o += sz[ty];
  }
  std::vector<std::pair<std::string, uint64_t>> off;
  for (uint64_t i = 0; i < nt; ++i) {
    auto n = str(); Tensor x{};
    for (auto& v : x.dims) v = 1;
    auto nd = rd(uint32_t{});
    for (uint32_t j = 0; j < nd; ++j) x.dims[j] = rd(uint64_t{});
    x.type = rd(uint32_t{}); off.emplace_back(n, rd(uint64_t{})); t[n] = x;
  }
  size_t base = (o + 31) / 32 * 32;
  for (auto& [n, v] : off) t[n].data = b + base + v;
}

static void pin(int cpu) { SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu); }
Pool::Pool(const std::vector<int>& cpus) : n(int(cpus.size())) {
  pin(cpus[0]);
  for (int i = 1; i < n; ++i)
    th.emplace_back([this, i, c = cpus[i]] {
      pin(c);
      for (uint64_t seen = 0;;) {
        while (gen.load(std::memory_order_acquire) == seen) { if (stop.load(std::memory_order_relaxed)) return; _mm_pause(); }
        ++seen; (*job)(i); left.fetch_sub(1, std::memory_order_release);
      }
    });
}
Pool::~Pool() { stop = true; for (auto& t : th) t.join(); }
void Pool::run(const std::function<void(int)>& f) {
  job = &f; left.store(n - 1, std::memory_order_relaxed); gen.fetch_add(1, std::memory_order_release);
  f(0);
  while (left.load(std::memory_order_acquire)) _mm_pause();
}

static float f16(uint16_t v) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v))); }
static void block_aux(const uint8_t* b, float& scale, float& mn) {
  uint16_t h[2]; memcpy(h, b, 4);
  scale = f16(h[0]) * (b[4] & 63); mn = f16(h[1]) * (b[8] & 63);
}
void repack(const Tensor& t, uint8_t* dst, Pool& pool) {
  if (t.type != 12) throw std::runtime_error("expected Q4_K");
  int rows = int(t.dims[1]), G = int(t.dims[0] / 256);
  auto* aux = reinterpret_cast<float*>(dst + code_bytes(rows, G * 256));
  std::atomic<int> next{0}; std::atomic<bool> bad{false};
  pool.run([&](int) {
    for (int r; (r = next.fetch_add(64)) < rows;)
      for (int i = r; i < std::min(rows, r + 64); ++i)
        for (int g = 0; g < G; ++g) {
          const uint8_t* b = t.data + (size_t(i) * G + g) * 144;
          // 8 つの小ブロックのスケールと下限が同じでなければ、この並びでは表せない
          for (int k = 5; k < 8; ++k) if ((b[k] & 63) != (b[4] & 63) || (b[k + 4] & 63) != (b[8] & 63)) bad = true;
          block_aux(b, aux[(size_t(i) * G + g) * 2], aux[(size_t(i) * G + g) * 2 + 1]);
          memcpy(dst + (size_t(i) * G + g) * 128, b + 16, 128);
        }
  });
  if (bad) throw std::runtime_error("non-uniform block");
  // 読み終えたページをすぐ手放す(ロックしていない領域への VirtualUnlock は、作業セットから外す働きをする)
  VirtualUnlock(const_cast<uint8_t*>(t.data), size_t(rows) * G * 144);
}
void dequant_row(const Tensor& t, int row, float* out) {
  int G = int(t.dims[0] / 256);
  for (int g = 0; g < G; ++g) {
    const uint8_t* b = t.data + (size_t(row) * G + g) * 144; float s, m; block_aux(b, s, m); b += 16;
    for (int c = 0; c < 4; ++c) for (int i = 0; i < 32; ++i) {
      out[g * 256 + c * 64 + i] = s * (b[c * 32 + i] & 15) - m;
      out[g * 256 + c * 64 + 32 + i] = s * (b[c * 32 + i] >> 4) - m;
    }
  }
}

void cpu_matmul(const Mat& m, int r0, int r1, int T, const int8_t* x, const float* xsum, const float* xs, float* out) {
  const int G = m.groups(); const __m256i mask = _mm256_set1_epi8(15);
  for (int r = r0; r < r1; ++r) {
    const uint8_t* w0 = m.codes + size_t(r) * G * 128; const float* a = m.aux + size_t(r) * G * 2;
    for (int b = 0; b < T; b += 8) {
      __m256 acc = _mm256_setzero_ps();
      for (int g = 0; g < G; ++g) {
        const uint8_t* w = w0 + g * 128; const int8_t* xx = x + size_t(g * T + b) * 256;
        if (b == 0) { _mm_prefetch(reinterpret_cast<const char*>(w + 1024), _MM_HINT_T0); _mm_prefetch(reinterpret_cast<const char*>(w + 1088), _MM_HINT_T0); }
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        for (int k = 0; k < 4; ++k) {
          __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k * 32));
          __m256i lo = _mm256_and_si256(v, mask), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
#define ONE(j) s##j = _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(s##j, lo, *reinterpret_cast<const __m256i*>(xx + j * 256 + k * 64)), hi, *reinterpret_cast<const __m256i*>(xx + j * 256 + k * 64 + 32));
          ONE(0) ONE(1) ONE(2) ONE(3) ONE(4) ONE(5) ONE(6) ONE(7)
#undef ONE
        }
        __m256i t0 = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
        __m256i t1 = _mm256_hadd_epi32(_mm256_hadd_epi32(s4, s5), _mm256_hadd_epi32(s6, s7));
        __m256i s = _mm256_add_epi32(_mm256_permute2x128_si256(t0, t1, 0x20), _mm256_permute2x128_si256(t0, t1, 0x31));
        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_load_ps(xs + g * T + b)), _mm256_broadcast_ss(a + g * 2), acc);
        acc = _mm256_fnmadd_ps(_mm256_load_ps(xsum + g * T + b), _mm256_broadcast_ss(a + g * 2 + 1), acc);
      }
      _mm256_storeu_ps(out + size_t(r) * T + b, acc);
    }
  }
}

static __m256 exp8(__m256 x) {
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(87.f));
  __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.42860677e-6f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145752f), x));
  __m256 p = _mm256_set1_ps(1.f / 720);
  for (float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
  return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}
void cpu_swiglu(int n, int T, const float* g, const float* u, float* p) {
  const __m256 one = _mm256_set1_ps(1.f), sign = _mm256_set1_ps(-0.f);
  for (int b = 0; b < T; b += 8) {
    for (int i = 0; i < n; ++i) {
      size_t o = size_t(i) * T + b; __m256 x = _mm256_loadu_ps(g + o);
      __m256 v = _mm256_mul_ps(_mm256_div_ps(x, _mm256_add_ps(one, exp8(_mm256_xor_ps(x, sign)))), _mm256_loadu_ps(u + o));
      _mm256_storeu_ps(p + o, v);
    }
  }
}
void cpu_quant(int g0, int g1, int T, const float* p, int8_t* x, float* xsum, float* xs) {
  for (int g = g0; g < g1; ++g)
    for (int b = 0; b < T; b += 8) {
      __m256i sum = _mm256_setzero_si256(); __m256 m = _mm256_set1_ps(1e-20f);
      for (int i = 0; i < 256; ++i) m = _mm256_max_ps(m, _mm256_andnot_ps(_mm256_set1_ps(-0.f), _mm256_loadu_ps(p + size_t(g * 256 + i) * T + b)));
      const __m256 c = _mm256_set1_ps(127.f), iv = _mm256_div_ps(c, m), sc = _mm256_div_ps(m, c);
      for (int i = 0; i < 256; i += 8) {
        __m256i r[8], t[8];
        for (int k = 0; k < 8; ++k) { r[k] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p + size_t(g * 256 + i + k) * T + b), iv)); sum = _mm256_add_epi32(sum, r[k]); }
        for (int k = 0; k < 8; k += 2) { t[k] = _mm256_unpacklo_epi32(r[k], r[k + 1]); t[k + 1] = _mm256_unpackhi_epi32(r[k], r[k + 1]); }
        for (int k = 0; k < 8; k += 4) { r[k] = _mm256_unpacklo_epi64(t[k], t[k + 2]); r[k + 1] = _mm256_unpackhi_epi64(t[k], t[k + 2]); r[k + 2] = _mm256_unpacklo_epi64(t[k + 1], t[k + 3]); r[k + 3] = _mm256_unpackhi_epi64(t[k + 1], t[k + 3]); }
        for (int k = 0; k < 4; ++k) { t[k] = _mm256_permute2x128_si256(r[k], r[k + 4], 0x20); t[k + 4] = _mm256_permute2x128_si256(r[k], r[k + 4], 0x31); }
        for (int j = 0; j < 8; ++j) {
          __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(t[j]), _mm256_extracti128_si256(t[j], 1));
          _mm_storel_epi64(reinterpret_cast<__m128i*>(x + size_t(g * T + b + j) * 256 + i), _mm_packs_epi16(w, w));
        }
      }
      _mm256_storeu_ps(xs + g * T + b, sc); _mm256_storeu_ps(xsum + g * T + b, _mm256_mul_ps(_mm256_cvtepi32_ps(sum), sc));
    }
}

void to_gpu_layout(const Mat& m, uint8_t* codes, float* aux, Pool& pool) {
  const int G = m.groups(); std::atomic<int> next{0};
  pool.run([&](int) {
    for (int b; (b = next.fetch_add(1)) < m.rows / 32;)
      for (int g = 0; g < G; ++g)
        for (int r = 0; r < 32; ++r) {
          const size_t src = size_t(b * 32 + r) * G + g, dst = size_t(b) * G + g;
          for (int u = 0; u < 8; ++u) memcpy(codes + ((dst * 8 + u) * 32 + r) * 16, m.codes + src * 128 + u * 16, 16);
          memcpy(aux + (dst * 32 + r) * 2, m.aux + src * 2, 8);
        }
  });
}

void ffn_to_gpu_layout(const uint8_t* src, uint8_t* dst, Pool& pool) {
  const Ffn f = Ffn::at(src); const GpuFfn o = GpuFfn::at(dst);
  auto c = [](const Mat& m) { return const_cast<uint8_t*>(m.codes); }; auto a = [](const Mat& m) { return const_cast<float*>(m.aux); };
  to_gpu_layout(f.gate, c(o.gate_up), a(o.gate_up), pool);
  to_gpu_layout(f.up, c(o.gate_up) + code_bytes(FF, D), a(o.gate_up) + aux_bytes(FF, D) / 4, pool);
  to_gpu_layout(f.down, c(o.down), a(o.down), pool);
}

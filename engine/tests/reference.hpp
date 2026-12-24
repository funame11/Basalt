// 低速だが正確な参照実装。docs/NUMERICS.md をそのまま書いたもので、テストの期待値を作る。
#pragma once
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace ref {
// エンジンに渡すテンソルの一覧と中身。
struct Weights {
  std::vector<densil_tensor> list;
  std::vector<std::vector<uint8_t>> data;
  void add(uint32_t layer, uint32_t kind, uint32_t enc, size_t rows, size_t cols, const void* p, size_t n, uint32_t draft = 0, uint32_t first_row = 0) {
    list.push_back({kind, layer, enc, first_row, uint32_t(rows), uint32_t(cols), draft, 0, n});
    data.emplace_back(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
  }
  densil_status create(densil_config c, densil_engine** e) const {
    c.struct_size = sizeof c, c.tensors = list.data(), c.n_tensors = uint32_t(list.size());
    c.embed_scale = c.residual_scale = c.rope_scale = 1;
    return densil_engine_create(&c, e);
  }
  densil_status put(densil_engine* e, size_t i) const {
    void* dst;
    if (const auto s = densil_tensor_begin(e, &list[i], &dst)) return s;
    std::memcpy(dst, data[i].data(), data[i].size());
    return densil_tensor_commit(e);
  }
  densil_status load(densil_engine* e) const {
    for (size_t i = 0; i < list.size(); ++i)
      if (const auto s = put(e, i)) return s;
    return densil_engine_ready(e);
  }
};

using densil::GROUP;
using densil::Mat;
using Vec = std::vector<float>;

inline float half_to_float(uint16_t h) {
  const int e = h >> 10 & 31, m = h & 1023;
  const float v = e ? std::ldexp(float(m | 1024), e - 25) : std::ldexp(float(m), -24);
  return h >> 15 ? -v : v;
}
// 正の正規化数だけを扱う。
inline uint16_t float_to_half(float v) {
  const uint16_t sign = std::signbit(v) ? 0x8000 : 0;
  v = std::fabs(v);
  if (v < 0x1p-14f) return sign | uint16_t(std::nearbyint(v * 0x1p24f));  // 非正規化数
  int e;
  const float m = std::frexp(v, &e);
  return sign | uint16_t((e + 14) * 1024 + int(std::nearbyint(m * 2048)) - 1024);
}

// 重みを CPU 用の並びで持つ行列。
struct Matrix {
  std::vector<uint8_t> blob;
  int rows, cols;
  Matrix(int r, int c) : blob(Mat::bytes(r, c) + 64), rows(r), cols(c) {}
  Mat mat() const { return Mat::at(const_cast<uint8_t*>(blob.data()), rows, cols); }
  size_t bytes() const { return Mat::bytes(rows, cols); }

  // 各要素の標準偏差が 1 / sqrt(cols) 程度になる乱数。
  static Matrix random(int r, int c, std::mt19937& rng) {
    Matrix a(r, c);
    const Mat m = a.mat();
    const size_t n = size_t(r) * (c / GROUP);
    for (size_t i = 0; i < n * 128; ++i) m.codes[i] = uint8_t(rng());
    std::uniform_real_distribution<float> u(.5f, 1.5f);
    for (size_t i = 0; i < n; ++i) {
      const float s = u(rng) / (4.6f * std::sqrt(float(c)));
      const auto mul = uint8_t(1 + rng() % 63);
      const uint16_t h[2] = {float_to_half(s), float_to_half(7.5f * s / float(mul))};
      std::memcpy(m.aux + i * 4, h, 4);
      m.mul[i] = mul;
    }
    return a;
  }
  int code(int r, int c) const {
    const int g = c / GROUP, e = c % GROUP;
    const uint8_t b = blob[(size_t(r) * (cols / GROUP) + g) * 128 + e / 64 * 32 + e % 32];
    return e % 64 < 32 ? b & 15 : b >> 4;
  }
  void aux(int r, int g, float& scale, float& min) const {
    const size_t i = size_t(r) * (cols / GROUP) + g;
    uint16_t h[2];
    std::memcpy(h, mat().aux + i * 4, 4);
    scale = half_to_float(h[0]);
    min = half_to_float(h[1]) * float(mat().mul[i]);
  }
  Vec row(int r) const {
    Vec v(cols);
    for (int i = 0; i < cols; ++i) {
      float s, m;
      aux(r, i / GROUP, s, m);
      v[i] = s * float(code(r, i)) - m;
    }
    return v;
  }
};

struct Quantized {
  std::vector<int> q;
  Vec sum, scale;
};
inline Quantized quantize(const Vec& v) {
  Quantized r;
  for (size_t g = 0; g < v.size(); g += GROUP) {
    float m = 1e-20f;
    for (int i = 0; i < GROUP; ++i) m = std::max(m, std::fabs(v[g + i]));
    int s = 0;
    for (int i = 0; i < GROUP; ++i) {
      r.q.push_back(int(std::nearbyint(v[g + i] * (127.f / m))));
      s += r.q.back();
    }
    r.scale.push_back(m / 127.f);
    r.sum.push_back(float(s) * (m / 127.f));
  }
  return r;
}

inline Vec matmul(const Matrix& m, const Quantized& x) {
  Vec out(m.rows);
  for (int r = 0; r < m.rows; ++r) {
    float acc = 0;
    for (int g = 0; g < m.cols / GROUP; ++g) {
      int s = 0;
      for (int i = 0; i < GROUP; ++i) s += m.code(r, g * GROUP + i) * x.q[size_t(g) * GROUP + i];
      float scale, min;
      m.aux(r, g, scale, min);
      acc = std::fma(float(s) * x.scale[g], scale, acc);
      acc = std::fma(-x.sum[g], min, acc);
    }
    out[r] = acc;
  }
  return out;
}

inline float exp_poly(float x) {
  x = std::min(std::max(x, -87.f), 87.f);
  const float n = std::nearbyint(x * 1.44269504f);
  float r = std::fma(-n, 0.693145752f, x);
  r = std::fma(-n, 1.42860677e-6f, r);
  float p = 1.f / 720;
  for (float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f}) p = std::fma(p, r, c);
  return p * std::ldexp(1.f, int(n));
}
inline float swiglu(float g, float u) { return g / (1.f + exp_poly(-g)) * u; }
// 定義どおりの式を、倍精度で
inline double gelu(double x) { return x * .5 * (1 + std::tanh(std::sqrt(2 / 3.14159265358979323846) * (x + .044715 * x * x * x))); }
inline Vec ffn(const Matrix& gate, const Matrix& up, const Matrix& down, const Vec& x) {
  const auto q = quantize(x);
  Vec g = matmul(gate, q), u = matmul(up, q);
  for (size_t i = 0; i < g.size(); ++i) g[i] = swiglu(g[i], u[i]);
  return matmul(down, quantize(g));
}

// ここから先は倍精度で計算し、許容誤差で比べる。
inline Vec rms_norm(const Vec& v, const Vec* w, double eps) {
  double s = 0;
  for (float x : v) s += double(x) * x;
  const double r = 1 / std::sqrt(s / double(v.size()) + eps);
  Vec o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = float(v[i] * r * (w ? (*w)[i] : 1.f));
  return o;
}
// 隣どうしの要素を組にして回す。halves なら、前半と後半の同じ番号の要素を組にする。
inline void rope(float* v, int dim, int pos, double theta, bool halves = false) {
  for (int i = 0; i < dim; i += 2) {
    float &u = v[halves ? i / 2 : i], &w = v[halves ? i / 2 + dim / 2 : i + 1];
    const double a = pos * std::pow(theta, -double(i) / dim), c = std::cos(a), s = std::sin(a), x = u, y = w;
    u = float(x * c - y * s);
    w = float(x * s + y * c);
  }
}
// f16 にして戻した値(ローカル層の KV)。
inline void f16(float* v, int n) {
  for (int i = 0; i < n; ++i) {
    int e;
    std::frexp(v[i], &e);
    const float unit = std::ldexp(1.f, std::max(e - 11, -24));
    v[i] = std::nearbyint(v[i] / unit) * unit;
  }
}
// 128 要素を INT8 にして戻した値(グローバル層の KV)。
inline void q8(float* v, int n) {
  float m = 1e-20f;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(v[i]));
  for (int i = 0; i < n; ++i) v[i] = std::nearbyint(v[i] * (127.f / m)) * (m / 127.f);
}
// 1 つの問い合わせ。keys と values は見える範囲の [位置][dim]。mass には、値の絶対値で同じ平均を取ったものが入る。
inline std::vector<double> attend(const float* q, const std::vector<const float*>& keys, const std::vector<const float*>& values, int dim, std::vector<double>* mass = nullptr) {
  std::vector<double> s(keys.size());
  double top = -1e300, z = 0;
  for (size_t i = 0; i < keys.size(); ++i) {
    for (int d = 0; d < dim; ++d) s[i] += double(q[d]) * keys[i][d];
    top = std::max(top, s[i] /= std::sqrt(double(dim)));
  }
  std::vector<double> o(dim), m(dim);
  for (size_t i = 0; i < keys.size(); ++i) {
    const double w = std::exp(s[i] - top);
    z += w;
    for (int d = 0; d < dim; ++d) o[d] += w * values[i][d], m[d] += w * std::fabs(values[i][d]);
  }
  for (double& x : o) x /= z;
  for (double& x : m) x /= z;
  if (mass) *mass = m;
  return o;
}

}  // namespace ref

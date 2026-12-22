// ggml の Q4_K と Q6_K の、低速だが正確な参照実装。
#pragma once
#include "reference.hpp"

namespace {
using namespace basalt;

// ggml と同じ並びの行列。
struct Blocks {
  Enc enc;
  int rows, cols;
  std::vector<uint8_t> b;
  size_t size() const { return Mat::parts(enc).all(); }
  const uint8_t* block(int r, int g) const { return &b[(size_t(r) * (cols / GROUP) + g) * size()]; }
  Mat raw() const { return Mat::at(const_cast<uint8_t*>(b.data()), rows, cols, enc); }

  // 各要素の標準偏差が 1 / sqrt(cols) 程度になる乱数。
  static Blocks random(Enc e, int r, int c, std::mt19937& rng) {
    Blocks m{e, r, c, std::vector<uint8_t>(Mat::bytes(r, c, e))};
    for (auto& x : m.b) x = uint8_t(rng());
    std::uniform_real_distribution<float> u(.5f, 1.5f);
    for (size_t i = 0; i < m.b.size(); i += m.size()) {
      const float s = u(rng) / std::sqrt(float(c));
      if (e == Enc::Q4K) {
        const uint16_t h[2] = {ref::float_to_half(s / 145), ref::float_to_half(s / 19)};  // 係数は平均 31、符号は平均 7.5
        std::memcpy(&m.b[i], h, 4);
      } else {
        const auto h = uint16_t(std::lround(s / 1370 * (1 << 24)));  // 実際のモデルと同じく、非正規化数になる
        std::memcpy(&m.b[i + 208], &h, 2);
      }
    }
    return m;
  }
  // 小ブロックの係数と、下限の係数(Q4_K だけ)
  std::pair<int, int> scale(const uint8_t* p, int i) const {
    if (enc == Enc::Q6K) return {int8_t(p[192 + i / 16]), 0};
    const int k = i / 32, j = k % 4;
    if (k < 4) return {p[4 + j] & 63, p[8 + j] & 63};
    return {(p[12 + j] & 15) | (p[4 + j] >> 6) << 4, p[12 + j] >> 4 | (p[8 + j] >> 6) << 4};
  }
  int code(const uint8_t* p, int i) const {
    if (enc == Enc::Q4K) return p[16 + i / 64 * 32 + i % 32] >> (i % 64 / 32 * 4) & 15;
    const int h = i / 128, r = i % 128;
    return ((p[h * 64 + r % 64] >> (r / 64 * 4) & 15) | (p[128 + h * 32 + r % 32] >> (r / 32 * 2) & 3) << 4) - 32;
  }
  std::pair<float, float> base(const uint8_t* p) const {
    uint16_t h[2]{};
    std::memcpy(h, enc == Enc::Q4K ? p : p + 208, enc == Enc::Q4K ? 4 : 2);
    return {ref::half_to_float(h[0]), ref::half_to_float(h[1])};
  }
  ref::Vec row(int r) const {
    ref::Vec v(cols);
    for (int i = 0; i < cols; ++i) {
      const uint8_t* p = block(r, i / GROUP);
      const auto [d, dmin] = base(p);
      const auto [s, m] = scale(p, i % GROUP);
      v[i] = d * float(s) * float(code(p, i % GROUP)) - dmin * float(m);
    }
    return v;
  }
  // docs/NUMERICS.md の「Q4_K と Q6_K の行列積」
  ref::Vec mul(const ref::Vec& x) const {
    const auto q = ref::quantize(x);
    ref::Vec out(rows);
    for (int r = 0; r < rows; ++r) {
      float acc = 0;
      for (int g = 0; g < cols / GROUP; ++g) {
        const uint8_t* p = block(r, g);
        const auto [d, dmin] = base(p);
        int s = 0, m = 0;
        for (int i = 0; i < GROUP; ++i) {
          const auto [a, b] = scale(p, i);
          const int v = q.q[size_t(g) * GROUP + i];
          s += a * code(p, i) * v, m += b * v;
        }
        acc = std::fma(float(s) * q.scale[g], d, acc);
        if (enc == Enc::Q4K) acc = std::fma(-(float(m) * q.scale[g]), dmin, acc);
      }
      out[r] = acc;
    }
    return out;
  }
};

}  // namespace

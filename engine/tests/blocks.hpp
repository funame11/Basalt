// ggml の形式の、低速だが正確な参照実装。復元の正しさは formats_test.cpp が ggml と比べて確かめる。
#pragma once
#include "formats.hpp"
#include "reference.hpp"

#include <bit>

namespace {
using namespace densil;

// ggml と同じ並びの行列。F16 と BF16 も扱う。
struct Blocks {
  Enc enc;
  int rows, cols;
  std::vector<uint8_t> b;
  size_t size() const { return Mat::parts(enc).all(); }
  const uint8_t* block(int r, int g) const { return &b[(size_t(r) * (cols / GROUP) + g) * size()]; }
  Mat raw() const { return Mat::at(const_cast<uint8_t*>(b.data()), rows, cols, enc); }

  // 各要素の標準偏差が 1 / sqrt(cols) になる乱数。係数の大きさを、形式ごとに実際の値から決める。
  static Blocks random(Enc e, int r, int c, std::mt19937& rng) {
    Blocks m{e, r, c, std::vector<uint8_t>(Mat::bytes(r, c, e))};
    for (auto& x : m.b) x = uint8_t(rng());
    std::uniform_real_distribution<float> u(.5f, 1.5f);
    if (e == Enc::F16 || e == Enc::Bf16) {
      std::normal_distribution<float> n(0, 1 / std::sqrt(float(c)));
      for (size_t i = 0; i < m.b.size(); i += 2) {
        const float x = n(rng);
        const uint16_t h = e == Enc::F16 ? ref::float_to_half(x) : uint16_t(std::bit_cast<uint32_t>(x) >> 16);
        std::memcpy(&m.b[i], &h, 2);
      }
      return m;
    }
    for (size_t i = 0; i < m.b.size(); i += m.size()) {
      // 係数を 1 / 1024 としたときの大きさを測り、目標に合わせて係数を直す
      const auto set = [&](float d, float dmin) {
        const uint16_t h = ref::float_to_half(d), l = ref::float_to_half(dmin);
        const auto at = [&](size_t k, uint16_t x) { std::memcpy(&m.b[i + k], &x, 2); };
        switch (e) {
          case Enc::Q2K: return at(80, h), at(82, l);
          case Enc::Q4K:
          case Enc::Q5K: return at(0, h), at(2, l);
          case Enc::Q3K: return at(108, h);
          case Enc::Q6K: return at(208, h);
          case Enc::Q80: for (int k = 0; k < 8; ++k) at(k * 34, h); return;
          case Enc::Iq4Nl: for (int k = 0; k < 8; ++k) at(k * 18, h); return;
          case Enc::Q20: for (int k = 0; k < 4; ++k) at(k * 18, h); return;
          case Enc::Iq1M: for (int k = 0; k < 4; ++k) m.b[i + 49 + 2 * k] = uint8_t((m.b[i + 49 + 2 * k] & 15) | (h >> 4 * k & 15) << 4); return;
          default: return at(0, h);
        }
      };
      const float half_level = e == Enc::Q2K ? 1.5f : e == Enc::Q4K ? 7.5f : 15.5f;  // 下限で、値の平均を 0 に近づける
      set(1.f / 1024, half_level / 1024);
      Group o;
      float v[GROUP];
      decode(e, &m.b[i], o), to_floats(o, v);
      double s = 0;
      for (float x : v) s += double(x) * x;
      const float d = u(rng) / 1024 / std::sqrt(float(s / GROUP) * float(c));
      set(d, d * half_level);
    }
    return m;
  }
  float plain(const uint8_t* p) const {  // F16 と BF16 の 1 要素
    uint16_t h;
    std::memcpy(&h, p, 2);
    return enc == Enc::F16 ? ref::half_to_float(h) : std::bit_cast<float>(uint32_t(h) << 16);
  }
  bool floats() const { return enc == Enc::F16 || enc == Enc::Bf16; }
  ref::Vec row(int r) const {
    ref::Vec v(cols);
    for (int g = 0; g < cols / GROUP; ++g) {
      if (floats()) {
        for (int i = 0; i < GROUP; ++i) v[size_t(g) * GROUP + i] = plain(block(r, g) + i * 2);
        continue;
      }
      Group o;
      decode(enc, block(r, g), o), to_floats(o, &v[size_t(g) * GROUP]);
    }
    return v;
  }
  // docs/NUMERICS.md の「ggml の形式の行列積」
  ref::Vec mul(const ref::Vec& x) const {
    const auto q = ref::quantize(x);
    ref::Vec out(rows);
    for (int r = 0; r < rows; ++r) {
      float acc = 0;
      for (int g = 0; g < cols / GROUP; ++g) {
        const uint8_t* p = block(r, g);
        const auto* v = &q.q[size_t(g) * GROUP];
        if (floats()) {
          float lane[8]{};
          for (int i = 0; i < GROUP; ++i) lane[i % 8] = std::fma(plain(p + i * 2), float(v[i]), lane[i % 8]);
          const float s = ((lane[0] + lane[4]) + (lane[1] + lane[5])) + ((lane[2] + lane[6]) + (lane[3] + lane[7]));
          acc = std::fma(s, q.scale[g], acc);
          continue;
        }
        Group o;
        decode(enc, p, o);
        const bool each32 = enc == Enc::Q80 || enc == Enc::Q20 || enc == Enc::Iq4Nl;
        int s = 0, m = 0;
        for (int i = 0; i < GROUP; ++i) {
          s += o.scale[i / 16] * o.value[i] * v[i], m += o.min[i / 16] * v[i];
          if (each32 && i % 32 == 31) acc = std::fma(float(s) * q.scale[g], o.d[i / 32], acc), s = 0;
        }
        if (!each32) acc = std::fma(float(s) * q.scale[g], o.d[0], acc);
        if (enc == Enc::Q2K || enc == Enc::Q4K || enc == Enc::Q5K) acc = std::fma(-(float(m) * q.scale[g]), o.dmin, acc);
      }
      out[r] = acc;
    }
    return out;
  }
};

}  // namespace

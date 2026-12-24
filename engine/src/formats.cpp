// ggml の形式の復元。llama.cpp の ggml/src/ggml-quants.c と同じ値を返す(THIRD_PARTY.md)。
// 式と並びは docs/NUMERICS.md と docs/FORMAT.md にある。
#include "formats.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace densil {
namespace {

#define DENSIL_TABLE constexpr
#include "grids.inc"
#undef DENSIL_TABLE

constexpr int8_t LEVELS_IQ1[] = {-1, 0, 1}, LEVELS_IQ2[] = {8, 25, 43}, LEVELS_IQ3[] = {4, 12, 20, 28, 36, 44, 52, 62}, LEVELS_IQ3S[] = {1, 3, 5, 7, 9, 11, 13, 15};

uint16_t u16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }
uint32_t u32(const uint8_t* p) { return u16(p) | uint32_t(u16(p + 2)) << 16; }
int nibble(const uint8_t* p, int i) { return p[i / 2] >> i % 2 * 4 & 15; }

float half(uint16_t h) {
  const uint32_t e = h >> 10 & 31, m = h & 1023, sign = uint32_t(h & 0x8000) << 16;
  if (e == 0) return std::bit_cast<float>(sign | std::bit_cast<uint32_t>(float(m) * 0x1p-24f));
  return std::bit_cast<float>(sign | (e == 31 ? 0x7F800000u : (e + 112) << 23) | m << 13);
}

// NVFP4 の係数だけに使う。0 以上で、半精度でちょうど表せる値
uint16_t to_half(float x) {
  const uint32_t b = std::bit_cast<uint32_t>(x), e = b >> 23;
  return e < 113 ? uint16_t(x * 0x1p24f) : uint16_t((e - 112) << 10 | (b >> 13 & 1023));
}

// 8 要素の符号。下の 7 ビットから、マイナスの数が偶数になるように 8 個目を補う。
uint32_t signs8(uint32_t bits) { return bits | uint32_t(std::popcount(bits) & 1) << 7; }

struct Writer {
  int8_t* v;
  // 段階の番号を詰めた grid を、符号を付けて書く。signs の立っているビットの要素を負にする
  template <int BITS, int COUNT>
  void put(uint32_t grid, const int8_t* levels, uint32_t signs) {
    for (int i = 0; i < COUNT; ++i) {
      const int8_t x = levels[grid >> i * BITS & ((1 << BITS) - 1)];
      *v++ = int8_t(signs >> i & 1 ? -x : x);
    }
  }
  // IQ1。値は 8 * (-1、0、1) ± 1
  void put1(uint32_t grid, bool minus) {
    for (int i = 0; i < 8; ++i) *v++ = int8_t(8 * LEVELS_IQ1[grid >> 2 * i & 3] + (minus ? -1 : 1));
  }
};

// Q4_K と Q5_K の、6 ビットの係数と下限
void scales6(const uint8_t* b, Group& o) {
  for (int k = 0; k < 8; ++k) {
    const uint8_t a = b[k % 4], c = b[4 + k % 4], low = b[8 + k % 4];
    o.scale[2 * k] = o.scale[2 * k + 1] = int8_t(k < 4 ? a & 63 : (low & 15) | (a >> 6) << 4);
    o.min[2 * k] = o.min[2 * k + 1] = int8_t(k < 4 ? c & 63 : low >> 4 | (c >> 6) << 4);
  }
}

}  // namespace

void decode(Enc enc, const uint8_t* b, Group& o) {
  std::fill_n(o.scale, 16, int8_t(1)), std::fill_n(o.min, 16, int8_t(0)), std::fill_n(o.low, 8, 0.f), o.dmin = 0;
  const auto base = [&](int at, float by = 1) { std::fill_n(o.d, 16, half(u16(b + at)) * by); };
  const auto d32 = [&](int k, float d) { o.d[2 * k] = o.d[2 * k + 1] = d; };  // 32 要素ごとの係数
  // 32 要素ごとのブロックに、16 バイトの番号がある形式
  const auto nibbles32 = [&](int size, int at, auto value) {
    for (int i = 0; i < GROUP; ++i) o.value[i] = int8_t(value(b[i / 32 * size + at + i % 16] >> i % 32 / 16 * 4 & 15, i));
  };
  // 32 要素ごとの係数を 2 つの小ブロックに入れる
  const auto pair = [&](int k, int s) { o.scale[2 * k] = o.scale[2 * k + 1] = int8_t(s); };
  Writer w{o.value};
  switch (enc) {
    case Enc::Q2K:
      base(80), o.dmin = half(u16(b + 82));
      for (int i = 0; i < 16; ++i) o.scale[i] = b[i] & 15, o.min[i] = b[i] >> 4;
      for (int i = 0; i < GROUP; ++i) o.value[i] = b[16 + i / 128 * 32 + i % 32] >> i % 128 / 32 * 2 & 3;
      return;
    case Enc::Q3K:
      base(108);
      for (int i = 0; i < 16; ++i) o.scale[i] = int8_t(((b[96 + i % 8] >> i / 8 * 4 & 15) | (b[104 + i % 4] >> i / 4 * 2 & 3) << 4) - 32);
      for (int i = 0; i < GROUP; ++i) o.value[i] = int8_t((b[32 + i / 128 * 32 + i % 32] >> i % 128 / 32 * 2 & 3) - (b[i % 32] >> i / 32 & 1 ? 0 : 4));
      return;
    case Enc::Q4K:
      base(0), o.dmin = half(u16(b + 2)), scales6(b + 4, o);
      for (int i = 0; i < GROUP; ++i) o.value[i] = b[16 + i / 64 * 32 + i % 32] >> i % 64 / 32 * 4 & 15;
      return;
    case Enc::Q5K:
      base(0), o.dmin = half(u16(b + 2)), scales6(b + 4, o);
      for (int i = 0; i < GROUP; ++i) o.value[i] = int8_t((b[48 + i / 64 * 32 + i % 32] >> i % 64 / 32 * 4 & 15) | (b[16 + i % 32] >> i / 32 & 1) << 4);
      return;
    case Enc::Q6K:
      base(208), std::memcpy(o.scale, b + 192, 16);
      for (int i = 0; i < GROUP; ++i) {
        const int h = i / 128, r = i % 128;
        o.value[i] = int8_t(((b[h * 64 + r % 64] >> r / 64 * 4 & 15) | (b[128 + h * 32 + r % 32] >> r / 32 * 2 & 3) << 4) - 32);
      }
      return;
    case Enc::Q80:
      for (int k = 0; k < 8; ++k) d32(k, half(u16(b + k * 34))), std::memcpy(o.value + k * 32, b + k * 34 + 2, 32);
      return;
    case Enc::Q20:
      for (int k = 0; k < 8; ++k) d32(k, half(u16(b + k / 2 * 18)));
      for (int i = 0; i < GROUP; ++i) o.value[i] = int8_t((b[i / 64 * 18 + 2 + i % 64 / 4] >> i % 4 * 2 & 3) - 1);
      return;
    case Enc::Iq4Nl:
      for (int k = 0; k < 8; ++k) d32(k, half(u16(b + k * 18)));
      return nibbles32(18, 2, [](int x, int) { return IQ4_LEVELS[x]; });
    case Enc::Q40:
      for (int k = 0; k < 8; ++k) d32(k, half(u16(b + k * 18)));
      return nibbles32(18, 2, [](int x, int) { return x - 8; });
    case Enc::Q41:
      for (int k = 0; k < 8; ++k) d32(k, half(u16(b + k * 20))), o.low[k] = half(u16(b + k * 20 + 2));
      return nibbles32(20, 4, [](int x, int) { return x; });
    case Enc::Q50:
    case Enc::Q51: {
      const bool low = enc == Enc::Q51;
      const int at = low ? 4 : 2, size = at + 20;  // 係数、最上位のビット 32 個、番号
      for (int k = 0; k < 8; ++k) d32(k, half(u16(b + k * size))), o.low[k] = low ? half(u16(b + k * size + 2)) : 0;
      return nibbles32(size, at + 4, [&](int x, int i) { return (x | int(u32(b + i / 32 * size + at) >> i % 32 & 1) << 4) - (low ? 0 : 16); });
    }
    case Enc::Mxfp4:  // 係数は 2 の累乗の番号
      for (int k = 0; k < 8; ++k) {
        const uint32_t e = b[k * 17];
        d32(k, std::bit_cast<float>(e < 2 ? 0x200000u << e : (e - 1) << 23));
      }
      return nibbles32(17, 1, [&](int x, int) { return level(enc, x); });
    case Enc::Nvfp4:  // 64 要素のブロックに、16 要素ごとの 8 ビットの小数が 4 つと、番号 32 バイト
      for (int i = 0; i < 16; ++i) {
        const uint32_t x = b[i / 4 * 36 + i % 4], e = x >> 3 & 15, m = x & 7;
        o.d[i] = x == 127 ? 0 : e ? std::bit_cast<float>((e + 119) << 23 | m << 20) : float(m) * 0x1p-10f;
      }
      for (int i = 0; i < GROUP; ++i) o.value[i] = int8_t(level(enc, nibble(b + i / 64 * 36 + 4 + i % 64 / 16 * 8, i % 8 * 2 + i % 16 / 8)));
      return;
    case Enc::Iq4Xs:
      base(0);
      for (int k = 0; k < 8; ++k) pair(k, (nibble(b + 4, k) | (u16(b + 2) >> 2 * k & 3) << 4) - 32);
      for (int i = 0; i < GROUP; ++i) o.value[i] = int8_t(IQ4_LEVELS[b[8 + i / 32 * 16 + i % 16] >> i % 32 / 16 * 4 & 15]);
      return;
    case Enc::Iq1S:
      base(0, .125f);
      for (int k = 0; k < 8; ++k) {
        const uint32_t h = u16(b + 34 + 2 * k);
        pair(k, 2 * int(h >> 12 & 7) + 1);
        for (int l = 0; l < 4; ++l) w.put1(iq1s_grid[b[2 + 4 * k + l] | (h >> 3 * l & 7) << 8], h >> 15);
      }
      return;
    case Enc::Iq1M: {
      uint32_t d = 0;
      for (int k = 0; k < 4; ++k) d |= uint32_t(b[49 + 2 * k] >> 4) << 4 * k;
      std::fill_n(o.d, 16, half(uint16_t(d)) * .125f);
      for (int i = 0; i < 16; ++i) o.scale[i] = int8_t(2 * (u16(b + 48 + i / 4 * 2) >> 3 * (i % 4) & 7) + 1);
      for (int i = 0; i < 32; ++i) {
        const uint32_t h = uint32_t(nibble(b + 32, i));
        w.put1(iq1s_grid[b[i] | (h & 7) << 8], h >> 3);
      }
      return;
    }
    case Enc::Iq2Xxs:
      base(0, .125f);
      for (int k = 0; k < 8; ++k) {
        const uint32_t a = u32(b + 6 + 8 * k);
        pair(k, 2 * int(a >> 28) + 1);
        for (int l = 0; l < 4; ++l) w.put<2, 8>(iq2xxs_grid[b[2 + 8 * k + l]], LEVELS_IQ2, signs8(a >> 7 * l & 127));
      }
      return;
    case Enc::Iq2Xs:
      base(0, .125f);
      for (int i = 0; i < 16; ++i) o.scale[i] = int8_t(2 * nibble(b + 66, i) + 1);
      for (int i = 0; i < 32; ++i) w.put<2, 8>(iq2xs_grid[u16(b + 2 + 2 * i) & 511], LEVELS_IQ2, signs8(u16(b + 2 + 2 * i) >> 9));
      return;
    case Enc::Iq2S:
      base(0, .125f);
      for (int i = 0; i < 16; ++i) o.scale[i] = int8_t(2 * nibble(b + 74, i) + 1);
      for (int i = 0; i < 32; ++i) w.put<2, 8>(iq2s_grid[b[2 + i] | (b[66 + i / 4] >> i % 4 * 2 & 3) << 8], LEVELS_IQ2, b[34 + i]);
      return;
    case Enc::Iq3Xxs:
      base(0, .25f);
      for (int k = 0; k < 8; ++k) {
        const uint32_t a = u32(b + 66 + 4 * k);
        pair(k, 2 * int(a >> 28) + 1);
        for (int l = 0; l < 8; ++l) w.put<3, 4>(iq3xxs_grid[b[2 + 8 * k + l]], LEVELS_IQ3, signs8(a >> 7 * (l / 2) & 127) >> l % 2 * 4);
      }
      return;
    case Enc::Iq3S:
      base(0);
      for (int k = 0; k < 8; ++k) {
        pair(k, 2 * nibble(b + 106, k) + 1);
        for (int l = 0; l < 8; ++l) w.put<3, 4>(iq3s_grid[b[2 + 8 * k + l] | (b[66 + k] >> l & 1) << 8], LEVELS_IQ3S, b[74 + 4 * k + l / 2] >> l % 2 * 4);
      }
      return;
    case Enc::Int4:
    case Enc::F16:
    case Enc::Bf16: break;
  }
  fail(DENSIL_UNSUPPORTED, "format " + std::to_string(uint32_t(enc)));
}

void gpu_block(Enc e, const uint8_t* b, uint8_t* out) {
  const size_t all = Mat::parts(e).all();
  const auto put = [&](size_t from, size_t n) { std::memcpy(out, b + from, n), out += n; };
  // {係数 head バイト, 値 n バイト} が count 個続く形式
  const auto apart = [&](size_t n, size_t count, size_t head = 2) {
    for (size_t k = 0; k < count; ++k) put(k * (n + head) + head, n);
    for (size_t k = 0; k < count; ++k) put(k * (n + head), head);
  };
  // {係数 head バイト, 最上位のビット 4 バイト, 下の 4 ビット 16 バイト} が 8 個続く形式
  const auto five = [&](size_t head) {
    for (size_t k = 0; k < 8; ++k) put(k * (head + 20) + head + 4, 16);
    for (size_t k = 0; k < 8; ++k) put(k * (head + 20) + head, 4);
    for (size_t k = 0; k < 8; ++k) put(k * (head + 20), head);
  };
  const auto table = [](auto one) {
    std::array<uint8_t, 256> to;
    for (int i = 0; i < 256; ++i) to[i] = uint8_t(one(i & 15) | one(i >> 4) << 4);
    return to;
  };
  static const auto iq4 = table([](int i) { return int(std::find(IQ4_OPENED, IQ4_OPENED + 16, IQ4_LEVELS[i]) - IQ4_OPENED); });
  static const auto fp4 = table([](int i) { return i == 8 ? 0 : i; });
  uint8_t* const start = out;
  switch (e) {
    case Enc::Q2K: return put(16, 64), put(0, 16), put(80, 4);
    case Enc::Q4K:
    case Enc::Q5K: return put(16, all - 16), put(0, 16);
    case Enc::Q80: return apart(32, 8);
    case Enc::Q20: return apart(16, 4);
    case Enc::Iq1S:
    case Enc::Iq2Xxs:
    case Enc::Iq2Xs:
    case Enc::Iq2S:
    case Enc::Iq3Xxs: return apart(all - 2, 1);
    case Enc::Iq3S: return put(2, 64), put(74, 32), put(66, 8), put(106, 4), put(0, 2);
    case Enc::Q40: return apart(16, 8);
    case Enc::Q41: return apart(16, 8, 4);
    case Enc::Q50: return five(2);
    case Enc::Q51: return five(4);
    case Enc::Mxfp4: apart(16, 8, 1); break;
    case Enc::Nvfp4: apart(32, 4, 4); break;
    case Enc::Iq4Nl: apart(16, 8); break;
    case Enc::Iq4Xs: put(8, 128), put(0, 8); break;
    default: return put(0, all);
  }
  const auto& to = e == Enc::Mxfp4 || e == Enc::Nvfp4 ? fp4 : iq4;
  for (int i = 0; i < 128; ++i) start[i] = to[start[i]];
}

void open_blocks(Enc e, const uint8_t* b, size_t n, uint8_t* codes, uint8_t* aux) {
  const size_t from = Mat::parts(e).all();
  const Form f = form(e);
  uint8_t code[256]{};  // 値 → 番号
  for (int i = 15; i >= 0; --i) code[uint8_t(level(e, i))] = uint8_t(i);
  Group o;
  for (; n; --n, b += from) {
    decode(e, b, o);
    const auto put = [](uint8_t*& to, const void* a, size_t k) { std::memcpy(to, a, k), to += k; };
    if (f == Form::F4Half) {
      for (const float d : o.d) {
        const uint16_t h = to_half(d);
        put(aux, &h, 2);
      }
    } else if (many_floats(f)) {
      for (int k = 0; k < 8; ++k) put(aux, &o.d[2 * k], 4);
      if (has_low(f)) put(aux, o.low, 32);
    } else {
      put(aux, o.d, 4), put(codes, o.scale, 16);
      if (has_min(f)) put(aux, &o.dmin, 4), put(codes, o.min, 16);
    }
    if (!nibbles(f)) {
      put(codes, o.value, GROUP);
    } else {
      for (int i = 0; i < GROUP; i += 64, codes += 32)
        for (int k = 0; k < 32; ++k) codes[k] = uint8_t(code[uint8_t(o.value[i + k])] | code[uint8_t(o.value[i + k + 32])] << 4);
    }
  }
}

void to_floats(const Group& o, float* out) {
  for (int i = 0; i < GROUP; ++i) out[i] = o.d[i / 16] * float(o.scale[i / 16]) * float(o.value[i]) - o.dmin * float(o.min[i / 16]) + o.low[i / 32];
}

}  // namespace densil

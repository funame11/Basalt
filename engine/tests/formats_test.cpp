// ggml の形式の復元。
#include "blocks.hpp"

#include <gtest/gtest.h>

#include <bit>

namespace {

struct Case {
  const char* name;
  Enc enc;
  size_t bytes;             // 256 要素のバイト数
  std::vector<int> halves;  // 16 ビットの小数が置かれている位置
  uint64_t want;            // tools/fixtures/ggml_formats.py が、公式ビルドの ggml から求める
};
std::vector<int> every(int step, int count) {
  std::vector<int> v;
  for (int i = 0; i < count; ++i) v.push_back(i * step);
  return v;
}
const Case CASES[] = {
    {"Q2_K", Enc::Q2K, 84, {80, 82}, 0xE0945223C5D83B77},
    {"Q3_K", Enc::Q3K, 110, {108}, 0xDE2E66C1956787DF},
    {"Q4_K", Enc::Q4K, 144, {0, 2}, 0x9538F36FC164E97A},
    {"Q5_K", Enc::Q5K, 176, {0, 2}, 0xEACF249A8330730B},
    {"Q6_K", Enc::Q6K, 210, {208}, 0x216C10C5C5F600F5},
    {"Q8_0", Enc::Q80, 272, every(34, 8), 0xD8A8FFB2FBF0F562},
    {"IQ1_S", Enc::Iq1S, 50, {0}, 0xFF07088AD39ECB94},
    {"IQ1_M", Enc::Iq1M, 56, {54}, 0xD3B9E09053E63664},
    {"IQ2_XXS", Enc::Iq2Xxs, 66, {0}, 0x48695F6410039DE8},
    {"IQ2_XS", Enc::Iq2Xs, 74, {0}, 0xE19798EC29B1C117},
    {"IQ2_S", Enc::Iq2S, 82, {0}, 0xE8CC412BB074581A},
    {"IQ3_XXS", Enc::Iq3Xxs, 98, {0}, 0x81D286771EC88944},
    {"IQ3_S", Enc::Iq3S, 110, {0}, 0x11BE86B0D00F9D6E},
    {"IQ4_XS", Enc::Iq4Xs, 136, {0}, 0x7DA17AE48B53BC86},
    {"IQ4_NL", Enc::Iq4Nl, 144, every(18, 8), 0xF56AF4F974521432},
    {"Q2_0", Enc::Q20, 72, every(18, 4), 0xA91712CD5C9079E0},
};

uint64_t mix(uint64_t x) {
  x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9u, x = (x ^ x >> 27) * 0x94D049BB133111EBu;
  return x ^ x >> 31;
}

}  // namespace

// 52 万要素の乱数のブロックを、ggml と 1 ビットも違わない値に戻す。
TEST(Formats, DecodeLikeGgml) {
  constexpr size_t BLOCKS = 2048;
  for (const Case& c : CASES) {
    ASSERT_EQ(Mat::parts(c.enc).all(), c.bytes) << c.name;
    std::vector<uint8_t> b(BLOCKS * c.bytes);
    uint32_t s = 12345;
    for (auto& x : b) s = s * 1664525u + 1013904223u, x = uint8_t(s >> 24);
    uint64_t sum = 0;
    float v[GROUP];
    for (size_t i = 0; i < BLOCKS; ++i) {
      for (int h : c.halves) b[i * c.bytes + h + 1] &= 0xBF;
      Group o;
      decode(c.enc, &b[i * c.bytes], o);
      to_floats(o, v);
      for (size_t k = 0; k < GROUP; ++k) sum += mix(std::bit_cast<uint32_t>(v[k] + 0.f) ^ (i * GROUP + k) * 0x9E3779B97F4A7C15u);
    }
    EXPECT_EQ(sum, c.want) << c.name;
  }
}

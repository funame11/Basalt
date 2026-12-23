// ggml の形式の復元。
#include "blocks.hpp"
#include "cpu.hpp"
#include "host.hpp"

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
      // RAM 用に開いても、値と係数は変わらない
      const Form f = form(c.enc);
      if (f != Form::Same) {
        const size_t n = Mat::parts(ram_form(c.enc)).all();
        std::vector<uint8_t> open(n);
        open_blocks(c.enc, &b[i * c.bytes], 1, open.data());
        const bool floats = f == Form::F4 || f == Form::F8, nibbles = f == Form::W4 || f == Form::W4Min || f == Form::F4;
        const uint8_t* p = open.data();
        ASSERT_EQ(std::memcmp(p, o.d, floats ? 32 : 4), 0) << c.name;
        p += floats ? 32 : 4;
        if (!floats) {
          ASSERT_EQ(std::memcmp(p, o.scale, 16), 0) << c.name;
          p += 16;
        }
        for (int k = 0; k < GROUP; ++k) ASSERT_EQ(nibbles ? level(c.enc, p[k / 64 * 32 + k % 32] >> k % 64 / 32 * 4 & 15) : int8_t(p[k]), o.value[k]) << c.name;
        p += nibbles ? 128 : 256;
        if (f == Form::W4Min || f == Form::W8Min) {
          ASSERT_TRUE(!std::memcmp(p, &o.dmin, 4) && !std::memcmp(p + 4, o.min, 16)) << c.name;
          p += 20;
        }
        ASSERT_EQ(p, open.data() + n) << c.name;
      }
      for (size_t k = 0; k < GROUP; ++k) sum += mix(std::bit_cast<uint32_t>(v[k] + 0.f) ^ (i * GROUP + k) * 0x9E3779B97F4A7C15u);
    }
    EXPECT_EQ(sum, c.want) << c.name;
  }
}

// CPU の行列積は、すべての形式で参照実装とビット単位で一致する。
TEST(Formats, CpuMatchesTheReference) {
  std::mt19937 rng(9);
  std::normal_distribution<float> n(0, 1);
  constexpr int rows = 5, cols = 3072, groups = cols / GROUP;
  std::vector<Enc> all{Enc::F16, Enc::Bf16};
  for (const Case& c : CASES) all.push_back(c.enc);
  for (const Enc enc : all) {
    const auto m = Blocks::random(enc, rows, cols, rng);
    std::vector<uint8_t> w(Mat::bytes(rows, cols, ram_form(enc)) + 64);
    const Mat open = Mat::at(w.data(), rows, cols, ram_form(enc));
    to_ram_layout(m.raw(), 0, 2, open), to_ram_layout(m.raw(), 2, rows, open);
    for (const int T : {1, 2, 3, 4, 5, 6, 7, 8, 11, 64}) {
      ref::Vec h(size_t(cols) * T), sum(size_t(groups) * T + 8), scale(sum.size()), out(size_t(rows) * T + 1, 5.f);
      std::vector<int8_t> q(h.size());
      std::vector<int> sub(size_t(groups) * T * 8);
      std::vector<ref::Vec> want;
      for (int t = 0; t < T; ++t) {
        ref::Vec x(cols);
        for (int i = 0; i < cols; ++i) h[size_t(i) * T + t] = x[i] = n(rng) * std::pow(10.f, float(t % 7 - 3));
        want.push_back(m.mul(x));
      }
      const Act a{q.data(), sum.data(), scale.data(), sub.data()};
      cpu_quantize(0, groups, T, h.data(), a);
      for (bool vnni : {false, true}) {
        if (vnni && !cpu_has_vnni()) continue;
        cpu_matmul(open, 0, 2, T, a, out.data(), vnni), cpu_matmul(open, 2, rows, T, a, out.data(), vnni);
        for (int r = 0; r < rows; ++r)
          for (int t = 0; t < T; ++t) ASSERT_EQ(out[size_t(r) * T + t], want[t][r]) << "形式 " << uint32_t(enc) << " T=" << T << " VNNI=" << vnni;
        EXPECT_EQ(out.back(), 5.f);
      }
    }
  }
}

// CPU の速さを形式ごとに測る。通常のテストでは動かさない:
//   densil_engine_tests --gtest_also_run_disabled_tests --gtest_filter=Formats.*Throughput
TEST(Formats, DISABLED_CpuThroughput) {
  constexpr int rows = 17408, cols = 5120, copies = 3, groups = cols / GROUP;
  std::mt19937 rng(1);
  Pool pool(physical_cores());
  pool.pin_caller();
  std::printf("  形式       バイト/群    T=1    T=4    T=8 (10 億重み/秒)   開く時間(1 億重み)\n");
  std::vector<std::pair<const char*, Enc>> all;
  for (const Case& c : CASES) all.push_back({c.name, c.enc});
  std::swap(all[0], all[2]);  // Q4_K を基準として、最初と最後に測る
  all.push_back(all[0]);
  for (const auto& [name, enc] : all) {
    const auto small = Blocks::random(enc, 64, cols, rng);
    const size_t bytes = Mat::bytes(rows, cols, ram_form(enc));
    HostMem w(pages(bytes) * copies);
    double open_ns = 0;
    for (int c = 0; c < copies; ++c) {
      const Mat to = Mat::at(w.data() + pages(bytes) * c, rows, cols, ram_form(enc));
      const auto t = Clock::now();
      pool.each(rows, 64, [&](int a, int b) { to_ram_layout(small.raw(), 0, b - a, Mat::at(to.codes + Mat::bytes(a, cols, ram_form(enc)), rows, cols, ram_form(enc))); });
      open_ns = double(ns(t, Clock::now()));
    }
    double rate[3];
    int at = 0;
    for (const int T : {1, 4, 8}) {
      std::vector<int8_t> q(size_t(cols) * T, 77);
      ref::Vec sum(size_t(groups) * T + 8, 1.f), scale(sum), out(size_t(rows) * T);
      std::vector<int> sub(size_t(groups) * T * 8, 5);
      std::vector<double> v;
      pool.awake(true);
      for (int i = 0; i < 90; ++i) {
        const Mat m = Mat::at(w.data() + pages(bytes) * (i % copies), rows, cols, ram_form(enc));
        const auto t = Clock::now();
        pool.each(rows, 32, [&](int a, int b) { cpu_matmul(m, a, b, T, {q.data(), sum.data(), scale.data(), sub.data()}, out.data(), cpu_has_vnni()); });
        v.push_back(double(rows) * cols / double(ns(t, Clock::now())));
      }
      pool.awake(false);
      std::sort(v.begin(), v.end());
      rate[at++] = v[v.size() / 2];
    }
    std::printf("  %-8s   %6zu     %6.1f %6.1f %6.1f        %6.1f ms\n", name, Mat::parts(ram_form(enc)).all(), rate[0], rate[1], rate[2], open_ns / 1e6 / (double(rows) * cols / 1e8));
  }
}

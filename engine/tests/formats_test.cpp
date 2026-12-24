// ggml の形式の復元。
#include "blocks.hpp"
#include "cpu.hpp"
#include "gpu.hpp"
#include "host.hpp"
#include "igpu.hpp"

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
std::vector<int> pairs(int step) {  // 32 要素ごとに 2 つ
  std::vector<int> v;
  for (int i = 0; i < 8; ++i) v.push_back(i * step), v.push_back(i * step + 2);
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
    {"Q4_0", Enc::Q40, 144, every(18, 8), 0x5D43D6623C336888},
    {"Q4_1", Enc::Q41, 160, pairs(20), 0x31801681E07C9964},
    {"Q5_0", Enc::Q50, 176, every(22, 8), 0x8087062BE6482CB0},
    {"Q5_1", Enc::Q51, 192, pairs(24), 0x8C66399937821715},
    {"MXFP4", Enc::Mxfp4, 136, {}, 0xBE8E5A91154522AF},
    {"NVFP4", Enc::Nvfp4, 144, {}, 0xEBBDEE4AE3525DBC},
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
        const Mat::Parts n = Mat::parts(ram_form(c.enc));
        std::vector<uint8_t> value(n.codes), aux(n.aux);
        open_blocks(c.enc, &b[i * c.bytes], 1, value.data(), aux.data());
        const bool floats = many_floats(f), min = has_min(f);
        const uint8_t* p = value.data();
        ASSERT_EQ(n.aux, has_low(f) ? 64u : floats ? 32u : min ? 8u : 4u);
        for (int k = 0; k < (floats ? 16 : 1); ++k) {
          float d;
          uint16_t h;
          std::memcpy(&d, aux.data() + k / 2 * 4, 4), std::memcpy(&h, aux.data() + k * 2, 2);
          ASSERT_EQ(f == Form::F4Half ? ref::half_to_float(h) : d, o.d[k]) << c.name;
        }
        if (has_low(f)) ASSERT_EQ(std::memcmp(aux.data() + 32, o.low, 32), 0) << c.name;
        if (!floats) {
          ASSERT_EQ(std::memcmp(p, o.scale, 16), 0) << c.name;
          p += 16;
        }
        if (min) {
          ASSERT_TRUE(!std::memcmp(aux.data() + 4, &o.dmin, 4) && !std::memcmp(p, o.min, 16)) << c.name;
          p += 16;
        }
        for (int k = 0; k < GROUP; ++k) ASSERT_EQ(nibbles(f) ? level(c.enc, p[k / 64 * 32 + k % 32] >> k % 64 / 32 * 4 & 15) : int8_t(p[k]), o.value[k]) << c.name;
        ASSERT_EQ(p + (nibbles(f) ? 128 : 256), value.data() + n.codes) << c.name;
      }
      for (size_t k = 0; k < GROUP; ++k) sum += mix(std::bit_cast<uint32_t>(v[k] + 0.f) ^ (i * GROUP + k) * 0x9E3779B97F4A7C15u);
    }
    EXPECT_EQ(sum, c.want) << c.name;
  }
}

// CPU と内蔵 GPU の行列積は、すべての形式で参照実装とビット単位で一致する。
TEST(Formats, RamSideMatchesTheReference) {
  std::mt19937 rng(9);
  std::normal_distribution<float> n(0, 1);
  constexpr int rows = 64, cols = 3072, groups = cols / GROUP;
  std::string why;
  const auto ig = Igpu::open(cols, why);
  if (!ig) std::printf("内蔵 GPU なし: %s\n", why.c_str());
  std::vector<Enc> all{Enc::F16, Enc::Bf16};
  for (const Case& c : CASES) all.push_back(c.enc);
  for (const Enc enc : all) {
    const auto m = Blocks::random(enc, rows, cols, rng);
    HostMem w(Mat::bytes(rows, cols, ram_form(enc)));
    const bool igpu = ig && ig->prepare(ram_form(enc));
    EXPECT_EQ(igpu, ig && enc != Enc::F16 && enc != Enc::Bf16);
    Mat open = Mat::at(w.data(), rows, cols, ram_form(enc));
    open.factor = m.factor;
    to_ram_layout(m.raw(), 0, 2, open), to_ram_layout(m.raw(), 2, rows, open);
    for (const int T : {1, 2, 3, 4, 5, 6, 7, 8, 11, 64}) {
      ref::Vec h(size_t(cols) * T), sum(size_t(groups) * T + 8);
      HostMem qs(h.size()), scales(sum.size() * 4), outs((size_t(rows) * T + 1) * 4);
      auto* const q = reinterpret_cast<int8_t*>(qs.data());
      auto *const scale = reinterpret_cast<float*>(scales.data()), *const out = reinterpret_cast<float*>(outs.data());
      std::vector<int> sub(size_t(groups) * T * 8);
      std::vector<ref::Vec> want;
      for (int t = 0; t < T; ++t) {
        ref::Vec x(cols);
        for (int i = 0; i < cols; ++i) h[size_t(i) * T + t] = x[i] = n(rng) * std::pow(10.f, float(t % 7 - 3));
        want.push_back(m.mul(x));
      }
      const Act a{q, sum.data(), scale, sub.data()};
      cpu_quantize(0, groups, T, h.data(), a);
      for (bool vnni : {false, true}) {
        if (vnni && !cpu_has_vnni()) continue;
        out[size_t(rows) * T] = 5;
        cpu_matmul(open, 0, 2, T, a, out, vnni), cpu_matmul(open, 2, rows, T, a, out, vnni);
        for (int r = 0; r < rows; ++r)
          for (int t = 0; t < T; ++t) ASSERT_EQ(out[size_t(r) * T + t], want[t][r]) << "形式 " << uint32_t(enc) << " T=" << T << " VNNI=" << vnni;
        EXPECT_EQ(out[size_t(rows) * T], 5.f);
      }
      if (!igpu || enc == Enc::Q4K) continue;  // Q4_K は blocks_test.cpp で確かめる
      std::memset(outs.data(), 0, outs.size());
      const auto id = [&](const HostMem& m) { return ig->share(m.data(), m.size()); };
      ig->submit({id(qs), -1, -1, id(scales), groups, T}, {{id(w), 0, rows, 0, id(outs), open.enc, open.factor}});
      ig->wait();
      for (int r = 0; r < rows; ++r)
        for (int t = 0; t < T; ++t) ASSERT_EQ(out[size_t(r) * T + t], want[t][r]) << "内蔵 GPU 形式 " << uint32_t(enc) << " T=" << T;
    }
  }
}

// NVIDIA GPU の行列積も、すべての形式で参照実装とビット単位で一致する。
TEST(Formats, GpuMatchesTheReference) {
  std::mt19937 rng(10);
  std::normal_distribution<float> n(0, 1);
  constexpr int rows = 77, cols = 1536, groups = cols / GROUP;
  Gpu g;
  Pool pool({0, 0});
  std::vector<Enc> all{Enc::F16, Enc::Bf16};
  for (const Case& c : CASES) all.push_back(c.enc);
  for (const Enc enc : all) {
    const auto m = Blocks::random(enc, rows, cols, rng);
    uint8_t* const mem = g.alloc(Mat::bytes(96, cols, enc));
    const Mat d = Mat::at(mem, 96, cols, enc);
    // 離れた行へ分けて書いても同じになる
    g.upload_matrix(Mat::at(m.raw().codes + Mat::bytes(64, cols, enc), rows - 64, cols, enc), d, 64, pool);
    g.upload_matrix(Mat::at(m.raw().codes, 64, cols, enc), d, 0, pool);
    Mat view = d;
    view.rows = rows, view.factor = m.factor;
    for (int T = 1; T <= 64; T += T < 18 ? 1 : 23) {
      const auto h = g.share<float>(size_t(cols) * T), out = g.share<float>(size_t(rows) * T), sum = g.share<float>(size_t(groups) * T + 8), scale = g.share<float>(size_t(groups) * T + 8), tmp = g.share<float>(1);
      const auto q = g.share<int8_t>(size_t(cols) * T);
      const auto sub = g.share<int>(size_t(groups) * T * 8);
      std::vector<ref::Vec> want;
      for (int t = 0; t < T; ++t) {
        ref::Vec x(cols);
        for (int i = 0; i < cols; ++i) h.host[size_t(i) * T + t] = x[i] = t % 5 == 3 && i < GROUP ? 0 : n(rng) * std::pow(10.f, float(t % 7 - 3));
        want.push_back(m.mul(x));
      }
      const Act a{q.dev, sum.dev, scale.dev, sub.dev};
      g.vec({.h = h.dev, .n = cols, .T = T}, a, tmp.dev);
      g.matmul(view, a, T, out.dev);
      g.sync();
      int wrong = 0;
      for (int r = 0; r < rows; ++r)
        for (int t = 0; t < T; ++t) wrong += out.host[size_t(r) * T + t] != want[t][r];
      EXPECT_EQ(wrong, 0) << "形式 " << uint32_t(enc) << " T=" << T << " " << out.host[0] << " " << want[0][0];
      if (wrong) break;
    }
    g.free(mem);
  }
}

// NVIDIA GPU の速さを形式ごとに測る。通常のテストでは動かさない。
TEST(Formats, DISABLED_GpuThroughput) {
  // どの形式でも、GPU の L2(32 MB)に収まらない大きさにする
  constexpr int rows = 69632, cols = 5120, groups = cols / GROUP;
  std::mt19937 rng(1);
  Pool pool(physical_cores());
  Gpu g;
  std::printf("  形式       バイト/群   T=1    T=4    T=8    T=16 (10 億重み/秒)   T=8 の 1 重みの時間 / Q4_K\n");
  const char* only = std::getenv("DENSIL_FORMATS");
  double base = 0;
  for (const auto& [name, enc] : {std::pair{"Q4_K", Enc::Q4K}, {"Int4", Enc::Int4}, {"Q3_K", Enc::Q3K}, {"Q2_K", Enc::Q2K}, {"Q5_K", Enc::Q5K}, {"Q6_K", Enc::Q6K}, {"Q8_0", Enc::Q80}, {"IQ1_S", Enc::Iq1S}, {"IQ1_M", Enc::Iq1M}, {"IQ2_XXS", Enc::Iq2Xxs}, {"IQ2_XS", Enc::Iq2Xs}, {"IQ2_S", Enc::Iq2S}, {"IQ3_XXS", Enc::Iq3Xxs}, {"IQ3_S", Enc::Iq3S}, {"IQ4_XS", Enc::Iq4Xs}, {"IQ4_NL", Enc::Iq4Nl}, {"Q2_0", Enc::Q20}, {"Q4_0", Enc::Q40}, {"Q4_1", Enc::Q41}, {"Q5_0", Enc::Q50}, {"Q5_1", Enc::Q51}, {"MXFP4", Enc::Mxfp4}, {"NVFP4", Enc::Nvfp4}, {"F16", Enc::F16}, {"BF16", Enc::Bf16}}) {
    if (only && !std::strstr(only, name)) continue;
    const auto part = enc == Enc::Int4 ? Blocks::random(Enc::Q4K, 512, cols, rng) : Blocks::random(enc, 512, cols, rng);
    uint8_t* const mem = g.alloc(Mat::bytes(rows, cols, enc));
    const Mat d = Mat::at(mem, rows, cols, enc);
    for (int r = 0; r < rows; r += 512) g.upload_matrix(Mat::at(part.raw().codes, 512, cols, enc), d, r, pool);
    double rate[4];
    int at = 0;
    for (const int T : {1, 4, 8, 16}) {
      uint8_t* const buf = g.alloc(size_t(cols) * T + size_t(groups) * T * 40 + size_t(rows) * T * 4 + 1024);
      std::vector<uint8_t> x(size_t(cols) * T + size_t(groups) * T * 40, 7);
      g.upload(buf, x.data(), x.size());
      auto* const f = reinterpret_cast<float*>(buf + size_t(cols) * T);
      const Act a{reinterpret_cast<int8_t*>(buf), f, f + groups * T, reinterpret_cast<int*>(f + 2 * groups * T)};
      auto* const out = reinterpret_cast<float*>(buf + size_t(cols) * T + size_t(groups) * T * 40);
      std::vector<double> v;
      const auto run = [&] {
        const auto t = Clock::now();
        for (int k = 0; k < 5; ++k) g.matmul(d, a, T, out);
        g.sync();
        v.push_back(5. * rows * cols / double(ns(t, Clock::now())));
      };
      // 最初だけ、クロックが上がるまで慣らす
      for (const auto t = Clock::now(); !base && T == 1 && Clock::now() - t < std::chrono::seconds(2);) run();
      v.clear();
      for (int i = 0; i < 12; ++i) run();
      std::sort(v.begin(), v.end());
      rate[at++] = v[v.size() / 2];
      g.free(buf);
    }
    if (enc == Enc::Q4K) base = rate[2];
    std::printf("  %-8s   %6zu     %6.1f %6.1f %6.1f %6.1f          %5.2f\n", name, Mat::parts(enc).all(), rate[0], rate[1], rate[2], rate[3], base / rate[2]);
    g.free(mem);
  }
}

// CPU と内蔵 GPU の速さを、別々に、形式ごとに測る。通常のテストでは動かさない:
//   densil_engine_tests --gtest_also_run_disabled_tests --gtest_filter=Formats.*Throughput
TEST(Formats, DISABLED_RamSideThroughput) {
  constexpr int rows = 17408, cols = 5120, copies = 3, groups = cols / GROUP;
  std::mt19937 rng(1);
  Pool pool(physical_cores());
  pool.pin_caller();
  std::string why;
  std::printf("  形式       バイト/群   CPU T=1    T=8   内蔵 GPU T=1    T=8   (10 億重み/秒)   カーネルを作る時間、1 億重みを開く時間\n");
  std::vector<std::pair<const char*, Enc>> all;
  for (const Case& c : CASES) all.push_back({c.name, c.enc});
  std::swap(all[0], all[2]);  // Q4_K を基準として、最初と最後に測る
  all.push_back(all[0]);
  const char* only = std::getenv("DENSIL_FORMATS");  // 例: "IQ3_S Q2_K"。指定したものだけ測る
  for (const auto& [name, enc] : all) {
    if (only && !std::strstr(only, name)) continue;
    const auto small = Blocks::random(enc, 64, cols, rng);
    const size_t bytes = Mat::bytes(rows, cols, ram_form(enc));
    HostMem w(pages(bytes) * copies);
    double open_ns = 0;
    for (int c = 0; c < copies; ++c) {
      const Mat to = Mat::at(w.data() + pages(bytes) * c, rows, cols, ram_form(enc));
      const auto t = Clock::now();
      pool.each(rows, 64, [&](int a, int b) { 
        const Mat::Parts z = Mat::parts(to.enc);  // 小さな行列を繰り返し並べる
        const size_t n = size_t(a) * groups;
        to_ram_layout(small.raw(), 0, b - a, {to.codes + n * (z.codes + (to.enc == Enc::Q4K ? z.aux : 0)), to.aux + n * z.aux, to.mul, rows, cols, to.enc});
      });
      open_ns = double(ns(t, Clock::now()));
    }
    const auto ig = Igpu::open(cols, why);
    const auto t0 = Clock::now();
    if (ig) ig->prepare(ram_form(enc));
    const double build_ns = double(ns(t0, Clock::now()));
    const int wid = ig ? ig->share(w.data(), w.size()) : 0;
    double rate[4]{};
    int at = 0;
    for (const int T : {1, 8}) {
      HostMem qs(size_t(cols) * T), scales((size_t(groups) * T + 8) * 4), subs(size_t(groups) * T * 32), outs(size_t(rows) * T * 4);
      std::memset(qs.data(), 77, qs.size());
      auto *const scale = reinterpret_cast<float*>(scales.data()), *const out = reinterpret_cast<float*>(outs.data());
      ref::Vec sum(size_t(groups) * T + 8, 1.f);
      const Act x{reinterpret_cast<int8_t*>(qs.data()), sum.data(), scale, reinterpret_cast<int*>(subs.data())};
      std::vector<double> v;
      pool.awake(true);
      for (int i = 0; i < 90; ++i) {
        const Mat m = Mat::at(w.data() + pages(bytes) * (i % copies), rows, cols, ram_form(enc));
        const auto t = Clock::now();
        pool.each(rows, 32, [&](int a, int b) { cpu_matmul(m, a, b, T, x, out, cpu_has_vnni()); });
        v.push_back(double(rows) * cols / double(ns(t, Clock::now())));
      }
      pool.awake(false);
      std::sort(v.begin(), v.end());
      rate[at++] = v[v.size() / 2];
      if (!ig) continue;
      const auto id = [&](const HostMem& m) { return ig->share(m.data(), m.size()); };
      const Igpu::Input in{id(qs), -1, id(subs), id(scales), groups, T};
      const int oid = id(outs);
      v.clear();
      for (int i = 0; i < 40; ++i) {
        const auto t = Clock::now();
        ig->submit(in, {{wid, pages(bytes) * (i % copies), rows, 0, oid, ram_form(enc)}}), ig->wait();
        v.push_back(double(rows) * cols / double(ns(t, Clock::now())));
      }
      std::sort(v.begin(), v.end());
      rate[at + 1] = v[v.size() / 2];
    }
    std::printf("  %-8s   %6zu     %6.1f %6.1f        %6.1f %6.1f          %5.0f ms, %5.1f ms\n", name, Mat::parts(ram_form(enc)).all(), rate[0], rate[1], rate[2], rate[3], build_ns / 1e6, open_ns / 1e6 / (double(rows) * cols / 1e8));
  }
}

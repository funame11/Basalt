// 小さなモデルを C ABI から動かし、参照実装や、別の割り当てと比べる。
#include "basalt_abi.h"
#include "engine.hpp"
#include "reference.hpp"

#include <gtest/gtest.h>

#include <future>
#include <map>

using namespace basalt;

namespace {

constexpr int D = 512, FF = 1024, HEADS = 8, QD = HEADS * HEAD_DIM, V = 256, LAYERS = 4, CONTEXT = 768, WINDOW = 128;
constexpr float SCALE = .4f, CAP = 20;

bool global(int l) { return l % 4 == 3; }

struct Model {
  std::map<std::pair<uint32_t, uint32_t>, ref::Matrix> mats;
  std::map<std::pair<uint32_t, uint32_t>, ref::Vec> vecs;
  Model() {
    std::mt19937 rng(11);
    std::normal_distribution<float> n(1, .2f);
    const auto mat = [&](uint32_t l, Kind k, int r, int c) { mats.emplace(std::pair{l, uint32_t(k)}, ref::Matrix::random(r, c, rng)); };
    const auto vec = [&](uint32_t l, Kind k, int c) {
      ref::Vec v(c);
      for (float& x : v) x = n(rng);
      vecs[{l, uint32_t(k)}] = v;
    };
    mat(BASALT_NO_LAYER, TokenEmbd, V, D), mat(BASALT_NO_LAYER, Output, V, D), vec(BASALT_NO_LAYER, OutputNorm, D);
    for (int l = 0; l < LAYERS; ++l) {
      mat(l, AttnQ, QD, D), mat(l, AttnGate, QD, D), mat(l, AttnK, HEAD_DIM, D), mat(l, AttnV, HEAD_DIM, D), mat(l, AttnOutput, D, QD);
      mat(l, FfnGate, FF, D), mat(l, FfnUp, FF, D), mat(l, FfnDown, D, FF);
      for (Kind k : {AttnNorm, AttnPostNorm, FfnNorm, FfnPostNorm}) vec(l, k, D);
      vec(l, AttnQNorm, HEAD_DIM), vec(l, AttnKNorm, HEAD_DIM);
    }
  }
  // 全トークンのロジット。jitter は、残差に足す前の値に掛ける相対的な揺らぎ
  std::vector<ref::Vec> run(const std::vector<uint32_t>& tokens, float jitter = 0) const {
    std::mt19937 rng(3);
    std::normal_distribution<float> noise(0, 1);
    std::vector<ref::Vec> h;
    for (uint32_t t : tokens) h.push_back(ref::rms_norm(mats.at({BASALT_NO_LAYER, TokenEmbd}).row(t), nullptr, 1e-5));
    const auto add = [&](ref::Vec& a, const ref::Vec& b) {
      for (size_t i = 0; i < a.size(); ++i) a[i] += jitter ? b[i] * (1 + jitter * noise(rng)) : b[i];
    };
    for (uint32_t l = 0; l < LAYERS; ++l) {
      const auto M = [&](Kind k) -> const ref::Matrix& { return mats.at({l, uint32_t(k)}); };
      const auto W = [&](Kind k) { return &vecs.at({l, uint32_t(k)}); };
      std::vector<ref::Vec> ks, vs;
      for (size_t p = 0; p < h.size(); ++p) {
        const auto x = ref::quantize(ref::rms_norm(h[p], W(AttnNorm), 1e-5));
        auto q = ref::matmul(M(AttnQ), x), k = ref::rms_norm(ref::matmul(M(AttnK), x), W(AttnKNorm), 1e-5), v = ref::matmul(M(AttnV), x);
        const auto gate = ref::matmul(M(AttnGate), x);
        if (!global(l)) ref::rope(k.data(), HEAD_DIM, int(p), 5e5);
        for (auto* x : {&k, &v}) global(l) ? ref::q8(x->data(), HEAD_DIM) : ref::f16(x->data(), HEAD_DIM);
        ks.push_back(k), vs.push_back(v);
        std::vector<const float*> kp, vp;
        for (size_t i = global(l) || p < WINDOW ? 0 : p - WINDOW + 1; i <= p; ++i) kp.push_back(ks[i].data()), vp.push_back(vs[i].data());
        ref::Vec a(QD);
        for (int i = 0; i < HEADS; ++i) {
          auto qh = ref::rms_norm(ref::Vec(q.begin() + i * HEAD_DIM, q.begin() + (i + 1) * HEAD_DIM), W(AttnQNorm), 1e-5);
          if (!global(l)) ref::rope(qh.data(), HEAD_DIM, int(p), 5e5);
          const auto o = ref::attend(qh.data(), kp, vp, HEAD_DIM);
          for (int d = 0; d < HEAD_DIM; ++d) a[i * HEAD_DIM + d] = float(o[d] / (1 + std::exp(-double(gate[i * HEAD_DIM + d]))));
        }
        add(h[p], ref::rms_norm(ref::matmul(M(AttnOutput), ref::quantize(a)), W(AttnPostNorm), 1e-8));
        add(h[p], ref::rms_norm(ref::ffn(M(FfnGate), M(FfnUp), M(FfnDown), ref::rms_norm(h[p], W(FfnNorm), 1e-5)), W(FfnPostNorm), 1e-8));
      }
    }
    for (auto& x : h) {
      x = ref::matmul(mats.at({BASALT_NO_LAYER, Output}), ref::quantize(ref::rms_norm(x, &vecs.at({BASALT_NO_LAYER, OutputNorm}), 1e-5)));
      for (float& v : x) v = CAP * std::tanh(v * SCALE / CAP);
    }
    return h;
  }
};
const Model& model() {
  static const Model m;
  return m;
}

struct Handle {
  basalt_engine* e = nullptr;
  uint32_t length = 0;
  explicit Handle(const std::string& places, bool igpu = true, uint64_t vram = 1 << 28, uint64_t pinned = 1 << 26) {
    std::vector<basalt_layer> ls;
    for (int l = 0; l < LAYERS; ++l) ls.push_back({places[l] == 'G' ? 0u : places[l] == 'S' ? 1u : 2u, global(l) ? 0u : WINDOW, global(l) ? 0.f : 5e5f});
    const basalt_config c{sizeof c, LAYERS, D, FF, HEADS, 1, HEAD_DIM, V, CONTEXT, 64, 16, 4, igpu, 1e-5f, 1e-8f, SCALE, CAP, 0, vram, pinned, ls.data()};
    if (basalt_engine_create(&c, &e)) return;
    const auto put = [&](std::pair<uint32_t, uint32_t> id, uint32_t enc, int r, int c2, const void* src, size_t n) {
      const basalt_tensor t{id.second, id.first, enc, uint32_t(r), uint32_t(c2), 0, n};
      void* dst;
      ok(basalt_tensor_begin(e, &t, &dst));
      std::memcpy(dst, src, n);
      ok(basalt_tensor_commit(e));
    };
    for (const auto& [id, m] : model().mats) put(id, BASALT_ENC_INT4_GROUP, m.rows, m.cols, m.blob.data(), m.bytes());
    EXPECT_EQ(basalt_engine_ready(e), BASALT_INVALID) << "重みがそろう前は断る";
    for (const auto& [id, v] : model().vecs) put(id, BASALT_ENC_F32, 1, int(v.size()), v.data(), v.size() * 4);
    ok(basalt_engine_ready(e));
  }
  ~Handle() { basalt_engine_destroy(e); }
  static void ok(basalt_status s) { ASSERT_EQ(s, BASALT_OK) << basalt_last_error(); }

  // tokens を counts の長さずつに分けて計算し、全位置のロジットを返す。
  ref::Vec run(const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& counts, uint32_t from = 0) {
    ref::Vec all;
    for (uint32_t p = from, i = 0; p < tokens.size(); ++i) {
      const uint32_t n = std::min<uint32_t>(counts[i % counts.size()], uint32_t(tokens.size()) - p);
      std::vector<uint32_t> at(n);
      for (uint32_t k = 0; k < n; ++k) at[k] = k;
      ref::Vec l(size_t(n) * V);
      std::vector<basalt_output> out(n);
      const basalt_step s{&tokens[p], at.data(), n, n, p, BASALT_STEP_LOGITS, {0, 0, 1, 0, 0}};
      uint64_t t = 0;
      ok(basalt_step_submit(e, &s, &t));
      ok(basalt_step_wait(e, t, out.data(), l.data()));
      for (uint32_t k = 0; k < n; ++k) EXPECT_EQ(out[k].token, std::max_element(&l[k * V], &l[k * V] + V) - &l[k * V]);
      all.insert(all.end(), l.begin(), l.end());
      p += n;
    }
    return all;
  }
};

std::vector<uint32_t> text(int n) {
  std::mt19937 r(5);
  std::vector<uint32_t> t(n);
  for (auto& x : t) x = r() % V;
  return t;
}
bool equal(const ref::Vec& a, const ref::Vec& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }

}  // namespace

TEST(Abi, LibraryReportsHeaderVersion) { EXPECT_EQ(basalt_abi_version(), BASALT_ABI_VERSION); }

// 丸めの差は、INT8 化の段階で 1 目盛りの差に広がる。その大きさは、参照実装に単精度の丸めと同じ程度の
// 揺らぎを入れて測り、エンジンの差がそれと同程度に収まることを確かめる。
TEST(Engine, MatchesTheReferenceModel) {
  const auto t = text(160);  // ローカル層の範囲(128)より長くする
  auto jittered = std::async(std::launch::async, [&] { return model().run(t, 1e-7f); });
  const auto want = model().run(t), other = jittered.get();
  const auto got = Handle("GGGG").run(t, {16, 1, 7});
  const auto compare = [&](const char* who, auto at) {
    double e = 0, s = 0;
    int agree = 0;
    for (size_t p = 0; p < t.size(); ++p) {
      const float* g = at(p);
      for (int i = 0; i < V; ++i) e += std::pow(double(g[i]) - want[p][i], 2), s += std::pow(double(want[p][i]), 2);
      agree += std::max_element(g, g + V) - g == std::max_element(want[p].begin(), want[p].end()) - want[p].begin();
    }
    std::printf("%s: ロジットの相対誤差 %.2e、最大のトークンの一致 %d / %zu\n", who, std::sqrt(e / s), agree, t.size());
    return std::sqrt(e / s);
  };
  const double floor = compare("揺らぎを入れた参照実装", [&](size_t p) { return other[p].data(); });
  const double error = compare("エンジン", [&](size_t p) { return &got[p * V]; });
  EXPECT_LT(error, 1.5 * floor);
}

// 担当の割り当て、まとめるトークン数、内蔵 GPU の割合を変えても、結果はビット単位で同じ。
TEST(Engine, PlacementDoesNotChangeTheResult) {
  const auto t = text(700);
  const auto want = Handle("GGGG").run(t, {16});
  for (const char* places : {"RRRR", "SSSS", "GSRG", "RSSR", "SRGS"})
    for (bool igpu : {false, true}) {
      Handle h(places, igpu);
      EXPECT_TRUE(equal(h.run(t, {1, 16, 3, 8, 13}), want)) << places << " 内蔵 GPU " << igpu;
      for (float f : {0.f, .3f, 1.f}) {
        ASSERT_EQ(basalt_engine_set_igpu_share(h.e, f, 1 - f), BASALT_OK);
        EXPECT_TRUE(equal(h.run(t, {16, 5}), want)) << places << " 割合 " << f;
      }
    }
}

TEST(Engine, RewindAndPrefillWithoutOutputs) {
  const auto t = text(400);
  Handle h("GSRG");
  const auto want = h.run(t, {16});
  // 64 トークンずつ、出力なしで進めてから最後だけ求める
  uint64_t k;
  for (uint32_t p = 0; p < 384; p += 64) {
    const basalt_step s{&t[p], nullptr, 64, 0, p, 0, {0, 0, 1, 0, 0}};
    Handle::ok(basalt_step_submit(h.e, &s, &k));
    Handle::ok(basalt_step_wait(h.e, k, nullptr, nullptr));
  }
  EXPECT_TRUE(equal(h.run(t, {16}, 384), ref::Vec(want.begin() + 384 * V, want.end())));
  EXPECT_TRUE(equal(h.run(t, {9}, 340), ref::Vec(want.begin() + 340 * V, want.end()))) << "60 個戻す";
  const basalt_step far{&t[0], nullptr, 1, 0, 300, 0, {0, 0, 1, 0, 0}};
  EXPECT_EQ(basalt_step_submit(h.e, &far, &k), BASALT_INVALID);
}

TEST(Engine, MaskArrivesDuringTheStep) {
  Handle h("GRSG");
  const uint32_t tok = 3, at = 0;
  const basalt_step s{&tok, &at, 1, 1, 0, BASALT_STEP_MASK, {9, 1, 1, 0, 0}};
  uint64_t k;
  basalt_output o;
  std::vector<uint32_t> bits(V / 32);
  bits[2] = 1 << 5;
  Handle::ok(basalt_step_submit(h.e, &s, &k));
  EXPECT_EQ(basalt_step_mask(h.e, k, bits.data(), 1), BASALT_INVALID);
  Handle::ok(basalt_step_mask(h.e, k, bits.data(), V / 32));
  Handle::ok(basalt_step_wait(h.e, k, &o, nullptr));
  EXPECT_EQ(o.token, 69u);
  Handle::ok(basalt_step_submit(h.e, &s, &k));  // マスクを待っている途中で破棄しても止まらない
}

TEST(Engine, StatsAccountForEveryLayer) {
  Handle h("GSRR");
  const auto t = text(64);
  h.run(t, {8});
  basalt_stats s;
  basalt_info i;
  Handle::ok(basalt_engine_stats(h.e, &s));
  Handle::ok(basalt_engine_info(h.e, &i));
  const size_t layer = 2 * Mat::bytes(FF, D) + Mat::bytes(D, FF);
  EXPECT_EQ(s.steps, 8u);
  EXPECT_EQ(s.tokens, 64u);
  EXPECT_EQ(s.resident_bytes, 8 * layer);
  EXPECT_EQ(s.streamed_bytes, 8 * layer);
  EXPECT_EQ(s.ram_bytes, 16 * layer);
  EXPECT_EQ(s.cpu_bytes + s.igpu_bytes, s.ram_bytes);
  EXPECT_GE(s.copy_bytes, 8 * layer);
  EXPECT_GT(s.gpu_busy_ns, 0u);
  EXPECT_LT(s.gpu_busy_ns, s.step_ns);
  EXPECT_LE(i.vram_used, i.vram_budget);
  EXPECT_GT(i.pcie_peak, 1e9);
  basalt_layer_time times[8];
  uint32_t n;
  Handle::ok(basalt_engine_timeline(h.e, times, 8, &n));
  ASSERT_EQ(n, 2u);
  EXPECT_EQ(times[1].layer, 3u);
  EXPECT_GT(times[1].begin, times[0].end);
}

TEST(Engine, RefusesWhatDoesNotFit) {
  EXPECT_EQ(Handle("GGGG", false, 1 << 20).e, nullptr);
  EXPECT_NE(std::string(basalt_last_error()).find("予算"), std::string::npos);
  EXPECT_EQ(Handle("GSSG", false, 1 << 28, 1 << 20).e, nullptr);
  EXPECT_NE(std::string(basalt_last_error()).find("固定メモリ"), std::string::npos);
  Handle h("GGGG");
  const uint32_t bad = V;
  uint64_t k;
  const basalt_step s{&bad, nullptr, 1, 0, 0, 0, {0, 0, 1, 0, 0}};
  EXPECT_EQ(basalt_step_submit(h.e, &s, &k), BASALT_INVALID);
  EXPECT_EQ(basalt_step_wait(h.e, 1, nullptr, nullptr), BASALT_INVALID);
}

// 作っては壊すことを繰り返しても、VRAM が減っていかない。
TEST(Engine, ReleasesEverything) {
  const auto free_mib = [] {
    Gpu g;
    return g.free_bytes() >> 20;
  };
  { Handle warm("GSRG"); }
  const auto before = free_mib();
  for (int i = 0; i < 20; ++i) {
    Handle h("GSRG");
    ASSERT_NE(h.e, nullptr) << basalt_last_error();
  }
  EXPECT_LE(before, free_mib() + 16);
}

// 構造ごとの違い(偏り、正規化の位置と幅、係数、RoPE の補正)。Q の幅は埋め込みと違い、寸法は 512 の倍数でも 32 の倍数でもないものを使う。
#include "densil_abi.h"
#include "blocks.hpp"
#include "engine.hpp"

#include <gtest/gtest.h>

#include <future>
#include <map>

using namespace densil;

namespace {

constexpr int D = 768, FF = 1280, HD = HEAD_DIM, HEADS = 8, KV = 2, QD = HEADS * HD, KD = KV * HD, V = 250, LAYERS = 4, CONTEXT = 512, WINDOW = 40;
constexpr float EPS = 1e-6f, THETA = 1e6f;
using Id = std::pair<uint32_t, uint32_t>;

struct Shape {
  const char* name;
  uint32_t features = 0;
  bool bias = false, factors = false;
  int rope = HD;                 // 回す要素の数
  bool windows = false;          // 4 層に 3 層がローカル層
  bool whole = false;            // 全体を見るが、KV は f16 で持つ
  bool still = false;            // グローバル層では RoPE を使わない
  float embed = 1, residual = 1, attn = 0, turn = 1, logit = 1;
  float beta = 0, origin = 0;
};
constexpr uint32_t QK = DENSIL_MODEL_QK_NORM, POST = DENSIL_MODEL_POST_NORM, HALF = DENSIL_MODEL_HALF_ROPE, NO_PRE = DENSIL_MODEL_NO_PRE_NORM;
const Shape SHAPES[] = {
    {.name = "qwen2", .features = HALF, .bias = true, .whole = true},  // seed_oss も同じ
    {.name = "mistral3", .factors = true, .turn = 1.2f, .beta = .1f, .origin = 16},
    {.name = "granite", .embed = 12, .residual = .22f, .attn = .0078125f, .logit = .125f},
    {.name = "glm4", .features = POST, .bias = true, .rope = 64},
    {.name = "olmo2", .features = QK | POST | HALF | NO_PRE | DENSIL_MODEL_WIDE_QK_NORM | DENSIL_MODEL_GLOBAL_SCALING, .factors = true, .windows = true, .turn = 1.2f},
    {.name = "exaone4", .features = QK | POST | HALF | NO_PRE, .windows = true, .still = true},
};

struct Model {
  Shape z;
  std::map<Id, Blocks> mats;
  std::map<Id, ref::Vec> vecs;
  std::vector<float> factors;

  bool has(uint32_t f) const { return z.features & f; }
  bool local(uint32_t l) const { return z.whole || (z.windows && l % 4 != 3); }
  int window(uint32_t l) const { return !local(l) ? 0 : z.whole ? 1 << 30 : WINDOW; }  // LayerConfig::WHOLE と同じ
  float theta(uint32_t l) const { return z.still && !local(l) ? 0 : THETA; }
  explicit Model(const Shape& shape) : z(shape) {
    std::mt19937 rng(31);
    const auto mat = [&](uint32_t l, uint32_t k, int r, int c, Enc e = Enc::Q4K) { mats.emplace(Id{l, k}, Blocks::random(e, r, c, rng)); };
    const auto vec = [&](uint32_t l, uint32_t k, int c, float mean = 1) {
      std::normal_distribution<float> n(mean, .2f);
      auto& v = vecs[{l, k}];
      for (int j = 0; j < c; ++j) v.push_back(n(rng));
    };
    mat(DENSIL_NO_LAYER, TokenEmbd, V, D), mat(DENSIL_NO_LAYER, Output, V, D, Enc::Q6K), vec(DENSIL_NO_LAYER, OutputNorm, D);
    const bool wide = has(DENSIL_MODEL_WIDE_QK_NORM);
    for (uint32_t l = 0; l < LAYERS; ++l) {
      if (!has(NO_PRE)) vec(l, AttnNorm, D), vec(l, FfnNorm, D);
      if (has(POST)) vec(l, AttnPostNorm, D), vec(l, FfnPostNorm, D);
      if (has(QK)) vec(l, AttnQNorm, wide ? QD : HD), vec(l, AttnKNorm, wide ? KD : HD);
      if (z.bias) vec(l, AttnQBias, QD, .1f), vec(l, AttnKBias, KD, -.1f), vec(l, AttnVBias, KD, .1f);
      mat(l, AttnQ, QD, D), mat(l, AttnK, KD, D, Enc::Q6K), mat(l, AttnV, KD, D), mat(l, AttnOutput, D, QD);
      mat(l, FfnGate, FF, D, l % 2 ? Enc::Q6K : Enc::Q4K), mat(l, FfnUp, FF, D), mat(l, FfnDown, D, FF);
    }
    if (z.factors)
      for (int i = 0; i < z.rope / 2; ++i) factors.push_back(1 + float(i) / 8);
  }
  void turn(float* v, uint32_t l, size_t p) const {
    if (theta(l) == 0) return;
    const bool scaled = !has(DENSIL_MODEL_GLOBAL_SCALING) || !local(l);
    const int n = z.rope, half = n / 2;
    for (int i = 0; i < half; ++i) {
      float &a = v[has(HALF) ? i : 2 * i], &b = v[has(HALF) ? i + half : 2 * i + 1];
      const double w = double(p) * std::pow(double(THETA), -2. * i / n) / (scaled && z.factors ? factors[size_t(i)] : 1.), m = scaled ? z.turn : 1, c = std::cos(w) * m, s = std::sin(w) * m, x = a, y = b;
      a = float(x * c - y * s), b = float(x * s + y * c);
    }
  }
  std::vector<ref::Vec> run(const std::vector<uint32_t>& tokens, float jitter, unsigned seed) const {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0, 1);
    std::vector<ref::Vec> h;
    for (uint32_t t : tokens) {
      h.push_back(mats.at({DENSIL_NO_LAYER, TokenEmbd}).row(int(t)));
      for (float& x : h.back()) x *= z.embed;
    }
    for (uint32_t l = 0; l < LAYERS; ++l) {
      const auto M = [&](uint32_t k, const ref::Vec& x) { return mats.at({l, k}).mul(x); };
      const auto N = [&](bool on, uint32_t k, const ref::Vec& x) { return on ? ref::rms_norm(x, &vecs.at({l, k}), EPS) : x; };
      const auto add = [&](ref::Vec& a, const ref::Vec& b) {
        for (size_t i = 0; i < a.size(); ++i) a[i] += b[i] * z.residual * (jitter ? 1 + jitter * noise(rng) : 1);
      };
      // ヘッドごとに分けて並べた Q、K、V
      const auto project = [&](uint32_t k, uint32_t bias, uint32_t norm, const ref::Vec& x, size_t p) {
        auto v = M(k, x);
        if (z.bias)
          for (size_t i = 0; i < v.size(); ++i) v[i] += vecs.at({l, bias})[i];
        if (norm && has(QK) && has(DENSIL_MODEL_WIDE_QK_NORM)) v = N(true, norm, v);
        for (size_t i = 0; i < v.size(); i += HD) {
          ref::Vec one(v.begin() + ptrdiff_t(i), v.begin() + ptrdiff_t(i + HD));
          if (norm) one = N(has(QK) && !has(DENSIL_MODEL_WIDE_QK_NORM), norm, one), turn(one.data(), l, p);
          if (k != AttnQ) local(l) ? ref::f16(one.data(), HD) : ref::q8(one.data(), HD);
          std::copy(one.begin(), one.end(), v.begin() + ptrdiff_t(i));
        }
        return v;
      };
      std::vector<ref::Vec> ks, vs;
      for (size_t p = 0; p < h.size(); ++p) {
        const auto x = N(!has(NO_PRE), AttnNorm, h[p]);
        auto q = project(AttnQ, AttnQBias, AttnQNorm, x, p);
        ks.push_back(project(AttnK, AttnKBias, AttnKNorm, x, p)), vs.push_back(project(AttnV, AttnVBias, 0, x, p));
        const double by = (z.attn > 0 ? z.attn * std::sqrt(double(HD)) : 1) * (z.beta > 0 ? 1 + z.beta * std::log(1 + std::floor(double(p) / z.origin)) : 1);
        for (float& y : q) y = float(y * by);
        ref::Vec a;
        for (int e = 0; e < HEADS; ++e) {
          std::vector<const float*> kp, vp;
          for (size_t i = local(l) && p >= size_t(window(l)) ? p - size_t(window(l)) + 1 : 0; i <= p; ++i) kp.push_back(&ks[i][size_t(e / (HEADS / KV)) * HD]), vp.push_back(&vs[i][size_t(e / (HEADS / KV)) * HD]);
          for (double y : ref::attend(&q[size_t(e) * HD], kp, vp, HD)) a.push_back(float(y));
        }
        add(h[p], N(has(POST), AttnPostNorm, M(AttnOutput, a)));
        const auto y = N(!has(NO_PRE), FfnNorm, h[p]);
        auto g = M(FfnGate, y);
        const auto u = M(FfnUp, y);
        for (size_t i = 0; i < g.size(); ++i) g[i] = ref::swiglu(g[i], u[i]);
        add(h[p], N(has(POST), FfnPostNorm, M(FfnDown, g)));
      }
    }
    for (auto& x : h) {
      x = mats.at({DENSIL_NO_LAYER, Output}).mul(ref::rms_norm(x, &vecs.at({DENSIL_NO_LAYER, OutputNorm}), EPS));
      for (float& y : x) y *= z.logit;
    }
    return h;
  }
};

void ok(densil_status s) { ASSERT_EQ(s, DENSIL_OK) << densil_last_error(); }

struct Handle {
  densil_engine* e = nullptr;
  Handle(const Model& m, const std::string& places, bool igpu = true) {
    std::vector<densil_layer> ls;
    for (uint32_t l = 0; l < LAYERS; ++l) {
      const uint32_t p = places[l] == 'G' ? 0 : places[l] == 'S' ? 1 : 2;
      ls.push_back({p, 1u << p, 0, uint32_t(m.window(l)), m.theta(l), 0});
    }
    densil_config c{};
    c.n_layer = LAYERS, c.d_model = D, c.d_ff = FF, c.n_head = HEADS, c.n_kv_head = KV, c.head_dim = HD, c.vocab = V;
    c.context = CONTEXT, c.max_batch = 64, c.max_picks = 64, c.max_seqs = 2, c.global_blocks = c.local_blocks = 4, c.threads = 4, c.use_igpu = igpu;
    c.norm_eps = c.post_norm_eps = EPS, c.logit_scale = m.z.logit, c.features = m.z.features;
    c.vram_budget = 1 << 28, c.pinned_budget = 1 << 26, c.layers = ls.data(), c.rope_dims = uint32_t(m.z.rope);
    if (m.z.factors) c.rope_factors = m.factors.data();
    c.embed_scale = m.z.embed, c.residual_scale = m.z.residual, c.attn_scale = m.z.attn, c.rope_scale = m.z.turn, c.temp_beta = m.z.beta, c.temp_origin = m.z.origin;
    ref::Weights w;
    for (const auto& [id, b] : m.mats) w.add(id.first, id.second, uint32_t(b.enc), size_t(b.rows), size_t(b.cols), b.b.data(), b.b.size());
    for (const auto& [id, v] : m.vecs) w.add(id.first, id.second, DENSIL_ENC_F32, 1, v.size(), v.data(), v.size() * 4);
    c.struct_size = sizeof c, c.tensors = w.list.data(), c.n_tensors = uint32_t(w.list.size());
    ok(densil_engine_create(&c, &e));
    if (e) ok(w.load(e));
  }
  ~Handle() { densil_engine_destroy(e); }
  // マスクで選べるトークンを 1 つに絞ったときの答えも確かめる
  ref::Vec run(const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& counts) {
    ref::Vec all;
    const uint32_t blocks[] = {2, 1};
    densil_seq q{blocks, blocks, 2, 0, 0, 0};
    for (uint32_t i = 0; q.length < tokens.size(); ++i) {
      const uint32_t n = std::min(counts[i % counts.size()], uint32_t(tokens.size()) - q.length), only = V - 1 - i % 3, words = (V + 31) / 32;
      std::vector<densil_token> b;
      std::vector<densil_pick> picks;
      std::vector<uint32_t> taken, bits(words);
      for (uint32_t k = 0; k < n; ++k) b.push_back({tokens[q.length + k], 0, k ? k - 1 : DENSIL_NONE}), picks.push_back({k, k ? DENSIL_NONE : 0, {0, 0, 1, 0, 0}}), taken.push_back(k);
      bits[only / 32] = 1u << only % 32;
      const densil_step s{&q, b.data(), picks.data(), 1, n, n, 1, DENSIL_STEP_LOGITS, 0};
      uint64_t t = 0;
      std::vector<densil_output> out(n);
      ref::Vec l(size_t(n) * V);
      ok(densil_step_submit(e, &s, &t));
      ok(densil_step_mask(e, t, bits.data(), words));
      ok(densil_step_wait(e, t, out.data(), l.data()));
      for (uint32_t k = 0; k < n; ++k) EXPECT_EQ(out[k].token, k ? uint32_t(std::max_element(&l[k * V], &l[k * V] + V) - &l[k * V]) : only);
      const densil_commit c{q, taken.data(), n, 0, DENSIL_NONE, 0};
      ok(densil_step_commit(e, t, &c, 1));
      q.length += n;
      all.insert(all.end(), l.begin(), l.end());
    }
    return all;
  }
};

class Arch : public testing::TestWithParam<Shape> {};

// 参照実装に単精度の丸めと同じ程度の揺らぎを入れたときと、同じ程度の差に収まる。担当とまとめ方を変えても、結果はビット単位で同じ。
TEST_P(Arch, MatchesTheReferenceModelInEveryPlacement) {
  const Model m(GetParam());
  std::mt19937 r(5);
  std::vector<uint32_t> t(100);
  for (auto& x : t) x = r() % V;
  std::vector<std::future<std::vector<ref::Vec>>> runs;
  for (unsigned i = 0; i < 4; ++i) runs.push_back(std::async(std::launch::async, [&, i] { return m.run(t, i ? 1e-7f : 0, i); }));
  const auto want = runs[0].get();
  const auto error = [&](auto at) {
    double e = 0, s = 0;
    for (size_t p = 0; p < t.size(); ++p)
      for (int i = 0; i < V; ++i) e += std::pow(double(at(p)[i]) - want[p][size_t(i)], 2), s += std::pow(double(want[p][size_t(i)]), 2);
    return std::sqrt(e / s);
  };
  double floor = 0;
  for (size_t i = 1; i < 4; ++i) {
    const auto other = runs[i].get();
    floor = std::max(floor, error([&](size_t p) { return other[p].data(); }));
  }
  const auto got = Handle(m, "GGGG").run(t, {16, 1, 7});
  const double e = error([&](size_t p) { return &got[p * V]; });
  std::printf("%s: 揺らぎ %.2e、エンジン %.2e\n", m.z.name, floor, e);
  EXPECT_LT(e, 2 * floor);
  for (const char* places : {"RRRR", "SSSS", "GSRG"})
    for (bool igpu : {false, true}) EXPECT_TRUE(Handle(m, places, igpu).run(t, {1, 32, 2, 3, 13}) == got) << places << " 内蔵 GPU " << igpu;
}
INSTANTIATE_TEST_SUITE_P(All, Arch, testing::ValuesIn(SHAPES), [](const auto& i) { return std::string(i.param.name); });

}  // namespace

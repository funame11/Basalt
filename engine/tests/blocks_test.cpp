// ggml の形式と、それが行列ごとに混ざるモデル(Llama 系、Qwen3)。
#include "densil_abi.h"
#include "blocks.hpp"
#include "cpu.hpp"
#include "engine.hpp"
#include "gpu.hpp"
#include "igpu.hpp"

#include <gtest/gtest.h>

#include <future>
#include <map>

using namespace densil;

namespace {

constexpr int D = 512, FF = 1024, HEADS = 4, QD = HEADS * HEAD_DIM, V = 256, LAYERS = 3, CONTEXT = 768;
using Id = std::pair<uint32_t, uint32_t>;

// 構造の違い。Qwen3 は QK-norm と、前半と後半を組にする RoPE。Llama 3.1 は、周波数を割る RoPE
struct Shape {
  bool qwen;
  int kv_heads;
};
struct Model {
  Shape s;
  std::map<Id, Blocks> mats;
  std::map<Id, ref::Vec> vecs;
  ref::Vec factors;
  explicit Model(Shape shape) : s(shape) {
    std::mt19937 rng(17);
    std::normal_distribution<float> n(1, .2f);
    // すべての形式を順に使う。行列は 23 個なので、最後の Q5_0 だけは現れない(Formats の試験で確かめる)
    constexpr Enc all[] = {Enc::Q4K, Enc::Iq3Xxs, Enc::Q6K, Enc::Iq2S, Enc::Q80, Enc::Iq4Xs, Enc::Q3K, Enc::Bf16, Enc::Iq2Xs, Enc::Q5K, Enc::Iq3S, Enc::F16, Enc::Iq2Xxs, Enc::Iq4Nl, Enc::Q2K, Enc::Iq1M, Enc::Q20, Enc::Iq1S, Enc::Q40, Enc::Nvfp4, Enc::Q51, Enc::Mxfp4, Enc::Q41, Enc::Q50};
    int i = 0;
    const auto mat = [&](uint32_t l, Kind k, int r, int c) { mats.emplace(Id{l, k}, Blocks::random(all[i++ % std::size(all)], r, c, rng)); };
    const auto vec = [&](uint32_t l, Kind k, int c) {
      auto& v = vecs[{l, k}];
      for (int j = 0; j < c; ++j) v.push_back(n(rng));
    };
    mat(DENSIL_NO_LAYER, TokenEmbd, V, D), mat(DENSIL_NO_LAYER, Output, V, D), vec(DENSIL_NO_LAYER, OutputNorm, D);
    const int kd = s.kv_heads * HEAD_DIM;
    for (uint32_t l = 0; l < LAYERS; ++l) {
      mat(l, AttnQ, QD, D), mat(l, AttnK, kd, D), mat(l, AttnV, kd, D), mat(l, AttnOutput, D, QD);
      mat(l, FfnGate, FF, D), mat(l, FfnUp, FF, D), mat(l, FfnDown, D, FF);
      vec(l, AttnNorm, D), vec(l, FfnNorm, D);
      if (s.qwen) vec(l, AttnQNorm, HEAD_DIM), vec(l, AttnKNorm, HEAD_DIM);
    }
    if (!s.qwen)
      for (int k = 0; k < HEAD_DIM / 2; ++k) factors.push_back(k < 30 ? 1.f : 8.f);
  }
  void rope(float* v, int pos) const {
    for (int k = 0; k < HEAD_DIM / 2; ++k) {
      float &u = v[s.qwen ? k : 2 * k], &w = v[s.qwen ? k + HEAD_DIM / 2 : 2 * k + 1];
      const double a = pos * std::pow(1e6, -2. * k / HEAD_DIM) / (s.qwen ? 1. : factors[k]), c = std::cos(a), z = std::sin(a), x = u, y = w;
      u = float(x * c - y * z), w = float(x * z + y * c);
    }
  }
  std::vector<ref::Vec> run(const std::vector<uint32_t>& tokens, float jitter = 0, unsigned seed = 0) const {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0, 1);
    std::vector<ref::Vec> h;
    for (uint32_t t : tokens) h.push_back(mats.at({DENSIL_NO_LAYER, TokenEmbd}).row(int(t)));
    const auto add = [&](ref::Vec& a, const ref::Vec& b) {
      for (size_t i = 0; i < a.size(); ++i) a[i] += jitter ? b[i] * (1 + jitter * noise(rng)) : b[i];
    };
    for (uint32_t l = 0; l < LAYERS; ++l) {
      const auto M = [&](Kind k, const ref::Vec& x) { return mats.at({l, k}).mul(x); };
      const auto W = [&](Kind k) { return &vecs.at({l, k}); };
      std::vector<ref::Vec> ks, vs;
      for (size_t p = 0; p < h.size(); ++p) {
        const auto x = ref::rms_norm(h[p], W(AttnNorm), 1e-6);
        const auto split = [&](ref::Vec v, const ref::Vec* norm, bool turn, bool kv) {
          ref::Vec o;
          for (size_t i = 0; i < v.size(); i += HEAD_DIM) {
            ref::Vec one(v.begin() + ptrdiff_t(i), v.begin() + ptrdiff_t(i + HEAD_DIM));
            if (norm) one = ref::rms_norm(one, norm, 1e-6);
            if (turn) rope(one.data(), int(p));
            if (kv) ref::q8(one.data(), HEAD_DIM);
            o.insert(o.end(), one.begin(), one.end());
          }
          return o;
        };
        const auto q = split(M(AttnQ, x), s.qwen ? W(AttnQNorm) : nullptr, true, false);
        ks.push_back(split(M(AttnK, x), s.qwen ? W(AttnKNorm) : nullptr, true, true)), vs.push_back(split(M(AttnV, x), nullptr, false, true));
        ref::Vec a;
        for (int e = 0; e < HEADS; ++e) {
          std::vector<const float*> kp, vp;
          const int at = e / (HEADS / s.kv_heads) * HEAD_DIM;
          for (size_t i = 0; i <= p; ++i) kp.push_back(&ks[i][at]), vp.push_back(&vs[i][at]);
          for (double v : ref::attend(&q[e * HEAD_DIM], kp, vp, HEAD_DIM)) a.push_back(float(v));
        }
        add(h[p], M(AttnOutput, a));
        const auto y = ref::rms_norm(h[p], W(FfnNorm), 1e-6);
        auto g = M(FfnGate, y);
        const auto u = M(FfnUp, y);
        for (size_t i = 0; i < g.size(); ++i) g[i] = ref::swiglu(g[i], u[i]);
        add(h[p], M(FfnDown, g));
      }
    }
    for (auto& x : h) x = mats.at({DENSIL_NO_LAYER, Output}).mul(ref::rms_norm(x, &vecs.at({DENSIL_NO_LAYER, OutputNorm}), 1e-6));
    return h;
  }
  uint32_t features() const { return s.qwen ? DENSIL_MODEL_QK_NORM | DENSIL_MODEL_HALF_ROPE : 0; }
};

ref::Weights weights(const Model& m) {
  ref::Weights w;
  for (const auto& [id, b] : m.mats) w.add(id.first, id.second, uint32_t(b.enc), size_t(b.rows), size_t(b.cols), b.b.data(), b.b.size()), w.list.back().factor = b.factor;
  for (const auto& [id, v] : m.vecs) w.add(id.first, id.second, DENSIL_ENC_F32, 1, v.size(), v.data(), v.size() * 4);
  return w;
}
// places は層ごとの FFN の担当。G は常駐、S は転送、R は RAM。backed なら、常駐する層の重みを RAM にも置く
densil_status create(const Model& m, const ref::Weights& w, uint64_t vram, densil_engine** e, const std::string& places = "GGG", bool igpu = false, bool backed = false) {
  std::vector<densil_layer> ls;
  for (char c : places) {
    const uint32_t p = c == 'G' ? 0 : c == 'S' ? 1 : 2;
    ls.push_back({p, 1u << p | (backed ? 4u : 0u), DENSIL_PLACE_RESIDENT, 0, 1e6f, 0, 1});
  }
  densil_config c{};
  c.n_layer = LAYERS, c.d_model = D, c.d_ff = FF, c.n_head = HEADS, c.n_kv_head = uint32_t(m.s.kv_heads), c.head_dim = HEAD_DIM, c.vocab = V;
  c.context = CONTEXT, c.max_batch = 64, c.max_picks = 32, c.max_seqs = 1, c.global_blocks = c.local_blocks = 3, c.threads = 4, c.use_igpu = igpu;
  c.norm_eps = 1e-6f, c.post_norm_eps = 1e-6f, c.logit_scale = 1, c.features = m.features();
  c.vram_budget = vram, c.pinned_budget = 1 << 26, c.layers = ls.data(), c.rope_factors = m.factors.empty() ? nullptr : m.factors.data();
  return w.create(c, e);
}
void ok(densil_status s) { ASSERT_EQ(s, DENSIL_OK) << densil_last_error(); }
// counts の長さずつに分けて計算し、全位置のロジットを返す。
ref::Vec run(densil_engine* e, const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& counts) {
  const uint32_t blocks[] = {2, 0, 1};
  ref::Vec all;
  uint32_t length = 0;
  for (size_t i = 0; length < tokens.size(); ++i) {
    const uint32_t n = std::min(counts[i % counts.size()], uint32_t(tokens.size()) - length);
    std::vector<densil_token> ts;
    std::vector<densil_pick> picks;
    std::vector<uint32_t> taken;
    for (uint32_t k = 0; k < n; ++k) ts.push_back({tokens[length + k], 0, k ? k - 1 : DENSIL_NONE}), picks.push_back({k, DENSIL_NONE, {0, 0, 1, 0, 0}}), taken.push_back(k);
    densil_seq seq{blocks, blocks, 3, length};
    const densil_step s{&seq, ts.data(), picks.data(), 1, n, n, 0, DENSIL_STEP_LOGITS, 0};
    uint64_t t = 0;
    ok(densil_step_submit(e, &s, &t));
    std::vector<densil_output> out(n);
    ref::Vec l(size_t(n) * V);
    ok(densil_step_wait(e, t, out.data(), l.data()));
    const densil_commit c{seq, taken.data(), n, 0, DENSIL_NONE, 0};
    ok(densil_step_commit(e, t, &c, 1));
    all.insert(all.end(), l.begin(), l.end());
    length += n;
  }
  return all;
}
double error(const float* got, const std::vector<ref::Vec>& want) {
  double e = 0, s = 0;
  for (size_t p = 0; p < want.size(); ++p)
    for (int i = 0; i < V; ++i) e += std::pow(double(got[p * V + i]) - want[p][i], 2), s += std::pow(double(want[p][i]), 2);
  return std::sqrt(e / s);
}

}  // namespace

// Q4_K と Q6_K の行列積は、参照実装とビット単位で一致する。
TEST(Blocks, MatmulMatchesTheReference) {
  std::mt19937 rng(5);
  const int rows = 320, cols = 4096 + 512;
  Gpu g;
  Pool pool({0, 0});
  for (const Enc enc : {Enc::Q4K, Enc::Q6K}) {
    const auto m = Blocks::random(enc, rows, cols, rng);
    const Mat d = Mat::at(g.alloc(m.b.size()), rows, cols, enc);
    g.upload_matrix(m.raw(), d, 0, pool);
    for (const int T : {1, 2, 3, 5, 8, 16, 21, 64}) {
      std::normal_distribution<float> n;
      const auto h = g.share<float>(size_t(cols) * T), out = g.share<float>(size_t(rows) * T), sum = g.share<float>(size_t(cols / GROUP) * T), scale = g.share<float>(size_t(cols / GROUP) * T), tmp = g.share<float>(1);
      const auto q = g.share<int8_t>(size_t(cols) * T);
      const auto sub = g.share<int>(size_t(cols / GROUP) * T * 8);
      std::vector<ref::Vec> x(T, ref::Vec(cols));
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < cols; ++i) h.host[size_t(i) * T + t] = x[t][i] = t % 5 == 3 && i < GROUP ? 0 : n(rng) * std::pow(10.f, float(t % 7 - 3));
      const Act a{q.dev, sum.dev, scale.dev, sub.dev};
      g.vec({.h = h.dev, .n = cols, .T = T}, a, tmp.dev);
      g.matmul(d, a, T, out.dev);
      g.sync();
      for (int t = 0; t < T; ++t) {
        const auto want = m.mul(x[t]);
        for (int r = 0; r < rows; ++r) ASSERT_EQ(out.host[size_t(r) * T + t], want[r]) << "形式 " << int(enc) << " T=" << T << " 行 " << r;
      }
    }
  }
}

// CPU と内蔵 GPU でも同じ結果になる。CPU の INT8 化は、32 要素ごとの和も GPU と同じ値にする。
TEST(Blocks, EveryDeviceMatchesTheReference) {
  std::mt19937 rng(9);
  const int rows = 128, cols = 4096 + 512, groups = cols / GROUP;
  Gpu g;
  Pool pool({0, 0});
  std::string why;
  const auto ig = Igpu::open(cols, why);
  if (!ig) std::printf("内蔵 GPU なし: %s\n", why.c_str());
  for (const Enc enc : {Enc::Q4K, Enc::Q6K}) {
  const auto m = Blocks::random(enc, rows, cols, rng);
  HostMem w(Mat::bytes(rows, cols, ram_form(enc)));
  const Mat open = Mat::at(w.data(), rows, cols, ram_form(enc));
  if (ig) ig->prepare(open.enc);
  to_ram_layout(m.raw(), 0, 50, open), to_ram_layout(m.raw(), 50, rows, open);
  const int wid = ig ? ig->share(w.data(), w.size()) : 0;
  // GPU 用の並びへは、離れた行へ分けて書いても同じになる
  const Mat d = Mat::at(g.alloc(m.b.size()), rows, cols, enc);
  g.upload_matrix(Mat::at(m.raw().codes + 64 * groups * m.size(), 64, cols, enc), d, 64, pool);
  g.upload_matrix(Mat::at(m.raw().codes, 64, cols, enc), d, 0, pool);
  for (int T = 1; T <= 64; T += T < 18 ? 1 : 23) {
    std::normal_distribution<float> n;
    const auto h = g.share<float>(size_t(cols) * T), out = g.share<float>(size_t(rows) * T), sum = g.share<float>(size_t(groups) * T + 8), scale = g.share<float>(size_t(groups) * T + 8), tmp = g.share<float>(1);
    const auto q = g.share<int8_t>(size_t(cols) * T);
    const auto sub = g.share<int>(size_t(groups) * T * 8);
    std::vector<ref::Vec> x(T, ref::Vec(cols)), want;
    for (int t = 0; t < T; ++t) {
      for (int i = 0; i < cols; ++i) h.host[size_t(i) * T + t] = x[t][i] = t % 5 == 3 && i < GROUP ? 0 : n(rng) * std::pow(10.f, float(t % 7 - 3));
      want.push_back(m.mul(x[t]));
    }
    const Act a{q.dev, sum.dev, scale.dev, sub.dev};
    g.vec({.h = h.dev, .n = cols, .T = T}, a, tmp.dev);
    g.matmul(d, a, T, out.dev);
    g.sync();
    const auto check = [&](const char* who) {
      for (int r = 0; r < rows; ++r)
        for (int t = 0; t < T; ++t) ASSERT_EQ(out.host[size_t(r) * T + t], want[t][r]) << who << " T=" << T << " 行 " << r << " 番目 " << t;
      std::fill_n(out.host, size_t(rows) * T, 0.f);
    };
    check("NVIDIA GPU");
    std::vector<int8_t> q2(size_t(cols) * T);
    std::vector<int> sub2(size_t(groups) * T * 8);
    ref::Vec sum2(size_t(groups) * T + 8), scale2(sum2.size());
    cpu_quantize(0, groups, T, h.host, {q2.data(), sum2.data(), scale2.data(), sub2.data()});
    EXPECT_FALSE(std::memcmp(sub2.data(), sub.host, sub2.size() * 4));
    EXPECT_FALSE(std::memcmp(q2.data(), q.host, q2.size()));
    for (bool vnni : {false, true}) {
      if (vnni && !cpu_has_vnni()) continue;
      const Act c{q.host, sum.host, scale.host, sub.host};
      cpu_matmul(open, 0, 61, T, c, out.host, vnni);
      cpu_matmul(open, 61, rows, T, c, out.host, vnni);
      check(vnni ? "CPU(VNNI)" : "CPU");
    }
    if (!ig) continue;
    const Igpu::Input in{ig->share(q.host, size_t(cols) * T), -1, ig->share(sub.host, size_t(groups) * T * 32), ig->share(scale.host, (size_t(groups) * T + 8) * 4), groups, T};
    ig->submit(in, {{wid, 0, rows, 0, ig->share(out.host, size_t(rows) * T * 4), open.enc}});
    ig->wait();
    check("内蔵 GPU");
  }
  }
}

TEST(Blocks, EmbeddingRowsAreDecoded) {
  std::mt19937 rng(6);
  for (const Enc enc : {Enc::Q4K, Enc::Q6K}) {
    const auto m = Blocks::random(enc, 64, 512, rng);
    ref::Vec out(512 * 2);
    cpu_embed(m.raw(), 37, nullptr, out.data(), 2);
    const auto want = m.row(37);
    for (int i = 0; i < 512; ++i) EXPECT_EQ(out[i * 2], want[i]);
  }
}

// Qwen3 と Llama の構造が参照実装と合い、まとめて計算するトークン数によらない。KV を分け合うヘッドは 4、2、1。
TEST(Blocks, ModelsMatchTheReference) {
  std::mt19937 rng(8);
  std::vector<uint32_t> t(48);
  for (auto& x : t) x = rng() % V;
  // 丸めの差で INT8 の 1 目盛りがずれるかは偶然で決まる。揺らぎの大きさは、すべての構造と試行の中の最大とする
  double floor = 0;
  std::vector<double> errors;
  for (const Shape s : {Shape{true, 1}, Shape{false, 2}, Shape{false, 4}}) {
    const Model m(s);
    densil_engine* e = nullptr;
    const auto w = weights(m);
    ASSERT_EQ(create(m, w, 1 << 28, &e), DENSIL_OK) << densil_last_error();
    ok(w.load(e));
    const auto got = run(e, t, {16, 1, 7}), other = run(e, t, {32, 3});
    EXPECT_EQ(std::memcmp(got.data(), other.data(), got.size() * 4), 0);
    densil_engine_destroy(e);
    std::vector<std::future<std::vector<ref::Vec>>> jittered;
    for (unsigned seed : {1u, 2u, 3u}) jittered.push_back(std::async(std::launch::async, [&, seed] { return m.run(t, 1e-7f, seed); }));
    const auto want = m.run(t);
    for (auto& f : jittered) {
      ref::Vec flat;
      for (const auto& v : f.get()) flat.insert(flat.end(), v.begin(), v.end());
      floor = std::max(floor, error(flat.data(), want));
    }
    errors.push_back(error(got.data(), want));
  }
  std::printf("揺らぎ %.2e、エンジン %.2e %.2e %.2e\n", floor, errors[0], errors[1], errors[2]);
  for (double e : errors) EXPECT_LT(e, 2 * floor);
}

// 形式が混ざっていても、担当を変えても、実行中に層を動かしても、結果はビット単位で同じ。
TEST(Blocks, PlacementDoesNotChangeTheResult) {
  std::mt19937 rng(4);
  std::vector<uint32_t> t(120);
  for (auto& x : t) x = rng() % V;
  const Model m({true, 1});
  const auto w = weights(m);
  ref::Vec want;
  for (const char* places : {"GGG", "RRR", "SSS", "RSG"})
    for (const bool igpu : {false, true}) {
      densil_engine* e = nullptr;
      ASSERT_EQ(create(m, w, 1 << 28, &e, places, igpu, true), DENSIL_OK) << densil_last_error();
      ok(w.load(e));
      const auto got = run(e, t, {16, 1, 7});
      if (want.empty()) want = got;
      EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * 4), 0) << places << " 内蔵 GPU " << igpu;
      std::vector<uint32_t> back, out(LAYERS, DENSIL_PLACE_RAM);
      for (const char* p = places; *p; ++p) back.push_back(*p == 'G' ? 0 : *p == 'S' ? 1 : 2);
      densil_info before, after;
      ok(densil_engine_info(e, &before));
      for (const auto& p : {out, back}) {
        ok(densil_engine_set_places(e, p.data(), LAYERS));
        const auto moved = run(e, t, {32, 3});
        EXPECT_EQ(std::memcmp(moved.data(), want.data(), want.size() * 4), 0) << places << " 移したあと";
      }
      ok(densil_engine_info(e, &after));
      EXPECT_EQ(before.vram_used, after.vram_used);
      EXPECT_EQ(before.shared_used, after.shared_used);
      densil_engine_destroy(e);
    }
}

TEST(Blocks, RefusesBadLists) {
  const Model m({true, 1});
  densil_engine* e = nullptr;
  const auto refused = [&](auto change) {
    auto w = weights(m);
    change(w.list);
    EXPECT_NE(create(m, w, 1 << 28, &e), DENSIL_OK);
    EXPECT_EQ(e, nullptr);
  };
  refused([](auto& l) { l.pop_back(); });
  refused([](auto& l) { l.push_back(l[0]); });
  refused([](auto& l) { l[0].rows -= 32; });
  refused([](auto& l) { l[0].cols *= 2; });
  refused([](auto& l) { l[0].bytes += 1; });
  refused([](auto& l) { l[0].encoding = 77; });
  refused([](auto& l) { l.push_back({AttnGate, 0, DENSIL_ENC_F32, 0, 1, 1, 0, 0, 4}); });
  const auto w = weights(m);
  uint64_t small = 1 << 20;
  while (small < 1 << 28 && create(m, w, small, &e)) small += 1 << 20;
  ASSERT_TRUE(e) << densil_last_error();
  densil_info i;
  ok(densil_engine_info(e, &i));
  EXPECT_LE(i.vram_used, small);
  void* dst;
  densil_tensor other = w.list[0];
  other.encoding = other.encoding == DENSIL_ENC_Q4_K ? DENSIL_ENC_Q6_K : DENSIL_ENC_Q4_K;
  EXPECT_EQ(densil_tensor_begin(e, &other, &dst), DENSIL_INVALID) << "一覧と違う形式";
  densil_engine_destroy(e);
}

// ggml の Q4_K と Q6_K を使うモデル(Llama 系、Qwen3)。すべて VRAM に置く。
#include "basalt_abi.h"
#include "cpu.hpp"
#include "engine.hpp"
#include "gpu.hpp"
#include "reference.hpp"

#include <gtest/gtest.h>

#include <future>
#include <map>

using namespace basalt;

namespace {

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
    int i = 0;
    const auto mat = [&](uint32_t l, Kind k, int r, int c) { mats.emplace(Id{l, k}, Blocks::random(++i % 3 ? Enc::Q4K : Enc::Q6K, r, c, rng)); };
    const auto vec = [&](uint32_t l, Kind k, int c) {
      auto& v = vecs[{l, k}];
      for (int j = 0; j < c; ++j) v.push_back(n(rng));
    };
    mat(BASALT_NO_LAYER, TokenEmbd, V, D), mat(BASALT_NO_LAYER, Output, V, D), vec(BASALT_NO_LAYER, OutputNorm, D);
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
    for (uint32_t t : tokens) h.push_back(mats.at({BASALT_NO_LAYER, TokenEmbd}).row(int(t)));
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
    for (auto& x : h) x = mats.at({BASALT_NO_LAYER, Output}).mul(ref::rms_norm(x, &vecs.at({BASALT_NO_LAYER, OutputNorm}), 1e-6));
    return h;
  }
  uint32_t features() const { return BASALT_MODEL_BLOCK_WEIGHTS | (s.qwen ? BASALT_MODEL_QK_NORM | BASALT_MODEL_HALF_ROPE : 0); }
};

basalt_status create(const Model& m, uint64_t vram, basalt_engine** e, uint32_t place = BASALT_PLACE_RESIDENT) {
  const std::vector<basalt_layer> ls(LAYERS, {place, 1u << place, BASALT_PLACE_RESIDENT, 0, 1e6f});
  basalt_config c{};
  c.struct_size = sizeof c;
  c.n_layer = LAYERS, c.d_model = D, c.d_ff = FF, c.n_head = HEADS, c.n_kv_head = uint32_t(m.s.kv_heads), c.head_dim = HEAD_DIM, c.vocab = V;
  c.context = CONTEXT, c.max_batch = 64, c.max_picks = 32, c.max_seqs = 1, c.global_blocks = c.local_blocks = 3, c.threads = 4;
  c.norm_eps = 1e-6f, c.post_norm_eps = 1e-6f, c.logit_scale = 1, c.features = m.features();
  c.vram_budget = vram, c.layers = ls.data(), c.rope_factors = m.factors.empty() ? nullptr : m.factors.data();
  return basalt_engine_create(&c, e);
}
void ok(basalt_status s) { ASSERT_EQ(s, BASALT_OK) << basalt_last_error(); }
basalt_status put(basalt_engine* e, Id id, uint32_t enc, size_t rows, size_t cols, const void* src, size_t n) {
  const basalt_tensor t{id.second, id.first, enc, uint32_t(rows), uint32_t(cols), 0, n};
  void* dst;
  if (const auto s = basalt_tensor_begin(e, &t, &dst)) return s;
  std::memcpy(dst, src, n);
  return basalt_tensor_commit(e);
}
void load(basalt_engine* e, const Model& m) {
  for (const auto& [id, b] : m.mats) ok(put(e, id, uint32_t(b.enc), size_t(b.rows), size_t(b.cols), b.b.data(), b.b.size()));
  for (const auto& [id, v] : m.vecs) ok(put(e, id, BASALT_ENC_F32, 1, v.size(), v.data(), v.size() * 4));
  ok(basalt_engine_ready(e));
}
// counts の長さずつに分けて計算し、全位置のロジットを返す。
ref::Vec run(basalt_engine* e, const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& counts) {
  const uint32_t blocks[] = {2, 0, 1};
  ref::Vec all;
  uint32_t length = 0;
  for (size_t i = 0; length < tokens.size(); ++i) {
    const uint32_t n = std::min(counts[i % counts.size()], uint32_t(tokens.size()) - length);
    std::vector<basalt_token> ts;
    std::vector<basalt_pick> picks;
    std::vector<uint32_t> taken;
    for (uint32_t k = 0; k < n; ++k) ts.push_back({tokens[length + k], 0, k ? k - 1 : BASALT_NONE}), picks.push_back({k, BASALT_NONE, {0, 0, 1, 0, 0}}), taken.push_back(k);
    basalt_seq seq{blocks, blocks, 3, length};
    const basalt_step s{&seq, ts.data(), picks.data(), 1, n, n, 0, BASALT_STEP_LOGITS, 0};
    uint64_t t = 0;
    ok(basalt_step_submit(e, &s, &t));
    std::vector<basalt_output> out(n);
    ref::Vec l(size_t(n) * V);
    ok(basalt_step_wait(e, t, out.data(), l.data()));
    const basalt_commit c{seq, taken.data(), n, 0};
    ok(basalt_step_commit(e, t, &c, 1));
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
    g.upload_blocks(m.b.data(), d, pool);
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
    basalt_engine* e = nullptr;
    ASSERT_EQ(create(m, 1 << 28, &e), BASALT_OK) << basalt_last_error();
    load(e, m);
    const auto got = run(e, t, {16, 1, 7}), other = run(e, t, {32, 3});
    EXPECT_EQ(std::memcmp(got.data(), other.data(), got.size() * 4), 0);
    basalt_engine_destroy(e);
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

TEST(Blocks, RefusesWhatDoesNotFit) {
  const Model m({true, 1});
  basalt_engine* e = nullptr;
  EXPECT_EQ(create(m, 1 << 28, &e, BASALT_PLACE_RAM), BASALT_UNSUPPORTED);
  // 作業領域は入るが、重みが入らない
  uint64_t small = 1 << 20;
  while (small < 1 << 28 && create(m, small, &e)) small += 1 << 20;
  ASSERT_TRUE(e) << basalt_last_error();
  basalt_status s = BASALT_OK;
  for (const auto& [id, b] : m.mats)
    if (!s) s = put(e, id, uint32_t(b.enc), size_t(b.rows), size_t(b.cols), b.b.data(), b.b.size());
  EXPECT_EQ(s, BASALT_NO_MEMORY) << basalt_last_error();
  basalt_engine_destroy(e);
}

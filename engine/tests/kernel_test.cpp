// 各担当のカーネルを、参照実装(reference.hpp)と比べる。
#include "cpu.hpp"
#include "gpu.hpp"
#include "igpu.hpp"
#include "reference.hpp"

#include <gtest/gtest.h>

using namespace basalt;

namespace {

Gpu& gpu() {
  static Gpu g;
  return g;
}
std::mt19937& rng() {
  static std::mt19937 r(7);
  return r;
}
float noise(float scale = 1) { return std::normal_distribution<float>(0, scale)(rng()); }

// T 本のベクトル。大きさをトークンごとに変え、0 だけの群も混ぜる。
std::vector<ref::Vec> tokens(int T, int n) {
  std::vector<ref::Vec> v(T, ref::Vec(n));
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < n; ++i) v[t][i] = t % 5 == 3 && i < GROUP ? 0 : noise(std::pow(10.f, float(t % 7 - 3)));
  return v;
}
ref::Vec interleave(const std::vector<ref::Vec>& v) {
  const size_t T = v.size(), n = v[0].size();
  ref::Vec o(T * n);
  for (size_t t = 0; t < T; ++t)
    for (size_t i = 0; i < n; ++i) o[i * T + t] = v[t][i];
  return o;
}

// [群][トークン][256] に並べた活性値。領域は CPU、GPU、内蔵 GPU のどれからも見える。
struct Input {
  Shared<int8_t> q;
  Shared<float> sum, scale;
  size_t groups, T;
  Input(const std::vector<ref::Vec>& v) : groups(v[0].size() / GROUP), T(v.size()) {
    q = gpu().share<int8_t>(groups * T * GROUP);
    sum = gpu().share<float>(groups * T + 8), scale = gpu().share<float>(groups * T + 8);
    for (size_t t = 0; t < T; ++t) {
      const auto r = ref::quantize(v[t]);
      for (size_t g = 0; g < groups; ++g) {
        for (int i = 0; i < GROUP; ++i) q.host[(g * T + t) * GROUP + i] = int8_t(r.q[g * GROUP + i]);
        sum.host[g * T + t] = r.sum[g], scale.host[g * T + t] = r.scale[g];
      }
    }
  }
  Act host() const { return {q.host, sum.host, scale.host}; }
  Act dev() const { return {q.dev, sum.dev, scale.dev}; }
};

::testing::AssertionResult same(const float* a, const float* b, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (std::memcmp(a + i, b + i, 4)) return ::testing::AssertionFailure() << "位置 " << i << ": " << a[i] << " と " << b[i];
  return ::testing::AssertionSuccess();
}
double error(const ref::Vec& got, const ref::Vec& want) {
  double e = 0, s = 0;
  for (size_t i = 0; i < want.size(); ++i) e += std::pow(double(got[i]) - want[i], 2), s += std::pow(double(want[i]), 2);
  return std::sqrt(e / s);
}

const int COUNTS[] = {1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 17, 31, 64};

}  // namespace

// 行列積は、どの担当でも参照実装とビット単位で一致する。
TEST(Matmul, EveryDeviceMatchesTheReference) {
  const int rows = 320, cols = 6656;  // 列は実際のモデルと同じ幅。CPU 版が群を区切る経路も通る
  const auto m = ref::Matrix::random(rows, cols, rng());
  Pool pool({0, 0});
  Gpu g;
  uint8_t* mem;
  g.reserve(&mem, m.bytes());
  g.commit(1 << 24);
  const Mat d = Mat::at(mem, rows, cols);
  g.upload_matrix(m.mat(), d, 0, pool);
  std::string why;
  const auto ig = Igpu::open(cols, why);
  if (!ig) std::printf("内蔵 GPU なし: %s\n", why.c_str());
  HostMem w(m.bytes());
  std::memcpy(w.data(), m.blob.data(), m.bytes());
  const int wid = ig ? ig->share(w.data(), w.size()) : 0;
  for (int T : COUNTS) {
    const auto v = tokens(T, cols);
    std::vector<ref::Vec> want;
    for (const auto& x : v) want.push_back(ref::matmul(m, ref::quantize(x)));
    const auto expect = interleave(want);
    const Input x(v);
    for (bool vnni : {false, true}) {
      if (vnni && !cpu_has_vnni()) continue;
      ref::Vec out(size_t(rows) * T + 1, 5.f);
      cpu_matmul(m.mat(), 0, 61, T, x.host(), out.data(), vnni);
      cpu_matmul(m.mat(), 61, rows, T, x.host(), out.data(), vnni);
      EXPECT_TRUE(same(out.data(), expect.data(), expect.size())) << "CPU T=" << T << " VNNI=" << vnni;
      EXPECT_EQ(out.back(), 5.f);
    }
    const auto o = gpu().share<float>(size_t(rows) * T);
    gpu().matmul(d, x.dev(), T, o.dev);
    gpu().sync();
    EXPECT_TRUE(same(o.host, expect.data(), expect.size())) << "GPU T=" << T;
    if (!ig) continue;
    std::fill_n(o.host, expect.size(), 0.f);
    const auto id = [&](void* p, size_t n) { return ig->share(p, n); };
    const Igpu::Input in{id(x.q.host, size_t(cols) * T), id(x.sum.host, x.groups * T * 4 + 32), id(x.scale.host, x.groups * T * 4 + 32), int(x.groups), T};
    ig->submit(in, {{wid, 0, rows, 64, id(o.host, size_t(rows) * T * 4)}});
    ig->wait();
    EXPECT_TRUE(same(o.host + 64 * T, expect.data() + 64 * T, expect.size() - 64 * T)) << "内蔵 GPU T=" << T;
    EXPECT_EQ(o.host[64 * T - 1], 0.f);
  }
}

// CPU 版は、T = 1〜64 のすべてで参照実装と一致する。
TEST(Matmul, CpuMatchesForEveryTokenCount) {
  const int rows = 19, cols = 6656;
  const auto m = ref::Matrix::random(rows, cols, rng());
  const auto v = tokens(64, cols);
  std::vector<ref::Vec> want;
  for (const auto& x : v) want.push_back(ref::matmul(m, ref::quantize(x)));
  for (int T = 1; T <= 64; ++T) {
    const auto expect = interleave({want.begin(), want.begin() + T});
    const Input x({v.begin(), v.begin() + T});
    for (bool vnni : {false, true}) {
      if (vnni && !cpu_has_vnni()) continue;
      ref::Vec out(size_t(rows) * T);
      cpu_matmul(m.mat(), 0, rows, T, x.host(), out.data(), vnni);
      EXPECT_TRUE(same(out.data(), expect.data(), expect.size())) << "T=" << T << " VNNI=" << vnni;
    }
  }
}

// 活性化関数と INT8 化は、CPU と GPU で参照実装とビット単位で一致する。
TEST(Activation, CpuAndGpuMatchTheReference) {
  const int n = 1024;
  for (int T : COUNTS) {
    auto g = tokens(T, n), u = tokens(T, n);
    for (int i = 0; i < 40; ++i) g[0][i] = float(i - 20) * 9;  // expf の範囲外も通す
    g[0][40] = 1e-41f;                                         // 非正規化数
    auto p = g;
    for (int t = 0; t < T; ++t)
      for (int i = 0; i < n; ++i) p[t][i] = ref::swiglu(g[t][i], u[t][i]);
    const auto want = interleave(p), gi = interleave(g), ui = interleave(u);
    ref::Vec cpu(want.size());
    cpu_swiglu(want.size(), gi.data(), ui.data(), cpu.data());
    EXPECT_TRUE(same(cpu.data(), want.data(), want.size())) << "CPU T=" << T;
    const auto in = gpu().share<float>(want.size() * 2), out = gpu().share<float>(want.size());
    std::copy(gi.begin(), gi.end(), in.host);
    std::copy(ui.begin(), ui.end(), in.host + gi.size());
    gpu().swiglu(in.dev, out.dev, n, T);

    const Input x(p);
    const auto q = gpu().share<int8_t>(n * T);
    const auto sum = gpu().share<float>(n / GROUP * T), scale = gpu().share<float>(n / GROUP * T);
    gpu().vec({.h = out.dev, .n = n, .T = T}, {q.dev, sum.dev, scale.dev}, nullptr);
    gpu().sync();
    EXPECT_TRUE(same(out.host, want.data(), want.size())) << "GPU T=" << T;
    const auto check = [&](const char* who) {
      EXPECT_FALSE(std::memcmp(q.host, x.q.host, size_t(n) * T)) << who << " T=" << T;
      EXPECT_TRUE(same(sum.host, x.sum.host, n / GROUP * T)) << who << " T=" << T;
      EXPECT_TRUE(same(scale.host, x.scale.host, n / GROUP * T)) << who << " T=" << T;
    };
    check("GPU");
    std::fill_n(q.host, n * T, int8_t(0));
    cpu_quantize(0, 1, T, want.data(), {q.host, sum.host, scale.host});
    cpu_quantize(1, n / GROUP, T, want.data(), {q.host, sum.host, scale.host});
    check("CPU");
  }
}

TEST(Embedding, RowIsDecodedAndNormalized) {
  const auto m = ref::Matrix::random(64, 512, rng());
  ref::Vec out(512 * 3);
  cpu_embed(m.mat(), 37, 1e-5f, out.data() + 1, 3);
  const auto want = ref::rms_norm(m.row(37), nullptr, 1e-5);
  for (int i = 0; i < 512; ++i) EXPECT_NEAR(out[i * 3 + 1], want[i], 1e-6);
}

TEST(Norm, ResidualAndSelection) {
  const int n = 1536, T = 5;
  const auto h = tokens(T, n), add = tokens(T, n);
  ref::Vec post(n), norm(n);
  for (int i = 0; i < n; ++i) post[i] = noise(), norm[i] = noise();
  const auto put = [&](const ref::Vec& v) {
    const auto s = gpu().share<float>(v.size());
    std::copy(v.begin(), v.end(), s.host);
    return s;
  };
  const auto hs = put(interleave(h)), as = put(interleave(add)), ps = put(post), ns = put(norm), tmp = gpu().share<float>(n * T);
  const auto map = gpu().share<uint32_t>(2);
  map.host[0] = 1, map.host[1] = 4;
  const auto q = gpu().share<int8_t>(n * 2);
  const auto sum = gpu().share<float>(n / GROUP * 2), scale = gpu().share<float>(n / GROUP * 2);
  gpu().vec({.add = as.dev, .post = ps.dev, .post_eps = 1e-8f, .h = hs.dev, .norm = ns.dev, .eps = 1e-5f, .n = n, .T = T, .map = map.dev, .outputs = 2},
            {q.dev, sum.dev, scale.dev}, tmp.dev);
  gpu().sync();
  for (int t = 0; t < T; ++t) {
    auto want = ref::rms_norm(add[t], &post, 1e-8);
    ref::Vec got(n);
    for (int i = 0; i < n; ++i) want[i] += h[t][i], got[i] = hs.host[i * T + t];
    EXPECT_LT(error(got, want), 1e-6) << t;
    for (int o = 0; o < 2; ++o) {
      if (map.host[o] != uint32_t(t)) continue;
      const auto w = ref::rms_norm(want, &norm, 1e-5);
      for (int i = 0; i < n; ++i) {
        const int at = i / GROUP * 2 + o;
        EXPECT_NEAR(q.host[at * GROUP + i % GROUP] * scale.host[at], w[i], scale.host[at] * .501) << i;
      }
    }
  }
}

// 位置を少しずつ進め、ローカル層の循環バッファを一周させる。
static void check_attention(int window, double tolerance) {
  const int heads = 16, kvh = 2, context = 640, batch = 64, dim = HEAD_DIM, QD = heads * dim, KD = kvh * dim;
  const double theta = 5e5;
  Gpu g;
  Kv kv = Kv::shape(window, context, batch);
  g.reserve(&kv.k, kv.bytes(kvh)), g.reserve(&kv.v, kv.bytes(kvh));
  g.reserve(&kv.k_scale, kv.scale_bytes(kvh)), g.reserve(&kv.v_scale, kv.scale_bytes(kvh));
  g.commit(1 << 26);
  ref::Vec qn(dim), kn(dim);
  const auto qns = gpu().share<float>(dim), kns = gpu().share<float>(dim);
  for (int i = 0; i < dim; ++i) qns.host[i] = qn[i] = 1 + noise(.2f), kns.host[i] = kn[i] = 1 + noise(.2f);
  std::vector<ref::Vec> keys, values;  // 位置ごと
  double worst = 0;
  const auto run = [&](int p0, int T) {
    const int rows = 2 * QD + 2 * KD;
    const auto v = tokens(T, rows);
    const auto in = gpu().share<float>(size_t(rows) * T), rope = gpu().share<float>(T * dim), q = gpu().share<float>(QD * T), out = gpu().share<float>(QD * T);
    const auto flat = interleave(v);
    std::copy(flat.begin(), flat.end(), in.host);
    for (int t = 0; t < T; ++t)
      for (int k = 0; k < dim / 2; ++k) {
        const double a = (p0 + t) * std::pow(theta, -2.0 * k / dim);
        rope.host[t * dim + k * 2] = float(std::cos(a)), rope.host[t * dim + k * 2 + 1] = float(std::sin(a));
      }
    gpu().qkv(in.dev, qns.dev, kns.dev, 1e-5f, window ? rope.dev : nullptr, kv, heads, kvh, p0, T, q.dev);
    gpu().attend(q.dev, kv, in.dev + size_t(QD + 2 * KD) * T, heads, kvh, p0, T, out.dev);
    gpu().sync();
    const auto head = [&](const ref::Vec& x, int at, const ref::Vec* norm, int pos) {
      ref::Vec h(x.begin() + at, x.begin() + at + dim);
      if (norm) h = ref::rms_norm(h, norm, 1e-5);
      if (norm && window) ref::rope(h.data(), dim, pos, theta);
      return h;
    };
    keys.resize(p0), values.resize(p0);
    for (int t = 0; t < T; ++t) {
      ref::Vec k, val;
      for (int h = 0; h < kvh; ++h) {
        auto a = head(v[t], QD + h * dim, &kn, p0 + t), b = head(v[t], QD + KD + h * dim, nullptr, 0);
        for (auto* x : {&a, &b}) window ? ref::f16(x->data(), dim) : ref::q8(x->data(), dim);
        k.insert(k.end(), a.begin(), a.end()), val.insert(val.end(), b.begin(), b.end());
      }
      keys.push_back(k), values.push_back(val);
    }
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < heads; ++h) {
        const int p = p0 + t, lo = window ? std::max(0, p - window + 1) : 0, off = h / (heads / kvh) * dim;
        std::vector<const float*> ks, vs;
        for (int i = lo; i <= p; ++i) ks.push_back(keys[i].data() + off), vs.push_back(values[i].data() + off);
        const auto a = ref::attend(head(v[t], h * dim, &qn, p).data(), ks, vs, dim);
        ref::Vec got(dim), want(dim);
        for (int d = 0; d < dim; ++d) {
          want[d] = float(a[d] / (1 + std::exp(-double(v[t][QD + 2 * KD + h * dim + d]))));
          got[d] = out.host[(h * dim + d) * T + t];
        }
        worst = std::max(worst, error(got, want));
      }
  };
  int p = 0;
  for (int T : {1, 7, 64, 64, 64, 3, 64, 64, 1, 64, 64, 64, 1, 16}) run(p, T), p += T;
  run(p - 5, 9);  // 少し戻ってやり直す
  EXPECT_LT(worst, tolerance);
  std::printf("相対誤差の最大 %.2e\n", worst);
}
// f16 の丸めの境目では、単精度の誤差で 1 要素が 1 目盛りずれる。その影響は 2^-11 / √128 = 4.3e-5 程度
TEST(Attention, LocalLayerWrapsAround) { check_attention(192, 1e-4); }
TEST(Attention, GlobalLayerUsesInt8) { check_attention(0, 1e-5); }

namespace {
struct Sampler {
  int V, O;
  Gpu g;
  uint8_t* work;
  Shared<float> raw, logits;
  Shared<basalt_output> out;
  Shared<uint32_t> mask;
  std::vector<uint32_t> map;
  Sampler(int v, int o) : V(v), O(o) {
    g.reserve(&work, Gpu::sampler_bytes(V, O));
    g.commit(1 << 26);
    raw = g.share<float>(size_t(V) * O), logits = g.share<float>(size_t(V) * O), out = g.share<basalt_output>(O), mask = g.share<uint32_t>(V / 32);
    for (int i = 0; i < O; ++i) map.push_back(i);
  }
  void run(basalt_sampling s, uint32_t position = 0, bool masked = false, float cap = 0) {
    const Gpu::Head h{V, O, 1, cap, masked ? mask.dev : nullptr, s, position, map.data()};
    g.logits(raw.dev, h, logits.dev);
    g.sample(h, logits.dev, work, out.dev);
    g.sync();
  }
};
}  // namespace

TEST(Sampling, GreedyMaskAndLogprob) {
  Sampler s(4096, 3);
  for (int i = 0; i < s.V * s.O; ++i) s.raw.host[i] = noise(3);
  s.raw.host[900 * 3 + 1] = s.raw.host[17 * 3 + 1] = s.raw.host[3000 * 3 + 1] = 50;  // 同点
  s.run({0, 0, 1, 0, 0}, 0, false, 20);
  for (int o = 0; o < 3; ++o) {
    int best = 0;
    double z = 0;
    const auto l = [&](int i) { return 20 * std::tanh(double(s.raw.host[i * 3 + o]) / 20); };
    for (int i = 0; i < s.V; ++i) {
      if (l(i) > l(best)) best = i;
      z += std::exp(l(i));
    }
    EXPECT_EQ(s.out.host[o].token, uint32_t(best));
    EXPECT_NEAR(s.out.host[o].logprob, l(best) - std::log(z), 2e-5);
  }
  EXPECT_EQ(s.out.host[1].token, 17u);
  std::fill_n(s.mask.host, s.V / 32, ~0u);
  s.mask.host[0] &= ~(1u << 17);
  s.run({0, 0, 1, 0, 0}, 0, true);
  EXPECT_EQ(s.out.host[1].token, 900u);
  std::fill_n(s.mask.host, s.V / 32, 0u);
  for (float t : {0.f, 1.f}) {
    s.run({1, t, .9f, 0, 0}, 0, true);
    EXPECT_EQ(s.out.host[0].token, ~0u);
  }
}

// 抽選の結果が、絞り込んだ分布に従うことをカイ二乗検定で確かめる。
TEST(Sampling, FollowsTheFilteredDistribution) {
  Sampler s(1024, 16);
  ref::Vec l(s.V);
  for (float& x : l) x = noise(1.5f);
  for (int i = 0; i < s.V * s.O; ++i) s.raw.host[i] = l[i / s.O];
  std::vector<int> order(s.V);
  for (int i = 0; i < s.V; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return l[a] > l[b]; });
  for (const basalt_sampling c : {basalt_sampling{3, .7f, 1, 0, 8}, {4, 1.3f, .3f, 0, 0}, {5, 1, 1, .4f, 0}, {6, .9f, .8f, .2f, 40}}) {
    // 期待する分布: top-k、top-p、min-p の順に絞り、温度を適用する
    int n = c.top_k ? int(c.top_k) : s.V;
    double z = 0, cum = 0;
    for (int i = 0; i < n; ++i) z += std::exp(double(l[order[i]]));
    for (int i = 0; i < n; ++i)
      if ((cum += std::exp(double(l[order[i]]))) >= c.top_p * z && c.top_p < 1) n = i + 1;
    if (c.min_p > 0)
      while (n > 1 && l[order[n - 1]] < l[order[0]] + std::log(c.min_p)) --n;
    z = 0;
    for (int i = 0; i < n; ++i) z += std::exp(double(l[order[i]]) / c.temperature);
    std::vector<int> count(s.V);
    const int rounds = 400, total = rounds * s.O;
    for (int r = 0; r < rounds; ++r) {
      s.run(c, r * s.O);
      for (int o = 0; o < s.O; ++o) ++count[s.out.host[o].token];
    }
    double chi = 0;
    int cells = 0, seen = 0;
    for (int i = 0; i < n; ++i) {
      const double e = total * std::exp(double(l[order[i]]) / c.temperature) / z;
      seen += count[order[i]];
      if (e >= 5) chi += std::pow(count[order[i]] - e, 2) / e, ++cells;
    }
    EXPECT_EQ(seen, total) << "絞り込みの外を選んだ";
    EXPECT_LT(chi, cells + 4 * std::sqrt(2.0 * cells)) << n << " 候補";
    // 同じシードと位置なら、同じトークンになる
    const auto last = s.out.host[3].token;
    s.map[0] = 3;
    s.run(c, (rounds - 1) * s.O);
    EXPECT_EQ(s.out.host[0].token, last);
    s.map[0] = 0;
  }
}

TEST(Memory, BudgetsAreEnforced) {
  Gpu g;
  uint8_t *a, *b;
  g.reserve(&a, 5000), g.reserve(&b, 1);
  EXPECT_THROW(g.commit(3 * PAGE - 1), Error);
  EXPECT_EQ(g.commit(3 * PAGE), 3 * PAGE);
  EXPECT_EQ(b - a, ptrdiff_t(2 * PAGE));
  g.pinned(1 << 20, 3 << 19);
  EXPECT_THROW(g.pinned(1 << 20, 3 << 19), Error);
  EXPECT_EQ(g.pinned_used(), size_t(1) << 20);
}

// 同じ領域を使い回し、分担する行を変えながら繰り返しても、CPU と内蔵 GPU は互いの書き込みを正しく読む。
TEST(Igpu, SharedMemoryStaysCoherent) try {
  const int rows = 1024, cols = 512, T = 5;
  const auto m = ref::Matrix::random(rows, cols, rng());
  std::string why;
  const auto ig = Igpu::open(cols, why);
  if (!ig) GTEST_SKIP() << why;
  HostMem w(m.bytes());
  std::memcpy(w.data(), m.blob.data(), m.bytes());
  const size_t n = size_t(rows) * T;
  HostMem q(cols * T), sum(PAGE), scale(PAGE), out(n * 4);
  const auto id = [&](const HostMem& h) { return ig->share(h.data(), h.size()); };
  const Igpu::Input in{id(q), id(sum), id(scale), cols / GROUP, T};
  const int wid = id(w), oid = id(out);
  const Act x{reinterpret_cast<int8_t*>(q.data()), reinterpret_cast<float*>(sum.data()), reinterpret_cast<float*>(scale.data())};
  auto* const o = reinterpret_cast<float*>(out.data());
  std::vector<float> want(n);
  int stale = 0, wrong = 0;
  for (int i = 0; i < 4000; ++i) {
    const auto p = interleave(tokens(T, cols));
    cpu_quantize(0, cols / GROUP, T, p.data(), x);
    const auto before = want;
    cpu_matmul(m.mat(), 0, rows, T, x, want.data(), cpu_has_vnni());
    const int mine = i % 3 == 0 ? 0 : int(rng()() % 17) * 64;
    ig->submit(in, {{wid, 0, rows, mine, oid}});
    cpu_matmul(m.mat(), 0, mine, T, x, o, cpu_has_vnni());
    ig->wait();
    for (size_t k = 0; k < n; ++k)
      if (std::memcmp(o + k, &want[k], 4)) ++wrong, stale += !std::memcmp(o + k, &before[k], 4);
  }
  // 投入から完了を知るまでの往復
  std::vector<double> us;
  for (int i = 0; i < 300; ++i) {
    const auto t = Clock::now();
    ig->submit(in, {{wid, 0, rows, rows - 64, oid}, {wid, 0, rows, rows - 64, oid}});
    ig->wait();
    us.push_back(double(ns(t, Clock::now())) / 1e3);
  }
  std::sort(us.begin(), us.end());
  std::printf("往復 中央値 %.0f µs、90%% 点 %.0f µs\n", us[150], us[270]);
  EXPECT_EQ(wrong, 0) << "そのうち 1 回前の値のまま: " << stale;
} catch (const Error& e) {
  FAIL() << e.what;
}

// 各担当を単独で動かしたときの速度。通常のテストでは動かさない:
//   basalt_engine_tests --gtest_also_run_disabled_tests --gtest_filter=*Throughput
TEST(Matmul, DISABLED_Throughput) {
  const int rows = 19968, cols = 6656, G = cols / GROUP, copies = 3;
  const size_t bytes = Mat::bytes(rows, cols);
  HostMem w(pages(bytes) * copies);
  std::vector<uint32_t> seed(1 << 16);
  for (auto& s : seed) s = rng()();
  for (size_t i = 0; i < w.size(); i += seed.size() * 4) std::memcpy(w.data() + i, seed.data(), std::min(w.size() - i, seed.size() * 4));
  const auto at = [&](int c) { return Mat::at(w.data() + pages(bytes) * c, rows, cols); };
  for (int c = 0; c < copies; ++c) {
    // 係数は、無限大や非数にならない値にする
    const Mat m = at(c);
    const uint16_t h[2] = {0x1000, 0x1400};
    for (size_t i = 0; i < size_t(rows) * G; ++i) std::memcpy(m.aux + i * 4, h, 4), m.mul[i] &= 63;
  }
  Pool pool(physical_cores());
  pool.pin_caller();
  Gpu g;
  uint8_t* mem;
  Act dx;
  float* dout;
  g.reserve(&mem, bytes), g.reserve(&dx.q, cols * 16), g.reserve(&dx.sum, G * 64), g.reserve(&dx.scale, G * 64), g.reserve(&dout, rows * 64);
  g.commit(size_t(1) << 28);
  const Mat d = Mat::at(mem, rows, cols);
  g.upload_matrix(at(0), d, 0, pool);
  std::string why;
  const auto ig = Igpu::open(cols, why);
  const int wid = ig ? ig->share(w.data(), w.size()) : 0;
  std::printf("  T    CPU         AVX2        内蔵 GPU    NVIDIA GPU (GB/s)\n");
  for (int T : {1, 2, 3, 4, 6, 8, 16}) {
    const Input x(tokens(T, cols));
    HostMem out(size_t(rows) * T * 4);
    auto* o = reinterpret_cast<float*>(out.data());
    const auto rate = [&](auto&& f) {
      std::vector<double> v;
      for (int i = 0; i < 24; ++i) {
        const auto t = Clock::now();
        f(i % copies);
        v.push_back(double(bytes) / double(ns(t, Clock::now())));
      }
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    double cpu[2];
    pool.awake(true);
    for (bool vnni : {false, true})
      cpu[vnni] = rate([&](int c) { pool.each(rows, 32, [&](int a, int b) { cpu_matmul(at(c), a, b, T, x.host(), o, vnni); }); });
    pool.awake(false);
    double igpu = 0;
    if (ig) {
      const Igpu::Input in{ig->share(x.q.host, size_t(cols) * T), ig->share(x.sum.host, size_t(G) * T * 4), ig->share(x.scale.host, size_t(G) * T * 4), G, T};
      const int oid = ig->share(out.data(), out.size());
      igpu = rate([&](int c) { ig->submit(in, {{wid, pages(bytes) * c, rows, 0, oid}}), ig->wait(); });
    }
    g.upload(dx.q, x.q.host, size_t(cols) * T), g.upload(dx.sum, x.sum.host, size_t(G) * T * 4), g.upload(dx.scale, x.scale.host, size_t(G) * T * 4);
    const double nv = rate([&](int) { g.matmul(d, dx, T, dout), g.sync(); });
    std::printf("  %-3d %6.1f      %6.1f      %6.1f      %6.1f\n", T, cpu[1], cpu[0], igpu, nv);
  }
  // PCIe 転送と同時に、CPU だけ(T=6)と、CPU と内蔵 GPU(T=8)で行を分けて 15 秒ずつ続ける
  std::atomic<bool> stop{false};
  std::thread copier([&] {
    Gpu c;
    uint8_t* to;
    c.reserve(&to, 1 << 24);
    c.commit(1 << 24);
    double sum = 0;
    int n = 0;
    while (!stop) sum += c.measure_pcie(to, 1 << 24), ++n;
    std::printf("PCIe %.1f GB/s\n", sum / n / 1e9);
  });
  for (int T : {6, 8}) {
    const Input x(tokens(T, cols));
    HostMem out(size_t(rows) * T * 4);
    auto* o = reinterpret_cast<float*>(out.data());
    const bool both = T == 8 && ig;
    Igpu::Input in{};
    int oid = 0;
    if (both) in = {ig->share(x.q.host, size_t(cols) * T), ig->share(x.sum.host, size_t(G) * T * 4), ig->share(x.scale.host, size_t(G) * T * 4), G, T}, oid = ig->share(out.data(), out.size());
    pool.awake(true);
    double f = both ? .4 : 0;
    const auto start = Clock::now();
    for (int block = 0; block < 3; ++block) {
      const auto t = Clock::now();
      double n = 0;
      for (; ns(t, Clock::now()) < 5'000'000'000ull; ++n) {
        const int c = int(n) % copies, mine = int(rows * (1 - f)) / 64 * 64;
        if (mine < rows) ig->submit(in, {{wid, pages(bytes) * c, rows, mine, oid}});
        pool.each(mine, 32, [&](int p, int q) { cpu_matmul(at(c), p, q, T, x.host(), o, cpu_has_vnni()); });
        const bool first = mine == rows || ig->done();
        if (mine < rows) ig->wait();
        if (both) f = std::clamp(f + (first ? .004 : -.004), .1, .9);
      }
      std::printf("T=%d %s %2.0f 秒: %.1f GB/s(内蔵 GPU %.0f%%)\n", T, both ? "CPU + 内蔵 GPU" : "CPU", double(ns(start, Clock::now())) / 1e9, double(bytes) * n / double(ns(t, Clock::now())), f * 100);
    }
    pool.awake(false);
  }
  stop = true;
  copier.join();
}

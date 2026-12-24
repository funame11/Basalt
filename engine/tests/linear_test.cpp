// 線形 Attention(Gated DeltaNet)と通常の Attention が混ざるモデル(Qwen3.8)。形式は行列ごとに違い、行の途中でも変わる。
#include "densil_abi.h"
#include "blocks.hpp"
#include "engine.hpp"

#include <gtest/gtest.h>

#include <future>
#include <map>

using namespace densil;

namespace {

constexpr int D = 512, FF = 1024, HEADS = 6, HD = 256, QD = HEADS * HD, ROPE = 64, V = 256, LAYERS = 4, CONTEXT = 512;
constexpr int LH = 16, LK = 8, KERNEL = 4, LV = LH * HEAD_DIM, LC = (2 * LK + LH) * HEAD_DIM, STATES = 3, SAVED = 2;
constexpr float EPS = 1e-6f, THETA = 1e7f;
using Id = std::pair<uint32_t, uint32_t>;

constexpr uint32_t MTP = 100, MTP_ONCE = 101;  // MTP のテンソルは、この層の番号で区別する
constexpr int BLOCK = 7, TOP = 4;
constexpr uint32_t PIECE = 1000;  // 行列の後半は、種類の番号にこれを足して区別する
bool full(uint32_t l) { return l == 2; }
float sigmoid(float x) { return 1 / (1 + std::exp(-x)); }

struct Model {
  std::map<Id, Blocks> mats;
  std::map<Id, ref::Vec> vecs;
  Model() {
    std::mt19937 rng(23);
    const auto mat = [&](uint32_t l, uint32_t k, int r, int c, Enc e = Enc::Q4K) { mats.emplace(Id{l, k}, Blocks::random(e, r, c, rng)); };
    const auto vec = [&](uint32_t l, uint32_t k, int c, float mean = 1, float spread = .2f) {
      std::normal_distribution<float> n(mean, spread);
      auto& v = vecs[{l, k}];
      for (int j = 0; j < c; ++j) v.push_back(n(rng));
    };
    mat(DENSIL_NO_LAYER, TokenEmbd, V, D), mat(DENSIL_NO_LAYER, Output, V, D, Enc::Q6K), vec(DENSIL_NO_LAYER, OutputNorm, D);
    for (uint32_t l = 0; l < LAYERS; ++l) {
      vec(l, AttnNorm, D), vec(l, FfnNorm, D);
      mat(l, FfnGate, FF, D, l % 2 ? Enc::Q6K : Enc::Q4K), mat(l, FfnUp, FF, D), mat(l, FfnDown, D, FF, l < 2 ? Enc::Q4K : Enc::Q6K);
      if (full(l)) {
        mat(l, AttnQ, QD, D), mat(l, AttnGate, QD, D), mat(l, AttnK, HD, D), mat(l, AttnV, HD, D), mat(l, AttnOutput, D, QD);
        vec(l, AttnQNorm, HD), vec(l, AttnKNorm, HD);
      } else {
        mat(l, LinearIn, LC, D), mat(l, LinearIn + PIECE, LV, D, l ? Enc::Q6K : Enc::Q4K), mat(l, LinearOut, D, LV);
        mat(l, LinearCtl, LH, D, Enc::Q6K), mat(l, LinearCtl + PIECE, LH, D);
        vec(l, LinearConv, LC * KERNEL, .3f, .4f), vec(l, LinearNorm, HEAD_DIM), vec(l, LinearBias, LH, -2, 1), vec(l, LinearDecay, LH, -1, .3f);
      }
    }
    mat(MTP_ONCE, MtpIn, D, 2 * D, Enc::Q6K);
    for (uint32_t k : {MtpEmbedNorm, MtpHiddenNorm, OutputNorm}) vec(MTP_ONCE, k, D);
    mat(MTP, AttnQ, QD, D), mat(MTP, AttnGate, QD, D), mat(MTP, AttnK, HD, D, Enc::Q6K), mat(MTP, AttnV, HD, D), mat(MTP, AttnOutput, D, QD);
    mat(MTP, FfnGate, FF, D), mat(MTP, FfnUp, FF, D), mat(MTP, FfnDown, D, FF, Enc::Q6K);
    vec(MTP, AttnNorm, D), vec(MTP, FfnNorm, D), vec(MTP, AttnQNorm, HD), vec(MTP, AttnKNorm, HD);
  }
  // tokens を確定した後、next から続きを 1 つずつ出す。hidden は、本体の最後の正規化を終えた特徴。戻り値は [先の位置] のロジット
  std::vector<ref::Vec> draft(const std::vector<uint32_t>& tokens, const std::vector<ref::Vec>& hidden, uint32_t next, int depth) const {
    const auto M = [&](uint32_t k, const ref::Vec& x) { return mats.at({MTP, k}).mul(x); };
    const auto N = [&](uint32_t l, uint32_t k, const ref::Vec& x) { return ref::rms_norm(x, &vecs.at({l, k}), EPS); };
    const auto heads = [&](ref::Vec v, uint32_t norm, size_t p, bool kv) {
      for (size_t i = 0; i < v.size(); i += HD) {
        ref::Vec one(v.begin() + ptrdiff_t(i), v.begin() + ptrdiff_t(i + HD));
        if (norm) one = N(MTP, norm, one), ref::rope(one.data(), ROPE, int(p), THETA, true);
        if (kv) ref::q8(one.data(), HD);
        std::copy(one.begin(), one.end(), v.begin() + ptrdiff_t(i));
      }
      return v;
    };
    std::vector<ref::Vec> ks, vs, out;
    ref::Vec before(D, 0.f);
    for (size_t p = 0; p < tokens.size() + size_t(depth); ++p) {
      const bool known = p < tokens.size();
      auto in = N(MTP_ONCE, MtpEmbedNorm, mats.at({DENSIL_NO_LAYER, TokenEmbd}).row(int(known ? tokens[p] : next)));
      const auto rest = N(MTP_ONCE, MtpHiddenNorm, before);
      in.insert(in.end(), rest.begin(), rest.end());
      auto h = mats.at({MTP_ONCE, MtpIn}).mul(in);
      const auto x = N(MTP, AttnNorm, h);
      ks.push_back(heads(M(AttnK, x), AttnKNorm, p, true)), vs.push_back(heads(M(AttnV, x), 0, p, true));
      if (known) {
        before = hidden[p];
        continue;
      }
      const auto q = heads(M(AttnQ, x), AttnQNorm, p, false), gate = M(AttnGate, x);
      std::vector<const float*> kp, vp;
      for (size_t i = 0; i <= p; ++i) kp.push_back(ks[i].data()), vp.push_back(vs[i].data());
      ref::Vec a;
      for (int e = 0; e < HEADS; ++e)
        for (double v : ref::attend(&q[size_t(e) * HD], kp, vp, HD)) a.push_back(float(v) * sigmoid(gate[a.size()]));
      const auto add = [&](const ref::Vec& b) {
        for (size_t i = 0; i < h.size(); ++i) h[i] += b[i];
      };
      add(M(AttnOutput, a));
      const auto y = N(MTP, FfnNorm, h);
      auto g = M(FfnGate, y);
      const auto u = M(FfnUp, y);
      for (size_t i = 0; i < g.size(); ++i) g[i] = ref::swiglu(g[i], u[i]);
      add(M(FfnDown, g));
      before = N(MTP_ONCE, OutputNorm, h);
      out.push_back(mats.at({DENSIL_NO_LAYER, Output}).mul(before));
      next = uint32_t(std::max_element(out.back().begin(), out.back().end()) - out.back().begin());
    }
    return out;
  }
  // hidden があれば、最後の正規化を終えた特徴を入れる
  std::vector<ref::Vec> run(const std::vector<uint32_t>& tokens, float jitter = 0, unsigned seed = 0, std::vector<ref::Vec>* hidden = nullptr) const {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0, 1);
    std::vector<ref::Vec> h;
    for (uint32_t t : tokens) h.push_back(mats.at({DENSIL_NO_LAYER, TokenEmbd}).row(int(t)));
    const auto add = [&](ref::Vec& a, const ref::Vec& b) {
      for (size_t i = 0; i < a.size(); ++i) a[i] += jitter ? b[i] * (1 + jitter * noise(rng)) : b[i];
    };
    for (uint32_t l = 0; l < LAYERS; ++l) {
      const auto M = [&](uint32_t k, const ref::Vec& x) {
        auto y = mats.at({l, k}).mul(x);
        if (const auto rest = mats.find({l, k + PIECE}); rest != mats.end()) {
          const auto z = rest->second.mul(x);
          y.insert(y.end(), z.begin(), z.end());
        }
        return y;
      };
      const auto W = [&](uint32_t k) -> const ref::Vec& { return vecs.at({l, k}); };
      std::vector<ref::Vec> ks, vs, raw;
      std::vector<double> state(full(l) ? 0 : size_t(LV) * HEAD_DIM);  // [ヘッド][V の要素][K の要素]
      for (size_t p = 0; p < h.size(); ++p) {
        const auto x = ref::rms_norm(h[p], &W(AttnNorm), EPS);
        ref::Vec a;
        if (full(l)) {
          const auto split = [&](ref::Vec v, const ref::Vec* norm, bool kv) {
            ref::Vec o;
            for (size_t i = 0; i < v.size(); i += HD) {
              ref::Vec one(v.begin() + ptrdiff_t(i), v.begin() + ptrdiff_t(i + HD));
              if (norm) one = ref::rms_norm(one, norm, EPS), ref::rope(one.data(), ROPE, int(p), THETA, true);
              if (kv) ref::q8(one.data(), HD);
              o.insert(o.end(), one.begin(), one.end());
            }
            return o;
          };
          const auto q = split(M(AttnQ, x), &W(AttnQNorm), false), gate = M(AttnGate, x);
          ks.push_back(split(M(AttnK, x), &W(AttnKNorm), true)), vs.push_back(split(M(AttnV, x), nullptr, true));
          std::vector<const float*> kp, vp;
          for (size_t i = 0; i <= p; ++i) kp.push_back(ks[i].data()), vp.push_back(vs[i].data());
          for (int e = 0; e < HEADS; ++e)
            for (double v : ref::attend(&q[e * HD], kp, vp, HD)) a.push_back(float(v) * sigmoid(gate[a.size()]));
          add(h[p], M(AttnOutput, a));
        } else {
          const auto in = M(LinearIn, x), ctl = M(LinearCtl, x);
          raw.emplace_back(in.begin(), in.begin() + LC);
          ref::f16(raw.back().data(), LC);
          ref::Vec c(LC);
          for (int i = 0; i < LC; ++i) {
            double s = 0;
            for (int j = 0; j < KERNEL; ++j)
              if (const int at = int(p) + 1 - KERNEL + j; at >= 0) s += double(W(LinearConv)[i * KERNEL + j]) * raw[at][i];
            c[i] = float(s) * sigmoid(float(s));
          }
          for (int i = 0; i < 2 * LK; ++i) {
            double s = EPS;
            for (int d = 0; d < HEAD_DIM; ++d) s += double(c[i * HEAD_DIM + d]) * c[i * HEAD_DIM + d];
            for (int d = 0; d < HEAD_DIM; ++d) c[i * HEAD_DIM + d] /= float(std::sqrt(s));
            if (i >= LK) ref::f16(&c[i * HEAD_DIM], HEAD_DIM);
          }
          for (int e = 0; e < LH; ++e) {
            const float *q = &c[e % LK * HEAD_DIM], *k = &c[(LK + e % LK) * HEAD_DIM], *v = &c[(2 * LK + e) * HEAD_DIM];
            const double beta = sigmoid(ctl[e]), g = std::exp(W(LinearDecay)[e] * std::log1p(std::exp(double(ctl[LH + e]) + W(LinearBias)[e])));
            ref::Vec o(HEAD_DIM);
            for (int i = 0; i < HEAD_DIM; ++i) {
              double* s = &state[(size_t(e) * HEAD_DIM + i) * HEAD_DIM];
              double dot = 0, y = 0;
              for (int d = 0; d < HEAD_DIM; ++d) dot += (s[d] *= g) * k[d];
              float delta = float((v[i] - dot) * beta);
              ref::f16(&delta, 1);
              for (int d = 0; d < HEAD_DIM; ++d) y += (s[d] += double(k[d]) * delta) * q[d];
              o[i] = float(y / std::sqrt(double(HEAD_DIM)));
            }
            o = ref::rms_norm(o, &W(LinearNorm), EPS);
            for (int i = 0; i < HEAD_DIM; ++i) {
              const float z = in[LC + e * HEAD_DIM + i];
              a.push_back(o[i] * z * sigmoid(z));
            }
          }
          add(h[p], M(LinearOut, a));
        }
        const auto y = ref::rms_norm(h[p], &W(FfnNorm), EPS);
        auto g = M(FfnGate, y);
        const auto u = M(FfnUp, y);
        for (size_t i = 0; i < g.size(); ++i) g[i] = ref::swiglu(g[i], u[i]);
        add(h[p], M(FfnDown, g));
      }
    }
    for (auto& x : h) x = ref::rms_norm(x, &vecs.at({DENSIL_NO_LAYER, OutputNorm}), EPS);
    if (hidden) *hidden = h;
    for (auto& x : h) x = mats.at({DENSIL_NO_LAYER, Output}).mul(x);
    return h;
  }
};
const Model& model() {
  static const Model m;
  return m;
}

void ok(densil_status s) { ASSERT_EQ(s, DENSIL_OK) << densil_last_error(); }

struct Seq {
  std::vector<uint32_t> g;
  uint32_t length = 0, state = 0;
  densil_seq view() const { return {g.data(), g.data(), uint32_t(g.size()), length, state, 0}; }
};
using Path = std::vector<uint32_t>;

// places は層ごとの FFN の担当。G は常駐、S は転送、R は RAM。小文字なら Attention を転送する
struct Handle {
  densil_engine* e = nullptr;
  uint32_t used = 0;
  static constexpr uint32_t BLOCKS = 9;
  explicit Handle(const std::string& places, bool igpu = true, bool mtp = false) {
    std::vector<densil_layer> ls;
    for (uint32_t l = 0; l < LAYERS; ++l) {
      const char c = char(places[l] | 32);
      const uint32_t p = c == 'g' ? 0 : c == 's' ? 1 : 2;
      ls.push_back({p, 1u << p, places[l] >= 'a', 0, full(l) ? THETA : 0.f, !full(l), 1});
    }
    densil_config c{};
    c.n_layer = LAYERS, c.d_model = D, c.d_ff = FF, c.n_head = HEADS, c.n_kv_head = 1, c.head_dim = HD, c.vocab = V;
    c.context = CONTEXT, c.max_batch = 64, c.max_picks = 32, c.max_seqs = STATES, c.global_blocks = c.local_blocks = BLOCKS, c.threads = 4, c.use_igpu = igpu;
    c.norm_eps = EPS, c.post_norm_eps = EPS, c.logit_scale = 1, c.features = DENSIL_MODEL_ATTN_GATE | DENSIL_MODEL_QK_NORM | DENSIL_MODEL_HALF_ROPE;
    c.vram_budget = 1 << 28, c.pinned_budget = 1 << 26, c.layers = ls.data();
    c.rope_dims = ROPE;
    c.linear_heads = LH, c.linear_key_heads = LK, c.linear_kernel = KERNEL, c.states = STATES, c.saved_states = SAVED;
    densil_draft_config d{};
    d.kind = DENSIL_DRAFT_MTP, d.n_layer = 1, d.d_ff = FF, d.n_head = HEADS, d.n_kv_head = 1, d.block = BLOCK, d.top_k = TOP, d.rope_theta = THETA, d.norm_eps = EPS;
    if (mtp) c.draft = &d;
    ref::Weights w;
    const auto layer = [](uint32_t l) { return l == MTP ? 0u : l == MTP_ONCE ? DENSIL_NO_LAYER : l; };
    const auto draft = [](uint32_t l) { return uint32_t(l == MTP || l == MTP_ONCE); };
    for (const auto& [id, b] : model().mats) {
      if (draft(id.first) && !mtp) continue;
      const uint32_t kind = id.second % PIECE, first = id.second < PIECE ? 0u : uint32_t(model().mats.at({id.first, kind}).rows);
      w.add(layer(id.first), kind, uint32_t(b.enc), size_t(b.rows), size_t(b.cols), b.b.data(), b.b.size(), draft(id.first), first);
    }
    for (const auto& [id, v] : model().vecs) {
      if (draft(id.first) && !mtp) continue;
      const size_t rows = id.second == LinearConv ? LC : 1;
      w.add(layer(id.first), id.second, DENSIL_ENC_F32, rows, v.size() / rows, v.data(), v.size() * 4, draft(id.first));
    }
    ok(w.create(c, &e));
    if (!e) return;
    ok(w.load(e));
    for (uint32_t s = 0; s < STATES; ++s) copy(DENSIL_NONE, s);
  }
  ~Handle() { densil_engine_destroy(e); }
  void copy(uint32_t from, uint32_t to) {
    const uint32_t p[] = {from, to};
    ok(densil_state_copy(e, p, 1));
  }
  void grow(Seq& q, uint32_t length) {
    while (q.g.size() * DENSIL_KV_BLOCK < length) q.g.push_back(used++ * 5 % BLOCKS);
  }
  uint64_t submit(const std::vector<Seq>& seqs, const std::vector<densil_token>& tokens) {
    std::vector<densil_seq> qs;
    std::vector<densil_pick> picks;
    for (const Seq& q : seqs) qs.push_back(q.view());
    for (uint32_t i = 0; i < tokens.size(); ++i) picks.push_back({i, DENSIL_NONE, {0, 0, 1, 0, 0}});
    const densil_step s{qs.data(), tokens.data(), picks.data(), uint32_t(qs.size()), uint32_t(tokens.size()), uint32_t(picks.size()), 0, DENSIL_STEP_LOGITS, 0};
    uint64_t t = 0;
    ok(densil_step_submit(e, &s, &t));
    return t;
  }
  ref::Vec wait(uint64_t t, size_t n) {
    std::vector<densil_output> out(n);
    ref::Vec l(n * V);
    ok(densil_step_wait(e, t, out.data(), l.data()));
    return l;
  }
  void commit(uint64_t t, std::vector<Seq>& qs, const std::vector<Path>& taken, uint32_t save_at = 0, uint32_t save_to = DENSIL_NONE) {
    std::vector<densil_commit> c;
    for (size_t i = 0; i < qs.size(); ++i) grow(qs[i], qs[i].length + uint32_t(taken[i].size())), c.push_back({qs[i].view(), taken[i].data(), uint32_t(taken[i].size()), save_at, save_to, 0});
    ok(densil_step_commit(e, t, c.data(), uint32_t(c.size())));
    for (size_t i = 0; i < qs.size(); ++i) qs[i].length += uint32_t(taken[i].size());
  }
  // tokens の続きを counts の長さずつに分けて計算し、全位置のロジットを返す。save の位置の状態を RAM の最初の領域に残す
  ref::Vec run(Seq& q, const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& counts, uint32_t save = DENSIL_NONE) {
    ref::Vec all;
    std::vector<Seq> qs{q};
    for (uint32_t i = 0; qs[0].length < tokens.size(); ++i) {
      const uint32_t p = qs[0].length, n = std::min(counts[i % counts.size()], uint32_t(tokens.size()) - p);
      std::vector<densil_token> b;
      Path taken;
      for (uint32_t k = 0; k < n; ++k) b.push_back({tokens[p + k], 0, k ? k - 1 : DENSIL_NONE}), taken.push_back(k);
      const uint64_t t = submit(qs, b);
      const auto l = wait(t, n);
      const bool here = save >= p && save < p + n;
      commit(t, qs, {taken}, here ? save - p : 0, here ? uint32_t(STATES) : DENSIL_NONE);
      all.insert(all.end(), l.begin(), l.end());
    }
    q = qs[0];
    return all;
  }
  using Drafts = std::pair<std::vector<uint32_t>, ref::Vec>;
  Drafts draft(const std::vector<Seq>& qs, const std::vector<uint32_t>& next, uint32_t want = BLOCK - 1, float least = 0) {
    std::vector<densil_draft> d;
    for (size_t i = 0; i < qs.size(); ++i) d.push_back({qs[i].view(), next[i], least});
    const size_t n = qs.size() * (BLOCK - 1) * TOP;
    Drafts r{std::vector<uint32_t>(n), ref::Vec(n)};
    uint32_t depth = 0;
    ok(densil_draft_run(e, d.data(), uint32_t(d.size()), r.first.data(), r.second.data(), &depth));
    EXPECT_EQ(depth, want);
    return r;
  }
  ref::Vec run(const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& counts) {
    copy(DENSIL_NONE, 0);
    Seq q;
    return run(q, tokens, counts);
  }
};

std::vector<uint32_t> text(int n, unsigned seed = 5) {
  std::mt19937 r(seed);
  std::vector<uint32_t> t(n);
  for (auto& x : t) x = r() % V;
  return t;
}
bool equal(const ref::Vec& a, const ref::Vec& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }
ref::Vec part(const ref::Vec& v, size_t from) { return {v.begin() + ptrdiff_t(from * V), v.end()}; }

}  // namespace

// 参照実装に単精度の丸めと同じ程度の揺らぎを入れたときと、同じ程度の差に収まる。
TEST(Linear, MatchesTheReferenceModel) {
  const auto t = text(100);
  std::vector<std::future<std::vector<ref::Vec>>> runs;
  for (unsigned i = 0; i < 4; ++i) runs.push_back(std::async(std::launch::async, [&, i] { return model().run(t, i ? 1e-7f : 0, i); }));
  const auto want = runs[0].get();
  const auto error = [&](auto at) {
    double e = 0, s = 0;
    for (size_t p = 0; p < t.size(); ++p)
      for (int i = 0; i < V; ++i) e += std::pow(double(at(p)[i]) - want[p][i], 2), s += std::pow(double(want[p][i]), 2);
    return std::sqrt(e / s);
  };
  double floor = 0;
  for (int i = 1; i < 4; ++i) {
    const auto other = runs[size_t(i)].get();
    floor = std::max(floor, error([&](size_t p) { return other[p].data(); }));
  }
  const auto got = Handle("GGGG").run(t, {16, 1, 7});
  const double e = error([&](size_t p) { return &got[p * V]; });
  std::printf("揺らぎ %.2e、エンジン %.2e\n", floor, e);
  EXPECT_LT(e, 2 * floor);
}

// 担当の割り当てと、まとめるトークン数を変えても、結果はビット単位で同じ。
TEST(Linear, PlacementDoesNotChangeTheResult) {
  const auto t = text(300);
  const auto want = Handle("GGGG").run(t, {16});
  for (const char* places : {"RRRR", "SSSS", "GSRG", "gsrg"})
    for (bool igpu : {false, true}) {
      Handle h(places, igpu);
      EXPECT_TRUE(equal(h.run(t, {1, 32, 2, 3, 13}), want)) << places << " 内蔵 GPU " << igpu;
      ASSERT_EQ(densil_engine_set_igpu_share(h.e, .3f, .7f), DENSIL_OK);
      EXPECT_TRUE(equal(h.run(t, {16, 5}), want)) << places << " 内蔵 GPU " << igpu;
    }
}

// 外れた候補を混ぜた木で進めても、正しい枝の結果は 1 トークンずつ進めたときと同じになる。
TEST(Linear, TreesMatchPlainDecoding) {
  Handle h("GSRG");
  const auto t = text(300);
  const auto want = h.run(t, {1});
  h.copy(DENSIL_NONE, 0);
  std::vector<Seq> qs(1);
  std::mt19937 r(8);
  while (qs[0].length < t.size()) {
    const uint32_t p = qs[0].length, depth = std::min<uint32_t>(1 + r() % 8, uint32_t(t.size()) - p);
    std::vector<densil_token> b;
    Path path;
    while (path.size() < depth) {
      for (uint32_t k = r() % 3; k; --k) b.push_back({uint32_t(r() % V), 0, b.empty() ? DENSIL_NONE : uint32_t(r() % b.size())});
      const auto at = uint32_t(b.size());
      b.push_back({t[p + path.size()], 0, path.empty() ? DENSIL_NONE : path.back()}), path.push_back(at);
    }
    const uint64_t k = h.submit(qs, b);
    const auto l = h.wait(k, b.size());
    for (uint32_t d = 0; d < depth; ++d) ASSERT_FALSE(std::memcmp(&l[path[d] * V], &want[(p + d) * V], V * 4)) << "位置 " << p + d;
    path.resize(r() % (depth + 1));  // 途中までだけ採用する。1 つも採用しないこともある
    h.commit(k, qs, {path});
  }
}

// 長さの違う系列を同じステップに混ぜても、1 つずつ計算したときと同じ結果になる。
TEST(Linear, SequencesDoNotAffectEachOther) {
  Handle h("GSRG");
  std::vector<std::vector<uint32_t>> t;
  std::vector<ref::Vec> want, got(STATES);
  for (int i = 0; i < STATES; ++i) t.push_back(text(90 + 70 * i, 20 + unsigned(i))), want.push_back(h.run(t.back(), {16}));
  std::vector<Seq> qs(STATES);
  for (uint32_t i = 0; i < STATES; ++i) qs[i].state = STATES - 1 - i, h.copy(DENSIL_NONE, i);
  std::mt19937 r(2);
  for (bool more = true; more;) {
    std::vector<densil_token> b;
    std::vector<Path> taken(STATES);
    for (uint32_t i = 0; i < STATES; ++i)
      for (uint32_t k = 0, n = r() % 9; k < n && qs[i].length + k < t[i].size(); ++k) {
        const auto at = uint32_t(b.size());
        b.push_back({t[i][qs[i].length + k], i, k ? taken[i].back() : DENSIL_NONE}), taken[i].push_back(at);
      }
    if (!b.empty()) {
      const uint64_t k = h.submit(qs, b);
      const auto l = h.wait(k, b.size());
      for (int i = 0; i < STATES; ++i)
        for (uint32_t x : taken[i]) got[i].insert(got[i].end(), &l[x * V], &l[x * V] + V);
      h.commit(k, qs, taken);
    }
    more = false;
    for (int i = 0; i < STATES; ++i) more |= qs[i].length < t[i].size();
  }
  for (int i = 0; i < STATES; ++i) EXPECT_TRUE(equal(got[i], want[i])) << i;
}

// ステップの途中の位置で残した状態から、別の続きを計算できる。
TEST(Linear, SavedStatesResumeAnywhere) {
  Handle h("GSRG");
  const auto a = text(120, 1);
  for (uint32_t keep : {1u, 2u, 16u, 37u, 63u}) {
    auto b = text(140, 2);
    std::copy_n(a.begin(), keep, b.begin());
    const auto want = h.run(b, {16});
    h.copy(DENSIL_NONE, 0);
    Seq q;
    h.run(q, a, {16, 5}, keep);
    q.length = keep, q.state = 1;
    h.copy(STATES, STATES + 1), h.copy(STATES + 1, 2), h.copy(2, 1);  // RAM どうし、RAM から VRAM、VRAM どうし
    EXPECT_TRUE(equal(h.run(q, b, {9}), part(want, keep))) << keep;
  }
}

// 本体に付属する MTP。確定した列の KV と、最後の特徴から、続きを 1 つずつ出す。
TEST(Mtp, MatchesTheReferenceModel) {
  Handle h("GSRG", true, true);
  const auto t = text(40);
  std::vector<ref::Vec> hidden;
  model().run(t, 0, 0, &hidden);
  for (int n : {0, 1, 17, 40}) {
    h.copy(DENSIL_NONE, 0);
    Seq q;
    h.grow(q, 1);
    if (n) h.run(q, {t.begin(), t.begin() + n}, {16, 1, 7});
    const auto want = model().draft({t.begin(), t.begin() + n}, hidden, 9, BLOCK - 1);
    const auto got = h.draft({q}, {9});
    for (int o = 0; o < BLOCK - 1; ++o) {
      double e = 0, s = 0;
      for (int k = 0; k < TOP; ++k) {
        const double w = want[size_t(o)][got.first[size_t(o * TOP + k)]];
        e += std::pow(got.second[size_t(o * TOP + k)] - w, 2), s += w * w;
      }
      if (o == 0 || o == BLOCK - 2) std::printf("確定 %2d、%d 個先: 誤差 %.2e\n", n, o + 1, std::sqrt(e / s));
      EXPECT_LT(std::sqrt(e / s), .02) << n << " " << o;
      EXPECT_EQ(got.first[size_t(o * TOP)], std::max_element(want[size_t(o)].begin(), want[size_t(o)].end()) - want[size_t(o)].begin());
    }
  }
}

// 分け方、担当、外れた候補、同時に進める系列、状態の保存と復元によらず、候補はビット単位で同じになる。
TEST(Mtp, DoesNotDependOnHowTheSequenceWasComputed) {
  Handle h("GSRG", true, true), other("RRGS", false, true);
  std::vector<std::vector<uint32_t>> t;
  std::vector<Seq> qs(STATES);
  std::vector<Handle::Drafts> want;
  for (uint32_t i = 0; i < STATES; ++i) {
    t.push_back(text(30 + 25 * int(i), 40 + i));
    other.copy(DENSIL_NONE, 0);
    Seq q;
    other.run(q, t[i], {1});
    want.push_back(other.draft({q}, {i}));
    qs[i].state = STATES - 1 - i;
  }
  std::mt19937 r(3);
  while (std::any_of(qs.begin(), qs.end(), [&](const Seq& q) { return q.length < t[size_t(&q - qs.data())].size(); })) {
    std::vector<densil_token> b;
    std::vector<Path> taken(STATES);
    for (uint32_t i = 0; i < STATES; ++i)
      for (uint32_t k = 0, n = r() % 9; k < n && qs[i].length + k < t[i].size(); ++k) {
        const uint32_t parent = k ? taken[i].back() : DENSIL_NONE;
        if (r() % 2) b.push_back({uint32_t(r() % V), i, parent});
        taken[i].push_back(uint32_t(b.size())), b.push_back({t[i][qs[i].length + k], i, parent});
      }
    if (b.empty()) continue;
    b.resize(std::min<size_t>(b.size(), 32));
    for (auto& p : taken) std::erase_if(p, [&](uint32_t x) { return x >= b.size(); });
    const uint64_t k = h.submit(qs, b);
    h.wait(k, b.size());
    h.commit(k, qs, taken);
    if (r() % 3 == 0) h.draft(qs, {1, 2, 3});  // 途中で出しても、後に影響しない
  }
  const auto got = h.draft(qs, {0, 1, 2});
  constexpr size_t N = size_t(BLOCK - 1) * TOP;
  for (size_t i = 0; i < STATES; ++i) {
    EXPECT_TRUE(std::equal(want[i].first.begin(), want[i].first.end(), got.first.begin() + ptrdiff_t(i * N))) << i;
    EXPECT_FALSE(std::memcmp(want[i].second.data(), &got.second[i * N], N * 4)) << i;
  }
  // 途中の状態から続けても同じ
  other.copy(DENSIL_NONE, 0);
  Seq q;
  other.run(q, t[2], {16, 5}, 37);
  q.length = 37, q.state = 1;
  other.copy(STATES, 1);
  other.run(q, t[2], {9});
  EXPECT_TRUE(other.draft({q}, {2}) == want[2]);
  // 見込みが下がったらやめる
  const auto one = other.draft({q}, {2}, 1, 1.5f);
  EXPECT_TRUE(std::equal(one.first.begin(), one.first.begin() + TOP, want[2].first.begin()));
}

TEST(Linear, BadStatesAreRefused) {
  Handle h("GGGG");
  const uint32_t from[] = {STATES + SAVED, 0}, to[] = {0, STATES + SAVED};
  EXPECT_EQ(densil_state_copy(h.e, from, 1), DENSIL_INVALID);
  EXPECT_EQ(densil_state_copy(h.e, to, 1), DENSIL_INVALID);
  const densil_seq q{nullptr, nullptr, 0, 0, STATES, 0};
  const densil_token b[] = {{3, 0, DENSIL_NONE}};
  const densil_step s{&q, b, nullptr, 1, 1, 0, 0, 0, 0};
  uint64_t t;
  EXPECT_EQ(densil_step_submit(h.e, &s, &t), DENSIL_INVALID);
  Seq one;
  one.g = {0};
  const uint64_t k = h.submit({Seq{}}, {{3, 0, DENSIL_NONE}});
  h.wait(k, 1);
  const uint32_t taken[] = {0};
  for (const auto& [at, slot] : {std::pair{0u, 0u}, {0u, uint32_t(STATES + SAVED)}, {2u, uint32_t(STATES)}}) {
    const densil_commit c{one.view(), taken, 1, at, slot, 0};
    EXPECT_EQ(densil_step_commit(h.e, k, &c, 1), DENSIL_INVALID);
  }
}

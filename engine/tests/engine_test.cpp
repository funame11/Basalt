// 小さなモデルを C ABI から動かし、参照実装や、別の割り当てと比べる。
#include "densil_abi.h"
#include "engine.hpp"
#include "reference.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <future>
#include <map>

using namespace densil;

namespace {

constexpr int D = 512, FF = 1024, HEADS = 8, QD = HEADS * HEAD_DIM, V = 256, LAYERS = 4, CONTEXT = 768, WINDOW = 128;
constexpr float SCALE = .4f, CAP = 20;
// ドラフター
constexpr int DL = 2, DFF = 512, DHEADS = 8, DKV = 2, BLOCK = 8, TOP = 4, RANK = 64, TAPS = 2, CONV = 16, DWINDOW = 96, MASK = 7;
constexpr uint32_t TARGETS[] = {1, 3};
constexpr size_t FEATURES = std::size(TARGETS);
constexpr uint32_t DRAFT = 1000;  // ドラフターのテンソルは、層の番号にこれを足して区別する
constexpr uint32_t DRAFT_ONCE = DENSIL_NO_LAYER - 1;

bool global(int l) { return l % 4 == 3; }

struct Model {
  std::map<std::pair<uint32_t, uint32_t>, ref::Matrix> mats;
  std::map<std::pair<uint32_t, uint32_t>, ref::Vec> vecs;
  std::map<std::pair<uint32_t, uint32_t>, std::vector<uint16_t>> halves;  // BF16
  Model() {
    std::mt19937 rng(11);
    std::normal_distribution<float> n(1, .2f);
    const auto mat = [&](uint32_t l, Kind k, int r, int c) { mats.emplace(std::pair{l, uint32_t(k)}, ref::Matrix::random(r, c, rng)); };
    const auto vec = [&](uint32_t l, Kind k, int c) {
      ref::Vec v(c);
      for (float& x : v) x = n(rng);
      vecs[{l, uint32_t(k)}] = v;
    };
    mat(DENSIL_NO_LAYER, TokenEmbd, V, D), mat(DENSIL_NO_LAYER, Output, V, D), vec(DENSIL_NO_LAYER, OutputNorm, D);
    for (int l = 0; l < LAYERS; ++l) {
      mat(l, AttnQ, QD, D), mat(l, AttnGate, QD, D), mat(l, AttnK, HEAD_DIM, D), mat(l, AttnV, HEAD_DIM, D), mat(l, AttnOutput, D, QD);
      mat(l, FfnGate, FF, D), mat(l, FfnUp, FF, D), mat(l, FfnDown, D, FF);
      for (Kind k : {AttnNorm, AttnPostNorm, FfnNorm, FfnPostNorm}) vec(l, k, D);
      vec(l, AttnQNorm, HEAD_DIM), vec(l, AttnKNorm, HEAD_DIM);
    }
    const auto half = [&](uint32_t l, Kind k, int r, int c, float scale) {
      std::normal_distribution<float> d(0, scale);
      auto& v = halves[{l, uint32_t(k)}];
      for (int i = 0; i < r * c; ++i) v.push_back(uint16_t(std::bit_cast<uint32_t>(d(rng)) >> 16));
    };
    mat(DRAFT_ONCE, FeatureProj, D, FEATURES * D), vec(DRAFT_ONCE, FeatureNorm, D), vec(DRAFT_ONCE, OutputNorm, D);
    half(DRAFT_ONCE, SelectorHidden, RANK, D, .05f), half(DRAFT_ONCE, SelectorPrev, V, RANK, .5f), half(DRAFT_ONCE, SelectorNext, V, RANK, .5f);
    for (uint32_t l = DRAFT; l < DRAFT + DL; ++l) {
      mat(l, AttnQ, DHEADS * HEAD_DIM, D), mat(l, AttnK, DKV * HEAD_DIM, D), mat(l, AttnV, DKV * HEAD_DIM, D), mat(l, AttnOutput, D, DHEADS * HEAD_DIM);
      mat(l, FfnGate, DFF, D), mat(l, FfnUp, DFF, D), mat(l, FfnDown, D, DFF);
      vec(l, AttnNorm, D), vec(l, FfnNorm, D), vec(l, AttnQNorm, HEAD_DIM), vec(l, AttnKNorm, HEAD_DIM);
      vec(l, AttnConvBase, 2 * TAPS * D), vec(l, FfnConvBase, 2 * TAPS * D);
      half(l, AttnConvProj, 2 * TAPS * D / CONV, D, .02f), half(l, FfnConvProj, 2 * TAPS * D / CONV, D, .02f);
    }
  }
  static float wide(uint16_t h) { return std::bit_cast<float>(uint32_t(h) << 16); }
  ref::Vec bf16(uint32_t l, Kind k, const ref::Vec& x) const {
    const auto& m = halves.at({l, uint32_t(k)});
    ref::Vec o(m.size() / x.size());
    for (size_t r = 0; r < o.size(); ++r) {
      double a = 0;
      for (size_t i = 0; i < x.size(); ++i) a += double(wide(m[r * x.size() + i])) * x[i];
      o[r] = float(a);
    }
    return o;
  }

  // tokens がすべて確定しているとき、next から続く候補の点数 [BLOCK - 1][前の候補][候補]。候補の番号は ids に入る
  ref::Vec draft(const std::vector<ref::Vec>& features, uint32_t next, std::vector<uint32_t>& ids, float jitter = 0, unsigned seed = 0) const {
    std::mt19937 rng(4 + seed);
    std::normal_distribution<float> noise(0, 1);
    const int n = int(features.size());
    const auto V1 = [&](uint32_t l, Kind k) { return &vecs.at({l, uint32_t(k)}); };
    std::vector<ref::Vec> context, h;
    for (const auto& f : features) context.push_back(ref::rms_norm(ref::matmul(mats.at({DRAFT_ONCE, FeatureProj}), ref::quantize(f)), V1(DRAFT_ONCE, FeatureNorm), 1e-5));
    for (int t = 0; t < BLOCK; ++t) h.push_back(mats.at({DENSIL_NO_LAYER, TokenEmbd}).row(t ? MASK : int(next)));
    for (uint32_t l = DRAFT; l < DRAFT + DL; ++l) {
      const auto M = [&](Kind k) -> const ref::Matrix& { return mats.at({l, uint32_t(k)}); };
      // 前後を畳み込みで挟んだ 1 段
      const auto stage = [&](Kind norm, Kind proj, Kind base, auto middle) {
        std::vector<ref::Vec> x, dyn;
        for (const auto& v : h) x.push_back(ref::rms_norm(v, V1(l, norm), 1e-5)), dyn.push_back(bf16(l, proj, x.back()));
        const auto conv = [&](const std::vector<ref::Vec>& in, int side) {
          std::vector<ref::Vec> out(BLOCK, ref::Vec(D));
          for (int t = 0; t < BLOCK; ++t)
            for (int tap = 0; tap < TAPS && tap <= t; ++tap)
              for (int i = 0; i < D; ++i) out[t][i] += ((*V1(l, base))[(side * TAPS + tap) * D + i] + dyn[t][(side * TAPS + tap) * (D / CONV) + i / CONV]) * in[t - tap][i];
          return out;
        };
        const auto y = conv(middle(conv(x, 0)), 1);
        for (int t = 0; t < BLOCK; ++t)
          for (int i = 0; i < D; ++i) h[t][i] += y[t][i] * (jitter ? 1 + jitter * noise(rng) : 1);
      };
      stage(AttnNorm, AttnConvProj, AttnConvBase, [&](const std::vector<ref::Vec>& x) {
        std::vector<ref::Vec> ks, vs, out;
        const auto split = [&](ref::Vec v, int pos, const ref::Vec* norm) {
          ref::Vec o;
          for (size_t i = 0; i < v.size(); i += HEAD_DIM) {
            ref::Vec one(v.begin() + i, v.begin() + i + HEAD_DIM);
            if (norm) one = ref::rms_norm(one, norm, 1e-5), ref::rope(one.data(), HEAD_DIM, pos, 5e5, true);
            o.insert(o.end(), one.begin(), one.end());
          }
          return o;
        };
        for (int p = 0; p < n + BLOCK; ++p) {
          const auto q = ref::quantize(p < n ? context[p] : x[p - n]);
          ks.push_back(split(ref::matmul(M(AttnK), q), p, V1(l, AttnKNorm))), vs.push_back(split(ref::matmul(M(AttnV), q), p, nullptr));
          for (auto* z : {&ks.back(), &vs.back()}) ref::f16(z->data(), int(z->size()));
        }
        for (int t = 0; t < BLOCK; ++t) {
          const auto q = split(ref::matmul(M(AttnQ), ref::quantize(x[t])), n + t, V1(l, AttnQNorm));
          ref::Vec a;
          for (int e = 0; e < DHEADS; ++e) {
            std::vector<const float*> kp, vp;
            for (int p = std::max(0, n + t - DWINDOW + 1); p < n + BLOCK; ++p) kp.push_back(&ks[p][e / (DHEADS / DKV) * HEAD_DIM]), vp.push_back(&vs[p][e / (DHEADS / DKV) * HEAD_DIM]);
            for (double v : ref::attend(&q[e * HEAD_DIM], kp, vp, HEAD_DIM)) a.push_back(float(v));
          }
          out.push_back(ref::matmul(M(AttnOutput), ref::quantize(a)));
        }
        return out;
      });
      stage(FfnNorm, FfnConvProj, FfnConvBase, [&](std::vector<ref::Vec> x) {
        for (auto& v : x) v = ref::ffn(M(FfnGate), M(FfnUp), M(FfnDown), v);
        return x;
      });
    }
    ref::Vec scores;
    std::vector<uint32_t> before(TOP, next);
    ids.clear();
    for (int t = 1; t < BLOCK; ++t) {
      const auto x = ref::rms_norm(h[t], V1(DRAFT_ONCE, OutputNorm), 1e-5), l = ref::matmul(mats.at({DENSIL_NO_LAYER, Output}), ref::quantize(x)), gate = bf16(DRAFT_ONCE, SelectorHidden, x);
      std::vector<uint32_t> order(V);
      for (int i = 0; i < V; ++i) order[i] = uint32_t(i);
      std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return l[a] > l[b]; });
      order.resize(TOP);
      for (uint32_t p : before)
        for (uint32_t c : order) {
          double a = l[c];
          for (int r = 0; r < RANK; ++r) a += double(wide(halves.at({DRAFT_ONCE, SelectorPrev})[p * RANK + r])) * gate[r] * wide(halves.at({DRAFT_ONCE, SelectorNext})[c * RANK + r]);
          scores.push_back(float(a));
        }
      ids.insert(ids.end(), order.begin(), order.end());
      before = order;
    }
    return scores;
  }
  // 全トークンのロジット。jitter は、残差に足す前の値に掛ける相対的な揺らぎ
  std::vector<ref::Vec> run(const std::vector<uint32_t>& tokens, float jitter = 0, std::vector<ref::Vec>* features = nullptr, unsigned seed = 0) const {
    std::mt19937 rng(3 + seed);
    std::normal_distribution<float> noise(0, 1);
    std::vector<ref::Vec> h;
    for (uint32_t t : tokens) h.push_back(ref::rms_norm(mats.at({DENSIL_NO_LAYER, TokenEmbd}).row(t), nullptr, 1e-5));
    const auto add = [&](ref::Vec& a, const ref::Vec& b) {
      for (size_t i = 0; i < a.size(); ++i) a[i] += jitter ? b[i] * (1 + jitter * noise(rng)) : b[i];
    };
    if (features) features->assign(tokens.size(), {});
    for (uint32_t l = 0; l < LAYERS; ++l) {
      if (features && std::count(std::begin(TARGETS), std::end(TARGETS), l))
        for (size_t p = 0; p < h.size(); ++p) (*features)[p].insert((*features)[p].end(), h[p].begin(), h[p].end());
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
      x = ref::matmul(mats.at({DENSIL_NO_LAYER, Output}), ref::quantize(ref::rms_norm(x, &vecs.at({DENSIL_NO_LAYER, OutputNorm}), 1e-5)));
      for (float& v : x) v = CAP * std::tanh(v * SCALE / CAP);
    }
    return h;
  }
};
const Model& model() {
  static const Model m;
  return m;
}

// 1 つの系列の、確定した長さとブロックの表
struct Seq {
  std::vector<uint32_t> g, l;
  uint32_t length = 0;
  densil_seq view() const { return {g.data(), l.data(), uint32_t(g.size()), length}; }
};

// INT4_GROUP と同じ値を表す Q4_K。下限の項の丸めだけが変わる
std::vector<uint8_t> to_q4k(const ref::Matrix& m) {
  const size_t n = size_t(m.rows) * (m.cols / GROUP);
  std::vector<uint8_t> o(n * 144);
  const Mat a = m.mat();
  for (size_t i = 0; i < n; ++i) {
    uint8_t* p = &o[i * 144];
    const uint8_t lm = a.mul[i];
    std::memcpy(p, a.aux + i * 4, 4);
    for (int j = 0; j < 4; ++j) p[4 + j] = 1, p[8 + j] = uint8_t(lm | lm >> 4 << 6), p[12 + j] = uint8_t(1 | (lm & 15) << 4);
    std::memcpy(p + 16, a.codes + i * 128, 128);
  }
  return o;
}

struct Options {
  bool igpu = true, draft = false, movable = false;  // movable なら、重みの写しを RAM と固定メモリの両方に置く
  int format = 0;                                    // 行列の形式。0 はすべて INT4_GROUP、1 はすべて Q4_K、2 は行列ごとに交互
  uint64_t vram = 1 << 28, pinned = 1 << 26;
};

// places は層ごとの FFN の担当。G は常駐、S は転送、R は RAM。小文字なら Attention を転送する
struct Handle {
  densil_engine* e = nullptr;
  uint32_t used = 0;
  explicit Handle(const std::string& places, Options o = {}) {
    std::vector<densil_layer> ls;
    for (int l = 0; l < LAYERS; ++l) {
      const uint32_t p = place(places[l]);
      ls.push_back({p, 1u << p | (o.movable ? 6u : 0u), places[l] >= 'a', global(l) ? 0u : WINDOW, global(l) ? 0.f : 5e5f, 0, 1});
    }
    const densil_draft_config d{DL, DFF, DHEADS, DKV, BLOCK, TOP, RANK, TAPS, CONV, DWINDOW, MASK, FEATURES, 5e5f, 1e-5f, TARGETS, DENSIL_DRAFT_DFLASH2, 0};
    densil_config c{};
    c.n_layer = LAYERS, c.d_model = D, c.d_ff = FF, c.n_head = HEADS, c.n_kv_head = 1, c.head_dim = HEAD_DIM, c.vocab = V;
    c.context = CONTEXT, c.max_batch = 64, c.max_picks = 32, c.max_seqs = 8, c.global_blocks = c.local_blocks = BLOCKS, c.threads = 4, c.use_igpu = o.igpu;
    c.norm_eps = 1e-5f, c.post_norm_eps = 1e-8f, c.logit_scale = SCALE, c.logit_softcap = CAP;
    c.features = DENSIL_MODEL_EMBED_NORM | DENSIL_MODEL_ATTN_GATE | DENSIL_MODEL_QK_NORM | DENSIL_MODEL_POST_NORM;
    c.vram_budget = o.vram, c.pinned_budget = o.pinned, c.layers = ls.data(), c.draft = o.draft ? &d : nullptr;
    ref::Weights w;
    const auto put = [&](std::pair<uint32_t, uint32_t> id, uint32_t enc, size_t r, size_t c2, const void* src, size_t n) {
      const bool draft = id.first >= DRAFT && id.first != DENSIL_NO_LAYER;
      if (draft && !o.draft) return;
      const uint32_t layer = id.first == DRAFT_ONCE ? DENSIL_NO_LAYER : draft ? id.first - DRAFT : id.first;
      w.add(layer, id.second, enc, r, c2, src, n, draft);
    };
    int i = 0;
    for (const auto& [id, m] : model().mats) {
      const bool q4k = o.format == 1 || (o.format == 2 && ++i % 2);
      const auto b = q4k ? to_q4k(m) : std::vector<uint8_t>(m.blob.begin(), m.blob.begin() + ptrdiff_t(m.bytes()));
      put(id, q4k ? DENSIL_ENC_Q4_K : DENSIL_ENC_INT4_GROUP, m.rows, m.cols, b.data(), b.size());
    }
    for (const auto& [id, v] : model().vecs) {
      const size_t rows = id.second == AttnConvBase || id.second == FfnConvBase ? 2 * TAPS : 1;
      put(id, DENSIL_ENC_F32, rows, v.size() / rows, v.data(), v.size() * 4);
    }
    for (const auto& [id, v] : model().halves) {
      const size_t cols = id.second == SelectorPrev || id.second == SelectorNext ? RANK : D;
      put(id, DENSIL_ENC_BF16, v.size() / cols, cols, v.data(), v.size() * 2);
    }
    if (w.create(c, &e)) return;
    EXPECT_EQ(densil_engine_ready(e), DENSIL_INVALID) << "重みがそろう前は断る";
    ok(w.load(e));
  }
  ~Handle() { densil_engine_destroy(e); }
  static constexpr uint32_t BLOCKS = 13;
  static uint32_t place(char c) { return (c | 32) == 'g' ? 0u : (c | 32) == 's' ? 1u : 2u; }
  static void ok(densil_status s) { ASSERT_EQ(s, DENSIL_OK) << densil_last_error(); }

  // ブロックは飛び飛びの順に使い回す。同時に使う系列は、合わせて BLOCKS 個まで
  void grow(Seq& q, uint32_t length) {
    while (q.g.size() * DENSIL_KV_BLOCK < length) q.g.push_back(used * 5 % BLOCKS), q.l.push_back(used * 7 % BLOCKS), ++used;
  }
  struct Result {
    std::vector<densil_output> out;
    ref::Vec logits;
  };
  // 全トークンの次を求める。
  uint64_t submit(const std::vector<Seq>& seqs, const std::vector<densil_token>& tokens, densil_sampling p = {0, 0, 1, 0, 0}) {
    std::vector<densil_seq> qs;
    std::vector<densil_pick> picks;
    for (const Seq& q : seqs) qs.push_back(q.view());
    for (uint32_t i = 0; i < tokens.size() && i < 32; ++i) picks.push_back({i, DENSIL_NONE, p});
    const densil_step s{qs.data(), tokens.data(), picks.data(), uint32_t(qs.size()), uint32_t(tokens.size()), uint32_t(picks.size()), 0, DENSIL_STEP_LOGITS, 0};
    uint64_t t = 0;
    ok(densil_step_submit(e, &s, &t));
    return t;
  }
  Result wait(uint64_t t, size_t n) {
    Result r{std::vector<densil_output>(n), ref::Vec(n * V)};
    ok(densil_step_wait(e, t, r.out.data(), r.logits.data()));
    for (size_t k = 0; k < n; ++k) EXPECT_EQ(r.out[k].token, std::max_element(&r.logits[k * V], &r.logits[k * V] + V) - &r.logits[k * V]);
    return r;
  }
  // 系列ごとの、採用するトークン
  void commit(uint64_t t, std::vector<Seq>& seqs, const std::vector<std::vector<uint32_t>>& taken) {
    std::vector<densil_commit> c;
    for (size_t i = 0; i < seqs.size(); ++i) grow(seqs[i], seqs[i].length + uint32_t(taken[i].size())), c.push_back({seqs[i].view(), taken[i].data(), uint32_t(taken[i].size()), 0, DENSIL_NONE, 0});
    ok(densil_step_commit(e, t, c.data(), uint32_t(c.size())));
    for (size_t i = 0; i < seqs.size(); ++i) seqs[i].length += uint32_t(taken[i].size());
  }

  // tokens の続きを counts の長さずつに分けて計算し、全位置のロジットを返す。
  ref::Vec run(Seq& q, const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& counts) {
    ref::Vec all;
    std::vector<Seq> qs{q};
    for (uint32_t i = 0; qs[0].length < tokens.size(); ++i) {
      const uint32_t p = qs[0].length, n = std::min<uint32_t>(counts[i % counts.size()], uint32_t(tokens.size()) - p);
      std::vector<densil_token> b;
      std::vector<uint32_t> taken;
      for (uint32_t k = 0; k < n; ++k) b.push_back({tokens[p + k], 0, k ? k - 1 : DENSIL_NONE}), taken.push_back(k);
      const uint64_t t = submit(qs, b);
      const auto l = wait(t, n).logits;
      commit(t, qs, {taken});
      all.insert(all.end(), l.begin(), l.end());
    }
    q = qs[0];
    return all;
  }
  ref::Vec run(const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& counts) {
    Seq q;
    return run(q, tokens, counts);
  }
  void place_all(const std::string& places) {
    std::vector<uint32_t> p;
    for (char c : places) p.push_back(place(c));
    ok(densil_engine_set_places(e, p.data(), LAYERS));
  }
  std::pair<std::vector<uint32_t>, ref::Vec> draft(const std::vector<Seq>& qs, const std::vector<uint32_t>& next) {
    std::vector<densil_draft> d;
    for (size_t i = 0; i < qs.size(); ++i) d.push_back({qs[i].view(), next[i], 0});
    std::pair<std::vector<uint32_t>, ref::Vec> r{qs.size() * (BLOCK - 1) * TOP, qs.size() * (BLOCK - 1) * TOP * TOP};
    ok(densil_draft_run(e, d.data(), uint32_t(d.size()), r.first.data(), r.second.data(), nullptr));
    return r;
  }
};

std::vector<uint32_t> text(int n, unsigned seed = 5) {
  std::mt19937 r(seed);
  std::vector<uint32_t> t(n);
  for (auto& x : t) x = r() % V;
  return t;
}
ref::Vec part(const ref::Vec& v, size_t from, size_t n) { return {v.begin() + ptrdiff_t(from * V), v.begin() + ptrdiff_t((from + n) * V)}; }
bool equal(const ref::Vec& a, const ref::Vec& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }

}  // namespace

TEST(Abi, LibraryReportsHeaderVersion) { EXPECT_EQ(densil_abi_version(), DENSIL_ABI_VERSION); }
TEST(Abi, MessagesFollowTheLanguage) {
  EXPECT_NE(densil_engine_ready(nullptr), DENSIL_OK);
  EXPECT_EQ(std::string(densil_last_error()), "the engine is NULL");
  densil_set_language(DENSIL_LANG_JA);
  EXPECT_NE(densil_engine_ready(nullptr), DENSIL_OK);
  EXPECT_EQ(std::string(densil_last_error()), "エンジンが NULL です");
  densil_set_language(DENSIL_LANG_EN);
}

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
  for (const int format : {0, 2}) {
  const auto want = Handle("GGGG", {.format = format}).run(t, {16});
  for (const char* places : {"RRRR", "SSSS", "GSRG", "RSSR", "SRGS", "gggg", "srGs"})
    for (bool igpu : {false, true}) {
      Handle h(places, {.igpu = igpu, .format = format});
      EXPECT_TRUE(equal(h.run(t, {1, 16, 3, 8, 13}), want)) << places << " 内蔵 GPU " << igpu;
      for (float f : {0.f, .3f, 1.f}) {
        ASSERT_EQ(densil_engine_set_igpu_share(h.e, f, 1 - f), DENSIL_OK);
        EXPECT_TRUE(equal(h.run(t, {16, 5}), want)) << places << " 割合 " << f;
      }
    }
  }
}

// 実行中に担当を変えても結果は同じで、VRAM の使用量は担当に従って増減する。
TEST(Engine, PlacesChangeBetweenSteps) {
  const auto t = text(600);
  const auto want = Handle("GGGG").run(t, {16});
  Handle h("GGSR", {.movable = true});
  const auto vram = [&] {
    densil_info i;
    Handle::ok(densil_engine_info(h.e, &i));
    return i.vram_used;
  };
  const auto before = vram();
  Seq q;
  ref::Vec got;
  const char* const plans[] = {"GRSR", "SSSS", "RRRR", "GGGG", "RGRG", "GGSR"};
  for (int i = 0; i < 6; ++i) {
    h.place_all(plans[i]);
    const auto l = h.run(q, {t.begin(), t.begin() + (i + 1) * 100}, {7, 16});
    got.insert(got.end(), l.begin(), l.end());
    if (i == 2) { EXPECT_LT(vram(), before); }
  }
  EXPECT_TRUE(equal(got, want));
  EXPECT_EQ(vram(), before);
  // 写しのない場所へは移せない
  Handle fixed("GSRG");
  const uint32_t bad[] = {0, 2, 2, 0}, off[] = {1, 1, 2, 0};
  EXPECT_EQ(densil_engine_set_places(fixed.e, bad, LAYERS), DENSIL_INVALID);
  EXPECT_EQ(densil_engine_set_places(fixed.e, off, LAYERS), DENSIL_INVALID);
  EXPECT_TRUE(equal(fixed.run(t, {16}), want)) << "断った後も、そのまま使える";
}

// 長さの違う系列を同じステップに混ぜても、1 つずつ計算したときと同じ結果になる。
TEST(Engine, SequencesDoNotAffectEachOther) {
  Handle h("GSRG");
  std::vector<std::vector<uint32_t>> t;
  std::vector<ref::Vec> want, got(4);
  for (int i = 0; i < 4; ++i) t.push_back(text(150 + 170 * i, 20 + unsigned(i))), want.push_back(h.run(t.back(), {16}));
  std::vector<Seq> qs(4);
  std::mt19937 r(2);
  for (bool more = true; more;) {
    std::vector<densil_token> b;
    std::vector<std::vector<uint32_t>> taken(4);
    more = false;
    for (uint32_t i = 0; i < 4; ++i)
      for (uint32_t k = 0, n = r() % 9; k < n && qs[i].length + k < t[i].size(); ++k) {
        const auto at = uint32_t(b.size());
        b.push_back({t[i][qs[i].length + k], i, k ? taken[i].back() : DENSIL_NONE}), taken[i].push_back(at);
      }
    if (!b.empty()) {
      const uint64_t k = h.submit(qs, b);
      const auto l = h.wait(k, b.size()).logits;
      for (int i = 0; i < 4; ++i)
        for (uint32_t x : taken[i]) got[i].insert(got[i].end(), &l[x * V], &l[x * V] + V);
      h.commit(k, qs, taken);
    }
    for (int i = 0; i < 4; ++i) more |= qs[i].length < t[i].size();
  }
  for (int i = 0; i < 4; ++i) EXPECT_TRUE(equal(got[i], want[i])) << i;
}

// 外れた候補を混ぜた木で進めても、正しい枝の結果は 1 トークンずつ進めたときと同じになる。
TEST(Engine, TreesMatchPlainDecoding) {
  Handle h("GSRG");
  const auto t = text(600);
  const auto want = h.run(t, {1});
  std::vector<Seq> qs(1);
  std::mt19937 r(8);
  while (qs[0].length < t.size()) {
    const uint32_t p = qs[0].length, depth = std::min<uint32_t>(1 + r() % 8, uint32_t(t.size()) - p);
    std::vector<densil_token> b;
    std::vector<uint32_t> path;
    while (path.size() < depth) {
      // 外れた枝を先に置き、祖先の番号が飛び飛びになるようにする
      for (uint32_t k = r() % 3; k; --k) b.push_back({uint32_t(r() % V), 0, b.empty() ? DENSIL_NONE : uint32_t(r() % b.size())});
      const auto at = uint32_t(b.size());
      b.push_back({t[p + path.size()], 0, path.empty() ? DENSIL_NONE : path.back()}), path.push_back(at);
    }
    const uint64_t k = h.submit(qs, b);
    const auto l = h.wait(k, b.size()).logits;
    for (uint32_t d = 0; d < depth; ++d) ASSERT_FALSE(std::memcmp(&l[path[d] * V], &want[(p + d) * V], V * 4)) << "位置 " << p + d;
    path.resize(1 + r() % depth);  // 途中までだけ採用する
    h.commit(k, qs, {path});
  }
}

// 途中まで同じ系列は、いっぱいになったブロックを共有し、残りだけを写せばよい。
TEST(Engine, PrefixesAreSharedByCopyingOneBlock) {
  Handle h("GSRG", {.draft = true});
  const auto a = text(500, 1);
  auto b = text(700, 2);
  std::copy_n(a.begin(), 300, b.begin());
  const auto want = h.run(b, {16});
  Seq qa;
  h.run(qa, a, {16});
  Seq qb = qa;
  qb.length = 300, qb.g.resize(1), qb.l.resize(1);
  h.grow(qb, 300);
  const uint32_t g[] = {qa.g[1], qb.g[1]}, l[] = {qa.l[1], qb.l[1]};
  Handle::ok(densil_kv_copy(h.e, g, 1, l, 1));
  EXPECT_TRUE(equal(h.run(qb, b, {9}), part(want, 300, 400)));
  const auto one = h.draft({qb}, {5});
  Seq fresh;
  h.run(fresh, b, {16});
  EXPECT_TRUE(h.draft({fresh}, {5}) == one) << "ドラフターの KV も写す";
}

TEST(Engine, PrefillWithoutOutputs) {
  const auto t = text(400);
  Handle h("GSRG");
  const auto want = h.run(t, {16});
  std::vector<Seq> qs(1);
  for (uint32_t p = 0; p < 384; p += 64) {
    std::vector<densil_token> b;
    std::vector<uint32_t> taken;
    for (uint32_t k = 0; k < 64; ++k) b.push_back({t[p + k], 0, k ? k - 1 : DENSIL_NONE}), taken.push_back(k);
    const auto q = qs[0].view();
    const densil_step s{&q, b.data(), nullptr, 1, 64, 0, 0, 0, 0};
    uint64_t k;
    Handle::ok(densil_step_submit(h.e, &s, &k));
    Handle::ok(densil_step_wait(h.e, k, nullptr, nullptr));
    h.commit(k, qs, {taken});
  }
  EXPECT_TRUE(equal(h.run(qs[0], t, {16}), part(want, 384, 16)));
}

TEST(Engine, MasksArriveDuringTheStep) {
  Handle h("GRSG");
  const densil_seq q{nullptr, nullptr, 0, 0};
  const densil_token b[] = {{3, 0, DENSIL_NONE}, {4, 0, 0}, {5, 0, 1}};
  const densil_sampling p{9, 1, 1, 0, 0};
  const densil_pick picks[] = {{0, 1, p}, {1, 0, p}, {2, DENSIL_NONE, {0, 0, 1, 0, 0}}};
  const densil_step s{&q, b, picks, 1, 3, 3, 2, 0, 0};
  uint64_t k;
  densil_output o[3];
  std::vector<uint32_t> bits(V / 32 * 2);
  bits[2] = 1 << 5, bits[V / 32 + 1] = 1 << 4;
  Handle::ok(densil_step_submit(h.e, &s, &k));
  EXPECT_EQ(densil_step_mask(h.e, k, bits.data(), V / 32), DENSIL_INVALID);
  Handle::ok(densil_step_mask(h.e, k, bits.data(), V / 32 * 2));
  Handle::ok(densil_step_wait(h.e, k, o, nullptr));
  EXPECT_EQ(o[0].token, 36u);
  EXPECT_EQ(o[1].token, 69u);
  Handle::ok(densil_step_submit(h.e, &s, &k));  // マスクを待っている途中でも取り消せる
  Handle::ok(densil_step_cancel(h.e, k));
  EXPECT_EQ(densil_step_wait(h.e, k, o, nullptr), DENSIL_CANCELLED);
  Handle::ok(densil_step_submit(h.e, &s, &k));  // 待っている途中で破棄しても止まらない
}

// 途中で取り消しても KV は変わらず、転送の順序も元に戻る。
TEST(Engine, CancelledStepsLeaveNoTrace) {
  Handle h("SRsG");
  const auto t = text(200);
  const auto want = h.run(t, {16});
  Seq q;
  ref::Vec got;
  int cancelled = 0;
  for (uint32_t end = 10; end <= t.size(); end += 10) {
    std::vector<densil_token> b;
    for (uint32_t k = 0; k < 40; ++k) b.push_back({uint32_t(k * 3), 0, k ? k - 1 : DENSIL_NONE});
    const uint64_t k = h.submit({q}, b);
    for (const auto t0 = Clock::now(); ns(t0, Clock::now()) < end * 5000ull;) {}  // 0.05〜1 ミリ秒
    Handle::ok(densil_step_cancel(h.e, k));
    const auto r = densil_step_wait(h.e, k, nullptr, nullptr);
    ASSERT_TRUE(r == DENSIL_OK || r == DENSIL_CANCELLED) << densil_last_error();
    cancelled += r == DENSIL_CANCELLED;
    const auto l = h.run(q, {t.begin(), t.begin() + end}, {16});
    got.insert(got.end(), l.begin(), l.end());
  }
  EXPECT_GT(cancelled, 0);
  EXPECT_TRUE(equal(got, want));
}

// ドラフターの候補と点数を、参照実装と比べる。許す差は、本体と同じ方法で決める。1 回の揺らぎでは
// 順位の入れ替わる数が偶然で大きく変わるので、4 回のうち最も大きい差と比べる。
void check_draft(int format) {
  Handle h("GSRG", {.draft = true, .format = format});
  const auto t = text(140);  // ドラフターの範囲(96)より長くする
  constexpr unsigned SEEDS = 4;
  std::vector<ref::Vec> features, jittered[SEEDS];
  std::vector<std::future<void>> runs;
  for (unsigned s = 0; s < SEEDS; ++s) runs.push_back(std::async(std::launch::async, [&, s] { model().run(t, 1e-7f, &jittered[s], s); }));
  model().run(t, 0, &features);
  for (auto& r : runs) r.get();
  Seq q;
  double error = 0, floors[SEEDS]{}, size = 0;
  int same = 0, stables[SEEDS]{}, total = 0;
  for (uint32_t end : {1u, 3u, 40u, 90u, 97u, 140u}) {
    h.run(q, {t.begin(), t.begin() + end}, {16, 1, 5});
    std::vector<uint32_t> ids, other[SEEDS];
    const auto want = model().draft({features.begin(), features.begin() + end}, 9, ids);
    ref::Vec moved[SEEDS];
    for (unsigned s = 0; s < SEEDS; ++s) moved[s] = model().draft({jittered[s].begin(), jittered[s].begin() + end}, 9, other[s], 1e-7f, s);
    const auto got = h.draft({q}, {9});
    for (size_t o = 0; o < BLOCK - 1; ++o)
      for (size_t c = 0; c < TOP; ++c) {
        const size_t i = o * TOP + c;
        ++total, same += got.first[i] == ids[i];
        for (unsigned s = 0; s < SEEDS; ++s) stables[s] += other[s][i] == ids[i];
        for (size_t p = 0; p < TOP; ++p) {
          const size_t k = (o * TOP + p) * TOP + c;
          // 候補の順序が入れ替わった所は、点数を比べられない
          const size_t b = o ? (o - 1) * TOP + p : i;
          if (got.first[i] == ids[i] && got.first[b] == ids[b]) error += std::pow(double(got.second[k]) - want[k], 2), size += std::pow(double(want[k]), 2);
          for (unsigned s = 0; s < SEEDS; ++s)
            if (other[s][i] == ids[i] && other[s][b] == ids[b]) floors[s] += std::pow(double(moved[s][k]) - want[k], 2);
        }
      }
  }
  const double floor = *std::max_element(floors, floors + SEEDS);
  const int stable = *std::min_element(stables, stables + SEEDS);
  std::printf("揺らぎ 4 回の候補の一致 %d %d %d %d\n", stables[0], stables[1], stables[2], stables[3]);
  std::printf("点数の相対誤差 %.2e(揺らぎを入れた参照実装 %.2e)、候補の一致 %d(同 %d)/ %d\n", std::sqrt(error / size), std::sqrt(floor / size), same, stable, total);
  EXPECT_LT(std::sqrt(error / size), 2 * std::sqrt(floor / size));
  EXPECT_GE(same, stable - total / 20);
}
TEST(Draft, MatchesTheReferenceModel) { check_draft(0); }
TEST(Draft, MatchesTheReferenceModelInQ4K) { check_draft(1); }
TEST(Draft, MatchesTheReferenceModelInMixedFormats) { check_draft(2); }

// まとめ方や、本体の割り当てを変えても、ドラフトはビット単位で同じ。
TEST(Draft, DoesNotDependOnBatching) {
  Handle h("GSRG", {.draft = true}), other("RRGS", {.draft = true});
  std::vector<Seq> qs(9), alone(9);
  std::vector<uint32_t> next;
  std::pair<std::vector<uint32_t>, ref::Vec> want;
  for (uint32_t i = 0; i < 9; ++i) {
    const auto t = text(i ? 20 * int(i) : 300, i);
    h.run(qs[i], t, {16}), other.run(alone[i], t, {5, 1});
    next.push_back(i * 3);
    const auto one = other.draft({alone[i]}, {next[i]});
    want.first.insert(want.first.end(), one.first.begin(), one.first.end()), want.second.insert(want.second.end(), one.second.begin(), one.second.end());
  }
  EXPECT_TRUE(h.draft(qs, next) == want);
}

TEST(Engine, StatsAccountForEveryLayer) {
  Handle h("GSRR");
  const auto t = text(64);
  h.run(t, {8});
  densil_stats s;
  densil_info i;
  Handle::ok(densil_engine_stats(h.e, &s));
  Handle::ok(densil_engine_info(h.e, &i));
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
  Handle still("GRGR");
  Handle::ok(densil_engine_info(still.e, &i));
  EXPECT_EQ(i.pcie_peak, 0);
  densil_layer_time times[8];
  uint32_t n;
  Handle::ok(densil_engine_timeline(h.e, times, 8, &n));
  ASSERT_EQ(n, 2u);
  EXPECT_EQ(times[1].layer, 3u);
  EXPECT_GT(times[1].begin, times[0].end);
}

TEST(Engine, RefusesWhatDoesNotFit) {
  EXPECT_EQ(Handle("GGGG", {.vram = 1 << 20}).e, nullptr);
  EXPECT_NE(std::string(densil_last_error()).find("budget"), std::string::npos);
  EXPECT_EQ(Handle("GSSG", {.pinned = 1 << 20}).e, nullptr);
  EXPECT_NE(std::string(densil_last_error()).find("pinned memory"), std::string::npos);
  Handle h("GGGG");
  const uint32_t ok[] = {0, 1}, bad[] = {Handle::BLOCKS, 1}, gone[] = {DENSIL_NONE, 1};
  uint64_t k = 0;
  const auto submit = [&](densil_seq q, std::vector<densil_token> b) {
    const densil_step s{&q, b.data(), nullptr, 1, uint32_t(b.size()), 0, 0, 0, 0};
    return densil_step_submit(h.e, &s, &k);
  };
  const densil_token first{0, 0, DENSIL_NONE};
  EXPECT_EQ(submit({ok, ok, 0, 0}, {{V, 0, DENSIL_NONE}}), DENSIL_INVALID) << "語彙の外";
  EXPECT_EQ(submit({ok, ok, 0, 0}, {{0, 1, DENSIL_NONE}}), DENSIL_INVALID) << "ない系列";
  EXPECT_EQ(submit({ok, ok, 0, 0}, {{0, 0, 0}}), DENSIL_INVALID) << "自分が親";
  EXPECT_EQ(submit({ok, ok, 1, 300}, {first}), DENSIL_INVALID) << "表が短い";
  EXPECT_EQ(submit({bad, ok, 2, 300}, {first}), DENSIL_INVALID) << "ないブロック";
  EXPECT_EQ(submit({ok, gone, 2, 300}, {first}), DENSIL_INVALID) << "まだ範囲にあるブロックを返した";
  EXPECT_EQ(submit({ok, ok, 3, CONTEXT}, {first}), DENSIL_INVALID) << "長すぎる";
  Handle::ok(submit({ok, gone, 2, 400}, {first, {0, 0, DENSIL_NONE}}));
  EXPECT_EQ(submit({ok, ok, 0, 0}, {first}), DENSIL_INVALID) << "前のステップが終わっていない";
  Handle::ok(densil_step_wait(h.e, k, nullptr, nullptr));
  const uint32_t both[] = {0, 1};
  const densil_commit c{{ok, gone, 2, 400}, both, 2, 0, DENSIL_NONE, 0};
  EXPECT_EQ(densil_step_commit(h.e, k, &c, 1), DENSIL_INVALID) << "兄弟は 1 本の枝ではない";
  EXPECT_EQ(densil_draft_run(h.e, nullptr, 0, nullptr, nullptr, nullptr), DENSIL_INVALID) << "ドラフターがない";
  EXPECT_EQ(densil_step_wait(h.e, k, nullptr, nullptr), DENSIL_INVALID);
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
    ASSERT_NE(h.e, nullptr) << densil_last_error();
  }
  EXPECT_LE(before, free_mib() + 16);
}

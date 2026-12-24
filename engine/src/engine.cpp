#include "engine.hpp"

#include "cpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace densil {
namespace {

std::vector<uint64_t> choose_cores(uint32_t n) {
  auto v = physical_cores();
  if (n && n < v.size()) v.resize(n);
  return v;
}

uint32_t global_dim(const densil_config& c) { return c.global_head_dim ? c.global_head_dim : c.head_dim; }
uint32_t global_kv(const densil_config& c) { return c.global_kv_heads ? c.global_kv_heads : c.n_kv_head; }

const densil_config& checked(const densil_config& c) {
  const auto need = [](bool ok, const char* what) {
    if (!ok) fail(DENSIL_UNSUPPORTED, std::string(tr("unsupported model or setting: ", "対応していないモデルか設定です: ")) + what);
  };
  if (c.struct_size != sizeof(densil_config)) fail(DENSIL_INVALID, tr("densil_config has a different size", "densil_config の大きさが違います"));
  if (!cpu_supported()) fail(DENSIL_UNSUPPORTED, tr("this CPU does not support AVX2, FMA and F16C", "この CPU は AVX2、FMA、F16C に対応していません"));
  need(c.n_layer && c.layers, tr("number of layers", "層数"));
  need(c.d_model && c.d_model % GROUP == 0 && c.d_ff && c.d_ff % GROUP == 0, tr("the hidden and FFN sizes must be multiples of 256", "隠れ層と FFN の大きさは 256 の倍数"));
  const auto head = [&](uint32_t dim, uint32_t kv) { need((dim == 128 || dim == 256 || dim == 512) && kv && c.n_head % kv == 0, tr("the head size must be 128, 256 or 512", "ヘッドの大きさは 128、256、512")); };
  head(c.head_dim, c.n_kv_head), head(global_dim(c), global_kv(c));
  need(c.n_head * c.head_dim % GROUP == 0 && c.n_head * global_dim(c) % GROUP == 0, tr("the attention width must be a multiple of 256", "Attention の幅は 256 の倍数"));
  need(c.rope_dims <= std::min(c.head_dim, global_dim(c)) && c.rope_dims % 2 == 0, tr("number of elements RoPE rotates", "RoPE で回す要素の数"));
  need(c.tensors && c.n_tensors, tr("list of tensors", "テンソルの一覧"));
  const auto on = [&](uint32_t f) { return (c.features & f) != 0; };
  need(c.features < 2 * DENSIL_MODEL_GELU && (!on(DENSIL_MODEL_NO_PRE_NORM) || on(DENSIL_MODEL_POST_NORM)) && (!on(DENSIL_MODEL_WIDE_QK_NORM) || on(DENSIL_MODEL_QK_NORM)), tr("norms of this architecture", "この構造の正規化"));
  need(c.embed_scale > 0 && c.residual_scale > 0 && c.attn_scale >= 0 && c.rope_scale > 0 && c.temp_beta >= 0 && (c.temp_beta == 0 || c.temp_origin >= 1), tr("multipliers of this architecture", "この構造の係数"));
  const bool linear = std::any_of(c.layers, c.layers + c.n_layer, [](const densil_layer& l) { return l.linear != 0; });
  if (linear) {
    need(c.linear_key_heads && c.linear_heads && c.linear_heads % c.linear_key_heads == 0 && c.linear_heads % 16 == 0, tr("number of linear attention heads", "線形 Attention のヘッド数"));
    need(c.linear_kernel >= 2 && c.linear_kernel <= 16 && c.states && c.states <= MAX_BATCH, tr("linear attention settings", "線形 Attention の設定"));
  }
  need(c.vocab, tr("vocabulary size", "語彙の大きさ"));
  need(c.context && c.max_batch && c.max_batch <= MAX_BATCH && c.max_picks && c.max_picks <= c.max_batch && c.max_seqs && c.max_seqs <= MAX_BATCH, tr("step size", "ステップの大きさ"));
  need(c.global_blocks && c.local_blocks, tr("number of KV blocks", "KV のブロック数"));
  for (uint32_t l = 0; l < c.n_layer; ++l) {
    const densil_layer& y = c.layers[l];
    need(y.ffn_place <= DENSIL_PLACE_RAM && (y.ffn_copies & ~7u) == 0 && (y.ffn_copies >> y.ffn_place & 1), tr("FFN placement", "FFN の担当"));
    need(y.attn_place <= DENSIL_PLACE_STREAMED, tr("attention placement", "Attention の担当"));
    need(y.out_scale > 0 && std::isfinite(y.out_scale), tr("multipliers of this architecture", "この構造の係数"));
  }
  if (const densil_draft_config* d = c.draft; d && d->kind == DENSIL_DRAFT_MTP) {
    const uint32_t f = c.features & ~DENSIL_MODEL_HALF_ROPE;
    need(linear && f == (DENSIL_MODEL_ATTN_GATE | DENSIL_MODEL_QK_NORM) && c.embed_scale == 1 && c.residual_scale == 1 && c.attn_scale == 0 && c.rope_scale == 1 && c.temp_beta == 0, tr("MTP for this architecture", "この構造の MTP"));
    need(d->n_layer == 1 && d->d_ff == c.d_ff && d->n_head == c.n_head && d->n_kv_head == c.n_kv_head && !d->window && !d->n_targets, tr("MTP dimensions", "MTP の寸法"));
    need(d->block >= 2 && d->block <= c.max_batch && d->top_k && d->top_k <= 64 && d->rope_theta > 0, tr("MTP settings", "MTP の設定"));
  } else if (d && d->kind == DENSIL_DRAFT_ASSISTANT) {
    const uint32_t f = DENSIL_MODEL_QK_NORM | DENSIL_MODEL_POST_NORM, never = DENSIL_MODEL_EMBED_NORM | DENSIL_MODEL_ATTN_GATE | DENSIL_MODEL_NO_PRE_NORM | DENSIL_MODEL_WIDE_QK_NORM;
    need(!linear && (c.features & (f | never)) == f && c.temp_beta == 0, tr("MTP for this architecture", "この構造の MTP"));
    need(d->n_layer && d->n_layer <= 16 && d->layers && d->d_model && d->d_model % GROUP == 0 && d->d_ff && d->d_ff % GROUP == 0 && !d->n_targets, tr("MTP dimensions", "MTP の寸法"));
    need(d->block >= 2 && d->block <= c.max_batch && d->top_k && d->top_k <= 64, tr("MTP settings", "MTP の設定"));
    need(std::any_of(c.layers, c.layers + c.n_layer, [](const densil_layer& l) { return !l.window; }), tr("MTP for this architecture", "この構造の MTP"));
    for (uint32_t i = 0; i < d->n_layer; ++i) {
      const densil_layer& y = d->layers[i];
      const bool local = y.window != 0;
      need(std::any_of(c.layers, c.layers + c.n_layer, [&](const densil_layer& l) { return (l.window != 0) == local; }), tr("layers the drafter refers to", "ドラフターが参照する層"));
      need(d->n_head && d->n_head % (local ? c.n_kv_head : global_kv(c)) == 0 && d->n_head * (local ? c.head_dim : global_dim(c)) % GROUP == 0, tr("number of drafter heads", "ドラフターのヘッド数"));
      need(y.rope_theta > 0 && y.out_scale > 0 && std::isfinite(y.out_scale), tr("MTP settings", "MTP の設定"));
    }
  } else if (d) {
    need(d->kind == DENSIL_DRAFT_DFLASH2, tr("kind of drafter", "ドラフターの種類"));
    need(d->n_layer && d->d_ff && d->d_ff % 512 == 0, tr("drafter dimensions", "ドラフターの寸法"));
    need(d->n_kv_head && d->n_head % d->n_kv_head == 0 && d->n_head / d->n_kv_head % 4 == 0 && d->n_head * HEAD_DIM % 512 == 0, tr("number of drafter heads", "ドラフターのヘッド数"));
    need(d->block >= 2 && d->block <= c.max_batch && d->block - 1 <= c.max_picks && d->top_k && d->top_k <= 64, tr("drafter block", "ドラフターのブロック"));
    need(d->rank && d->rank % 8 == 0 && d->conv_kernel && d->conv_group && c.d_model % d->conv_group == 0, tr("drafter candidate selection and convolution", "ドラフターの候補選択と畳み込み"));
    need(d->window && d->mask_token < c.vocab && d->n_targets && d->targets, tr("drafter settings", "ドラフターの設定"));
    for (uint32_t i = 0; i < d->n_targets; ++i) need(d->targets[i] < c.n_layer && (!i || d->targets[i] > d->targets[i - 1]), tr("layers the drafter refers to", "ドラフターが参照する層"));
  }
  return c;
}

float next_share(float f, double cpu, double igpu) {
  const double r = f / igpu, c = (1 - f) / cpu;
  return float(std::clamp(f + .25 * (r / (r + c) - f), .05, .95));
}
int ceil_div(int a, int b) { return (a + b - 1) / b; }
float factor(const densil_tensor& t) { return t.factor == 0 ? 1 : t.factor; }
}  // namespace

void Stack::add(Enc e, int n, float factor) {
  if (!parts.empty() && parts.back().enc == e && parts.back().factor == factor && parts.back().rows % 32 == 0) parts.back().rows += n;
  else parts.push_back({e, rows, n, 0, factor});
  rows += n, bytes = 0, weights = 0;
  for (Part& p : parts) p.at = bytes, bytes += pages(Mat::bytes(ceil_div(p.rows, 32) * 32, cols, p.enc)), weights += Mat::bytes(p.rows, cols, p.enc);
}
Mat Stack::mat(uint8_t* p, const Part& s, int from, int n) const {
  const Mat m = Mat::at(p + s.at, ceil_div(s.rows, 32) * 32, cols, s.enc);
  const Mat::Parts z = Mat::parts(s.enc);
  const size_t o = size_t(from) * m.groups();
  return {m.codes + o * z.codes, m.aux + o * z.aux, m.mul + o * z.mul, n, cols, s.enc, s.factor};
}
bool Stack::uses(bool (*f)(Enc)) const {
  return std::any_of(parts.begin(), parts.end(), [&](const Part& p) { return f(p.enc); });
}

// kinds の順に、行列をつなぐ。
Stack Engine::stack(uint32_t draft, uint32_t layer, std::initializer_list<uint32_t> kinds) const {
  Stack s;
  for (uint32_t k : kinds) {
    const auto at = tensors_.find({draft, layer, k});
    if (at == tensors_.end()) continue;
    s.cols = int(at->second[0].cols);
    for (const densil_tensor& t : at->second) s.add(Enc(t.encoding), int(t.rows), factor(t));
  }
  return s;
}

Engine::Engine(const densil_config& c)
    : c_(checked(c)), D_(int(c.d_model)), FF_(int(c.d_ff)), HD_(int(c.head_dim)), QD_(int(c.n_head * c.head_dim)), KD_(int(c.n_kv_head * c.head_dim)), V_(int(c.vocab)),
      rope_dims_(int(c.rope_dims ? c.rope_dims : c.head_dim)), LC_(int(2 * c.linear_key_heads + c.linear_heads) * HEAD_DIM), LV_(int(c.linear_heads) * HEAD_DIM),
      vnni_(cpu_has_vnni()), pool_(choose_cores(c.threads)), layers_(c.n_layer) {
  if (c.draft) dc_ = *c.draft, targets_.assign(dc_.targets, dc_.targets + dc_.n_targets), draft_.resize(dc_.n_layer);
  for (size_t i = 0; assistant() && i < draft_.size(); ++i) {
    const densil_layer& y = dc_.layers[i];
    draft_[i].local = y.window, draft_[i].hd = int(y.window ? c.head_dim : global_dim(c)), draft_[i].theta = y.rope_theta, draft_[i].out_scale = y.out_scale;
    draft_[i].stride = size_t(std::max(c.head_dim, global_dim(c)));
  }
  for (uint32_t i = 0; i < c.n_layer; ++i)
    if (c.layers[i].window) local_window_ = int(c.layers[i].window);
  const bool drafts = !draft_.empty();
  global_ = {.heads = int(global_kv(c)), .blocks = int(c.global_blocks), .q8 = true, .dim = int(global_dim(c))};
  local_ = {.heads = int(c.n_kv_head), .blocks = int(c.local_blocks), .dim = HD_};
  const int dq = draft_q(), dkv = draft_kv(), wide_ff = std::max(FF_, int(dc_.d_ff));
  for (uint32_t i = 0; i < c.n_layer; ++i) {
    Layer& l = layers_[i];
    const bool all = !c.layers[i].window;
    l.linear = c.layers[i].linear, l.hd = int(all ? global_dim(c) : c.head_dim), l.qd = int(c.n_head) * l.hd, l.kd = int(all ? global_kv(c) : c.n_kv_head) * l.hd;
  }
  const int wide_q = std::max(QD_, int(c.n_head * global_dim(c))), wide_kv = std::max(KD_, int(global_kv(c) * global_dim(c)));
  const size_t T = c.max_batch, O = c.max_picks, widest = size_t(std::max({D_, wide_ff, wide_q, dq, int(dc_.n_targets) * D_, mtp() || assistant() ? 2 * D_ : 0, LV_})), groups = widest / GROUP;
  stride_ = ceil_div(int(c.context), KV_BLOCK);
  // 補正をグローバル層だけに使うなら、個数もその層のヘッドに合わせてある
  if (c.rope_factors) rope_factors_.assign(c.rope_factors, c.rope_factors + (c.rope_dims ? c.rope_dims : has(DENSIL_MODEL_GLOBAL_SCALING) ? global_dim(c) : c.head_dim) / 2);

  // 1. VRAM。途中で返すことのある FFN と転送先だけを、別々に確保する
  states_ = {.heads = int(c.linear_heads), .keys = int(c.linear_key_heads), .kernel = int(c.linear_kernel)};
  plan_tensors(c);
  size_t resident = 0;
  for (uint32_t i = 0; i < c.n_layer; ++i) {
    Layer& l = layers_[i];
    l.attn = {l.linear ? stack(0, i, {LinearIn}) : stack(0, i, {AttnQ, AttnK, AttnV, AttnGate}), stack(0, i, {l.linear ? LinearOut : AttnOutput})};
    l.ffn = {stack(0, i, {FfnGate, FfnUp}), stack(0, i, {FfnDown})};
    l.place = c.layers[i].ffn_place, l.copies = c.layers[i].ffn_copies, l.attn_place = c.layers[i].attn_place;
    l.window = int(c.layers[i].window), l.out_scale = c.layers[i].out_scale;
    l.kv = l.linear ? states_.layers++ : l.window ? local_.layers++ : global_.layers++;
    if (l.attn_place == DENSIL_PLACE_RESIDENT) gpu_.reserve(&l.attn_at, l.attn.bytes());
    if (!has(DENSIL_MODEL_NO_PRE_NORM))
      for (float** p : {&l.attn_norm, &l.ffn_norm}) gpu_.reserve(p, size_t(D_) * 4);
    if (tensors_.contains({0, i, AttnQBias})) gpu_.reserve(&l.qkv_bias, size_t(l.qd + 2 * l.kd) * 4);
    if (has(DENSIL_MODEL_POST_NORM))
      for (float** p : {&l.attn_post, &l.ffn_post}) gpu_.reserve(p, size_t(D_) * 4);
    if (l.linear) {
      l.ctl = stack(0, i, {LinearCtl});
      gpu_.reserve(&l.ctl_at, l.ctl.bytes);
      gpu_.reserve(&l.conv, size_t(LC_) * c.linear_kernel * 4), gpu_.reserve(&l.norm, HEAD_DIM * 4);
      for (float** p : {&l.decay, &l.bias}) gpu_.reserve(p, c.linear_heads * 4);
    } else if (has(DENSIL_MODEL_QK_NORM)) {
      const bool wide = has(DENSIL_MODEL_WIDE_QK_NORM);
      gpu_.reserve(&l.q_norm, size_t(wide ? l.qd : l.hd) * 4), gpu_.reserve(&l.k_norm, size_t(wide ? l.kd : l.hd) * 4);
    }
    if (l.place == DENSIL_PLACE_RESIDENT) resident += l.ffn.bytes();
    if (l.place == DENSIL_PLACE_STREAMED) ring_bytes_ = std::max(ring_bytes_, l.ffn.bytes());
    if (l.attn_place == DENSIL_PLACE_STREAMED) ring_bytes_ = std::max(ring_bytes_, l.attn.bytes());
  }
  if (global_.layers) gpu_.reserve_kv(global_);
  if (local_.layers) gpu_.reserve_kv(local_);
  if (states_.layers) {
    states_.extra = mtp() ? D_ : 0;
    gpu_.reserve_states(states_, int(c.states));
    gpu_.reserve(&ctl_, 2 * c.linear_heads * T * 4);
    saved_.resize(c.saved_states);
  }
  if (mtp()) {
    reserve_mtp(c);
  } else if (assistant()) {
    reserve_assistant(c);
  } else if (drafts) {
    draft_kv_ = {.layers = int(dc_.n_layer), .heads = int(dc_.n_kv_head), .blocks = int(c.local_blocks)};
    gpu_.reserve_kv(draft_kv_);
    const size_t rows = 2 * size_t(dc_.conv_kernel) * (D_ / dc_.conv_group), conv = rows * D_ * 2, base = 2 * size_t(dc_.conv_kernel) * D_ * 4;
    for (uint32_t i = 0; i < dc_.n_layer; ++i) {
      DraftLayer& l = draft_[i];
      l.attn = {stack(1, i, {AttnQ, AttnK, AttnV}), stack(1, i, {AttnOutput})};
      l.ffn = {stack(1, i, {FfnGate, FfnUp}), stack(1, i, {FfnDown})};
      gpu_.reserve(&l.attn_at, l.attn.bytes()), gpu_.reserve(&l.ffn_at, l.ffn.bytes());
      gpu_.reserve(&l.attn_conv, conv), gpu_.reserve(&l.ffn_conv, conv);
      gpu_.reserve(&l.attn_base, base), gpu_.reserve(&l.ffn_base, base);
      gpu_.reserve(&l.attn_norm, size_t(D_) * 4), gpu_.reserve(&l.ffn_norm, size_t(D_) * 4);
      gpu_.reserve(&l.q_norm, HEAD_DIM * 4), gpu_.reserve(&l.k_norm, HEAD_DIM * 4);
    }
    feat_in_ = stack(1, DENSIL_NO_LAYER, {FeatureProj});
    gpu_.reserve(&feat_at_, feat_in_.bytes);
    gpu_.reserve(&feat_norm_, size_t(D_) * 4), gpu_.reserve(&draft_norm_, size_t(D_) * 4);
    gpu_.reserve(&selector_, size_t(dc_.rank) * D_ * 2);
    gpu_.reserve(&feat_, size_t(dc_.n_targets) * D_ * T * 4);
    gpu_.reserve(&dyn_, rows * T * 4);
  }
  head_ = stack(0, DENSIL_NO_LAYER, {Output});
  gpu_.reserve(&head_at_, head_.bytes);
  if (std::any_of(c.tensors, c.tensors + c.n_tensors, [](const densil_tensor& t) { return known(t.encoding) && uses_sub(Enc(t.encoding)); })) gpu_.reserve(&x_.sub, groups * T * 8 * 4);
  gpu_.reserve(&out_norm_, size_t(D_) * 4);
  gpu_.reserve(&x_.q, widest * T);
  gpu_.reserve(&x_.sum, groups * T * 4);
  gpu_.reserve(&x_.scale, groups * T * 4);
  const size_t qkvg = std::max({2 * wide_q + 2 * wide_kv, dq + 2 * dkv, LC_ + LV_}), qd = std::max({wide_q, dq, LV_});
  const std::pair<float**, size_t> floats[] = {{&h_, D_ * T}, {&tmp_, D_ * T}, {&f_, D_ * T}, {&qkvg_, qkvg * T},
                                               {&q_, qd * T}, {&att_, qd * T}, {&gu_, 2 * wide_ff * T}, {&p_, wide_ff * T}, {&raw_, V_ * O}, {&logits_, V_ * O}};
  for (const auto& [p, n] : floats) gpu_.reserve(p, n * 4);
  gpu_.reserve(&sampler_, Gpu::sampler_bytes(V_, int(O)));
  const size_t ref_words = sizeof(Batch) / 4 + 2 * size_t(c.max_seqs) * stride_;
  RefBuf* const refs[] = {&step_refs_, &commit_refs_, &draft_refs_};
  for (RefBuf* r : refs) gpu_.reserve(&r->dev, ref_words * 4);
  const size_t separate = resident + 2 * ring_bytes_;
  if (separate > c.vram_budget) fail(DENSIL_NO_MEMORY, tr("over the VRAM budget (the FFN alone needs ", "VRAM の予算を超えます(FFN だけで ") + std::to_string(separate >> 20) + " MiB)");
  vram_used_ = gpu_.commit(c.vram_budget - separate) + separate;
  for (Layer& l : layers_)
    if (l.place == DENSIL_PLACE_RESIDENT) l.vram = gpu_.alloc(l.ffn.bytes());
  if (ring_bytes_)
    for (auto& r : ring_) r = gpu_.alloc(ring_bytes_);

  // 2. RAM。固定メモリは転送する層と、小さな受け渡し領域だけに使う
  bool any_ram = false;
  for (uint32_t i = 0; i < c.n_layer; ++i) {
    Layer& l = layers_[i];
    if (l.attn_place == DENSIL_PLACE_STREAMED) l.attn_at = gpu_.pinned(l.attn.bytes(), c.pinned_budget);
    if (l.copies >> DENSIL_PLACE_STREAMED & 1) l.pinned = gpu_.pinned(l.ffn.bytes(), c.pinned_budget);
    if (!(l.copies >> DENSIL_PLACE_RAM & 1)) continue;
    any_ram = true;
    const std::pair<Mat*, Kind> mats[] = {{&l.gate, FfnGate}, {&l.up, FfnUp}, {&l.down, FfnDown}};
    size_t n = 0;
    for (int pass = 0; pass < 2; ++pass, n = 0) {  // 1 度目で大きさを数える
      for (const auto& [m, k] : mats) {
        const densil_tensor& t = tensors_.at({0, i, k})[0];
        const Enc from = Enc(t.encoding), to = ram_form(from);
        if (pass) *m = Mat::at(l.ram.data() + n, int(t.rows), int(t.cols), to), m->factor = factor(t);
        n += pages(Mat::bytes(int(t.rows), int(t.cols), to)), l.same &= from == to;
      }
      if (!pass) l.ram = HostMem(n), ram_used_ += l.ram.size();
    }
  }
  if (assistant()) {
    draft_from_ = gpu_.share<uint32_t>(c.max_seqs), draft_h0_ = gpu_.share<float>(size_t(D_) * c.max_seqs);
    cand_ids_ = gpu_.share<uint32_t>(c.max_seqs * dc_.top_k), cand_values_ = gpu_.share<float>(c.max_seqs * dc_.top_k);
    draft_rope_ = gpu_.share<float>(draft_.size() * c.max_seqs * size_t(std::max(HD_, global_.dim)));
  } else if (mtp()) {
    commit_from_ = gpu_.share<uint32_t>(T), draft_from_ = gpu_.share<uint32_t>(c.max_seqs), draft_h0_ = gpu_.share<float>(size_t(D_) * c.max_seqs);
    cand_ids_ = gpu_.share<uint32_t>(c.max_seqs * dc_.top_k), cand_values_ = gpu_.share<float>(c.max_seqs * dc_.top_k);
    commit_rope_ = gpu_.share<float>(T * rope_dims_), draft_rope_ = gpu_.share<float>(size_t(c.max_seqs) * rope_dims_);
  } else if (drafts) {
    selector_prev_ = HostMem(size_t(V_) * dc_.rank * 2), selector_next_ = HostMem(size_t(V_) * dc_.rank * 2);
    ram_used_ += selector_prev_.size() + selector_next_.size();
    cand_ids_ = gpu_.share<uint32_t>(O * dc_.top_k), cand_values_ = gpu_.share<float>(O * dc_.top_k);
    gate_ = gpu_.share<float>(dc_.rank * T);
    commit_rope_ = gpu_.share<float>(T * HEAD_DIM), draft_rope_ = gpu_.share<float>(T * HEAD_DIM);
  }
  for (RefBuf* r : refs) r->host = gpu_.share<uint32_t>(ref_words);
  commit_src_ = gpu_.share<uint32_t>(T), commit_order_ = gpu_.share<uint32_t>(T);
  for (uint32_t i = 0; i < T; ++i) commit_order_.host[i] = i;
  h0_ = gpu_.share<float>(D_ * T);
  if (c.temp_beta > 0) temp_ = gpu_.share<float>(T);
  y_ = gpu_.share<float>(D_ * T);
  // 後ろの 8 個は、CPU カーネルがまとめて読むための余白
  q1_ = gpu_.share<int8_t>(D_ * T);
  sum1_ = gpu_.share<float>(D_ / GROUP * T + 8);
  scale1_ = gpu_.share<float>(D_ / GROUP * T + 8);
  sub1_ = gpu_.share<int>(D_ / GROUP * T * 8);
  map_ = gpu_.share<uint32_t>(O);
  draws_ = gpu_.share<Draw>(O);
  mask_ = gpu_.share<uint32_t>(size_t(ceil_div(V_, 32)) * O);
  out_ = gpu_.share<densil_output>(O);
  for (uint32_t i = 0; i < c.n_layer; ++i) {
    const double theta = c.layers[i].rope_theta;
    if (theta <= 0) continue;
    const Turn turn{theta, !has(DENSIL_MODEL_GLOBAL_SCALING) || !layers_[i].window, int(c.rope_dims ? c.rope_dims : uint32_t(layers_[i].hd))};
    const auto at = std::find(turns_.begin(), turns_.end(), turn);
    layers_[i].rope = int(at - turns_.begin());
    if (at != turns_.end()) continue;
    turns_.push_back(turn);
    rope_.push_back(gpu_.share<float>(T * turn.dims));
  }
  if (any_ram) {
    g_ = HostMem(FF_ * T * 4), u_ = HostMem(FF_ * T * 4), act_ = HostMem(FF_ * T * 4);
    q2_ = HostMem(FF_ * T), sum2_ = HostMem((FF_ / GROUP * T + 8) * 4), scale2_ = HostMem((FF_ / GROUP * T + 8) * 4), sub2_ = HostMem(FF_ / GROUP * T * 32);
  }

  // 3. 内蔵 GPU。使えなければ CPU だけで続ける
  if (!c.use_igpu) igpu_note_ = tr("disabled in the settings", "設定で無効");
  else if (!any_ram) igpu_note_ = tr("no layers on the RAM side", "RAM 側の層がない");
  else igpu_ = Igpu::open(size_t(std::max(D_, FF_)), igpu_note_);
  if (igpu_) {
    try {
      const auto id = [&](const HostMem& m) { return igpu_->share(m.data(), m.size()); };
      const size_t sums = (D_ / GROUP * T + 8) * 4;
      ids_ = {igpu_->share(q1_.host, D_ * T), igpu_->share(sum1_.host, sums), igpu_->share(sub1_.host, D_ / GROUP * T * 32), igpu_->share(scale1_.host, sums),
              id(g_), id(u_), id(q2_), id(sum2_), id(sub2_), id(scale2_), igpu_->share(y_.host, D_ * T * 4)};
      for (Layer& l : layers_)
        if (l.ram.size()) {
          l.ram_id = id(l.ram);
          const bool gate = igpu_->prepare(l.gate.enc), up = igpu_->prepare(l.up.enc);
          l.igpu[0] = gate && up, l.igpu[1] = igpu_->prepare(l.down.enc);
        }
    } catch (const Error& e) {
      igpu_note_ = e.what;
      igpu_.reset();
    }
  }
  for (auto& s : recent_) s[0] = s[1] = .5f;
  c_.layers = nullptr, c_.draft = nullptr, c_.tensors = nullptr, dc_.targets = nullptr, dc_.layers = nullptr, c_.rope_factors = nullptr;  // 呼び出し側の領域は、この後は使わない
}

Engine::~Engine() {
  {
    std::lock_guard g(m_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

// ---- 重みの読み込み ----

std::pair<int, int> Engine::shape(const Id& id) const {
  const auto [draft, layer, kind] = id;
  if (draft && mtp()) {
    if (kind == MtpIn) return {D_, 2 * D_};
  } else if (draft && assistant()) {
    const int d = int(dc_.d_model), ff = int(dc_.d_ff), hd = layer < draft_.size() ? draft_[layer].hd : 0, q = int(dc_.n_head) * hd;
    switch (kind) {
      case Output: return {V_, d};
      case MtpIn: return {d, 2 * D_};
      case MtpOut: return {D_, d};
      case AttnQ: return {q, d};
      case AttnOutput: return {d, q};
      case AttnQNorm: return {1, hd};
      case FfnGate:
      case FfnUp: return {ff, d};
      case FfnDown: return {d, ff};
      default: return {1, d};
    }
  } else if (draft) {
    const int q = int(dc_.n_head) * HEAD_DIM, kv = int(dc_.n_kv_head) * HEAD_DIM, ff = int(dc_.d_ff), taps = 2 * int(dc_.conv_kernel);
    switch (kind) {
      case AttnQ: return {q, D_};
      case AttnK:
      case AttnV: return {kv, D_};
      case AttnOutput: return {D_, q};
      case AttnQNorm:
      case AttnKNorm: return {1, HEAD_DIM};
      case FfnGate:
      case FfnUp: return {ff, D_};
      case FfnDown: return {D_, ff};
      case FeatureProj: return {D_, int(dc_.n_targets) * D_};
      case SelectorHidden: return {int(dc_.rank), D_};
      case SelectorPrev:
      case SelectorNext: return {V_, int(dc_.rank)};
      case AttnConvBase:
      case FfnConvBase: return {taps, D_};
      case AttnConvProj:
      case FfnConvProj: return {taps * (D_ / int(dc_.conv_group)), D_};
      case OutputNorm:
      case FeatureNorm:
      case AttnNorm:
      case FfnNorm: return {1, D_};
      default: fail(DENSIL_INVALID, tr("the drafter has no such kind of tensor", "ドラフターにないテンソルの種類"));
    }
  }
  const bool own = !draft && layer < layers_.size();
  const int hd = own ? layers_[layer].hd : HD_, qd = own ? layers_[layer].qd : QD_, kd = own ? layers_[layer].kd : KD_;
  switch (kind) {
    case TokenEmbd:
    case Output: return {V_, D_};
    case AttnQ:
    case AttnGate: return {qd, D_};
    case AttnK:
    case AttnV: return {kd, D_};
    case AttnOutput: return {D_, qd};
    case AttnQNorm: return {1, has(DENSIL_MODEL_WIDE_QK_NORM) ? qd : hd};
    case AttnKNorm: return {1, has(DENSIL_MODEL_WIDE_QK_NORM) ? kd : hd};
    case AttnQBias: return {1, qd};
    case AttnKBias:
    case AttnVBias: return {1, kd};
    case LinearIn: return {LC_ + LV_, D_};
    case LinearCtl: return {2 * states_.heads, D_};
    case LinearConv: return {LC_, states_.kernel};
    case LinearDecay:
    case LinearBias: return {1, states_.heads};
    case LinearNorm: return {1, HEAD_DIM};
    case LinearOut: return {D_, LV_};
    case FfnGate:
    case FfnUp: return {FF_, D_};
    case FfnDown: return {D_, FF_};
    default: return {1, D_};
  }
}

// 本体の、その種類の層にあるテンソルか。
bool Engine::has_kind(uint32_t kind, bool linear) const {
  if (kind >= LinearIn) return linear && kind <= LinearOut;
  switch (kind) {
    case AttnQ:
    case AttnK:
    case AttnV:
    case AttnOutput: return !linear;
    case AttnGate: return !linear && has(DENSIL_MODEL_ATTN_GATE);
    case AttnQNorm:
    case AttnKNorm: return !linear && has(DENSIL_MODEL_QK_NORM);
    case AttnNorm:
    case FfnNorm: return !has(DENSIL_MODEL_NO_PRE_NORM);
    case AttnPostNorm:
    case FfnPostNorm: return has(DENSIL_MODEL_POST_NORM);
    default: return kind < KindCount;
  }
}

// 渡されるテンソルの一覧が、モデルの構造に合い、すべてそろっているかを確かめる。
void Engine::plan_tensors(const densil_config& c) {
  const auto who = [](const Id& id) { return (id[0] ? tr("drafter tensor ", "ドラフターのテンソル ") : tr("tensor ", "テンソル ")) + std::to_string(id[2]); };
  for (uint32_t i = 0; i < c.n_tensors; ++i) tensors_[{c.tensors[i].draft, c.tensors[i].layer, c.tensors[i].kind}].push_back(c.tensors[i]);
  size_t found = 0;
  const auto expect = [&](const Id& id) {
    const auto at = tensors_.find(id);
    if (at == tensors_.end()) fail(DENSIL_INVALID, who(id) + tr(" is missing", " がありません"));
    ++found;
    auto& v = at->second;
    std::sort(v.begin(), v.end(), [](const densil_tensor& a, const densil_tensor& b) { return a.first_row < b.first_row; });
    const auto [rows, cols] = shape(id);
    const uint32_t kind = id[2];
    const bool wide = id[0] && (kind == SelectorHidden || kind == SelectorPrev || kind == SelectorNext || kind == AttnConvProj || kind == FfnConvProj);
    const bool plain = rows == 1 || kind == LinearConv || (id[0] && (kind == AttnConvBase || kind == FfnConvBase));
    const bool whole = plain || wide || (!id[0] && kind == TokenEmbd) || kind == FfnGate || kind == FfnUp || kind == FfnDown;
    uint32_t row = 0;
    for (const densil_tensor& t : v) {
      if (t.first_row != row || !t.rows || int(t.cols) != cols || t.rows > uint32_t(rows) - row) fail(DENSIL_INVALID, who(id) + tr(": wrong size", " の寸法"));
      row += t.rows;
      if (plain ? t.encoding != DENSIL_ENC_F32 : wide ? t.encoding != DENSIL_ENC_BF16 : !known(t.encoding)) fail(DENSIL_UNSUPPORTED, who(id) + tr(": wrong format", " の形式"));
      if (!std::isfinite(t.factor) || ((plain || wide) && factor(t) != 1)) fail(DENSIL_INVALID, who(id) + tr(": wrong factor", " の倍率"));
      const size_t n = size_t(t.rows) * t.cols;
      if (t.bytes != (plain ? n * 4 : wide ? n * 2 : Mat::bytes(int(t.rows), cols, Enc(t.encoding)))) fail(DENSIL_INVALID, tr("length of the tensor data", "テンソルの大きさ"));
    }
    if (int(row) != rows) fail(DENSIL_INVALID, who(id) + tr(": wrong size", " の寸法"));
    if (whole && v.size() > 1) fail(DENSIL_UNSUPPORTED, who(id) + tr(": cannot be split by rows", " は、行で分けて渡せません"));
  };
  for (uint32_t k : {TokenEmbd, OutputNorm, Output}) expect({0, DENSIL_NO_LAYER, k});
  for (uint32_t l = 0; l < c.n_layer; ++l) {
    for (uint32_t k = AttnNorm; k < AllKinds; ++k)
      if (has_kind(k, layers_[l].linear)) expect({0, l, k});
    if (!layers_[l].linear && tensors_.contains({0, l, AttnQBias}))
      for (uint32_t k : {AttnQBias, AttnKBias, AttnVBias}) expect({0, l, k});
  }
  if (mtp()) {
    for (uint32_t k : {OutputNorm, MtpIn, MtpEmbedNorm, MtpHiddenNorm}) expect({1, DENSIL_NO_LAYER, k});
    for (uint32_t k : {AttnNorm, AttnQ, AttnK, AttnV, AttnGate, AttnOutput, AttnQNorm, AttnKNorm, FfnNorm, FfnGate, FfnUp, FfnDown}) expect({1, 0, k});
  } else if (assistant()) {
    for (uint32_t k : {Output, OutputNorm, MtpIn, MtpOut}) expect({1, DENSIL_NO_LAYER, k});
    for (uint32_t l = 0; l < dc_.n_layer; ++l)
      for (uint32_t k : {AttnNorm, AttnQ, AttnOutput, AttnQNorm, AttnPostNorm, FfnNorm, FfnGate, FfnUp, FfnDown, FfnPostNorm}) expect({1, l, k});
  } else if (!draft_.empty()) {
    for (uint32_t k : {OutputNorm, FeatureProj, FeatureNorm, SelectorHidden, SelectorPrev, SelectorNext}) expect({1, DENSIL_NO_LAYER, k});
    for (uint32_t l = 0; l < dc_.n_layer; ++l)
      for (uint32_t k : {AttnNorm, AttnQ, AttnK, AttnV, AttnOutput, AttnQNorm, AttnKNorm, FfnNorm, FfnGate, FfnUp, FfnDown, AttnConvBase, AttnConvProj, FfnConvBase, FfnConvProj}) expect({1, l, k});
  }
  if (found != tensors_.size()) fail(DENSIL_INVALID, tr("a tensor this architecture does not have", "この構造にないテンソルがあります"));
  n_tensors_ = c.n_tensors;
}

void* Engine::tensor_begin(const densil_tensor& t) {
  if (ready_ || open_) fail(DENSIL_INVALID, tr("weights were passed in the wrong order", "重みを渡す順序が違います"));
  const auto at = tensors_.find({t.draft, t.layer, t.kind});
  const auto same = [&](const densil_tensor& p) { return p.first_row == t.first_row && p.rows == t.rows && p.cols == t.cols && p.encoding == t.encoding && p.bytes == t.bytes; };
  if (at == tensors_.end() || std::none_of(at->second.begin(), at->second.end(), same)) fail(DENSIL_INVALID, tr("tensor ", "テンソル ") + std::to_string(t.kind) + tr(" is not in the list passed at creation", " は、作るときに渡した一覧にありません"));
  if (loaded_.contains({t.draft, t.layer, t.kind, t.first_row})) fail(DENSIL_INVALID, tr("the same tensor was passed twice", "同じテンソルを 2 度渡しています"));
  if (!t.draft && t.kind == TokenEmbd) {
    embed_ = HostMem(t.bytes), ram_used_ += t.bytes;
    embed_mat_ = Mat::at(embed_.data(), V_, D_, Enc(t.encoding));
    dst_ = embed_.data();
  } else if (t.draft && (t.kind == SelectorPrev || t.kind == SelectorNext)) {
    dst_ = (t.kind == SelectorPrev ? selector_prev_ : selector_next_).data();
  } else {
    if (staging_.size() < t.bytes) staging_ = HostMem(t.bytes);
    dst_ = staging_.data();
    if (Mat* m = ram_matrix(t); m && m->enc == Enc(t.encoding)) dst_ = m->codes;
  }
  open_ = t;
  return dst_;
}

// RAM 側で計算するための写しの場所。なければ空
Mat* Engine::ram_matrix(const densil_tensor& t) {
  if (t.draft || (t.kind != FfnGate && t.kind != FfnUp && t.kind != FfnDown)) return nullptr;
  Layer& l = layers_[t.layer];
  return !l.ram.size() ? nullptr : t.kind == FfnGate ? &l.gate : t.kind == FfnUp ? &l.up : &l.down;
}

void Engine::tensor_commit() {
  if (!open_) fail(DENSIL_INVALID, tr("no tensor is being written", "書き込み中のテンソルがありません"));
  const densil_tensor t = *open_;
  open_.reset();
  loaded_.insert({t.draft, t.layer, t.kind, t.first_row});
  const Mat src = known(t.encoding) ? Mat::at(dst_, int(t.rows), int(t.cols), Enc(t.encoding)) : Mat{};
  const auto raw = [&](void* p) { gpu_.upload(p, dst_, t.bytes); };
  // p に置いた行列の、行 base から先が t.kind。pinned なら、固定メモリに GPU 用の並びで置く
  const auto mat = [&](const Stack& s, uint8_t* p, int base, bool pinned = false) {
    const int row = base + int(t.first_row);
    const Stack::Part& part = *std::find_if(s.parts.begin(), s.parts.end(), [&](const auto& q) { return row < q.row + q.rows; });
    const Mat m = s.mat(p, part, 0, part.rows);
    if (pinned) pool_.each(src.rows, 32, [&](int a, int b) { to_gpu_layout(src, a, b, m, row - part.row); });
    else gpu_.upload_matrix(src, m, row - part.row, pool_);
  };
  if (t.draft) {
    if (t.kind == SelectorPrev || t.kind == SelectorNext) return;
    if (t.kind == OutputNorm) return raw(draft_norm_);
    if (t.kind == FeatureNorm || t.kind == MtpHiddenNorm) return raw(feat_norm_);
    if (t.kind == MtpEmbedNorm) return raw(emb_norm_);
    if (t.kind == FeatureProj || t.kind == MtpIn) return mat(feat_in_, feat_at_, 0);
    if (t.kind == SelectorHidden) return raw(selector_);
    if (t.kind == Output) return mat(draft_head_, draft_head_at_, 0);
    if (t.kind == MtpOut) return mat(feat_out_, feat_out_at_, 0);
    DraftLayer& l = draft_[t.layer];
    const int q = draft_q(), kv = draft_kv();
    switch (t.kind) {
      case AttnQ: return mat(l.attn.in, l.attn_at, 0);
      case AttnK: return mat(l.attn.in, l.attn_at, q);
      case AttnV: return mat(l.attn.in, l.attn_at, q + kv);
      case AttnGate: return mat(l.attn.in, l.attn_at, q + 2 * kv);
      case AttnOutput: return mat(l.attn.out, l.attn_at + l.attn.in.bytes, 0);
      case AttnNorm: return raw(l.attn_norm);
      case AttnQNorm: return raw(l.q_norm);
      case AttnKNorm: return raw(l.k_norm);
      case FfnNorm: return raw(l.ffn_norm);
      case FfnGate: return mat(l.ffn.in, l.ffn_at, 0);
      case FfnUp: return mat(l.ffn.in, l.ffn_at, int(dc_.d_ff));
      case FfnDown: return mat(l.ffn.out, l.ffn_at + l.ffn.in.bytes, 0);
      case AttnPostNorm: return raw(l.attn_post);
      case FfnPostNorm: return raw(l.ffn_post);
      case AttnConvBase: return raw(l.attn_base);
      case FfnConvBase: return raw(l.ffn_base);
      case AttnConvProj: return raw(l.attn_conv);
      default: return raw(l.ffn_conv);
    }
  }
  if (t.kind == TokenEmbd) return;
  if (t.kind == Output) return mat(head_, head_at_, 0);
  if (t.kind == OutputNorm) return raw(out_norm_);
  Layer& l = layers_[t.layer];
  const auto attn = [&](bool out, int at) { mat(out ? l.attn.out : l.attn.in, l.attn_at + (out ? l.attn.in.bytes : 0), at, l.attn_place == DENSIL_PLACE_STREAMED); };
  const auto ffn = [&](bool down, int at) {
    if (l.vram) mat(down ? l.ffn.out : l.ffn.in, l.vram + (down ? l.ffn.in.bytes : 0), at);
    if (l.pinned) mat(down ? l.ffn.out : l.ffn.in, l.pinned + (down ? l.ffn.in.bytes : 0), at, true);
    if (const Mat* m = ram_matrix(t); m && m->enc != src.enc) pool_.each(src.rows, 32, [&](int a, int b) { to_ram_layout(src, a, b, *m); });
  };
  switch (t.kind) {
    case AttnQ: return attn(false, 0);
    case AttnK: return attn(false, l.qd);
    case AttnV: return attn(false, l.qd + l.kd);
    case AttnGate: return attn(false, l.qd + 2 * l.kd);
    case AttnOutput: return attn(true, 0);
    case AttnNorm: return raw(l.attn_norm);
    case AttnQNorm: return raw(l.q_norm);
    case AttnKNorm: return raw(l.k_norm);
    case AttnQBias: return raw(l.qkv_bias);
    case AttnKBias: return raw(l.qkv_bias + l.qd);
    case AttnVBias: return raw(l.qkv_bias + l.qd + l.kd);
    case AttnPostNorm: return raw(l.attn_post);
    case FfnNorm: return raw(l.ffn_norm);
    case FfnPostNorm: return raw(l.ffn_post);
    case LinearIn: return attn(false, 0);
    case LinearOut: return attn(true, 0);
    case LinearCtl: return mat(l.ctl, l.ctl_at, 0);
    case LinearConv: return raw(l.conv);
    case LinearDecay: return raw(l.decay);
    case LinearBias: return raw(l.bias);
    case LinearNorm: return raw(l.norm);
    case FfnGate: return ffn(false, 0);
    case FfnUp: return ffn(false, FF_);
    default: return ffn(true, 0);
  }
}

void Engine::ready() {
  if (ready_ || open_) fail(DENSIL_INVALID, tr("weights were passed in the wrong order", "重みを渡す順序が違います"));
  if (loaded_.size() != n_tensors_) fail(DENSIL_INVALID, tr("weights are missing (", "重みがそろっていません(") + std::to_string(loaded_.size()) + " / " + std::to_string(n_tensors_) + ")");
  staging_ = HostMem();
  // 起動が 0.5 秒ほど延びるので、送る重みがあるときだけ測る
  if (ring_bytes_ || gpu_.pinned_used()) pcie_peak_ = gpu_.measure_pcie(gu_, size_t(2 * FF_) * c_.max_batch * 4);
  start_stream();
  thread_ = std::thread([this] { loop(); });
  ready_ = true;
}

void Engine::start_stream() {
  std::vector<Gpu::Item> items;
  for (const Layer& l : layers_) {
    if (l.attn_place == DENSIL_PLACE_STREAMED) items.push_back({l.attn_at, l.attn.bytes()});
    if (l.place == DENSIL_PLACE_STREAMED) items.push_back({l.pinned, l.ffn.bytes()});
  }
  gpu_.stream_start(std::move(items), ring_);
}

void Engine::set_places(const uint32_t* places, uint32_t n) {
  std::lock_guard g(m_);
  check_idle();
  if (!places || n != c_.n_layer) fail(DENSIL_INVALID, tr("number of placements", "担当の数"));
  size_t used = vram_used_;
  size_t ring = ring_bytes_;
  bool changed = false;
  for (uint32_t i = 0; i < n; ++i) {
    const Layer& l = layers_[i];
    const uint32_t p = places[i];
    if (p > DENSIL_PLACE_RAM) fail(DENSIL_INVALID, tr("layer placement", "層の担当"));
    if (p == DENSIL_PLACE_STREAMED ? !l.pinned : p == DENSIL_PLACE_RAM ? !l.ram.size() : !l.vram && !l.pinned && !l.away.size() && !(l.ram.size() && l.same))
      fail(DENSIL_INVALID, tr("layer ", "層 ") + std::to_string(i) + tr(": the weights are not in the new place", " の重みは、移す先にありません"));
    if (p != DENSIL_PLACE_RESIDENT && l.vram && !l.pinned && !l.ram.size()) fail(DENSIL_INVALID, tr("a layer without another copy of its weights cannot leave VRAM", "重みの写しがない層は、VRAM から外せません"));
    if (p == DENSIL_PLACE_RESIDENT && !l.vram) used += l.ffn.bytes();
    if (p != DENSIL_PLACE_RESIDENT && l.vram) used -= l.ffn.bytes();
    if (p == DENSIL_PLACE_STREAMED) ring = std::max(ring, l.ffn.bytes());
    changed |= p != l.place;
  }
  if (!changed) return;
  used += 2 * (ring - ring_bytes_);
  if (used > c_.vram_budget) fail(DENSIL_NO_MEMORY, tr("over the VRAM budget (needs ", "VRAM の予算を超えます(必要 ") + std::to_string(used >> 20) + tr(" MiB, budget ", " MiB、予算 ") + std::to_string(c_.vram_budget >> 20) + " MiB)");
  gpu_.stream_start({}, ring_);  // 転送中の重みを使い終えてから動かす
  for (uint32_t i = 0; i < n; ++i)
    if (Layer& l = layers_[i]; places[i] != DENSIL_PLACE_RESIDENT && l.vram) {
      const size_t size = l.ffn.bytes();
      if (!l.pinned && !l.same) l.away = HostMem(size), ram_used_ += size, gpu_.download(l.away.data(), l.vram, size);
      gpu_.free(l.vram), l.vram = nullptr, l.place = places[i], vram_used_ -= size;
    }
  try {
    if (ring != ring_bytes_) {
      for (auto& r : ring_) {
        if (r) gpu_.free(r), vram_used_ -= ring_bytes_;
        r = nullptr;
      }
      ring_bytes_ = ring;
      for (auto& r : ring_) r = gpu_.alloc(ring), vram_used_ += ring;
    }
    for (uint32_t i = 0; i < n; ++i) {
      Layer& l = layers_[i];
      if (places[i] == DENSIL_PLACE_RESIDENT && !l.vram) {
        const size_t size = l.ffn.bytes();
        uint8_t* p = gpu_.alloc(size);
        vram_used_ += size;
        if (l.pinned) {
          gpu_.upload(p, l.pinned, size);
        } else if (!l.same) {
          gpu_.upload(p, l.away.data(), size);
          l.away = HostMem(), ram_used_ -= size;
        } else {
          for (const auto& [m, s, at, row] : {std::tuple{&l.gate, &l.ffn.in, p, 0}, {&l.up, &l.ffn.in, p, FF_}, {&l.down, &l.ffn.out, p + l.ffn.in.bytes, 0}}) {
            const Stack::Part& part = *std::find_if(s->parts.begin(), s->parts.end(), [&](const auto& q) { return row < q.row + q.rows; });
            gpu_.upload_matrix(*m, s->mat(at, part, 0, part.rows), row - part.row, pool_);
          }
        }
        l.vram = p;
      }
      l.place = places[i];
    }
  } catch (const Error&) {
    start_stream();  // 移せた層だけ新しい担当で続ける
    throw;
  }
  start_stream();
}

void Engine::kv_copy(const uint32_t* gp, uint32_t ng, const uint32_t* lp, uint32_t nl) {
  std::lock_guard g(m_);
  check_idle();
  if ((ng && !gp) || (nl && !lp)) fail(DENSIL_INVALID, tr("block to copy", "写すブロック"));
  for (uint32_t i = 0; i < 2 * ng; ++i)
    if (gp[i] >= c_.global_blocks) fail(DENSIL_INVALID, tr("block to copy", "写すブロック"));
  for (uint32_t i = 0; i < 2 * nl; ++i)
    if (lp[i] >= c_.local_blocks) fail(DENSIL_INVALID, tr("block to copy", "写すブロック"));
  const auto copy = [&](const uint32_t* p, uint32_t n, const KvPool& main, bool draft) {
    for (uint32_t i = 0; i < n; ++i) {
      gpu_.kv_copy(main, p[2 * i], p[2 * i + 1]);
      if (draft) gpu_.kv_copy(draft_kv_, p[2 * i], p[2 * i + 1]);
    }
  };
  copy(gp, ng, global_, draft_kv_.q8), copy(lp, nl, local_, !draft_kv_.q8);  // ドラフターの KV は、形式が同じ層のブロックに合わせる
  gpu_.flush();
}

// 番号は、VRAM の枠、RAM の領域の順。
void Engine::move_state(uint32_t from, uint32_t to) {
  const size_t n = states_.slot_bytes();
  const auto at = [&](uint32_t i) {
    if (i < c_.states) return states_.slots + i * n;
    HostMem& m = saved_[i - c_.states];
    if (!m.size()) m = HostMem(n), ram_used_ += n;
    return m.data();
  };
  if (from == DENSIL_NONE) return to < c_.states ? gpu_.clear(at(to), n) : (void)std::memset(at(to), 0, n);
  gpu_.copy(at(to), at(from), n);
}
void Engine::state_copy(const uint32_t* pairs, uint32_t n) {
  std::lock_guard g(m_);
  check_idle();
  const uint32_t all = states_.layers ? c_.states + c_.saved_states : 0;
  if (n && !pairs) fail(DENSIL_INVALID, tr("state to copy", "写す状態"));
  for (uint32_t i = 0; i < n; ++i)
    if ((pairs[2 * i] >= all && pairs[2 * i] != DENSIL_NONE) || pairs[2 * i + 1] >= all) fail(DENSIL_INVALID, tr("number of the state to copy", "写す状態の番号"));
  for (uint32_t i = 0; i < n; ++i) move_state(pairs[2 * i], pairs[2 * i + 1]);
  gpu_.flush();
}

// ---- 投入と完了 ----

void Engine::check_alive() const {
  if (dead_) throw *dead_;
  if (!ready_) fail(DENSIL_INVALID, tr("the weights are not loaded", "重みを読み込んでいません"));
}
void Engine::check_idle() const {
  check_alive();
  if (running_) fail(DENSIL_INVALID, tr("the previous step has not finished", "前のステップが終わっていません"));
}

// 位置 [0, length) を計算済みとして読み書きできる表か。
void Engine::check_seq(const densil_seq& s, uint32_t length) const {
  const uint32_t n = uint32_t(ceil_div(int(length), KV_BLOCK));
  if (length > c_.context || s.n_blocks < n || s.n_blocks > uint32_t(stride_) || (s.n_blocks && (!s.global_blocks || !s.local_blocks))) fail(DENSIL_INVALID, tr("sequence length or block table", "系列の長さか、ブロックの表"));
  if (states_.layers && s.state >= c_.states) fail(DENSIL_INVALID, tr("state number of the sequence", "系列の状態の番号"));
  int window = int(dc_.window);
  for (const Layer& l : layers_) window = std::max(window, l.window);
  const uint32_t lo = s.length + 1 > uint32_t(window) ? s.length + 1 - uint32_t(window) : 0;  // 次のトークンから見える、最も古い位置
  for (uint32_t i = 0; i < n; ++i) {
    if (s.global_blocks[i] >= c_.global_blocks) fail(DENSIL_INVALID, tr("block number in a global layer", "グローバル層のブロックの番号"));
    if (i >= lo / KV_BLOCK ? s.local_blocks[i] >= c_.local_blocks : s.local_blocks[i] >= c_.local_blocks && s.local_blocks[i] != DENSIL_NONE) fail(DENSIL_INVALID, tr("block number in a local layer", "ローカル層のブロックの番号"));
  }
}
void Engine::put_seq(const RefBuf& b, uint32_t i, const densil_seq& s, uint32_t length) const {
  b.batch().state[i] = int(s.state);
  uint32_t* const g = b.host.host + sizeof(Batch) / 4 + size_t(i) * stride_;
  uint32_t* const l = g + size_t(c_.max_seqs) * stride_;
  for (int k = 0, n = ceil_div(int(length), KV_BLOCK); k < n; ++k) g[k] = s.global_blocks[k], l[k] = s.local_blocks[k];
}
Refs Engine::send(const RefBuf& b, uint32_t n_seqs) {
  const size_t head = sizeof(Batch) / 4, half = size_t(c_.max_seqs) * stride_;
  gpu_.copy_words(b.host.dev, b.dev, head + half + size_t(n_seqs) * stride_);
  return {reinterpret_cast<const Batch*>(b.dev), b.dev + head, b.dev + head + half, stride_};
}
void Engine::fill_rope(float* out, int t, uint32_t position, double theta, int dims, const float* factors, double scale) {
  for (int k = 0; k < dims / 2; ++k) {
    const double a = position * std::pow(theta, -2.0 * k / dims) / (factors ? factors[k] : 1.);
    float* r = out + t * dims + k * 2;
    r[0] = float(std::cos(a) * scale), r[1] = float(std::sin(a) * scale);
  }
}

uint64_t Engine::submit(const densil_step& s) {
  std::lock_guard g(m_);
  check_idle();
  if (!s.n_tokens || s.n_tokens > c_.max_batch || !s.tokens) fail(DENSIL_INVALID, tr("number of tokens", "トークン数"));
  if (!s.n_seqs || s.n_seqs > c_.max_seqs || !s.seqs) fail(DENSIL_INVALID, tr("number of sequences", "系列の数"));
  if (s.n_picks > c_.max_picks || (s.n_picks && !s.picks)) fail(DENSIL_INVALID, tr("number of positions to choose", "選ぶ位置の数"));
  if (s.n_masks > s.n_picks) fail(DENSIL_INVALID, tr("number of masks", "マスクの数"));
  Job j;
  Batch& b = step_refs_.batch();
  for (uint32_t i = 0; i < s.n_seqs; ++i) check_seq(s.seqs[i], s.seqs[i].length), put_seq(step_refs_, i, s.seqs[i], s.seqs[i].length);
  for (uint32_t t = 0; t < s.n_tokens; ++t) {
    const densil_token& k = s.tokens[t];
    if (k.id >= c_.vocab) fail(DENSIL_INVALID, tr("a token outside the vocabulary", "語彙の範囲外のトークン"));
    if (k.seq >= s.n_seqs) fail(DENSIL_INVALID, tr("sequence number", "系列の番号"));
    int depth = 0;
    if (k.parent != DENSIL_NONE) {
      if (k.parent >= t || s.tokens[k.parent].seq != k.seq) fail(DENSIL_INVALID, tr("parent token", "親のトークン"));
      depth = b.token[k.parent].visible;
      std::memcpy(b.path[t], b.path[k.parent], size_t(depth));
    }
    b.path[t][depth] = uint8_t(t);
    const uint32_t length = s.seqs[k.seq].length, p = length + uint32_t(depth);
    if (p >= c_.context) fail(DENSIL_INVALID, tr("a position beyond the context length", "コンテキスト長を超える位置"));
    b.token[t] = {int(k.seq), int(p), int(length), depth + 1};
    j.tokens.push_back(k.id), j.seqs.push_back(k.seq), j.parents.push_back(k.parent), j.positions.push_back(p);
  }
  for (uint32_t i = 0; i < s.n_picks; ++i) {
    const densil_pick& k = s.picks[i];
    const auto& p = k.sampling;
    if (k.token >= s.n_tokens || (i && k.token <= s.picks[i - 1].token)) fail(DENSIL_INVALID, tr("position to choose", "選ぶ位置"));
    if (k.mask != DENSIL_NONE && k.mask >= s.n_masks) fail(DENSIL_INVALID, tr("mask number", "マスクの番号"));
    if (!(p.temperature >= 0 && std::isfinite(p.temperature) && p.top_p > 0 && p.top_p <= 1 && p.min_p >= 0 && p.min_p <= 1)) fail(DENSIL_INVALID, tr("sampling settings", "サンプリング設定"));
    j.picks.push_back(k.token);
    map_.host[i] = k.token;
    draws_.host[i] = {p, k.mask, j.positions[k.token] + 1};
  }
  j.flags = s.flags, j.masks = s.n_masks;
  masked_ = !s.n_masks;
  cancel_ = false, committable_ = false;
  error_.reset();
  job_ = std::move(j);
  running_ = true;
  cv_.notify_all();
  return ++ticket_;
}

void Engine::mask(uint64_t ticket, const uint32_t* bits, uint32_t words) {
  std::lock_guard g(m_);
  check_alive();
  if (!running_ || ticket != ticket_ || masked_) fail(DENSIL_INVALID, tr("masks were passed in the wrong order", "マスクを渡す順序が違います"));
  if (!job_) return;  // 渡す前に、取り消しか失敗で終わっている。結果は wait が返す
  if (!bits || words != job_->masks * uint32_t(ceil_div(V_, 32))) fail(DENSIL_INVALID, tr("mask length", "マスクの長さ"));
  std::memcpy(mask_.host, bits, size_t(words) * 4);
  masked_ = true;
  cv_.notify_all();
}

void Engine::cancel(uint64_t ticket) {
  std::lock_guard g(m_);
  check_alive();
  if (!running_ || ticket != ticket_) fail(DENSIL_INVALID, tr("this step was not submitted", "投入していないステップです"));
  cancel_ = true;
  cv_.notify_all();
}

void Engine::wait(uint64_t ticket, densil_output* out, float* logits) {
  std::unique_lock g(m_);
  if (!running_ || ticket != ticket_) {
    check_alive();
    fail(DENSIL_INVALID, tr("this step was not submitted", "投入していないステップです"));
  }
  cv_.wait(g, [&] { return !job_; });
  running_ = false;
  if (error_) throw *error_;
  committable_ = true;
  const size_t n = last_.picks.size();
  if (n && out) std::memcpy(out, out_.host, n * sizeof *out);
  if (logits) {
    if (host_logits_.size() < n * V_) fail(DENSIL_INVALID, tr("logits were not requested", "ロジットを求めていません"));
    std::memcpy(logits, host_logits_.data(), n * V_ * 4);
  }
}

void Engine::loop() {
  pool_.pin_caller();
  for (;;) {
    std::unique_lock g(m_);
    cv_.wait(g, [&] { return stop_ || job_; });
    if (!job_) return;
    const Job j = *job_;
    g.unlock();
    std::optional<Error> error;
    try {
      pool_.awake(true);
      step(j);
    } catch (const Error& e) {
      error = e;
    } catch (const std::exception& e) {
      error = Error{DENSIL_DEVICE, e.what()};
    }
    if (error && error->status == DENSIL_CANCELLED) {
      try {
        gpu_.abort();
        start_stream();  // 送りかけの層の順序を、先頭に戻す
      } catch (const Error& e) {
        error = e;
      }
    }
    pool_.awake(false);
    g.lock();
    error_ = error;
    if (error && error->status == DENSIL_DEVICE) dead_ = error;
    last_ = j;
    job_.reset();
    cv_.notify_all();
  }
}

// ---- 1 ステップ ----

void Engine::step(const Job& j) {
  const auto start = Clock::now();
  const int T = int(j.tokens.size()), heads = int(c_.n_head);
  const bool gated = has(DENSIL_MODEL_ATTN_GATE);
  pool_.each(T, 1, [&](int t, int) {
    cpu_embed(embed_mat_, int(j.tokens[t]), has(DENSIL_MODEL_EMBED_NORM) ? &c_.norm_eps : nullptr, h0_.host + t, T);
    if (c_.embed_scale != 1)
      for (int i = 0; i < D_; ++i) h0_.host[size_t(i) * T + t] *= c_.embed_scale;
    if (temp_.host) temp_.host[t] = float(1 + c_.temp_beta * std::log1p(std::floor(double(j.positions[t]) / c_.temp_origin)));
    for (size_t i = 0; i < turns_.size(); ++i) {
      const auto [theta, scaled, dims] = turns_[i];
      fill_rope(rope_[i].host, t, j.positions[t], theta, dims, scaled && !rope_factors_.empty() ? rope_factors_.data() : nullptr, scaled ? c_.rope_scale : 1);
    }
  });
  densil_stats s{};
  times_.clear();
  step_wait_ns_ = step_ram_ns_ = step_igpu_bytes_ = 0;
  plugged_ = !on_battery();
  gpu_.begin_span();
  const int seqs = int(*std::max_element(j.seqs.begin(), j.seqs.end())) + 1;
  const Refs refs = send(step_refs_, uint32_t(seqs));
  gpu_.copy_words(h0_.dev, h_, size_t(D_) * T);
  if (mtp()) gpu_.copy_words(h_, emb_, size_t(D_) * T);
  Gpu::Vec v{.post_eps = c_.post_norm_eps, .scale = c_.residual_scale, .h = h_, .eps = c_.norm_eps, .n = D_, .T = T};
  // 転送中の重みを待つ間は、計算時間に数えない
  const auto acquire = [&] {
    gpu_.end_span();
    uint8_t* w = gpu_.stream_acquire();
    gpu_.begin_span();
    return w;
  };
  size_t target = 0;
  for (uint32_t i = 0; i < c_.n_layer; ++i) {
    if (cancel_) fail(DENSIL_CANCELLED, tr("the step was cancelled", "ステップを取り消しました"));
    Layer& l = layers_[i];
    v.norm = l.attn_norm;
    gpu_.vec(v, x_, tmp_);
    if (target < targets_.size() && targets_[target] == i) gpu_.copy_words(h_, feat_ + target * D_ * T, size_t(D_) * T), ++target;
    const bool sent = l.attn_place == DENSIL_PLACE_STREAMED;
    uint8_t* const attn = sent ? acquire() : l.attn_at;
    Gpu::Attn at{l.window ? &local_ : &global_, l.kv, l.window, heads, c_.norm_eps, l.q_norm, l.k_norm, l.rope < 0 ? nullptr : rope_[l.rope].dev, has(DENSIL_MODEL_HALF_ROPE), l.rope < 0 ? 0 : turns_[size_t(l.rope)].dims};
    at.bias = l.qkv_bias, at.temp = temp_.dev, at.scale = c_.attn_scale, at.v_norm = has(DENSIL_MODEL_V_NORM);
    float* const gate = gated ? qkvg_ + size_t(l.qd + 2 * l.kd) * T : nullptr;
    matmul(l.attn.in, attn, T, qkvg_);
    if (l.linear) {
      matmul(l.ctl, l.ctl_at, T, ctl_);
      gpu_.linear(states_, l.kv, {l.conv, l.decay, l.bias, l.norm, c_.norm_eps}, refs, seqs, qkvg_, ctl_, T, att_);
    } else {
      if (has(DENSIL_MODEL_WIDE_QK_NORM)) gpu_.squares(qkvg_, l.qkv_bias, l.qd, l.kd, T, tmp_), at.squares = tmp_;
      gpu_.qkv(at, qkvg_, T, q_);
      gpu_.attend(at, refs, q_, gate, T, att_);
    }
    gpu_.vec({.h = att_, .n = l.linear ? LV_ : l.qd, .T = T}, x_, tmp_);
    matmul(l.attn.out, attn + l.attn.in.bytes, T, f_);
    if (sent) gpu_.stream_release();
    v.add = f_, v.post = l.attn_post, v.norm = l.ffn_norm, v.after = 1;
    gpu_.vec(v, x_, tmp_);
    switch (l.place) {
      case DENSIL_PLACE_RESIDENT:
        gpu_ffn_step(l.ffn, l.vram, FF_, T);
        s.resident_bytes += l.ffn.weights();
        break;
      case DENSIL_PLACE_STREAMED:
        gpu_ffn_step(l.ffn, acquire(), FF_, T);
        gpu_.stream_release();
        s.streamed_bytes += l.ffn.weights();
        break;
      default:
        gpu_.copy_words(x_.q, q1_.dev, size_t(D_) * T / 4);
        if (l.ffn.in.uses(uses_sub)) gpu_.copy_words(x_.sub, sub1_.dev, size_t(D_ / GROUP) * T * 8);
        if (l.ffn.in.uses(uses_sum)) gpu_.copy_words(x_.sum, sum1_.dev, size_t(D_ / GROUP) * T);
        gpu_.copy_words(x_.scale, scale1_.dev, size_t(D_ / GROUP) * T);
        gpu_.end_span();
        gpu_.signal();
        ram_ffn_step(l, i, T, start);
        s.ram_bytes += l.gate.bytes() + l.up.bytes() + l.down.bytes();
        gpu_.begin_span();
        // トークンごとに飛び飛びに読むと、PCIe で同じ行を T 回送ることになる。先にまとめて写す
        gpu_.copy_words(y_.dev, f_, size_t(D_) * T);
    }
    v.add = f_, v.post = l.ffn_post, v.after = l.out_scale;
  }
  finish(j, v);
  const auto end = Clock::now();
  uint64_t copy_ns = 0, copy_bytes = 0;
  gpu_.take_copied(copy_ns, copy_bytes);
  std::lock_guard g(m_);
  stats_.steps += 1;
  stats_.tokens += T;
  stats_.step_ns += ns(start, end);
  stats_.gpu_busy_ns += gpu_.take_busy_ns();
  stats_.copy_ns += copy_ns;
  stats_.copy_bytes += copy_bytes;
  stats_.resident_bytes += s.resident_bytes;
  stats_.streamed_bytes += s.streamed_bytes;
  stats_.ram_bytes += s.ram_bytes;
  stats_.gpu_wait_ns += step_wait_ns_;
  stats_.ram_ns += step_ram_ns_;
  stats_.igpu_bytes += step_igpu_bytes_;
  stats_.cpu_bytes += s.ram_bytes - step_igpu_bytes_;
  last_times_ = times_;
  last_tokens_ = uint32_t(T);
}

void Engine::matmul(const Stack& m, uint8_t* p, int T, float* out, int from, int rows) {
  for (const Stack::Part& s : m.parts) {
    const int a = std::max(s.row, from), b = std::min(s.row + s.rows, from + rows);
    if (a < b) gpu_.matmul(m.mat(p, s, a - s.row, b - a), x_, T, out + size_t(a - from) * T);
  }
}
void Engine::gpu_ffn_step(const Block& f, uint8_t* p, int ff, int T) {
  matmul(f.in, p, T, gu_);
  gpu_.activate(gu_, p_, ff, T, has(DENSIL_MODEL_GELU));
  gpu_.vec({.h = p_, .n = ff, .T = T}, x_, tmp_);
  matmul(f.out, p + f.in.bytes, T, f_);
}

// CPU が上の行、内蔵 GPU が下の行を計算する。活性化関数と INT8 化はすべて CPU が行う。
void Engine::ram_ffn_step(Layer& l, uint32_t index, int T, Clock::time_point start) {
  const auto now = [&] { return ns(start, Clock::now()); };
  const uint64_t called = now();
  gpu_.wait();
  densil_layer_time time{index, 0, now(), 0, 0, 0};
  step_wait_ns_ += time.begin - called;
  // GPU は、RAM 側を待つ間に省電力の状態へ落ちると、次の計算が何倍も遅い
  struct Hold {
    Gpu& g;
    Hold(Gpu& gpu, bool on) : g(gpu) {
      if (on) g.hold();
    }
    ~Hold() { g.release(); }
  } const hold(gpu_, plugged_);

  auto* const g = reinterpret_cast<float*>(g_.data());
  auto* const u = reinterpret_cast<float*>(u_.data());
  auto* const p = reinterpret_cast<float*>(act_.data());
  const Mat &gate = l.gate, &up = l.up, &down = l.down;
  const auto offset = [&](const Mat& m) { return size_t(m.codes - l.ram.data()); };
  const int range = std::bit_width(unsigned(T) - 1);
  const auto share = [&](int k) -> float& {
    float& s = share_[range][uint32_t(original((k ? down : gate).enc))][k];
    return s > 0 ? s : s = recent_[range][k];
  };
  // CPU が受け持つ行数。内蔵 GPU の行は 64 の倍数にする
  const auto split = [&](int rows, int k) {
    if (!igpu_ || !l.igpu[k]) return rows;
    const float f = fixed_share_ ? (*fixed_share_)[k] : share(k);
    return std::clamp(int(float(rows) * (1 - f)) / 64 * 64, 0, rows);
  };
  const auto act = [&](int a, int b) { cpu_activate(size_t(b - a) * T, g + size_t(a) * T, u + size_t(a) * T, p + size_t(a) * T, has(DENSIL_MODEL_GELU)); };
  // 投入済みの計算を待ち、次の割合を決める
  const auto join = [&](int k, int rows, int mine, uint64_t begin) {
    const uint64_t cpu = now();
    // 内蔵 GPU が先に終わっていた場合、終了時刻は分からないので、CPU の時間を少し下回ると見なす
    const bool first = mine < rows && igpu_->done();
    if (mine < rows) igpu_->wait();
    const uint64_t end = now();
    if (mine < rows && mine > 0 && !fixed_share_) recent_[range][k] = share(k) = next_share(share(k), double(cpu - begin), first ? double(cpu - begin) * .93 : double(end - begin));
    time.cpu_done = cpu, time.igpu_done = mine < rows ? end : 0;
    return end;
  };

  // 1. gate と up
  const Act x1{q1_.host, sum1_.host, scale1_.host, sub1_.host};
  int mine = split(FF_, 0);
  if (mine < FF_)
    igpu_->submit({ids_.q1, l.ffn.in.uses(uses_sum) ? ids_.sum1 : -1, l.ffn.in.uses(uses_sub) ? ids_.sub1 : -1, ids_.scale1, D_ / GROUP, T},
                  {{l.ram_id, offset(gate), FF_, mine, ids_.g, gate.enc, gate.factor}, {l.ram_id, offset(up), FF_, mine, ids_.u, up.enc, up.factor}});
  step_igpu_bytes_ += Mat::bytes(FF_ - mine, D_, gate.enc) + Mat::bytes(FF_ - mine, D_, up.enc);
  pool_.each(mine, 32, [&](int a, int b) {
    cpu_matmul(gate, a, b, T, x1, g, vnni_);
    cpu_matmul(up, a, b, T, x1, u, vnni_);
    act(a, b);
  });
  join(0, FF_, mine, time.begin);

  // 2. 活性化関数と INT8 化
  const Act x2{reinterpret_cast<int8_t*>(q2_.data()), reinterpret_cast<float*>(sum2_.data()), reinterpret_cast<float*>(scale2_.data()), reinterpret_cast<int*>(sub2_.data())};
  if (mine < FF_) pool_.each((FF_ - mine) / 64, 4, [&](int a, int b) { act(mine + a * 64, mine + b * 64); });
  pool_.each(FF_ / GROUP, 2, [&](int a, int b) { cpu_quantize(a, b, T, p, x2); });

  // 3. down
  const uint64_t third = now();
  mine = split(D_, 1);
  if (mine < D_) igpu_->submit({ids_.q2, uses_sum(down.enc) ? ids_.sum2 : -1, uses_sub(down.enc) ? ids_.sub2 : -1, ids_.scale2, FF_ / GROUP, T}, {{l.ram_id, offset(down), D_, mine, ids_.y, down.enc, down.factor}});
  step_igpu_bytes_ += Mat::bytes(D_ - mine, FF_, down.enc);
  pool_.each(mine, 16, [&](int a, int b) { cpu_matmul(down, a, b, T, x2, y_.host, vnni_); });
  time.end = join(1, D_, mine, third);
  step_ram_ns_ += time.end - time.begin;
  times_.push_back(time);
}

void Engine::finish(const Job& j, const Gpu::Vec& last) {
  Gpu::Vec v = last;
  const int O = int(j.picks.size());
  v.norm = out_norm_, v.map = map_.dev, v.outputs = O;
  gpu_.vec(v, x_, tmp_);
  if (mtp() || assistant()) gpu_.normalize(h_, out_norm_, v.eps, D_, v.T, hid_);
  if (O) {
    matmul(head_, head_at_, O, raw_);
    const Gpu::Head h{V_, O, c_.logit_scale, c_.logit_softcap, mask_.dev, draws_};
    gpu_.logits(raw_, h, logits_);
    if (j.masks) {
      gpu_.signal();  // マスクを待つ間に、ここまでの計算を進める
      std::unique_lock g(m_);
      cv_.wait(g, [&] { return masked_ || stop_ || cancel_; });
      if (cancel_) fail(DENSIL_CANCELLED, tr("the step was cancelled", "ステップを取り消しました"));
      if (!masked_) fail(DENSIL_INVALID, tr("the step ended without its masks", "マスクが渡されないまま終了しました"));
    }
    gpu_.sample(h, logits_, sampler_, out_.dev);
  }
  gpu_.end_span();
  gpu_.signal();
  gpu_.wait();
  for (int o = 0; o < O; ++o)
    if (out_.host[o].token == ~0u) fail(DENSIL_INVALID, tr("a mask that allows no token", "選べるトークンがないマスクです"));
  host_logits_.clear();
  if (O && j.flags & DENSIL_STEP_LOGITS) {
    host_logits_.resize(size_t(O) * V_);
    gpu_.download(host_logits_.data(), logits_, host_logits_.size() * 4);
  }
}

// ---- 採用したトークンの記録とドラフト ----

void Engine::commit(uint64_t ticket, const densil_commit* commits, uint32_t n) {
  std::lock_guard g(m_);
  check_idle();
  if (ticket != ticket_ || !committable_) fail(DENSIL_INVALID, tr("this step cannot be committed", "記録できるステップではありません"));
  if (n > c_.max_seqs || (n && !commits)) fail(DENSIL_INVALID, tr("number of sequences", "系列の数"));
  Batch& b = commit_refs_.batch();
  int count = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const densil_commit& c = commits[i];
    check_seq(c.seq, c.seq.length + c.n_tokens);
    if (c.n_tokens && !c.tokens) fail(DENSIL_INVALID, tr("accepted tokens", "採用するトークン"));
    if (c.save_to != DENSIL_NONE && (!states_.layers || c.save_to < c_.states || c.save_to >= c_.states + c_.saved_states || c.save_at > c.n_tokens)) fail(DENSIL_INVALID, tr("state to copy to", "状態の写し先"));
    put_seq(commit_refs_, i, c.seq, c.seq.length + c.n_tokens);
    for (uint32_t k = 0; k < c.n_tokens; ++k) {
      const uint32_t t = c.tokens[k];
      if (t >= last_.tokens.size() || count == MAX_BATCH || last_.parents[t] != (k ? c.tokens[k - 1] : DENSIL_NONE) || last_.positions[t] != c.seq.length + k)
        fail(DENSIL_INVALID, tr("the accepted tokens must be a single branch that continues the confirmed sequence", "採用するトークンは、確定した列から続く 1 本の枝にしてください"));
      commit_src_.host[count] = t;
      b.token[count++] = {int(i), int(last_.positions[t]), 0, 0};
    }
  }
  committable_ = false;
  if (mtp() && count) gather_mtp(commits, n);  // 前のトークンの特徴は、枠を進める前に読む
  if (states_.layers) {
    const uint32_t* src = commit_src_.dev;
    // 枠を、src[from] から src[to - 1] までのトークンで進める
    const auto advance = [&](const densil_commit& c, uint32_t from, uint32_t to) {
      if (from == to) return;
      gpu_.linear_commit(states_, int(c.seq.state), src + from, int(to - from));
      if (mtp()) gpu_.keep(hid_, int(last_.tokens.size()), int(c.tokens[to - 1]), states_, int(c.seq.state));
    };
    for (uint32_t i = 0; i < n; ++i) {
      const densil_commit& c = commits[i];
      const uint32_t first = c.save_to == DENSIL_NONE ? 0 : c.save_at;
      gpu_.begin_span();
      advance(c, 0, first);
      if (c.save_to != DENSIL_NONE) move_state(c.seq.state, c.save_to);
      advance(c, first, c.n_tokens);
      gpu_.end_span();
      src += c.n_tokens;
    }
  }
  if (!count) return;
  gpu_.begin_span();
  const Refs r = send(commit_refs_, n);
  gpu_.kv_store(global_, r, commit_src_.dev, count);
  gpu_.kv_store(local_, r, commit_src_.dev, count);
  if (assistant()) {
    for (uint32_t i = 0; i < n; ++i)
      if (const densil_commit& c = commits[i]; c.n_tokens) gpu_.keep(hid_, int(last_.tokens.size()), int(c.tokens[c.n_tokens - 1]), feats_, int(c.seq.global_blocks[(c.seq.length + c.n_tokens - 1) / KV_BLOCK]));
  } else if (mtp()) commit_mtp(r, count);
  else if (!draft_.empty()) commit_draft(r, commit_src_.dev, count);
  gpu_.end_span();
  gpu_.flush();
}

// 本体の中間特徴から、ドラフターの KV を作る。
void Engine::commit_draft(const Refs& r, const uint32_t* src, int n) {
  const int width = int(dc_.n_targets) * D_, q = int(dc_.n_head) * HEAD_DIM, kv = int(dc_.n_kv_head) * HEAD_DIM;
  for (int i = 0; i < n; ++i) fill_rope(commit_rope_.host, i, uint32_t(commit_refs_.batch().token[i].pos), dc_.rope_theta, HEAD_DIM);
  gpu_.vec({.h = feat_, .n = width, .T = int(last_.tokens.size()), .map = src, .outputs = n}, x_, tmp_);
  matmul(feat_in_, feat_at_, n, f_);
  gpu_.vec({.h = f_, .norm = feat_norm_, .eps = dc_.norm_eps, .n = D_, .T = n}, x_, tmp_);
  for (int l = 0; l < int(dc_.n_layer); ++l) {
    const DraftLayer& y = draft_[size_t(l)];
    matmul(y.attn.in, y.attn_at, n, qkvg_, q, 2 * kv);
    gpu_.qkv({&draft_kv_, l, int(dc_.window), 0, dc_.norm_eps, y.q_norm, y.k_norm, commit_rope_.dev, true}, qkvg_, n, q_);
  }
  gpu_.kv_store(draft_kv_, r, commit_order_.dev, n);
}

void Engine::reserve_mtp(const densil_config& c) {
  const size_t T = c.max_batch, d = size_t(D_) * 4;
  draft_kv_ = {.layers = 1, .heads = int(dc_.n_kv_head), .blocks = int(c.global_blocks), .q8 = true, .dim = HD_};
  gpu_.reserve_kv(draft_kv_);
  DraftLayer& l = draft_[0];
  l.attn = {stack(1, 0, {AttnQ, AttnK, AttnV, AttnGate}), stack(1, 0, {AttnOutput})};
  l.ffn = {stack(1, 0, {FfnGate, FfnUp}), stack(1, 0, {FfnDown})};
  gpu_.reserve(&l.attn_at, l.attn.bytes()), gpu_.reserve(&l.ffn_at, l.ffn.bytes());
  feat_in_ = stack(1, DENSIL_NO_LAYER, {MtpIn});
  gpu_.reserve(&feat_at_, feat_in_.bytes);
  for (float** p : {&l.attn_norm, &l.ffn_norm, &feat_norm_, &emb_norm_, &draft_norm_}) gpu_.reserve(p, d);
  for (float** p : {&l.q_norm, &l.k_norm}) gpu_.reserve(p, size_t(HD_) * 4);
  gpu_.reserve(&emb_, d * T), gpu_.reserve(&hid_, d * T), gpu_.reserve(&cat_, 2 * d * T);
}

// 採用したトークンごとに、その埋め込みと、1 つ前のトークンの特徴を並べる。
void Engine::gather_mtp(const densil_commit* commits, uint32_t n) {
  int count = 0;
  for (uint32_t i = 0; i < n; ++i)
    for (uint32_t k = 0; k < commits[i].n_tokens; ++k) commit_from_.host[count++] = k ? commits[i].tokens[k - 1] : Gpu::IN_SLOT | commits[i].seq.state;
  const int T = int(last_.tokens.size());
  gpu_.begin_span();
  gpu_.gather(emb_, T, states_, commit_src_.dev, count, tmp_);
  gpu_.normalize(tmp_, emb_norm_, dc_.norm_eps, D_, count, cat_);
  gpu_.gather(hid_, T, states_, commit_from_.dev, count, tmp_);
  gpu_.normalize(tmp_, feat_norm_, dc_.norm_eps, D_, count, cat_ + size_t(D_) * count);
  gpu_.end_span();
}
void Engine::enter_mtp(int T) {
  gpu_.vec({.h = cat_, .n = 2 * D_, .T = T}, x_, nullptr);
  matmul(feat_in_, feat_at_, T, h_);
  gpu_.vec({.h = h_, .norm = draft_[0].attn_norm, .eps = dc_.norm_eps, .n = D_, .T = T}, x_, nullptr);
}
// 採用したトークンの、MTP の層の KV を作る。
void Engine::commit_mtp(const Refs& r, int n) {
  const DraftLayer& y = draft_[0];
  for (int i = 0; i < n; ++i) fill_rope(commit_rope_.host, i, uint32_t(commit_refs_.batch().token[i].pos), dc_.rope_theta, rope_dims_, rope_factors_.empty() ? nullptr : rope_factors_.data());
  enter_mtp(n);
  matmul(y.attn.in, y.attn_at, n, qkvg_, QD_, 2 * KD_);
  gpu_.qkv({&draft_kv_, 0, 0, 0, dc_.norm_eps, y.q_norm, y.k_norm, commit_rope_.dev, has(DENSIL_MODEL_HALF_ROPE), rope_dims_}, qkvg_, n, q_);
  gpu_.kv_store(draft_kv_, r, commit_order_.dev, n);
}

void Engine::mtp_step(const Refs& r, int n, int depth) {
  const DraftLayer& y = draft_[0];
  const float eps = dc_.norm_eps;
  gpu_.normalize(tmp_, feat_norm_, eps, D_, n, cat_ + size_t(D_) * n);
  gpu_.copy_words(draft_h0_.dev, f_, size_t(D_) * n);
  gpu_.normalize(f_, emb_norm_, eps, D_, n, cat_);
  enter_mtp(n);
  matmul(y.attn.in, y.attn_at, n, qkvg_);
  const Gpu::Attn at{&draft_kv_, 0, 0, int(dc_.n_head), eps, y.q_norm, y.k_norm, draft_rope_.dev, has(DENSIL_MODEL_HALF_ROPE), rope_dims_, depth * n};
  gpu_.qkv(at, qkvg_, n, q_);
  gpu_.attend(at, r, q_, qkvg_ + size_t(QD_ + 2 * KD_) * n, n, att_);
  gpu_.vec({.h = att_, .n = QD_, .T = n}, x_, nullptr);
  matmul(y.attn.out, y.attn_at + y.attn.in.bytes, n, f_);
  gpu_.vec({.add = f_, .h = h_, .norm = y.ffn_norm, .eps = eps, .n = D_, .T = n}, x_, nullptr);
  gpu_ffn_step(y.ffn, y.ffn_at, FF_, n);
  gpu_.vec({.add = f_, .h = h_, .norm = draft_norm_, .eps = eps, .n = D_, .T = n}, x_, nullptr);
  gpu_.normalize(h_, draft_norm_, eps, D_, n, tmp_);
}

void Engine::reserve_assistant(const densil_config& c) {
  const size_t T = c.max_batch, d = size_t(dc_.d_model) * 4;
  for (uint32_t i = 0; i < dc_.n_layer; ++i) {
    DraftLayer& l = draft_[i];
    l.attn = {stack(1, i, {AttnQ}), stack(1, i, {AttnOutput})};
    l.ffn = {stack(1, i, {FfnGate, FfnUp}), stack(1, i, {FfnDown})};
    gpu_.reserve(&l.attn_at, l.attn.bytes()), gpu_.reserve(&l.ffn_at, l.ffn.bytes());
    for (float** p : {&l.attn_norm, &l.attn_post, &l.ffn_norm, &l.ffn_post}) gpu_.reserve(p, d);
    gpu_.reserve(&l.q_norm, size_t(l.hd) * 4);
  }
  feat_in_ = stack(1, DENSIL_NO_LAYER, {MtpIn}), feat_out_ = stack(1, DENSIL_NO_LAYER, {MtpOut}), draft_head_ = stack(1, DENSIL_NO_LAYER, {Output});
  gpu_.reserve(&feat_at_, feat_in_.bytes), gpu_.reserve(&feat_out_at_, feat_out_.bytes), gpu_.reserve(&draft_head_at_, draft_head_.bytes);
  gpu_.reserve(&draft_norm_, d);
  feats_.extra = D_;
  gpu_.reserve(&feats_.slots, feats_.slot_bytes() * size_t(global_.blocks));
  gpu_.reserve(&hid_, size_t(D_) * T * 4), gpu_.reserve(&cat_, 2 * size_t(D_) * c.max_seqs * 4);
}

void Engine::assist_step(const Refs& r, int n) {
  const int d = int(dc_.d_model), heads = int(dc_.n_head);
  gpu_.copy_words(draft_h0_.dev, cat_, size_t(D_) * n);
  gpu_.copy_words(tmp_, cat_ + size_t(D_) * n, size_t(D_) * n);
  gpu_.vec({.h = cat_, .n = 2 * D_, .T = n}, x_, nullptr);
  matmul(feat_in_, feat_at_, n, h_);
  Gpu::Vec v{.post_eps = dc_.norm_eps, .scale = c_.residual_scale, .h = h_, .eps = dc_.norm_eps, .n = d, .T = n};
  for (size_t l = 0; l < draft_.size(); ++l) {
    const DraftLayer& y = draft_[l];
    v.norm = y.attn_norm;
    gpu_.vec(v, x_, tmp_);
    matmul(y.attn.in, y.attn_at, n, qkvg_);
    // 本体の、同じ種類の最後の層
    const KvPool& kv = y.local ? local_ : global_;
    Gpu::Attn at{&kv, kv.layers - 1, y.local ? local_window_ : 0, heads, dc_.norm_eps, y.q_norm, nullptr, draft_rope_.dev + l * size_t(n) * draft_[0].stride, has(DENSIL_MODEL_HALF_ROPE), y.hd};
    at.scale = c_.attn_scale, at.only_q = true;
    gpu_.qkv(at, qkvg_, n, q_);
    gpu_.attend(at, r, q_, nullptr, n, att_);
    gpu_.vec({.h = att_, .n = heads * y.hd, .T = n}, x_, tmp_);
    matmul(y.attn.out, y.attn_at + y.attn.in.bytes, n, f_);
    v.add = f_, v.post = y.attn_post, v.norm = y.ffn_norm, v.after = 1;
    gpu_.vec(v, x_, tmp_);
    gpu_ffn_step(y.ffn, y.ffn_at, int(dc_.d_ff), n);
    v.add = f_, v.post = y.ffn_post, v.after = y.out_scale;
  }
  v.norm = draft_norm_;
  gpu_.vec(v, x_, tmp_);
  matmul(feat_out_, feat_out_at_, n, tmp_);
}

int Engine::mtp_some(const densil_draft* d, int n, uint32_t* ids, float* scores) {
  const int most = int(dc_.block) - 1, K = int(dc_.top_k);
  const bool other = assistant();  // 本体の KV を読む。位置は進めない
  Batch& b = draft_refs_.batch();
  std::vector<uint32_t> next;
  std::vector<double> p(size_t(n), 1.);  // ここまでの 1 番目の候補が、すべて当たる見込み
  for (int i = 0; i < n; ++i) {
    put_seq(draft_refs_, uint32_t(i), d[i].seq, d[i].seq.length);
    next.push_back(d[i].token);
    const uint32_t length = d[i].seq.length;
    if (other && !length) fail(DENSIL_INVALID, tr("draft arguments", "ドラフトの引数"));
    draft_from_.host[i] = Gpu::IN_SLOT | (other ? d[i].seq.global_blocks[(length - 1) / KV_BLOCK] : d[i].seq.state);
    for (size_t l = 0; other && l < draft_.size(); ++l) {
      const DraftLayer& y = draft_[l];
      const bool scaled = !y.local || !has(DENSIL_MODEL_GLOBAL_SCALING);
      fill_rope(draft_rope_.host + l * size_t(n) * draft_[0].stride, i, length, y.theta, y.hd, scaled && !rope_factors_.empty() ? rope_factors_.data() : nullptr, scaled ? c_.rope_scale : 1);
    }
  }
  for (int o = 0; o < most; ++o) {
    for (int i = 0; i < n; ++i) {
      const int length = int(d[i].seq.length);
      if (other) {
        b.token[i] = {i, length, length, 0};
      } else {
        b.token[i] = {i, length + o, length, o + 1};
        b.path[i][o] = uint8_t(o * n + i);  // 前の回の分は、そのまま残っている
        fill_rope(draft_rope_.host, i, uint32_t(length + o), dc_.rope_theta, rope_dims_, rope_factors_.empty() ? nullptr : rope_factors_.data());
      }
      cpu_embed(embed_mat_, int(next[size_t(i)]), nullptr, draft_h0_.host + i, n);
      for (int e = 0; other && e < D_; ++e) draft_h0_.host[size_t(e) * n + i] *= c_.embed_scale;
    }
    gpu_.begin_span();
    const Refs r = send(draft_refs_, uint32_t(n));
    // 2 回目からは、前の回の特徴が tmp_ にある
    if (!o) gpu_.gather(hid_, 1, other ? feats_ : states_, draft_from_.dev, n, tmp_);
    if (other) {
      assist_step(r, n);
      matmul(draft_head_, draft_head_at_, n, raw_);
      gpu_.logits(raw_, {V_, n, 1, 0, nullptr, {}}, logits_);
    } else {
      mtp_step(r, n, o);
      matmul(head_, head_at_, n, raw_);
      gpu_.logits(raw_, {V_, n, c_.logit_scale, c_.logit_softcap, nullptr, {}}, logits_);
    }
    gpu_.top_k(logits_, V_, n, K, sampler_, cand_ids_.dev, cand_values_.dev);
    gpu_.end_span();
    gpu_.signal();
    gpu_.wait();
    bool more = false;
    for (int i = 0; i < n; ++i) {
      const uint32_t* c = cand_ids_.host + size_t(i) * K;
      const float* v = cand_values_.host + size_t(i) * K;
      std::copy(c, c + K, ids + (size_t(i) * most + o) * K);
      std::copy(v, v + K, scores + (size_t(i) * most + o) * K);
      double z = 0;
      for (int k = 0; k < K; ++k) z += std::exp(double(v[k]) - v[0]);
      next[size_t(i)] = c[0];
      more |= (p[size_t(i)] /= z) >= d[i].least && d[i].seq.length + uint32_t(o) + 2 < c_.context;
    }
    if (!more) return o + 1;
  }
  return most;
}

void Engine::draft(const densil_draft* d, uint32_t n, uint32_t* ids, float* scores, uint32_t* depth) {
  std::lock_guard g(m_);
  check_idle();
  if (draft_.empty()) fail(DENSIL_INVALID, tr("there is no drafter", "ドラフターがありません"));
  if (n && (!d || !ids || !scores)) fail(DENSIL_INVALID, tr("draft arguments", "ドラフトの引数"));
  for (uint32_t i = 0; i < n; ++i) {
    check_seq(d[i].seq, d[i].seq.length);
    if (d[i].token >= c_.vocab) fail(DENSIL_INVALID, tr("a token outside the vocabulary", "語彙の範囲外のトークン"));
  }
  const auto start = Clock::now();
  const uint32_t most = std::min({c_.max_batch / dc_.block, c_.max_seqs, c_.max_picks}), rows = dc_.block - 1, K = dc_.top_k;
  // 何回かに分けるときは、いちばん浅いところまでを返す
  uint32_t deep = rows;
  for (uint32_t i = 0; i < n; i += most) {
    const int some = int(std::min(most, n - i));
    if (mtp() || assistant()) deep = std::min(deep, uint32_t(mtp_some(d + i, some, ids + size_t(i) * rows * K, scores + size_t(i) * rows * K)));
    else draft_some(d + i, some, ids + size_t(i) * rows * K, scores + size_t(i) * rows * K * K);
  }
  if (depth) *depth = deep;
  stats_.gpu_busy_ns += gpu_.take_busy_ns();
  stats_.drafts += n;
  stats_.draft_ns += ns(start, Clock::now());
}

void Engine::draft_some(const densil_draft* d, int n, uint32_t* ids, float* scores) {
  const int B = int(dc_.block), T = n * B, ff = int(dc_.d_ff), heads = int(dc_.n_head), K = int(dc_.top_k), R = int(dc_.rank);
  const int kernel = int(dc_.conv_kernel), group = int(dc_.conv_group), taps = kernel * (D_ / group);
  const float eps = dc_.norm_eps;
  Batch& b = draft_refs_.batch();
  for (int i = 0; i < n; ++i) {
    put_seq(draft_refs_, uint32_t(i), d[i].seq, d[i].seq.length);
    const int length = int(d[i].seq.length);
    for (int k = 0; k < B; ++k) {
      const int t = i * B + k;
      b.token[t] = {i, length + k, length, B};  // ブロックの中は、前後どちらも見る
      for (int o = 0; o < B; ++o) b.path[t][o] = uint8_t(i * B + o);
      fill_rope(draft_rope_.host, t, uint32_t(length + k), dc_.rope_theta, HEAD_DIM);
      if (t < 2 || !k) cpu_embed(embed_mat_, int(k ? dc_.mask_token : d[i].token), nullptr, h0_.host + t, T);
      else
        for (int e = 0; e < D_; ++e) h0_.host[size_t(e) * T + t] = h0_.host[size_t(e) * T + 1];
    }
  }
  gpu_.begin_span();
  const Refs r = send(draft_refs_, uint32_t(n));
  gpu_.copy_words(h0_.dev, h_, size_t(D_) * T);
  const auto conv = [&](const float* x, const float* base, int side, float* out, bool add) {
    gpu_.convolve(x, dyn_ + size_t(side) * taps * T, base + size_t(side) * kernel * D_, kernel, group, B, D_, T, out, add);
  };
  for (int l = 0; l < int(dc_.n_layer); ++l) {
    const DraftLayer& y = draft_[size_t(l)];
    const Gpu::Attn at{&draft_kv_, l, int(dc_.window), heads, eps, y.q_norm, y.k_norm, draft_rope_.dev, true};
    gpu_.normalize(h_, y.attn_norm, eps, D_, T, tmp_);
    gpu_.matmul_bf16(y.attn_conv, 2 * taps, D_, tmp_, T, dyn_);
    conv(tmp_, y.attn_base, 0, f_, false);
    gpu_.vec({.h = f_, .n = D_, .T = T}, x_, tmp_);
    matmul(y.attn.in, y.attn_at, T, qkvg_);
    gpu_.qkv(at, qkvg_, T, q_);
    gpu_.attend(at, r, q_, nullptr, T, att_);
    gpu_.vec({.h = att_, .n = heads * HEAD_DIM, .T = T}, x_, tmp_);
    matmul(y.attn.out, y.attn_at + y.attn.in.bytes, T, f_);
    conv(f_, y.attn_base, 1, h_, true);
    gpu_.normalize(h_, y.ffn_norm, eps, D_, T, tmp_);
    gpu_.matmul_bf16(y.ffn_conv, 2 * taps, D_, tmp_, T, dyn_);
    conv(tmp_, y.ffn_base, 0, f_, false);
    gpu_.vec({.h = f_, .n = D_, .T = T}, x_, tmp_);
    gpu_ffn_step(y.ffn, y.ffn_at, ff, T);
    conv(f_, y.ffn_base, 1, h_, true);
  }
  gpu_.normalize(h_, draft_norm_, eps, D_, T, tmp_);
  gpu_.matmul_bf16(selector_, R, D_, tmp_, T, gate_.dev);
  const int O = B - 1;
  std::vector<float> gate(static_cast<size_t>(R));
  std::vector<const uint16_t*> after(static_cast<size_t>(K));
  const auto row = [&](const HostMem& m, uint32_t id) { return reinterpret_cast<const uint16_t*>(m.data()) + size_t(id) * R; };
  for (int i = 0; i < n; ++i) {
    for (int o = 0; o < O; ++o) map_.host[o] = uint32_t(i * B + 1 + o);
    gpu_.vec({.h = tmp_, .n = D_, .T = T, .map = map_.dev, .outputs = O}, x_, nullptr);
    matmul(head_, head_at_, O, raw_);
    gpu_.logits(raw_, {V_, O, 1, 0, nullptr, {}}, logits_);
    gpu_.top_k(logits_, V_, O, K, sampler_, cand_ids_.dev, cand_values_.dev);
    gpu_.end_span();
    gpu_.signal();
    gpu_.wait();
    for (int o = 0; o < O; ++o) {
      const uint32_t* c = cand_ids_.host + size_t(o) * K;
      std::copy(c, c + K, ids + (size_t(i) * O + o) * K);
      for (int k = 0; k < R; ++k) gate[size_t(k)] = gate_.host[size_t(k) * T + i * B + 1 + o];
      for (int k = 0; k < K; ++k) after[size_t(k)] = row(selector_next_, c[k]);
      float* out = scores + (size_t(i) * O + o) * K * K;
      for (int p = 0; p < K; ++p) {
        if (p && !o) std::copy(out, out + K, out + size_t(p) * K);
        else cpu_pair_scores(row(selector_prev_, o ? c[p - K] : d[i].token), after.data(), K, gate.data(), R, cand_values_.host + size_t(o) * K, out + size_t(p) * K);
      }
    }
    if (i + 1 < n) gpu_.begin_span();
  }
}

// ---- 状態の取り出し ----

void Engine::set_igpu_share(float a, float b) {
  std::lock_guard g(m_);
  if (running_) fail(DENSIL_INVALID, tr("this cannot be changed during a step", "ステップの途中では変えられません"));
  if (a < 0 || b < 0) fixed_share_.reset();
  else fixed_share_ = {std::min(a, 1.f), std::min(b, 1.f)};
}

densil_info Engine::info() const {
  densil_info i{};
  const auto put = [](auto& dst, const std::string& s) { s.copy(dst, sizeof dst - 1); };
  put(i.gpu, gpu_.device().name);
  if (igpu_) put(i.igpu, igpu_->name());
  else put(i.note, igpu_note_);
  i.vram_used = vram_used_, i.vram_budget = c_.vram_budget;
  i.pinned_used = gpu_.pinned_used(), i.shared_used = ram_used_;
  i.pcie_peak = pcie_peak_;
  i.threads = uint32_t(pool_.size()), i.avx_vnni = vnni_;
  return i;
}
densil_stats Engine::stats() {
  std::lock_guard g(m_);
  densil_stats s = stats_;
  const uint32_t T = last_tokens_;
  for (int k = 0; k < 2; ++k) s.igpu_share[k] = !igpu_ ? 0 : fixed_share_ ? (*fixed_share_)[k] : recent_[std::bit_width(T - 1)][k];
  return s;
}
std::vector<densil_layer_time> Engine::timeline() {
  std::lock_guard g(m_);
  return last_times_;
}

}  // namespace densil

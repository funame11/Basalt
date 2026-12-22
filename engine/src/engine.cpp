#include "engine.hpp"

#include "cpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace basalt {
namespace {

std::vector<int> choose_cores(uint32_t n) {
  auto v = physical_cores();
  if (n && n < v.size()) v.resize(n);
  return v;
}

const basalt_config& checked(const basalt_config& c) {
  const auto need = [](bool ok, const char* what) {
    if (!ok) fail(BASALT_UNSUPPORTED, std::string("対応していないモデルか設定です: ") + what);
  };
  if (c.struct_size != sizeof(basalt_config)) fail(BASALT_INVALID, "basalt_config の大きさが違います");
  if (!cpu_supported()) fail(BASALT_UNSUPPORTED, "この CPU は AVX2、FMA、F16C に対応していません");
  need(c.n_layer && c.layers, "層数");
  need(c.d_model && c.d_model % 512 == 0 && c.d_ff && c.d_ff % 512 == 0, "隠れ層と FFN の大きさは 512 の倍数");
  need(c.head_dim == HEAD_DIM && c.n_kv_head && c.n_head % c.n_kv_head == 0, "ヘッドの大きさは 128");
  need(c.n_head / c.n_kv_head % 8 == 0 && c.n_head * HEAD_DIM % 512 == 0, "KV ヘッドあたりのヘッド数は 8 の倍数");
  need(c.vocab && c.vocab % 32 == 0, "語彙の大きさは 32 の倍数");
  need(c.context && c.max_batch && c.max_batch <= MAX_BATCH && c.max_outputs && c.max_outputs <= c.max_batch, "ステップの大きさ");
  for (uint32_t l = 0; l < c.n_layer; ++l) need(c.layers[l].place <= BASALT_PLACE_RAM, "層の担当");
  return c;
}

float next_share(float f, double cpu, double igpu) {
  const double r = f / igpu, c = (1 - f) / cpu;
  return float(std::clamp(f + .25 * (r / (r + c) - f), .05, .95));
}
// CPU が先に終われば、内蔵 GPU の終了時刻が分かる。逆の場合は CPU の時間を少し下回ると見なす。
double igpu_time(uint64_t begin, uint64_t cpu, uint64_t end) {
  return end - cpu > 3000 ? double(end - begin) : double(cpu - begin) * .93;
}

}  // namespace

Engine::GpuFfn Engine::gpu_ffn(uint8_t* p) const {
  return {Mat::at(p, 2 * FF_, D_), Mat::at(p + pages(Mat::bytes(2 * FF_, D_)), D_, FF_)};
}
Mat Engine::ram_ffn_part(const Layer& l, Kind k) const {
  const size_t n = pages(Mat::bytes(FF_, D_));
  if (k == FfnDown) return Mat::at(l.ram.data() + 2 * n, D_, FF_);
  return Mat::at(l.ram.data() + (k == FfnUp ? n : 0), FF_, D_);
}

Engine::Engine(const basalt_config& c)
    : c_(checked(c)), D_(int(c.d_model)), FF_(int(c.d_ff)), QD_(int(c.n_head * HEAD_DIM)), KD_(int(c.n_kv_head * HEAD_DIM)), V_(int(c.vocab)),
      vnni_(cpu_has_vnni()), pool_(choose_cores(c.threads)), layers_(c.n_layer) {
  const size_t T = c.max_batch, O = c.max_outputs, widest = size_t(std::max({D_, FF_, QD_})), groups = widest / GROUP;
  const size_t ffn_gpu = pages(Mat::bytes(2 * FF_, D_)) + pages(Mat::bytes(D_, FF_));
  const size_t ffn_ram = 2 * pages(Mat::bytes(FF_, D_)) + pages(Mat::bytes(D_, FF_));

  // 1. VRAM
  std::vector<uint8_t*> kv_mem;
  bool streams = false;
  for (uint32_t i = 0; i < c.n_layer; ++i) {
    Layer& l = layers_[i];
    l.place = c.layers[i].place;
    l.kv = Kv::shape(int(c.layers[i].window), int(c.context), int(T));
    gpu_.reserve(&l.kv.k, l.kv.bytes(int(c.n_kv_head)));
    gpu_.reserve(&l.kv.v, l.kv.bytes(int(c.n_kv_head)));
    if (const size_t n = l.kv.scale_bytes(int(c.n_kv_head))) {
      gpu_.reserve(&l.kv.k_scale, n);
      gpu_.reserve(&l.kv.v_scale, n);
    }
    gpu_.reserve(&l.qkvg_mem, Mat::bytes(2 * QD_ + 2 * KD_, D_));
    gpu_.reserve(&l.o_mem, Mat::bytes(D_, QD_));
    for (float** p : {&l.attn_norm, &l.attn_post, &l.ffn_norm, &l.ffn_post}) gpu_.reserve(p, size_t(D_) * 4);
    for (float** p : {&l.q_norm, &l.k_norm}) gpu_.reserve(p, HEAD_DIM * 4);
    if (l.place == BASALT_PLACE_RESIDENT) gpu_.reserve(&l.ffn, ffn_gpu);
    streams |= l.place == BASALT_PLACE_STREAMED;
  }
  if (streams)
    for (auto& r : ring_) gpu_.reserve(&r, ffn_gpu);
  gpu_.reserve(&head_mem_, Mat::bytes(V_, D_));
  gpu_.reserve(&out_norm_, size_t(D_) * 4);
  gpu_.reserve(&x_.q, widest * T);
  gpu_.reserve(&x_.sum, groups * T * 4);
  gpu_.reserve(&x_.scale, groups * T * 4);
  const std::pair<float**, size_t> floats[] = {{&h_, D_ * T}, {&tmp_, D_ * T}, {&f_, D_ * T}, {&qkvg_, size_t(2 * QD_ + 2 * KD_) * T},
                                               {&q_, QD_ * T}, {&att_, QD_ * T}, {&gu_, 2 * FF_ * T}, {&p_, FF_ * T}, {&raw_, V_ * O}, {&logits_, V_ * O}};
  for (const auto& [p, n] : floats) gpu_.reserve(p, n * 4);
  gpu_.reserve(&sampler_, Gpu::sampler_bytes(V_, int(O)));
  vram_used_ = gpu_.commit(c.vram_budget);
  for (Layer& l : layers_) {
    l.qkvg = Mat::at(l.qkvg_mem, 2 * QD_ + 2 * KD_, D_);
    l.o = Mat::at(l.o_mem, D_, QD_);
  }
  head_ = Mat::at(head_mem_, V_, D_);

  // 2. RAM。固定メモリは転送する層と、小さな受け渡し領域だけに使う
  embed_ = HostMem(Mat::bytes(V_, D_));
  bool any_ram = false;
  for (Layer& l : layers_) {
    if (l.place == BASALT_PLACE_STREAMED) l.ffn = gpu_.pinned(ffn_gpu, c.pinned_budget);
    if (l.place == BASALT_PLACE_RAM) l.ram = HostMem(ffn_ram), ram_used_ += l.ram.size(), any_ram = true;
  }
  ram_used_ += embed_.size();
  h0_ = gpu_.share<float>(D_ * T);
  y_ = gpu_.share<float>(D_ * T);
  // 後ろの 8 個は、CPU カーネルがまとめて読むための余白
  q1_ = gpu_.share<int8_t>(D_ * T);
  sum1_ = gpu_.share<float>(D_ / GROUP * T + 8);
  scale1_ = gpu_.share<float>(D_ / GROUP * T + 8);
  map_ = gpu_.share<uint32_t>(O);
  mask_ = gpu_.share<uint32_t>(size_t(V_) / 32);
  out_ = gpu_.share<basalt_output>(O);
  for (uint32_t i = 0; i < c.n_layer; ++i) {
    const double theta = c.layers[i].rope_theta;
    if (theta <= 0) continue;
    const auto at = std::find(thetas_.begin(), thetas_.end(), theta);
    layers_[i].rope = int(at - thetas_.begin());
    if (at != thetas_.end()) continue;
    thetas_.push_back(theta);
    rope_.push_back(gpu_.share<float>(T * HEAD_DIM));
  }
  if (any_ram) {
    g_ = HostMem(FF_ * T * 4), u_ = HostMem(FF_ * T * 4), act_ = HostMem(FF_ * T * 4);
    q2_ = HostMem(FF_ * T), sum2_ = HostMem((FF_ / GROUP * T + 8) * 4), scale2_ = HostMem((FF_ / GROUP * T + 8) * 4);
  }

  // 3. 内蔵 GPU。使えなければ CPU だけで続ける
  if (!c.use_igpu) igpu_note_ = "設定で無効";
  else if (!any_ram) igpu_note_ = "RAM 側の層がない";
  else igpu_ = Igpu::open(widest, igpu_note_);
  if (igpu_) {
    try {
      const auto id = [&](const HostMem& m) { return igpu_->share(m.data(), m.size()); };
      ids_ = {igpu_->share(q1_.host, D_ * T), igpu_->share(sum1_.host, (D_ / GROUP * T + 8) * 4), igpu_->share(scale1_.host, (D_ / GROUP * T + 8) * 4),
              id(g_), id(u_), id(q2_), id(sum2_), id(scale2_), igpu_->share(y_.host, D_ * T * 4)};
      for (Layer& l : layers_)
        if (l.place == BASALT_PLACE_RAM) l.ram_id = id(l.ram);
    } catch (const Error& e) {
      igpu_note_ = e.what;
      igpu_.reset();
    }
  }
  for (auto& s : share_) s[0] = s[1] = .5f;
  c_.layers = nullptr;  // 呼び出し側の領域は、この後は使わない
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

std::pair<int, int> Engine::shape(const basalt_tensor& t) const {
  switch (t.kind) {
    case TokenEmbd:
    case Output: return {V_, D_};
    case AttnQ:
    case AttnGate: return {QD_, D_};
    case AttnK:
    case AttnV: return {KD_, D_};
    case AttnOutput: return {D_, QD_};
    case AttnQNorm:
    case AttnKNorm: return {1, HEAD_DIM};
    case FfnGate:
    case FfnUp: return {FF_, D_};
    case FfnDown: return {D_, FF_};
    default: return {1, D_};
  }
}

void* Engine::tensor_begin(const basalt_tensor& t) {
  if (ready_ || open_) fail(BASALT_INVALID, "重みを渡す順序が違います");
  if (t.kind >= KindCount) fail(BASALT_INVALID, "テンソルの種類");
  const bool per_layer = t.kind >= AttnNorm;
  if (per_layer ? t.layer >= c_.n_layer : t.layer != BASALT_NO_LAYER) fail(BASALT_INVALID, "テンソルの層番号");
  const auto [rows, cols] = shape(t);
  if (int(t.rows) != rows || int(t.cols) != cols) fail(BASALT_INVALID, "テンソル " + std::to_string(t.kind) + " の寸法");
  const bool vector = rows == 1;
  if (t.encoding != (vector ? BASALT_ENC_F32 : BASALT_ENC_INT4_GROUP)) fail(BASALT_UNSUPPORTED, "テンソル " + std::to_string(t.kind) + " の形式");
  if (t.bytes != (vector ? size_t(cols) * 4 : Mat::bytes(rows, cols))) fail(BASALT_INVALID, "テンソルの大きさ");
  if (loaded_.contains({t.layer, t.kind})) fail(BASALT_INVALID, "同じテンソルを 2 度渡しています");
  const bool ffn = t.kind == FfnGate || t.kind == FfnUp || t.kind == FfnDown;
  if (t.kind == TokenEmbd) {
    dst_ = embed_.data();
  } else if (ffn && layers_[t.layer].place == BASALT_PLACE_RAM) {
    dst_ = ram_ffn_part(layers_[t.layer], Kind(t.kind)).codes;
  } else {
    if (staging_.size() < t.bytes) staging_ = HostMem(t.bytes);
    dst_ = staging_.data();
  }
  open_ = t;
  return dst_;
}

void Engine::tensor_commit() {
  if (!open_) fail(BASALT_INVALID, "書き込み中のテンソルがありません");
  const basalt_tensor t = *open_;
  open_.reset();
  if (dst_ == staging_.data()) {
    const Mat src = Mat::at(dst_, int(t.rows), int(t.cols));
    const auto vec = [&](float* p) { gpu_.upload(p, dst_, t.bytes); };
    const auto mat = [&](const Mat& m, int at) { gpu_.upload_matrix(src, m, at, pool_); };
    if (t.kind == Output) mat(head_, 0);
    else if (t.kind == OutputNorm) vec(out_norm_);
    else {
      Layer& l = layers_[t.layer];
      const auto ffn = [&](bool down, int at) {
        const GpuFfn f = gpu_ffn(l.ffn);
        const Mat& m = down ? f.down : f.gate_up;
        if (l.place == BASALT_PLACE_RESIDENT) mat(m, at);
        else pool_.each(src.rows, 32, [&](int a, int b) { to_gpu_layout(src, a, b, m, at); });
      };
      switch (t.kind) {
        case AttnQ: mat(l.qkvg, 0); break;
        case AttnK: mat(l.qkvg, QD_); break;
        case AttnV: mat(l.qkvg, QD_ + KD_); break;
        case AttnGate: mat(l.qkvg, QD_ + 2 * KD_); break;
        case AttnOutput: mat(l.o, 0); break;
        case AttnNorm: vec(l.attn_norm); break;
        case AttnQNorm: vec(l.q_norm); break;
        case AttnKNorm: vec(l.k_norm); break;
        case AttnPostNorm: vec(l.attn_post); break;
        case FfnNorm: vec(l.ffn_norm); break;
        case FfnPostNorm: vec(l.ffn_post); break;
        case FfnGate: ffn(false, 0); break;
        case FfnUp: ffn(false, FF_); break;
        case FfnDown: ffn(true, 0); break;
        default: fail(BASALT_INVALID, "テンソルの種類");
      }
    }
  }
  loaded_.insert({t.layer, t.kind});
}

void Engine::ready() {
  if (ready_ || open_) fail(BASALT_INVALID, "重みを渡す順序が違います");
  const size_t need = 3 + size_t(c_.n_layer) * (KindCount - AttnNorm);
  if (loaded_.size() != need) fail(BASALT_INVALID, "重みがそろっていません(" + std::to_string(loaded_.size()) + " / " + std::to_string(need) + ")");
  staging_ = HostMem();
  pcie_peak_ = gpu_.measure_pcie(gu_, size_t(2 * FF_) * c_.max_batch * 4);
  std::vector<const uint8_t*> stream;
  for (const Layer& l : layers_)
    if (l.place == BASALT_PLACE_STREAMED) stream.push_back(l.ffn);
  if (!stream.empty()) gpu_.stream_start(std::move(stream), ring_, pages(Mat::bytes(2 * FF_, D_)) + pages(Mat::bytes(D_, FF_)));
  thread_ = std::thread([this] { loop(); });
  ready_ = true;
}

// ---- 投入と完了 ----

void Engine::check_alive() const {
  if (dead_) throw *dead_;
  if (!ready_) fail(BASALT_INVALID, "重みを読み込んでいません");
}

uint64_t Engine::submit(const basalt_step& s) {
  std::lock_guard g(m_);
  check_alive();
  if (running_) fail(BASALT_INVALID, "前のステップが終わっていません");
  if (!s.n_tokens || s.n_tokens > c_.max_batch || !s.tokens) fail(BASALT_INVALID, "トークン数");
  if (s.n_outputs > c_.max_outputs || (s.n_outputs && !s.outputs)) fail(BASALT_INVALID, "出力の数");
  if (s.position > length_ || s.position + uint64_t(s.n_tokens) > c_.context) fail(BASALT_INVALID, "トークンの位置");
  for (const Layer& l : layers_)
    // 循環バッファが一周したあとは、max_batch 個より前に戻れない
    if (l.kv.window && s.position && length_ > uint32_t(l.kv.cap) && length_ - s.position > c_.max_batch) fail(BASALT_INVALID, "KV に残っていない位置へは戻れません");
  Job j;
  j.tokens.assign(s.tokens, s.tokens + s.n_tokens);
  if (s.n_outputs) j.outputs.assign(s.outputs, s.outputs + s.n_outputs);
  for (uint32_t t : j.tokens)
    if (t >= c_.vocab) fail(BASALT_INVALID, "語彙の範囲外のトークン");
  for (size_t i = 0; i < j.outputs.size(); ++i)
    if (j.outputs[i] >= s.n_tokens || (i && j.outputs[i] <= j.outputs[i - 1])) fail(BASALT_INVALID, "出力の位置");
  const auto& p = s.sampling;
  if (!(p.temperature >= 0 && std::isfinite(p.temperature) && p.top_p > 0 && p.top_p <= 1 && p.min_p >= 0 && p.min_p <= 1)) fail(BASALT_INVALID, "サンプリング設定");
  j.position = s.position, j.flags = s.flags, j.sampling = p;
  length_ = s.position + s.n_tokens;
  masked_ = false;
  error_.reset();
  job_ = std::move(j);
  running_ = true;
  cv_.notify_all();
  return ++ticket_;
}

void Engine::mask(uint64_t ticket, const uint32_t* bits, uint32_t words) {
  std::lock_guard g(m_);
  check_alive();
  if (!running_ || ticket != ticket_ || masked_) fail(BASALT_INVALID, "マスクを渡す順序が違います");
  if (!bits || words != (c_.vocab + 31) / 32) fail(BASALT_INVALID, "マスクの長さ");
  std::memcpy(mask_.host, bits, size_t(words) * 4);
  masked_ = true;
  cv_.notify_all();
}

void Engine::wait(uint64_t ticket, basalt_output* out, float* logits) {
  std::unique_lock g(m_);
  if (!running_ || ticket != ticket_) {
    check_alive();
    fail(BASALT_INVALID, "投入していないステップです");
  }
  cv_.wait(g, [&] { return !job_; });
  running_ = false;
  if (error_) throw *error_;
  const size_t n = last_outputs_;
  if (n && out) std::memcpy(out, out_.host, n * sizeof *out);
  if (logits) {
    if (host_logits_.size() < n * V_) fail(BASALT_INVALID, "ロジットを求めていません");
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
      error = Error{BASALT_DEVICE, e.what()};
    }
    pool_.awake(false);
    g.lock();
    error_ = error;
    if (error && error->status == BASALT_DEVICE) dead_ = error;
    if (error) length_ = 0;
    last_outputs_ = j.outputs.size();
    job_.reset();
    cv_.notify_all();
  }
}

// ---- 1 ステップ ----

void Engine::step(const Job& j) {
  const auto start = Clock::now();
  const int T = int(j.tokens.size()), p0 = int(j.position), kvh = int(c_.n_kv_head), heads = int(c_.n_head);
  const Mat embed = Mat::at(embed_.data(), V_, D_);
  pool_.each(T, 1, [&](int t, int) { cpu_embed(embed, int(j.tokens[t]), c_.norm_eps, h0_.host + t, T); });
  for (size_t i = 0; i < thetas_.size(); ++i)
    for (int t = 0; t < T; ++t)
      for (int k = 0; k < HEAD_DIM / 2; ++k) {
        const double a = (p0 + t) * std::pow(thetas_[i], -2.0 * k / HEAD_DIM);
        float* r = rope_[i].host + t * HEAD_DIM + k * 2;
        r[0] = float(std::cos(a)), r[1] = float(std::sin(a));
      }
  basalt_stats s{};
  times_.clear();
  step_wait_ns_ = step_ram_ns_ = step_igpu_bytes_ = 0;
  gpu_.begin_span();
  gpu_.copy_words(h0_.dev, h_, size_t(D_) * T);
  Gpu::Vec v{.post_eps = c_.post_norm_eps, .h = h_, .eps = c_.norm_eps, .n = D_, .T = T};
  for (uint32_t i = 0; i < c_.n_layer; ++i) {
    Layer& l = layers_[i];
    v.norm = l.attn_norm;
    gpu_.vec(v, x_, tmp_);
    gpu_.matmul(l.qkvg, x_, T, qkvg_);
    gpu_.qkv(qkvg_, l.q_norm, l.k_norm, c_.norm_eps, l.rope < 0 ? nullptr : rope_[l.rope].dev, l.kv, heads, kvh, p0, T, q_);
    gpu_.attend(q_, l.kv, qkvg_ + size_t(QD_ + 2 * KD_) * T, heads, kvh, p0, T, att_);
    gpu_.vec({.h = att_, .n = QD_, .T = T}, x_, tmp_);
    gpu_.matmul(l.o, x_, T, f_);
    v.add = f_, v.post = l.attn_post, v.norm = l.ffn_norm;
    gpu_.vec(v, x_, tmp_);
    const size_t bytes = Mat::bytes(2 * FF_, D_) + Mat::bytes(D_, FF_);
    switch (l.place) {
      case BASALT_PLACE_RESIDENT:
        gpu_ffn_step(gpu_ffn(l.ffn), T);
        s.resident_bytes += bytes;
        break;
      case BASALT_PLACE_STREAMED:
        gpu_.end_span();
        {
          auto* w = const_cast<uint8_t*>(gpu_.stream_acquire());
          gpu_.begin_span();
          gpu_ffn_step(gpu_ffn(w), T);
        }
        gpu_.stream_release();
        s.streamed_bytes += bytes;
        break;
      default:
        gpu_.copy_words(x_.q, q1_.dev, size_t(D_) * T / 4);
        gpu_.copy_words(x_.sum, sum1_.dev, size_t(D_ / GROUP) * T);
        gpu_.copy_words(x_.scale, scale1_.dev, size_t(D_ / GROUP) * T);
        gpu_.end_span();
        gpu_.signal();
        ram_ffn_step(l, i, T, start);
        s.ram_bytes += bytes;
        gpu_.begin_span();
    }
    v.add = l.place == BASALT_PLACE_RAM ? y_.dev : f_;
    v.post = l.ffn_post;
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

void Engine::gpu_ffn_step(const GpuFfn& f, int T) {
  gpu_.matmul(f.gate_up, x_, T, gu_);
  gpu_.swiglu(gu_, p_, FF_, T);
  gpu_.vec({.h = p_, .n = FF_, .T = T}, x_, tmp_);
  gpu_.matmul(f.down, x_, T, f_);
}

// CPU が上の行、内蔵 GPU が下の行を計算する。活性化関数と INT8 化はすべて CPU が行う。
void Engine::ram_ffn_step(Layer& l, uint32_t index, int T, Clock::time_point start) {
  const auto now = [&] { return ns(start, Clock::now()); };
  const uint64_t called = now();
  gpu_.wait();
  basalt_layer_time time{index, 0, now(), 0, 0, 0};
  step_wait_ns_ += time.begin - called;

  auto* const g = reinterpret_cast<float*>(g_.data());
  auto* const u = reinterpret_cast<float*>(u_.data());
  auto* const p = reinterpret_cast<float*>(act_.data());
  const Mat gate = ram_ffn_part(l, FfnGate), up = ram_ffn_part(l, FfnUp), down = ram_ffn_part(l, FfnDown);
  const auto offset = [&](const Mat& m) { return size_t(m.codes - l.ram.data()); };
  float* share = share_[std::bit_width(unsigned(T) - 1)];
  // CPU が受け持つ行数。内蔵 GPU の行は 64 の倍数にする
  const auto split = [&](int rows, int k) {
    if (!igpu_) return rows;
    const float f = fixed_share_ ? (*fixed_share_)[k] : share[k];
    return std::clamp(int(float(rows) * (1 - f)) / 64 * 64, 0, rows);
  };
  const auto act = [&](int a, int b) { cpu_swiglu(size_t(b - a) * T, g + size_t(a) * T, u + size_t(a) * T, p + size_t(a) * T); };
  // 投入済みの計算を待ち、次の割合を決める
  const auto join = [&](int k, int rows, int mine, uint64_t begin) {
    const uint64_t cpu = now();
    if (mine < rows) igpu_->wait();
    const uint64_t end = now();
    if (mine < rows && mine > 0 && !fixed_share_) share[k] = next_share(share[k], double(cpu - begin), igpu_time(begin, cpu, end));
    time.cpu_done = cpu, time.igpu_done = mine < rows ? end : 0;
    return end;
  };

  // 1. gate と up
  const Act x1{q1_.host, sum1_.host, scale1_.host};
  int mine = split(FF_, 0);
  if (mine < FF_)
    igpu_->submit({ids_.q1, ids_.sum1, ids_.scale1, D_ / GROUP, T}, {{l.ram_id, offset(gate), FF_, mine, ids_.g}, {l.ram_id, offset(up), FF_, mine, ids_.u}});
  step_igpu_bytes_ += 2 * Mat::bytes(FF_ - mine, D_);
  pool_.each(mine, 32, [&](int a, int b) {
    cpu_matmul(gate, a, b, T, x1, g, vnni_);
    cpu_matmul(up, a, b, T, x1, u, vnni_);
    act(a, b);
  });
  join(0, FF_, mine, time.begin);

  // 2. 活性化関数と INT8 化
  const Act x2{reinterpret_cast<int8_t*>(q2_.data()), reinterpret_cast<float*>(sum2_.data()), reinterpret_cast<float*>(scale2_.data())};
  if (mine < FF_) pool_.each((FF_ - mine) / 64, 4, [&](int a, int b) { act(mine + a * 64, mine + b * 64); });
  pool_.each(FF_ / GROUP, 2, [&](int a, int b) { cpu_quantize(a, b, T, p, x2); });

  // 3. down
  const uint64_t third = now();
  mine = split(D_, 1);
  if (mine < D_) igpu_->submit({ids_.q2, ids_.sum2, ids_.scale2, FF_ / GROUP, T}, {{l.ram_id, offset(down), D_, mine, ids_.y}});
  step_igpu_bytes_ += Mat::bytes(D_ - mine, FF_);
  pool_.each(mine, 16, [&](int a, int b) { cpu_matmul(down, a, b, T, x2, y_.host, vnni_); });
  time.end = join(1, D_, mine, third);
  step_ram_ns_ += time.end - time.begin;
  times_.push_back(time);
}

void Engine::finish(const Job& j, const Gpu::Vec& last) {
  Gpu::Vec v = last;
  const int O = int(j.outputs.size());
  v.norm = out_norm_, v.map = map_.dev, v.outputs = O;
  std::copy(j.outputs.begin(), j.outputs.end(), map_.host);
  gpu_.vec(v, x_, tmp_);
  if (O) {
    gpu_.matmul(head_, x_, O, raw_);
    const Gpu::Head h{V_, O, c_.logit_scale, c_.logit_softcap, j.flags & BASALT_STEP_MASK ? mask_.dev : nullptr, j.sampling, j.position, map_.host};
    gpu_.logits(raw_, h, logits_);
    if (h.mask) {
      gpu_.signal();  // マスクを待つ間に、ここまでの計算を進める
      std::unique_lock g(m_);
      cv_.wait(g, [&] { return masked_ || stop_; });
      if (!masked_) fail(BASALT_INVALID, "マスクが渡されないまま終了しました");
    }
    gpu_.sample(h, logits_, sampler_, out_.dev);
  }
  gpu_.end_span();
  gpu_.signal();
  gpu_.wait();
  for (int o = 0; o < O; ++o)
    if (out_.host[o].token == ~0u) fail(BASALT_INVALID, "選べるトークンがないマスクです");
  host_logits_.clear();
  if (O && j.flags & BASALT_STEP_LOGITS) {
    host_logits_.resize(size_t(O) * V_);
    gpu_.download(host_logits_.data(), logits_, host_logits_.size() * 4);
  }
}

// ---- 状態の取り出し ----

void Engine::set_igpu_share(float a, float b) {
  std::lock_guard g(m_);
  if (running_) fail(BASALT_INVALID, "ステップの途中では変えられません");
  if (a < 0 || b < 0) fixed_share_.reset();
  else fixed_share_ = {std::min(a, 1.f), std::min(b, 1.f)};
}

basalt_info Engine::info() const {
  basalt_info i{};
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
basalt_stats Engine::stats() {
  std::lock_guard g(m_);
  basalt_stats s = stats_;
  const uint32_t T = last_tokens_;
  for (int k = 0; k < 2; ++k) s.igpu_share[k] = !igpu_ ? 0 : fixed_share_ ? (*fixed_share_)[k] : share_[std::bit_width(T - 1)][k];
  return s;
}
std::vector<basalt_layer_time> Engine::timeline() {
  std::lock_guard g(m_);
  return last_times_;
}

}  // namespace basalt

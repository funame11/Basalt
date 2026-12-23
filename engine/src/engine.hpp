#pragma once
#include "common.hpp"
#include "gpu.hpp"
#include "host.hpp"
#include "igpu.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <vector>

namespace densil {

// densil_core::TensorKind と同じ番号。
enum Kind : uint32_t {
  TokenEmbd, OutputNorm, Output, AttnNorm, AttnQ, AttnK, AttnV, AttnGate, AttnOutput, AttnQNorm, AttnKNorm, AttnPostNorm,
  FfnNorm, FfnGate, FfnUp, FfnDown, FfnPostNorm, KindCount,
  // ドラフターだけにあるもの
  FeatureProj = KindCount, FeatureNorm, SelectorHidden, SelectorPrev, SelectorNext, AttnConvBase, AttnConvProj, FfnConvBase, FfnConvProj, DraftKindCount,
  // 線形 Attention の層だけにあるもの
  LinearIn = DENSIL_KIND_LINEAR_IN, LinearCtl, LinearConv, LinearDecay, LinearBias, LinearNorm, LinearOut, AllKinds
};

class Engine {
 public:
  explicit Engine(const densil_config& c);
  ~Engine();

  void* tensor_begin(const densil_tensor& t);
  void tensor_commit();
  void ready();

  uint64_t submit(const densil_step& s);
  void mask(uint64_t ticket, const uint32_t* bits, uint32_t words);
  void cancel(uint64_t ticket);
  void wait(uint64_t ticket, densil_output* out, float* logits);
  void commit(uint64_t ticket, const densil_commit* commits, uint32_t n);
  void draft(const densil_draft* d, uint32_t n, uint32_t* ids, float* scores);
  void kv_copy(const uint32_t* global_pairs, uint32_t n_global, const uint32_t* local_pairs, uint32_t n_local);
  void state_copy(const uint32_t* pairs, uint32_t n);

  void set_places(const uint32_t* places, uint32_t n);
  void set_igpu_share(float gate_up, float down);
  densil_info info() const;
  densil_stats stats();
  std::vector<densil_layer_time> timeline();

 private:
  struct Layer {
    uint32_t place = 0, copies = 0, attn_place = 0;
    int rope = -1;  // 余弦と正弦の表の番号。-1 は RoPE なし
    int window = 0;
    bool linear = false;
    int kv = 0;     // 同じ種類の層の中での番号。線形なら states_、window があれば local_、なければ global_
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *attn_post = nullptr, *ffn_norm = nullptr, *ffn_post = nullptr;
    // GPU 用の並び。常駐なら VRAM、転送なら固定メモリ
    uint8_t *attn = nullptr;
    uint8_t *vram = nullptr, *pinned = nullptr;  // FFN
    HostMem ram;                                 // FFN。CPU 用の並び
    int ram_id = -1;
    Mat weights[KindCount]{};  // DENSIL_MODEL_BLOCK_WEIGHTS のときの行列
    // 線形 Attention
    uint8_t* ctl = nullptr;
    float *conv = nullptr, *decay = nullptr, *bias = nullptr, *norm = nullptr;
  };
  struct DraftLayer {
    uint8_t *attn = nullptr, *ffn = nullptr, *attn_conv = nullptr, *ffn_conv = nullptr;
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *ffn_norm = nullptr, *attn_base = nullptr, *ffn_base = nullptr;
  };
  // 同じ入力を使う gate と up は、GPU では 1 つの行列にまとめる。Attention の Q、K、V、ゲートも同じ
  struct GpuFfn {
    Mat gate_up, down;
  };
  struct GpuAttn {
    Mat in, out;
  };
  static GpuFfn gpu_ffn(uint8_t* p, int d, int ff, Enc e);
  GpuFfn gpu_ffn(uint8_t* p) const { return gpu_ffn(p, D_, FF_, enc_); }
  GpuAttn gpu_attn(uint8_t* p, bool linear) const;
  GpuAttn draft_attn(uint8_t* p) const;
  Mat ram_ffn_part(const Layer& l, Kind k) const;
  struct Job {
    std::vector<uint32_t> tokens, seqs, parents, positions, picks;
    uint32_t flags = 0, masks = 0;
  };
  // CPU で書いた Batch と表を、GPU へ写して使うための領域
  struct RefBuf {
    Shared<uint32_t> host;
    uint32_t* dev = nullptr;
    Batch& batch() const { return *reinterpret_cast<Batch*>(host.host); }
  };

  void loop();
  void step(const Job& j);
  void gpu_ffn_step(const GpuFfn& f, int ff, int T);
  void ram_ffn_step(Layer& l, uint32_t index, int T, Clock::time_point start);
  void finish(const Job& j, const Gpu::Vec& last);
  void check_alive() const;
  void check_idle() const;
  void check_seq(const densil_seq& s, uint32_t length) const;
  // 系列の表を buf に書く
  void put_seq(const RefBuf& buf, uint32_t i, const densil_seq& s, uint32_t length) const;
  Refs send(const RefBuf& buf, uint32_t n_seqs);
  // dims 要素を回す表の、t 番目のトークンの分。factors があれば、周波数をその値で割る
  static void fill_rope(float* out, int t, uint32_t position, double theta, int dims, const float* factors = nullptr);
  void move_state(uint32_t from, uint32_t to);
  bool has(uint32_t feature) const { return c_.features & feature; }
  bool has_kind(uint32_t kind, bool linear) const;
  std::pair<int, int> shape(const densil_tensor& t) const;
  void commit_draft(const Refs& r, const uint32_t* src, int n);
  void draft_some(const densil_draft* d, int n, uint32_t* ids, float* scores);
  void start_stream();
  size_t ffn_bytes() const;
  size_t attn_bytes(bool linear) const;

  densil_config c_;
  int D_, FF_, HD_, QD_, KD_, V_, rope_dims_;
  int LC_, LV_;  // 線形 Attention の、畳み込みのチャンネルと、V の幅
  Enc enc_, denc_ = Enc::Int4;  // 層の行列の形式。denc_ はドラフターのもの
  bool vnni_;
  Pool pool_;
  Gpu gpu_;
  std::vector<Layer> layers_;
  // ドラフター。層がなければ使わない
  densil_draft_config dc_{};
  std::vector<uint32_t> targets_;
  std::vector<DraftLayer> draft_;

  // --- 読み込み ---
  std::set<std::array<uint32_t, 3>> loaded_;
  std::optional<densil_tensor> open_;
  HostMem staging_;
  void* dst_ = nullptr;
  bool ready_ = false;

  // --- VRAM ---
  size_t vram_used_ = 0, ram_used_ = 0;
  Act x_{};
  float *ctl_ = nullptr, *h_, *tmp_, *qkvg_, *q_, *att_, *f_, *gu_, *p_, *raw_, *logits_, *out_norm_;
  uint8_t *head_mem_, *sampler_, *ring_[2]{};
  size_t ring_bytes_ = 0;
  Mat embed_mat_{};
  std::vector<float> rope_factors_;
  Mat head_{};
  KvPool global_, local_, draft_kv_;
  StatePool states_;
  std::vector<HostMem> saved_;  // RAM に置く状態。使い始めるまで空
  // 中間特徴 [層 * D][T]、畳み込みの係数、特徴をまとめる行列、候補を絞る行列
  float *feat_ = nullptr, *dyn_ = nullptr, *feat_norm_ = nullptr, *draft_norm_ = nullptr;
  uint8_t *feat_mem_ = nullptr, *selector_ = nullptr;

  // --- CPU とやり取りする領域 ---
  HostMem embed_;
  Shared<float> h0_, y_, sum1_, scale1_;
  Shared<int8_t> q1_;
  Shared<int> sub1_;
  std::vector<double> thetas_;
  std::vector<Shared<float>> rope_;
  Shared<uint32_t> map_, mask_;
  Shared<Draw> draws_;
  Shared<densil_output> out_;
  RefBuf step_refs_, commit_refs_, draft_refs_;
  int stride_ = 0;  // 表の 1 系列分の長さ
  Shared<uint32_t> commit_src_, commit_order_, cand_ids_;
  Shared<float> commit_rope_, draft_rope_, cand_values_, gate_;
  HostMem selector_prev_, selector_next_;
  HostMem g_, u_, act_, q2_, sum2_, scale2_, sub2_;
  std::vector<float> host_logits_;

  // --- 内蔵 GPU ---
  std::unique_ptr<Igpu> igpu_;
  std::string igpu_note_;
  struct Ids {
    int q1, sum1, scale1, g, u, q2, sum2, scale2, y;
  } ids_{};
  // 内蔵 GPU が受け持つ行の割合。トークン数の桁ごとに、gate と up、down
  float share_[7][2];
  std::optional<std::array<float, 2>> fixed_share_;

  double pcie_peak_ = 0;

  // --- 投入と完了 ---
  std::mutex m_;
  std::condition_variable cv_;
  std::optional<Job> job_;
  bool running_ = false, stop_ = false, masked_ = false;
  std::atomic<bool> cancel_{false};
  uint64_t ticket_ = 0;
  uint32_t last_tokens_ = 1;
  Job last_;              // 直前に終わったステップ
  bool committable_ = false;
  uint64_t step_wait_ns_ = 0, step_ram_ns_ = 0, step_igpu_bytes_ = 0;  // 実行中のステップの分
  std::optional<Error> error_, dead_;
  densil_stats stats_{};
  std::vector<densil_layer_time> times_, last_times_;
  std::thread thread_;
};

}  // namespace densil

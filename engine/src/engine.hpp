#pragma once
#include "common.hpp"
#include "gpu.hpp"
#include "host.hpp"
#include "igpu.hpp"

#include <array>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <vector>

namespace basalt {

// basalt_core::TensorKind と同じ番号。
enum Kind : uint32_t {
  TokenEmbd, OutputNorm, Output, AttnNorm, AttnQ, AttnK, AttnV, AttnGate, AttnOutput, AttnQNorm, AttnKNorm, AttnPostNorm,
  FfnNorm, FfnGate, FfnUp, FfnDown, FfnPostNorm, KindCount
};

class Engine {
 public:
  explicit Engine(const basalt_config& c);
  ~Engine();

  void* tensor_begin(const basalt_tensor& t);
  void tensor_commit();
  void ready();

  uint64_t submit(const basalt_step& s);
  void mask(uint64_t ticket, const uint32_t* bits, uint32_t words);
  void wait(uint64_t ticket, basalt_output* out, float* logits);

  void set_igpu_share(float gate_up, float down);
  basalt_info info() const;
  basalt_stats stats();
  std::vector<basalt_layer_time> timeline();

 private:
  struct Layer {
    uint32_t place = 0;
    int rope = -1;  // 余弦と正弦の表の番号。-1 は RoPE なし
    Kv kv;
    uint8_t *qkvg_mem = nullptr, *o_mem = nullptr;
    Mat qkvg{}, o{};
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *attn_post = nullptr, *ffn_norm = nullptr, *ffn_post = nullptr;
    uint8_t* ffn = nullptr;  // Resident は VRAM、Streamed は固定メモリ。どちらも GPU 用の並び
    HostMem ram;             // Ram は CPU 用の並び
    int ram_id = -1;
  };
  // 同じ入力を使う gate と up は、GPU では 1 つの行列にまとめる
  struct GpuFfn {
    Mat gate_up, down;
  };
  GpuFfn gpu_ffn(uint8_t* p) const;
  Mat ram_ffn_part(const Layer& l, Kind k) const;
  struct Job {
    std::vector<uint32_t> tokens, outputs;
    uint32_t position = 0, flags = 0;
    basalt_sampling sampling{};
  };

  void loop();
  void step(const Job& j);
  void gpu_ffn_step(const GpuFfn& f, int T);
  void ram_ffn_step(Layer& l, uint32_t index, int T, Clock::time_point start);
  void finish(const Job& j, const Gpu::Vec& last);
  void check_alive() const;
  std::pair<int, int> shape(const basalt_tensor& t) const;

  basalt_config c_;
  int D_, FF_, QD_, KD_, V_;
  bool vnni_;
  Pool pool_;
  Gpu gpu_;
  std::vector<Layer> layers_;

  // --- 読み込み ---
  std::set<std::pair<uint32_t, uint32_t>> loaded_;
  std::optional<basalt_tensor> open_;
  HostMem staging_;
  void* dst_ = nullptr;
  bool ready_ = false;

  // --- VRAM ---
  size_t vram_used_ = 0, ram_used_ = 0;
  Act x_{};
  float *h_, *tmp_, *qkvg_, *q_, *att_, *f_, *gu_, *p_, *raw_, *logits_, *out_norm_;
  uint8_t *head_mem_, *sampler_, *ring_[2]{};
  Mat head_{};

  // --- CPU とやり取りする領域 ---
  HostMem embed_;
  Shared<float> h0_, y_, sum1_, scale1_;
  Shared<int8_t> q1_;
  std::vector<double> thetas_;
  std::vector<Shared<float>> rope_;
  Shared<uint32_t> map_, mask_;
  Shared<basalt_output> out_;
  HostMem g_, u_, act_, q2_, sum2_, scale2_;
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
  uint64_t ticket_ = 0;
  uint32_t length_ = 0, last_tokens_ = 1;
  size_t last_outputs_ = 0;
  uint64_t step_wait_ns_ = 0, step_ram_ns_ = 0, step_igpu_bytes_ = 0;  // 実行中のステップの分
  std::optional<Error> error_, dead_;
  basalt_stats stats_{};
  std::vector<basalt_layer_time> times_, last_times_;
  std::thread thread_;
};

}  // namespace basalt

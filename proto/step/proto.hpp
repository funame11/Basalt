#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// Muse Glimmer 1.5 30B の寸法。試作なので固定する。
constexpr int N_LAYER = 52, D = 6656, FF = 19968, HEADS = 32, KV_HEADS = 2, HD = 128, QD = HEADS * HD, KD = KV_HEADS * HD;
constexpr int VOCAB = 202048, SWA = 2048, GLOBAL_CTX = 8192, LOCAL_CAP = SWA + 64;
constexpr float EPS = 1e-5f, POST_EPS = 1e-8f, ROPE_BASE = 500000.f;

// INT4 行列。1 群 = 256 要素 = 128 バイト。aux は群ごとの {スケール, 下限}。値 = scale * code - min。
struct Mat {
  const uint8_t* codes;
  const float* aux;
  int rows, cols;
  int groups() const { return cols / 256; }
};
constexpr size_t code_bytes(int rows, int cols) { return size_t(rows) * cols / 2; }
constexpr size_t aux_bytes(int rows, int cols) { return size_t(rows) * (cols / 256) * 8; }
constexpr size_t mat_bytes(int rows, int cols) { return code_bytes(rows, cols) + aux_bytes(rows, cols); }

// FFN 1 層分の並び: gate, up, down。どの担当でも同じ並びを使う。
constexpr size_t FFN_BYTES = 2 * mat_bytes(FF, D) + mat_bytes(D, FF);
struct Ffn {
  Mat gate, up, down;
  static Ffn at(const uint8_t* p) {
    Ffn f{};
    auto take = [&](int r, int c) { Mat m{p, reinterpret_cast<const float*>(p + code_bytes(r, c)), r, c}; p += mat_bytes(r, c); return m; };
    f.gate = take(FF, D); f.up = take(FF, D); f.down = take(D, FF);
    return f;
  }
};

// RTX 4060 用の並び。32 行を 1 組にし、[組][群][16 バイト x 8][行 32] の順に置く(係数は [組][群][行 32])。
// 32 スレッドの読み出しが連続した 512 バイトになる。gate と up は 1 つの行列としてまとめる。
struct GpuFfn {
  Mat gate_up, down;
  static GpuFfn at(const uint8_t* p) {
    const size_t gu = mat_bytes(2 * FF, D);
    return {Mat{p, reinterpret_cast<const float*>(p + code_bytes(2 * FF, D)), 2 * FF, D}, Mat{p + gu, reinterpret_cast<const float*>(p + gu + code_bytes(D, FF)), D, FF}};
  }
};

// --- GGUF ---
struct Tensor { uint64_t dims[4]{1, 1, 1, 1}; uint32_t type; const uint8_t* data; };
struct Gguf {
  explicit Gguf(const std::string& path);
  const Tensor& operator[](const std::string& n) const { return t.at(n); }
  std::unordered_map<std::string, Tensor> t;
};

// --- CPU ---
class Pool {
 public:
  explicit Pool(const std::vector<int>& cpus);  // cpus[0] は呼び出し元のスレッド
  ~Pool();
  void run(const std::function<void(int)>& f);
  int size() const { return n; }
 private:
  int n;
  std::vector<std::thread> th;
  const std::function<void(int)>* job = nullptr;
  alignas(64) std::atomic<uint64_t> gen{0};
  alignas(64) std::atomic<int> left{0};
  std::atomic<bool> stop{false};
};
void repack(const Tensor& t, uint8_t* dst, Pool& pool);  // Q4_K -> Mat の並び
void to_gpu_layout(const Mat& m, uint8_t* codes, float* aux, Pool& pool);  // Mat -> GPU 用の並び
void ffn_to_gpu_layout(const uint8_t* src, uint8_t* dst, Pool& pool);
void dequant_row(const Tensor& t, int row, float* out);
// 行 [r0, r1) と T 本の活性値の積。x は [群][T][256]、xsum(要素の和 x 係数)と xs(係数)は [群][T]、out は [行][T]。
void cpu_matmul(const Mat& m, int r0, int r1, int T, const int8_t* x, const float* xsum, const float* xs, float* out);
void cpu_swiglu(int n, int T, const float* g, const float* u, float* p);
void cpu_quant(int g0, int g1, int T, const float* p, int8_t* x, float* xsum, float* xs);  // INT8 化。係数は 256 要素ごと

// --- 内蔵 GPU ---
class Igpu {
 public:
  bool init(int T);
  int add_shared(void* p, size_t bytes);  // ページ境界の共有メモリを登録し、番号を返す
  // 行 [r0, rows) を計算する命令を投入する。
  void submit(int blob, size_t codes_off, size_t aux_off, int groups, int r0, int rows, int xsum, int xs, int out);
  void load_x(int x, int groups);  // 以後の submit が使う入力を並べ替える
  void mark();       // これまでの命令の完了を知らせる命令を投入し、送り出す
  bool done() const;
  std::string name;
 private:
  void *ctx = nullptr, *q = nullptr, *k = nullptr, *kf = nullptr, *kp = nullptr, *xbuf = nullptr;
  int tokens = 0;
  std::vector<void*> bufs;
  volatile int* flag = nullptr;
  int flag_buf = -1, seq = 0;
};

// --- RTX 4060 ---
struct HostBufs {  // CUDA と内蔵 GPU の両方から見える小さな受け渡し領域
  float* h0;       // 埋め込み [D][T]
  int8_t* x1; float *xsum1, *xs1;  // FFN の入力(GPU -> CPU)
  float *g, *u, *p;                // [FF][T]
  int8_t* x2; float *xsum2, *xs2;  // down の入力
  float* y;                        // FFN の出力 [D][T](CPU -> GPU)
  volatile int* flag;
};
class Gpu {
 public:
  Gpu(int T, size_t vram_budget, const Gguf& g, Pool& pool, HostBufs& hb);
  uint8_t* alloc(size_t bytes);
  size_t free_budget() const { return budget - used; }
  void upload(uint8_t* dst, const uint8_t* src, size_t n);
  void draft();                                   // ドラフター相当の計算
  void begin();                                   // 埋め込みを読み込む
  void attention(int l, int p0, bool prev_host);  // 直前の FFN の結果を足し、Attention を計算する
  void ffn(const GpuFfn& f);
  void export_x();                                // FFN の入力を RAM へ出し、旗を立てる
  void finish(bool prev_host, int* argmax);       // 出力ヘッド。完了まで待つ
  void setup_stream(const std::vector<const uint8_t*>& layers);
  void ffn_streamed();
  void sync();
  void profile();
  void wait_flag();                               // 直前に立てた旗が CPU から見えるまで待つ
  int flag_value = 0;
  double stream_bytes = 0;
 private:
  struct Impl;
  Impl* d;
  int T;
  size_t budget, used = 0;
};
void* host_alloc_pinned(size_t n);
void host_register(void* p, size_t n);

// Rust と C++ の境界となる唯一のヘッダー。C として読めることを保つ。規約は docs/ABI.md にある。
#ifndef BASALT_ABI_H
#define BASALT_ABI_H

#include <assert.h>
#include <stdint.h>

// 互換性のない変更のたびに増やす。Rust 側は読み込み時に一致を確認する。
#define BASALT_ABI_VERSION 1u

#if defined(_WIN32)
#  if defined(BASALT_BUILDING_ENGINE)
#    define BASALT_API __declspec(dllexport)
#  else
#    define BASALT_API __declspec(dllimport)
#  endif
#else
#  define BASALT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct basalt_engine basalt_engine;

// 戻り値。0 以外のとき、basalt_last_error が説明を返す。
typedef int32_t basalt_status;
#define BASALT_OK 0
#define BASALT_INVALID 1      // 引数か呼び出し順の誤り
#define BASALT_NO_MEMORY 2    // 予算を超えたか、確保できなかった
#define BASALT_UNSUPPORTED 3  // この PC かモデルでは動かせない
#define BASALT_DEVICE 4       // GPU の実行エラー。以後このエンジンは使えない

// FFN 1 層の担当
#define BASALT_PLACE_RESIDENT 0u
#define BASALT_PLACE_STREAMED 1u
#define BASALT_PLACE_RAM 2u

typedef struct basalt_layer {
  uint32_t place;
  uint32_t window;   // 直近何トークンまで見るか。0 はグローバル層
  float rope_theta;  // 0 は RoPE なし
} basalt_layer;

typedef struct basalt_config {
  uint32_t struct_size;  // sizeof(basalt_config)
  uint32_t n_layer, d_model, d_ff, n_head, n_kv_head, head_dim, vocab;
  uint32_t context;
  uint32_t max_batch;    // 1 ステップのトークン数の上限(64 以下)
  uint32_t max_outputs;  // 1 ステップでロジットを求める位置の上限
  uint32_t threads;      // CPU のスレッド数。0 は自動
  uint32_t use_igpu;     // 0 なら内蔵 GPU を使わない
  float norm_eps, post_norm_eps, logit_scale;
  float logit_softcap;   // 0 は上限なし
  uint32_t reserved;
  uint64_t vram_budget;    // このエンジンが確保してよい VRAM(バイト)
  uint64_t pinned_budget;  // 転送用に固定してよい RAM(バイト)
  const basalt_layer* layers;  // n_layer 個。呼び出しの間だけ有効ならよい
} basalt_config;

// kind は basalt_core::TensorKind、encoding は 0 = F32、1 = INT4_GROUP(docs/FORMAT.md)
#define BASALT_ENC_F32 0u
#define BASALT_ENC_INT4_GROUP 1u
#define BASALT_NO_LAYER 0xFFFFFFFFu

typedef struct basalt_tensor {
  uint32_t kind, layer, encoding, rows, cols, reserved;
  uint64_t bytes;
} basalt_tensor;

// temperature が 0 なら greedy。top_k = 0、top_p = 1、min_p = 0 はそれぞれ無効。
typedef struct basalt_sampling {
  uint64_t seed;
  float temperature, top_p, min_p;
  uint32_t top_k;
} basalt_sampling;

#define BASALT_STEP_MASK 1u    // 抽選の前に basalt_step_mask を待つ
#define BASALT_STEP_LOGITS 2u  // ロジットを RAM へ書き出す

typedef struct basalt_step {
  const uint32_t* tokens;
  const uint32_t* outputs;  // ロジットを求める位置(tokens の添字、昇順)
  uint32_t n_tokens, n_outputs;
  uint32_t position;        // tokens[0] の位置。KV にある長さ以下なら、その位置まで巻き戻す
  uint32_t flags;
  basalt_sampling sampling;
} basalt_step;

typedef struct basalt_output {
  uint32_t token;
  float logprob;  // マスクと温度を適用する前の分布での対数確率
} basalt_output;

// 起動時に決まる値
typedef struct basalt_info {
  char gpu[64], igpu[64];  // UTF-8、0 終端。内蔵 GPU を使わないときは空
  char note[192];          // 内蔵 GPU を使わない理由など
  uint64_t vram_used, vram_budget, pinned_used, shared_used;
  double pcie_peak;        // 単独で測った PCIe の転送速度(バイト/秒)
  uint32_t threads, avx_vnni;
} basalt_info;

// basalt_engine_create からの累積値。差を取って使う。
typedef struct basalt_stats {
  uint64_t steps, tokens;
  uint64_t step_ns;       // ステップの所要時間の合計
  uint64_t gpu_busy_ns;   // NVIDIA GPU が計算していた時間
  uint64_t gpu_wait_ns;   // CPU が GPU の結果を待った時間
  uint64_t ram_ns;        // RAM 側の層の計算
  uint64_t ram_bytes;     // そのうち読んだ重み
  uint64_t cpu_bytes, igpu_bytes;
  uint64_t copy_ns;       // PCIe で重みを送っていた時間
  uint64_t copy_bytes;
  uint64_t resident_bytes, streamed_bytes;  // GPU が計算した FFN の重み
  float igpu_share[2];    // 直近の割合(gate と up、down)
} basalt_stats;

// 直近のステップでの、RAM 側の層ごとの時刻(ステップの開始からのナノ秒)
typedef struct basalt_layer_time {
  uint32_t layer, reserved;
  uint64_t begin, cpu_done, igpu_done, end;
} basalt_layer_time;

static_assert(sizeof(basalt_layer) == 12, "basalt_layer");
static_assert(sizeof(basalt_config) == 96, "basalt_config");
static_assert(sizeof(basalt_tensor) == 32, "basalt_tensor");
static_assert(sizeof(basalt_sampling) == 24, "basalt_sampling");
static_assert(sizeof(basalt_step) == 56, "basalt_step");
static_assert(sizeof(basalt_output) == 8, "basalt_output");
static_assert(sizeof(basalt_info) == 368, "basalt_info");
static_assert(sizeof(basalt_stats) == 112, "basalt_stats");
static_assert(sizeof(basalt_layer_time) == 40, "basalt_layer_time");

BASALT_API uint32_t basalt_abi_version(void);
// 直前に失敗した呼び出しの説明(UTF-8)。同じスレッドで次に呼ぶまで有効。
BASALT_API const char* basalt_last_error(void);

BASALT_API basalt_status basalt_engine_create(const basalt_config* config, basalt_engine** out);
BASALT_API void basalt_engine_destroy(basalt_engine* e);

// 重みを 1 つずつ渡す。begin が返す領域に書き、commit で確定する。
BASALT_API basalt_status basalt_tensor_begin(basalt_engine* e, const basalt_tensor* t, void** dst);
BASALT_API basalt_status basalt_tensor_commit(basalt_engine* e);
// すべての重みがそろったことを確かめ、計算を始められる状態にする。
BASALT_API basalt_status basalt_engine_ready(basalt_engine* e);

// 1 ステップを投入してすぐ戻る。同時に投入できるのは 1 つまで。
BASALT_API basalt_status basalt_step_submit(basalt_engine* e, const basalt_step* step, uint64_t* ticket);
// 語彙のうち選んでよいトークンのビット列。n_words = ceil(vocab / 32)。
BASALT_API basalt_status basalt_step_mask(basalt_engine* e, uint64_t ticket, const uint32_t* bits, uint32_t n_words);
// 完了を待つ。out は n_outputs 個、logits(NULL 可)は n_outputs * vocab 個。
BASALT_API basalt_status basalt_step_wait(basalt_engine* e, uint64_t ticket, basalt_output* out, float* logits);

// 内蔵 GPU が受け持つ行の割合を固定する(0〜1)。負の値で自動調整に戻す。
BASALT_API basalt_status basalt_engine_set_igpu_share(basalt_engine* e, float gate_up, float down);
BASALT_API basalt_status basalt_engine_info(basalt_engine* e, basalt_info* out);
BASALT_API basalt_status basalt_engine_stats(basalt_engine* e, basalt_stats* out);
// 最大 cap 個を書き、個数を n に返す。
BASALT_API basalt_status basalt_engine_timeline(basalt_engine* e, basalt_layer_time* out, uint32_t cap, uint32_t* n);

#ifdef __cplusplus
}
#endif

#endif

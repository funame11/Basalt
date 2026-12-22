// Rust と C++ の境界となる唯一のヘッダー。C として読めることを保つ。規約は docs/ABI.md にある。
#ifndef BASALT_ABI_H
#define BASALT_ABI_H

#include <assert.h>
#include <stdint.h>

// 互換性のない変更のたびに増やす。Rust 側は読み込み時に一致を確認する。
#define BASALT_ABI_VERSION 4u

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
#define BASALT_CANCELLED 5    // basalt_step_cancel で途中で止めた

// 重みの担当。copies では 1 << 担当 のビットで表す
#define BASALT_PLACE_RESIDENT 0u
#define BASALT_PLACE_STREAMED 1u
#define BASALT_PLACE_RAM 2u

#define BASALT_NONE 0xFFFFFFFFu
#define BASALT_KV_BLOCK 256u  // KV を管理する単位(位置の数)

typedef struct basalt_layer {
  uint32_t ffn_place;   // FFN の担当
  uint32_t ffn_copies;  // 実行中に担当を変えられるよう、重みを置いておく場所の集合。担当を含むこと
  uint32_t attn_place;  // Attention の担当。常駐か転送
  uint32_t window;      // 直近何トークンまで見るか。0 はグローバル層
  float rope_theta;     // 0 は RoPE なし
  uint32_t linear;      // 1 なら、KV の代わりに系列ごとの状態を持つ線形 Attention(Gated DeltaNet)
} basalt_layer;

// DFlash-2 ドラフター
typedef struct basalt_draft_config {
  uint32_t n_layer, d_ff, n_head, n_kv_head;
  uint32_t block, top_k;  // 1 回に扱う位置の数(先頭は確定済みのトークン)と、位置ごとの候補数
  uint32_t rank;          // 候補どうしの相性を求める表の幅
  uint32_t conv_kernel, conv_group;
  uint32_t window, mask_token, n_targets;
  float rope_theta, norm_eps;
  uint32_t matrix_encoding, reserved;  // 層の行列と、中間特徴をまとめる行列の形式。INT4_GROUP か Q4_K
  const uint32_t* targets;  // 入力を受け取る本体の層。n_targets 個
} basalt_draft_config;

// モデルの構造の違い
#define BASALT_MODEL_EMBED_NORM 1u   // 入力埋め込みを正規化する
#define BASALT_MODEL_ATTN_GATE 2u    // Attention の出力にゲートを掛ける
#define BASALT_MODEL_QK_NORM 4u      // Q と K をヘッドごとに正規化する
#define BASALT_MODEL_POST_NORM 8u    // 残差に足す前にも正規化する
#define BASALT_MODEL_HALF_ROPE 16u   // RoPE で、前半と後半の要素を組にする
#define BASALT_MODEL_BLOCK_WEIGHTS 32u  // 行列ごとに形式が違ってよい。すべて常駐で、ドラフターと線形 Attention は使えない

typedef struct basalt_config {
  uint32_t struct_size;  // sizeof(basalt_config)
  uint32_t n_layer, d_model, d_ff, n_head, n_kv_head, head_dim, vocab;
  uint32_t context;       // 1 つの系列の長さの上限
  uint32_t max_batch;     // 1 ステップのトークン数の上限(64 以下)
  uint32_t max_picks;     // 1 ステップで次のトークンを選ぶ位置の上限
  uint32_t max_seqs;      // 1 ステップに乗せる系列の上限
  uint32_t global_blocks, local_blocks;  // グローバル層とローカル層の KV のブロック数
  uint32_t threads;       // CPU のスレッド数。0 は自動
  uint32_t use_igpu;      // 0 なら内蔵 GPU を使わない
  float norm_eps, post_norm_eps, logit_scale;
  float logit_softcap;    // 0 は上限なし
  uint32_t features;      // BASALT_MODEL_* の組み合わせ
  uint32_t matrix_encoding;  // 層の行列の形式。INT4_GROUP か Q4_K。BLOCK_WEIGHTS では使わない
  uint64_t vram_budget;   // このエンジンが確保してよい VRAM(バイト)
  uint64_t pinned_budget; // 転送用に固定してよい RAM(バイト)
  const basalt_layer* layers;        // n_layer 個。呼び出しの間だけ有効ならよい
  const basalt_draft_config* draft;  // NULL ならドラフターなし
  const float* rope_factors;  // RoPE の周波数を割る値(head_dim / 2 個)。NULL ならそのまま。呼び出しの間だけ有効ならよい
  uint32_t head_encoding; // 出力ヘッドの形式。INT4_GROUP、Q4_K、Q6_K。BLOCK_WEIGHTS では使わない
  uint32_t rope_dims;     // ヘッドの先頭から、RoPE で回す要素の数。0 は全部
  // 線形 Attention。ヘッドの次元は 128。Q と K のヘッドは、V のヘッドが番号の余りで分け合う。なければ 0
  uint32_t linear_heads, linear_key_heads, linear_kernel;
  uint32_t states;        // 線形 Attention の状態を、VRAM に置く数
  uint32_t saved_states;  // RAM に置く数。使い始めるまで確保しない
  uint32_t reserved;
} basalt_config;

// kind は basalt_core::TensorKind。encoding は 0 = F32、1 = INT4_GROUP(docs/FORMAT.md)、2 = BF16、3 = Q4_K、4 = Q6_K(ggml と同じ並び)
#define BASALT_ENC_F32 0u
#define BASALT_ENC_INT4_GROUP 1u
#define BASALT_ENC_BF16 2u
#define BASALT_ENC_Q4_K 3u
#define BASALT_ENC_Q6_K 4u
#define BASALT_NO_LAYER 0xFFFFFFFFu
// 線形 Attention のテンソルの kind。L = linear_heads、K = linear_key_heads、C = (2K + L) * 128
#define BASALT_KIND_LINEAR_IN 26u     // [C + L * 128][d_model] Q、K、V とゲート
#define BASALT_KIND_LINEAR_CTL 27u    // [2L][d_model] β と α。形式は Q6_K
#define BASALT_KIND_LINEAR_CONV 28u   // [C][linear_kernel] 古い位置から順の係数。F32
#define BASALT_KIND_LINEAR_DECAY 29u  // [1][L] 減衰の係数(負の値)。F32
#define BASALT_KIND_LINEAR_BIAS 30u   // [1][L] α に足す値。F32
#define BASALT_KIND_LINEAR_NORM 31u   // [1][128] F32
#define BASALT_KIND_LINEAR_OUT 32u    // [d_model][L * 128]

typedef struct basalt_tensor {
  uint32_t kind, layer, encoding, rows, cols;
  uint32_t draft;  // 1 ならドラフターのテンソル
  uint64_t bytes;
} basalt_tensor;

// 1 つの系列の、確定した KV。表の i 番目は、位置 256i〜256i+255 を持つブロックの番号。
// ローカル層の範囲から外れた位置は BASALT_NONE でよい。
typedef struct basalt_seq {
  const uint32_t* global_blocks;
  const uint32_t* local_blocks;
  uint32_t n_blocks;
  uint32_t length;  // 確定したトークン数
  uint32_t state;   // 線形 Attention の状態の番号(states 未満)。線形 Attention がなければ使わない
  uint32_t reserved;
} basalt_seq;

typedef struct basalt_token {
  uint32_t id;
  uint32_t seq;     // seqs の添字
  uint32_t parent;  // 直前のトークン(tokens の添字。自分より前)。BASALT_NONE なら、確定した列の続き
} basalt_token;

// temperature が 0 なら greedy。top_k = 0、top_p = 1、min_p = 0 はそれぞれ無効。
typedef struct basalt_sampling {
  uint64_t seed;
  float temperature, top_p, min_p;
  uint32_t top_k;
} basalt_sampling;

// 次のトークンを選ぶ位置
typedef struct basalt_pick {
  uint32_t token;  // tokens の添字(昇順)
  uint32_t mask;   // 使うマスクの番号。BASALT_NONE ならなし
  basalt_sampling sampling;
} basalt_pick;

#define BASALT_STEP_LOGITS 1u  // ロジットを RAM へ書き出す

typedef struct basalt_step {
  const basalt_seq* seqs;
  const basalt_token* tokens;
  const basalt_pick* picks;
  uint32_t n_seqs, n_tokens, n_picks;
  uint32_t n_masks;  // 1 以上なら、抽選の前に basalt_step_mask を待つ
  uint32_t flags, reserved;
} basalt_step;

typedef struct basalt_output {
  uint32_t token;
  float logprob;  // マスクと温度を適用する前の分布での対数確率
} basalt_output;

// 直前のステップのうち、採用したトークン。seq.length の位置から順に KV へ書く。
typedef struct basalt_commit {
  basalt_seq seq;
  const uint32_t* tokens;  // tokens の添字。親子の順
  uint32_t n_tokens;
  uint32_t save_at;  // 先頭から save_at 個まで進めた状態を、save_to に写す
  uint32_t save_to;  // 状態の番号。BASALT_NONE なら写さない
  uint32_t reserved;
} basalt_commit;

typedef struct basalt_draft {
  basalt_seq seq;
  uint32_t token;  // まだ本体に渡していない、確定済みの最後のトークン。位置は seq.length
  uint32_t reserved;
} basalt_draft;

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
  uint64_t gpu_busy_ns;   // NVIDIA GPU が計算していた時間(ドラフトと KV への書き込みを含む)
  uint64_t gpu_wait_ns;   // CPU が GPU の結果を待った時間
  uint64_t ram_ns;        // RAM 側の層の計算
  uint64_t ram_bytes;     // そのうち読んだ重み
  uint64_t cpu_bytes, igpu_bytes;
  uint64_t copy_ns;       // PCIe で重みを送っていた時間
  uint64_t copy_bytes;
  uint64_t resident_bytes, streamed_bytes;  // GPU が計算した FFN の重み
  uint64_t drafts, draft_ns;  // ドラフトの回数と時間
  float igpu_share[2];    // 直近の割合(gate と up、down)
} basalt_stats;

// 直近のステップでの、RAM 側の層ごとの時刻(ステップの開始からのナノ秒)
typedef struct basalt_layer_time {
  uint32_t layer, reserved;
  uint64_t begin, cpu_done, igpu_done, end;
} basalt_layer_time;

static_assert(sizeof(basalt_layer) == 24, "basalt_layer");
static_assert(sizeof(basalt_draft_config) == 72, "basalt_draft_config");
static_assert(sizeof(basalt_config) == 160, "basalt_config");
static_assert(sizeof(basalt_tensor) == 32, "basalt_tensor");
static_assert(sizeof(basalt_seq) == 32, "basalt_seq");
static_assert(sizeof(basalt_token) == 12, "basalt_token");
static_assert(sizeof(basalt_sampling) == 24, "basalt_sampling");
static_assert(sizeof(basalt_pick) == 32, "basalt_pick");
static_assert(sizeof(basalt_step) == 48, "basalt_step");
static_assert(sizeof(basalt_output) == 8, "basalt_output");
static_assert(sizeof(basalt_commit) == 56, "basalt_commit");
static_assert(sizeof(basalt_draft) == 40, "basalt_draft");
static_assert(sizeof(basalt_info) == 368, "basalt_info");
static_assert(sizeof(basalt_stats) == 128, "basalt_stats");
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

// 1 ステップを投入してすぐ戻る。同時に投入できるのは 1 つまで。KV は変わらない。
BASALT_API basalt_status basalt_step_submit(basalt_engine* e, const basalt_step* step, uint64_t* ticket);
// 語彙のうち選んでよいトークンのビット列を、n_masks 個続けて渡す。n_words = n_masks * ceil(vocab / 32)。
BASALT_API basalt_status basalt_step_mask(basalt_engine* e, uint64_t ticket, const uint32_t* bits, uint32_t n_words);
// 残りの計算をやめる。wait は BASALT_CANCELLED を返す。すでに終わっていれば何もしない。
BASALT_API basalt_status basalt_step_cancel(basalt_engine* e, uint64_t ticket);
// 完了を待つ。out は n_picks 個、logits(NULL 可)は n_picks * vocab 個。
BASALT_API basalt_status basalt_step_wait(basalt_engine* e, uint64_t ticket, basalt_output* out, float* logits);
// 完了したステップのトークンを KV に書く。1 ステップに 1 度だけ、次の投入の前に呼ぶ。
BASALT_API basalt_status basalt_step_commit(basalt_engine* e, uint64_t ticket, const basalt_commit* commits, uint32_t n);

// 続きの候補を求める。ids は [n][block - 1][top_k]、scores は [n][block - 1][前の候補][候補]。
// 先頭の位置では、前の候補によらず同じ値になる。
BASALT_API basalt_status basalt_draft_run(basalt_engine* e, const basalt_draft* d, uint32_t n, uint32_t* ids, float* scores);

// KV のブロックを写す。pairs は (元, 先) の組の列。
BASALT_API basalt_status basalt_kv_copy(basalt_engine* e, const uint32_t* global_pairs, uint32_t n_global, const uint32_t* local_pairs, uint32_t n_local);

// 線形 Attention の状態を写す。pairs は (元, 先) の組の列。番号は、VRAM の states 個、RAM の saved_states 個の順。
// 元が BASALT_NONE なら、先を系列の初めの状態にする。
BASALT_API basalt_status basalt_state_copy(basalt_engine* e, const uint32_t* pairs, uint32_t n);

// FFN の担当を変える。常駐以外へは、copies に含めた場所にだけ移せる。
BASALT_API basalt_status basalt_engine_set_places(basalt_engine* e, const uint32_t* places, uint32_t n);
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

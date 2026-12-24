// Rust と C++ の境界となる唯一のヘッダー。C として読めることを保つ。規約は docs/ABI.md にある。
#ifndef DENSIL_ABI_H
#define DENSIL_ABI_H

#include <assert.h>
#include <stdint.h>

// 互換性のない変更のたびに増やす。Rust 側は読み込み時に一致を確認する。
#define DENSIL_ABI_VERSION 9u

#if defined(_WIN32)
#  if defined(DENSIL_BUILDING_ENGINE)
#    define DENSIL_API __declspec(dllexport)
#  else
#    define DENSIL_API __declspec(dllimport)
#  endif
#else
#  define DENSIL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct densil_engine densil_engine;

// 戻り値。0 以外のとき、densil_last_error が説明を返す。
typedef int32_t densil_status;
#define DENSIL_OK 0
#define DENSIL_INVALID 1      // 引数か呼び出し順の誤り
#define DENSIL_NO_MEMORY 2    // 予算を超えたか、確保できなかった
#define DENSIL_UNSUPPORTED 3  // この PC かモデルでは動かせない
#define DENSIL_DEVICE 4       // GPU の実行エラー。以後このエンジンは使えない
#define DENSIL_CANCELLED 5    // densil_step_cancel で途中で止めた

// 重みの担当。copies では 1 << 担当 のビットで表す
#define DENSIL_PLACE_RESIDENT 0u
#define DENSIL_PLACE_STREAMED 1u
#define DENSIL_PLACE_RAM 2u

#define DENSIL_NONE 0xFFFFFFFFu
#define DENSIL_KV_BLOCK 256u  // KV を管理する単位(位置の数)

typedef struct densil_layer {
  uint32_t ffn_place;   // FFN の担当
  uint32_t ffn_copies;  // 実行中に担当を変えられるよう、重みを置いておく場所の集合。担当を含むこと
  uint32_t attn_place;  // Attention の担当。常駐か転送
  uint32_t window;      // 直近何トークンまで見るか。0 はグローバル層
  float rope_theta;     // 0 は RoPE なし
  uint32_t linear;      // 1 なら、KV の代わりに系列ごとの状態を持つ線形 Attention(Gated DeltaNet)
  float out_scale;      // 層の最後に、残差を足し終えた値へ掛ける。標準は 1
} densil_layer;

// 続きの候補を出すモデルの種類
#define DENSIL_DRAFT_DFLASH2 0u  // 本体とは別の、専用のドラフター。続きを一度に出す
#define DENSIL_DRAFT_MTP 1u      // 本体に付属する 1 層。続きを 1 つずつ出す。線形 Attention のあるモデルだけ

// 本体とは別の小さな数層。自分の K と V は持たず、本体の、同じ種類の最後の層の KV を読む(Gemma 4)。
// 続きは MTP と同じく 1 つずつ出すが、位置はどれも確定した列の次のまま進めない
#define DENSIL_DRAFT_ASSISTANT 2u

// ドラフター。行列の形式は densil_config.tensors で渡す。
// MTP では、層の大きさは本体と同じにする。rank から n_targets までと targets は使わない。
// ASSISTANT では、さらに n_kv_head と rope_theta も使わず、d_model と layers を使う
typedef struct densil_draft_config {
  uint32_t n_layer, d_ff, n_head, n_kv_head;
  uint32_t block, top_k;  // 1 回に扱う位置の数(先頭は確定済みのトークン)と、位置ごとの候補数
  uint32_t rank;          // 候補どうしの相性を求める表の幅
  uint32_t conv_kernel, conv_group;
  uint32_t window, mask_token, n_targets;
  float rope_theta, norm_eps;
  const uint32_t* targets;  // 入力を受け取る本体の層。n_targets 個
  uint32_t kind;
  uint32_t d_model;            // ASSISTANT だけ。隠れ層の大きさ
  const densil_layer* layers;  // ASSISTANT だけ。n_layer 個。window(0 か、それ以外か)、rope_theta、out_scale を使う
} densil_draft_config;

// モデルの構造の違い
#define DENSIL_MODEL_EMBED_NORM 1u   // 入力埋め込みを正規化する
#define DENSIL_MODEL_ATTN_GATE 2u    // Attention の出力にゲートを掛ける
#define DENSIL_MODEL_QK_NORM 4u      // Q と K をヘッドごとに正規化する
#define DENSIL_MODEL_POST_NORM 8u    // 残差に足す前にも正規化する
#define DENSIL_MODEL_HALF_ROPE 16u   // RoPE で、前半と後半の要素を組にする
#define DENSIL_MODEL_NO_PRE_NORM 32u  // Attention と FFN の前で正規化しない(POST_NORM と組み合わせる)
#define DENSIL_MODEL_WIDE_QK_NORM 64u  // QK_NORM を、ヘッドごとではなく全ヘッドをまとめて行う。重みの幅は Q と K の全体
#define DENSIL_MODEL_GLOBAL_SCALING 128u  // rope_factors と rope_scale を、window が 0 の層だけに使う
#define DENSIL_MODEL_V_NORM 256u  // V も、ヘッドごとに正規化する。重みはない
#define DENSIL_MODEL_GELU 512u    // FFN の活性化関数を、SiLU ではなく GELU(tanh による近似)にする

// 行列の形式。並びは docs/FORMAT.md にある。INT4_GROUP のほかは ggml と同じ
#define DENSIL_ENC_F32 0u
#define DENSIL_ENC_INT4_GROUP 1u
#define DENSIL_ENC_BF16 2u
#define DENSIL_ENC_Q4_K 3u
#define DENSIL_ENC_Q6_K 4u
#define DENSIL_ENC_F16 5u
#define DENSIL_ENC_Q2_K 6u
#define DENSIL_ENC_Q3_K 7u
#define DENSIL_ENC_Q5_K 8u
#define DENSIL_ENC_Q8_0 9u
#define DENSIL_ENC_IQ1_S 10u
#define DENSIL_ENC_IQ1_M 11u
#define DENSIL_ENC_IQ2_XXS 12u
#define DENSIL_ENC_IQ2_XS 13u
#define DENSIL_ENC_IQ2_S 14u
#define DENSIL_ENC_IQ3_XXS 15u
#define DENSIL_ENC_IQ3_S 16u
#define DENSIL_ENC_IQ4_XS 17u
#define DENSIL_ENC_IQ4_NL 18u
#define DENSIL_ENC_Q2_0 19u
#define DENSIL_ENC_Q4_0 20u
#define DENSIL_ENC_Q4_1 21u
#define DENSIL_ENC_Q5_0 22u
#define DENSIL_ENC_Q5_1 23u
#define DENSIL_ENC_MXFP4 24u
#define DENSIL_ENC_NVFP4 25u
#define DENSIL_NO_LAYER 0xFFFFFFFFu
// 線形 Attention のテンソルの kind。L = linear_heads、K = linear_key_heads、C = (2K + L) * 128
#define DENSIL_KIND_LINEAR_IN 26u     // [C + L * 128][d_model] Q、K、V とゲート
#define DENSIL_KIND_LINEAR_CTL 27u    // [2L][d_model] β と α
#define DENSIL_KIND_LINEAR_CONV 28u   // [C][linear_kernel] 古い位置から順の係数。F32
#define DENSIL_KIND_LINEAR_DECAY 29u  // [1][L] 減衰の係数(負の値)。F32
#define DENSIL_KIND_LINEAR_BIAS 30u   // [1][L] α に足す値。F32
#define DENSIL_KIND_LINEAR_NORM 31u   // [1][128] F32
#define DENSIL_KIND_LINEAR_OUT 32u    // [d_model][L * 128]
// Q、K、V に足す値。[1][幅] F32。あるモデルだけが、3 つとも渡す
#define DENSIL_KIND_ATTN_Q_BIAS 33u
#define DENSIL_KIND_ATTN_K_BIAS 34u
#define DENSIL_KIND_ATTN_V_BIAS 35u
// MTP だけにあるもの。残りは、本体の層と同じ種類で、layer を 0 にする
#define DENSIL_KIND_MTP_IN 36u           // [d_model][2 * d_model] 埋め込みと、本体の最後の特徴
#define DENSIL_KIND_MTP_EMBED_NORM 37u   // [1][d_model] F32
#define DENSIL_KIND_MTP_HIDDEN_NORM 38u  // [1][d_model] F32
// ASSISTANT では、MTP_IN は [隠れ層][2 * d_model]。語彙の行列 OUTPUT も自分のものを持つ
#define DENSIL_KIND_MTP_OUT 39u          // [d_model][隠れ層] 次の候補に渡す特徴

// 1 つのテンソル。kind は densil_core::TensorKind。
// 行の途中で形式が変わる行列は、行の範囲ごとに分けて渡す。
typedef struct densil_tensor {
  uint32_t kind, layer, encoding;
  uint32_t first_row, rows, cols;  // 行 [first_row, first_row + rows)
  uint32_t draft;  // 1 ならドラフターのテンソル
  float factor;    // 行列積の結果に掛ける数。0 は 1 と同じ
  uint64_t bytes;
} densil_tensor;

typedef struct densil_config {
  uint32_t struct_size;  // sizeof(densil_config)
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
  uint32_t features;      // DENSIL_MODEL_* の組み合わせ
  uint32_t n_tensors;
  uint64_t vram_budget;   // このエンジンが確保してよい VRAM(バイト)
  uint64_t pinned_budget; // 転送用に固定してよい RAM(バイト)
  const densil_layer* layers;        // n_layer 個。呼び出しの間だけ有効ならよい
  const densil_draft_config* draft;  // NULL ならドラフターなし
  const densil_tensor* tensors;      // これから渡すすべてのテンソル。n_tensors 個。呼び出しの間だけ有効ならよい
  const float* rope_factors;  // RoPE の周波数を割る値(回す要素の数の半分の個数)。NULL ならそのまま。呼び出しの間だけ有効ならよい
  uint32_t rope_dims;     // ヘッドの先頭から、RoPE で回す要素の数。0 は全部
  // 線形 Attention。ヘッドの次元は 128。Q と K のヘッドは、V のヘッドが番号の余りで分け合う。なければ 0
  uint32_t linear_heads, linear_key_heads, linear_kernel;
  uint32_t states;        // 線形 Attention の状態を、VRAM に置く数
  uint32_t saved_states;  // RAM に置く数。使い始めるまで確保しない
  // 構造の違い
  float embed_scale, residual_scale;  // 入力埋め込みと、残差に足す値に掛ける。標準は 1
  float attn_scale;       // Q と K の内積に掛ける。0 なら 1 / √head_dim
  float rope_scale;       // 余弦と正弦に掛ける(YaRN)。標準は 1
  float temp_beta, temp_origin;  // Q に 1 + temp_beta * ln(1 + ⌊位置 / temp_origin⌋) を掛ける。0 なら掛けない
  // window が 0 の層の、KV のヘッド数とヘッドの次元。0 なら n_kv_head と head_dim と同じ
  uint32_t global_kv_heads, global_head_dim;
} densil_config;

// 1 つの系列の、確定した KV。表の i 番目は、位置 256i〜256i+255 を持つブロックの番号。
// ローカル層の範囲から外れた位置は DENSIL_NONE でよい。
typedef struct densil_seq {
  const uint32_t* global_blocks;
  const uint32_t* local_blocks;
  uint32_t n_blocks;
  uint32_t length;  // 確定したトークン数
  uint32_t state;   // 線形 Attention の状態の番号(states 未満)。線形 Attention がなければ使わない
  uint32_t reserved;
} densil_seq;

typedef struct densil_token {
  uint32_t id;
  uint32_t seq;     // seqs の添字
  uint32_t parent;  // 直前のトークン(tokens の添字。自分より前)。DENSIL_NONE なら、確定した列の続き
} densil_token;

// temperature が 0 なら greedy。top_k = 0、top_p = 1、min_p = 0 はそれぞれ無効。
typedef struct densil_sampling {
  uint64_t seed;
  float temperature, top_p, min_p;
  uint32_t top_k;
} densil_sampling;

// 次のトークンを選ぶ位置
typedef struct densil_pick {
  uint32_t token;  // tokens の添字(昇順)
  uint32_t mask;   // 使うマスクの番号。DENSIL_NONE ならなし
  densil_sampling sampling;
} densil_pick;

#define DENSIL_STEP_LOGITS 1u  // ロジットを RAM へ書き出す

typedef struct densil_step {
  const densil_seq* seqs;
  const densil_token* tokens;
  const densil_pick* picks;
  uint32_t n_seqs, n_tokens, n_picks;
  uint32_t n_masks;  // 1 以上なら、抽選の前に densil_step_mask を待つ
  uint32_t flags, reserved;
} densil_step;

typedef struct densil_output {
  uint32_t token;
  float logprob;  // マスクと温度を適用する前の分布での対数確率
} densil_output;

// 直前のステップのうち、採用したトークン。seq.length の位置から順に KV へ書く。
typedef struct densil_commit {
  densil_seq seq;
  const uint32_t* tokens;  // tokens の添字。親子の順
  uint32_t n_tokens;
  uint32_t save_at;  // 先頭から save_at 個まで進めた状態を、save_to に写す
  uint32_t save_to;  // 状態の番号。DENSIL_NONE なら写さない
  uint32_t reserved;
} densil_commit;

typedef struct densil_draft {
  densil_seq seq;
  uint32_t token;  // まだ本体に渡していない、確定済みの最後のトークン。位置は seq.length
  float least;     // 続きを 1 つずつ出すとき、1 番目の候補が当たり続ける見込みがこれを下回ったら、先をやめる
} densil_draft;

// 起動時に決まる値
typedef struct densil_info {
  char gpu[64], igpu[64];  // UTF-8、0 終端。内蔵 GPU を使わないときは空
  char note[192];          // 内蔵 GPU を使わない理由など
  uint64_t vram_used, vram_budget, pinned_used, shared_used;
  double pcie_peak;        // 単独で測った PCIe の転送速度(バイト/秒)。転送することのないエンジンでは 0
  uint32_t threads, avx_vnni;
} densil_info;

// densil_engine_create からの累積値。差を取って使う。
typedef struct densil_stats {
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
} densil_stats;

// 直近のステップでの、RAM 側の層ごとの時刻(ステップの開始からのナノ秒)
typedef struct densil_layer_time {
  uint32_t layer, reserved;
  uint64_t begin, cpu_done, igpu_done, end;
} densil_layer_time;

static_assert(sizeof(densil_layer) == 28, "densil_layer");
static_assert(sizeof(densil_draft_config) == 80, "densil_draft_config");
static_assert(sizeof(densil_config) == 192, "densil_config");
static_assert(sizeof(densil_tensor) == 40, "densil_tensor");
static_assert(sizeof(densil_seq) == 32, "densil_seq");
static_assert(sizeof(densil_token) == 12, "densil_token");
static_assert(sizeof(densil_sampling) == 24, "densil_sampling");
static_assert(sizeof(densil_pick) == 32, "densil_pick");
static_assert(sizeof(densil_step) == 48, "densil_step");
static_assert(sizeof(densil_output) == 8, "densil_output");
static_assert(sizeof(densil_commit) == 56, "densil_commit");
static_assert(sizeof(densil_draft) == 40, "densil_draft");
static_assert(sizeof(densil_info) == 368, "densil_info");
static_assert(sizeof(densil_stats) == 128, "densil_stats");
static_assert(sizeof(densil_layer_time) == 40, "densil_layer_time");

DENSIL_API uint32_t densil_abi_version(void);
// 説明の文の言語。すべてのエンジンに効く。いつ、どのスレッドから呼んでもよい。既定は英語。
#define DENSIL_LANG_EN 0u
#define DENSIL_LANG_JA 1u
DENSIL_API void densil_set_language(uint32_t language);
// 直前に失敗した呼び出しの説明(UTF-8)。同じスレッドで次に呼ぶまで有効。
DENSIL_API const char* densil_last_error(void);

DENSIL_API densil_status densil_engine_create(const densil_config* config, densil_engine** out);
DENSIL_API void densil_engine_destroy(densil_engine* e);

// tensors に挙げた重みを、1 つずつ渡す。順序は問わない。begin が返す領域に書き、commit で確定する。
DENSIL_API densil_status densil_tensor_begin(densil_engine* e, const densil_tensor* t, void** dst);
DENSIL_API densil_status densil_tensor_commit(densil_engine* e);
// すべての重みがそろったことを確かめ、計算を始められる状態にする。
DENSIL_API densil_status densil_engine_ready(densil_engine* e);

// 1 ステップを投入してすぐ戻る。同時に投入できるのは 1 つまで。KV は変わらない。
DENSIL_API densil_status densil_step_submit(densil_engine* e, const densil_step* step, uint64_t* ticket);
// 語彙のうち選んでよいトークンのビット列を、n_masks 個続けて渡す。n_words = n_masks * ceil(vocab / 32)。
DENSIL_API densil_status densil_step_mask(densil_engine* e, uint64_t ticket, const uint32_t* bits, uint32_t n_words);
// 残りの計算をやめる。wait は DENSIL_CANCELLED を返す。すでに終わっていれば何もしない。
DENSIL_API densil_status densil_step_cancel(densil_engine* e, uint64_t ticket);
// 完了を待つ。out は n_picks 個、logits(NULL 可)は n_picks * vocab 個。
DENSIL_API densil_status densil_step_wait(densil_engine* e, uint64_t ticket, densil_output* out, float* logits);
// 完了したステップのトークンを KV に書く。1 ステップに 1 度だけ、次の投入の前に呼ぶ。
DENSIL_API densil_status densil_step_commit(densil_engine* e, uint64_t ticket, const densil_commit* commits, uint32_t n);

// 続きの候補を求める。ids は [n][block - 1][top_k]、scores は [n][block - 1][前の候補][候補]。
// 先頭の位置では、前の候補によらず同じ値になる。
// MTP と ASSISTANT では、どの位置の点数も前の位置の 1 番目に続くものだけで、scores は [n][block - 1][候補]。
// depth(NULL 可)には、求めた位置の数を返す。その先の ids と scores は書かない。
DENSIL_API densil_status densil_draft_run(densil_engine* e, const densil_draft* d, uint32_t n, uint32_t* ids, float* scores, uint32_t* depth);

// KV のブロックを写す。pairs は (元, 先) の組の列。
DENSIL_API densil_status densil_kv_copy(densil_engine* e, const uint32_t* global_pairs, uint32_t n_global, const uint32_t* local_pairs, uint32_t n_local);

// 線形 Attention の状態を写す。pairs は (元, 先) の組の列。番号は、VRAM の states 個、RAM の saved_states 個の順。
// 元が DENSIL_NONE なら、先を系列の初めの状態にする。
DENSIL_API densil_status densil_state_copy(densil_engine* e, const uint32_t* pairs, uint32_t n);

// FFN の担当を変える。常駐以外へは、copies に含めた場所にだけ移せる。
DENSIL_API densil_status densil_engine_set_places(densil_engine* e, const uint32_t* places, uint32_t n);
// 内蔵 GPU が受け持つ行の割合を固定する(0〜1)。負の値で自動調整に戻す。
DENSIL_API densil_status densil_engine_set_igpu_share(densil_engine* e, float gate_up, float down);
DENSIL_API densil_status densil_engine_info(densil_engine* e, densil_info* out);
DENSIL_API densil_status densil_engine_stats(densil_engine* e, densil_stats* out);
// 最大 cap 個を書き、個数を n に返す。
DENSIL_API densil_status densil_engine_timeline(densil_engine* e, densil_layer_time* out, uint32_t cap, uint32_t* n);

#ifdef __cplusplus
}
#endif

#endif

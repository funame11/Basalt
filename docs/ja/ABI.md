<sub><a href="../ABI.md">English</a> · <b>日本語</b></sub>

# C ABI v5

Rust(`crates/densil-engine`)と C++ / CUDA(`engine/`)の境界。型と関数は `engine/include/densil_abi.h` にあり、ここでは使い方の規約を定める。

## 版

- 互換性のない変更のたびに `DENSIL_ABI_VERSION` を増やす。Rust は読み込み時に `densil_abi_version()` を確かめ、違えば使わない。
- 構造体の大きさは、C++ 側の `static_assert` と Rust 側のテストで同じ数字に固定する。`densil_config.struct_size` は、同じ版のまま片方だけ古い場合に気付くために使う。

## 所有権

| もの | 所有者 | 有効な期間 |
|---|---|---|
| `densil_engine` | 呼び出し側が `create` で得て、`destroy` で 1 度だけ解放する | — |
| 関数に渡すポインタ(`submit`、`commit` などの入力) | 呼び出し側 | 呼び出しの間だけ。エンジンは戻る前に写し取る |
| `tensor_begin` が返す領域 | エンジン | 次の `tensor_commit` まで。呼び出し側は `bytes` バイトを書く |
| `wait`、`info`、`stats`、`timeline` の書き込み先 | 呼び出し側 | 呼び出しの間だけ |
| `last_error` の文字列 | エンジン | 同じスレッドで次に失敗するまで |

`.dnst` を読むのは Rust だけで、エンジンはファイルに触れない。

## モデルの構造

`densil_config.features` で、系列ごとの計算の違いを渡す。

| ビット | 内容 | Muse Glimmer | Llama | Qwen3 | Qwen3.5〜3.8 |
|---|---|---|---|---|---|
| `EMBED_NORM` | 入力埋め込みの正規化 | ○ | | | |
| `ATTN_GATE` | Attention の出力のゲート | ○ | | | ○ |
| `QK_NORM` | Q と K の正規化 | ○ | | ○ | ○ |
| `POST_NORM` | 残差に足す前の正規化 | ○ | | | |
| `HALF_ROPE` | RoPE で、前半と後半の要素を組にする | | | ○ | ○ |
| `BLOCK_WEIGHTS` | 行列ごとに形式が違ってよい | | 重みによる | 重みによる | |

- 構造にないテンソルを渡すと `DENSIL_INVALID` を返す。
- `BLOCK_WEIGHTS` では、すべての層を VRAM に置く。ドラフターと線形 Attention は使えず、`set_places` で動かすこともできない。行列の大きさが層によって違うので、VRAM は `tensor_begin` と `tensor_commit` のたびに確保する。予算を超えると `DENSIL_NO_MEMORY` を返す。
- `BLOCK_WEIGHTS` を付けない場合、層の行列はすべて同じ形式(`matrix_encoding`、`INT4_GROUP` か `Q4_K`)にそろえる。出力ヘッド(`head_encoding`)とドラフター(`draft.matrix_encoding`)は、別の形式でよい。
- `rope_dims` は、ヘッドの先頭から何要素を RoPE で回すか。0 ならすべて。
- `rope_factors` は、RoPE の周波数を割る値(Llama 3.1 以降)。

## スレッド

- 1 つのエンジンの関数を、同時に複数のスレッドから呼んではならない。呼ぶスレッドが途中で変わるのは構わない。
- 例外は `densil_step_cancel` で、別のスレッドが `wait` している間にも呼べる。
- `submit` は仕事を渡してすぐ戻る。計算はエンジンが持つスレッドで進む。
- エンジンから Rust を呼び返すことはない。

## 呼び出し順

1. `create`
2. テンソルごとに `tensor_begin` → 書き込み → `tensor_commit`。順序は自由で、すべて 1 度ずつ渡す
3. `ready`
4. ステップごとに `submit` →(`n_masks` が 1 以上なら `mask`)→ `wait` →(KV に残すなら `commit`)
5. ステップの間に、必要なら `draft_run`、`kv_copy`、`set_places`
6. `destroy`。いつでも呼べる。投入済みのステップがあれば、終わるのを待つ

同時に投入できるステップは 1 つ。順序を誤ると `DENSIL_INVALID` を返し、状態は変わらない。

## KV と系列

エンジンはブロックの中身だけを持ち、どの系列がどのブロックを使うかは知らない。割り当て、共有、解放は Rust が行う。

- 1 ブロックは 256 位置。グローバル層とローカル層は、別の番号のブロックを使う。ドラフターの KV はローカル層のブロックに含まれる。
- 系列の表の `i` 番目は、位置 `256i` 〜 `256i + 255` を持つブロックの番号。
- ローカル層の範囲から完全に外れた位置は `DENSIL_NONE` でよい。範囲は、本体とドラフターの `window` の大きいほうで決まる。
- 複数の系列が同じブロックを読んでよい。書き込む先が共有されていないことは、呼び出し側が保証する。

## 線形 Attention の状態

`densil_layer.linear` が 1 の層は、KV の代わりに、長さによらず一定の大きさの状態を持つ。

- 状態の番号は、VRAM の `states` 個、RAM の `saved_states` 個の順に続く。系列は、VRAM の状態を 1 つ使う(`densil_seq.state`)。RAM の状態は控えで、計算には直接使えない。
- **状態は途中の長さに戻せない。** 前置きを使い回すには、その長さちょうどの控えが要る。`commit` の `save_at` と `save_to` で、進める途中の状態を控えに写せる。
- `densil_state_copy` で、状態どうしを写す。元を `DENSIL_NONE` にすると、系列の初めの状態になる。新しい系列は、必ずこれで始める。
- ステップが状態を変えない点は KV と同じで、`commit` のときに進む。

## ステップ

- トークンは木の形で渡す。`parent` は自分より前のトークンで、位置は「系列の長さ + 根からの深さ」になる。別の枝や別の系列は互いに見えない。
- **ステップは KV を変えない。** 採用したトークンだけを `commit` で書く。渡さなかった枝は捨てられるので、巻き戻しは要らない。
- `commit` は、根から続く 1 本の枝を系列ごとに渡す。1 ステップに 1 度だけ、次の `submit` より前に呼ぶ。
- 1 ステップの分け方、相乗りの組み合わせ、担当の割り当ては、結果に影響しない。
- 抽選に使う乱数は、`seed` と、選ぶトークンの位置だけで決まる(`NUMERICS.md`)。
- `mask` は計算の途中で渡せる。エンジンは抽選の直前で待つ。
- `cancel` を呼ぶと、残りの層と未投入の転送をやめ、`wait` が `DENSIL_CANCELLED` を返す。KV は変わらない。

## ドラフト

`draft_run` は、確定済みの最後のトークン(本体にはまだ渡していない)から先の候補を返す。入力には、`commit` のときに保存した本体の中間特徴を使う。特徴は VRAM から出ない。

## 担当の変更

`set_places` は、`ffn_copies` で写しを置いた場所にだけ層を移せる。先読みした重みは捨て、新しい順序で送り直す。常駐に戻すときに VRAM の予算を超える場合は `DENSIL_NO_MEMORY` を返し、移せた層までの担当で動き続ける。

## エラー

- C++ の例外は境界を越えない。すべて戻り値と `last_error` に変える。
- `densil_set_language` は、`last_error` と `densil_info.note` の言語をプロセス全体で決める。既定は英語。いつ、どのスレッドから呼んでもよい。
- `DENSIL_DEVICE` のあとは、そのエンジンを `destroy` するしかない。ほかの関数は同じエラーを返す。

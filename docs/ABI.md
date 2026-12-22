# C ABI v1

Rust(`crates/basalt-engine`)と C++ / CUDA(`engine/`)の境界。型と関数は `engine/include/basalt_abi.h` にあり、ここでは使い方の規約を定める。

## 版

- 互換性のない変更のたびに `BASALT_ABI_VERSION` を増やす。Rust は読み込み時に `basalt_abi_version()` を確かめ、違えば使わない。
- 構造体の大きさは、C++ 側の `static_assert` と Rust 側のテストで同じ数字に固定する。`basalt_config.struct_size` は、同じ版のまま片方だけ古い場合に気付くために使う。

## 所有権

| もの | 所有者 | 有効な期間 |
|---|---|---|
| `basalt_engine` | 呼び出し側が `create` で得て、`destroy` で 1 度だけ解放する | — |
| `create`、`submit`、`mask` に渡すポインタ | 呼び出し側 | 呼び出しの間だけ。エンジンは戻る前に写し取る |
| `tensor_begin` が返す領域 | エンジン | 次の `tensor_commit` まで。呼び出し側は `bytes` バイトを書く |
| `wait`、`info`、`stats`、`timeline` の書き込み先 | 呼び出し側 | 呼び出しの間だけ |
| `last_error` の文字列 | エンジン | 同じスレッドで次に失敗するまで |

`.dnst` を読むのは Rust だけで、エンジンはファイルに触れない。

## スレッド

- 1 つのエンジンの関数を、同時に複数のスレッドから呼んではならない。呼ぶスレッドが途中で変わるのは構わない。
- `submit` は仕事を渡してすぐ戻る。計算はエンジンが持つスレッドで進む。
- エンジンから Rust を呼び返すことはない。

## 呼び出し順

1. `create`
2. テンソルごとに `tensor_begin` → 書き込み → `tensor_commit`。順序は自由で、すべて 1 度ずつ渡す
3. `ready`
4. ステップごとに `submit` →(`BASALT_STEP_MASK` を指定した場合は `mask`)→ `wait`
5. `destroy`。いつでも呼べる。投入済みのステップがあれば、終わるのを待つ

同時に投入できるステップは 1 つ。順序を誤ると `BASALT_INVALID` を返し、状態は変わらない。

## ステップ

- `position` より後ろの KV は捨てられる。ローカル層の KV は `window + max_batch` 個の循環バッファなので、一周したあとに戻れるのは `max_batch` 個まで。0 へ戻すのはいつでもできる。
- 1 ステップの分け方(まとめて計算するトークン数)と、担当の割り当ては、結果に影響しない。
- 抽選に使う乱数は、`seed` と、選ぶトークンの位置だけで決まる(`NUMERICS.md`)。
- `mask` は計算の途中で渡せる。エンジンは抽選の直前で待つ。

## エラー

- C++ の例外は境界を越えない。すべて戻り値と `last_error` に変える。
- `BASALT_DEVICE` のあとは、そのエンジンを `destroy` するしかない。ほかの関数は同じエラーを返す。

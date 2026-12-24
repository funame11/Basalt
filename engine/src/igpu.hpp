#pragma once
#include "common.hpp"

#include <memory>
#include <vector>

namespace densil {

// Intel の内蔵 GPU。RAM 上の重みをコピーせずに読み、CPU と同じ結果を返す。
class Igpu {
 public:
  // 使えなければ空を返し、理由を why に書く。max_cols は行列の列数の上限。
  static std::unique_ptr<Igpu> open(size_t max_cols, std::string& why);
  ~Igpu();
  const std::string& name() const;
  // 形式 e(RAM 用の並び)の行列積を使えるようにする。submit の前に、使う形式ごとに 1 度呼ぶ。計算できない形式なら false。
  bool prepare(Enc e);
  // ページ境界から始まる RAM を登録し、番号を返す。
  int share(void* p, size_t bytes);

  struct Input {
    int q, sum, sub, scale;  // share の番号。sum と sub は、行列の形式が使わなければ -1 でよい(uses_sum、uses_sub)
    int groups, T;
  };
  struct Rows {
    int weights;       // share の番号
    size_t offset;     // その中での行列の先頭
    int rows, first;   // 行 [first, rows) を計算する。どちらも 64 の倍数
    int out;
    Enc enc = Enc::Int4;  // RAM 用の形式
    float factor = 1;     // 結果に掛ける数
  };
  // 行列ごとの計算を投入し、すぐ戻る。
  void submit(const Input& x, const std::vector<Rows>& work);
  bool done() const;
  void wait() const;  // 終わるまで待つ

 private:
  struct Impl;
  explicit Igpu(std::unique_ptr<Impl> p);
  std::unique_ptr<Impl> d;
};

}  // namespace densil

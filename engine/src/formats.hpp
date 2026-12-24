#pragma once
#include "common.hpp"

namespace densil {

// ggml の 1 ブロック(256 要素に満たない形式は、256 要素分)を、整数と単精度の係数に戻したもの。
//   値 = d[i / 16] * scale[i / 16] * value[i] - dmin * min[i / 16] + low[i / 32]
// dmin と low は、どちらかだけを使う。
// 掛ける順は左から。どの形式でも、ggml の復元と(0 の符号を除いて)ビット単位で同じ値になる。
struct Group {
  int8_t value[GROUP];
  int8_t scale[16], min[16];
  float d[16], dmin, low[8];  // 256 要素で係数が 1 つの形式では、d はすべて同じ値
};

// b はファイルの並びの 1 群。Int4 と F16、BF16、RAM だけの形式は扱わない。
void decode(Enc e, const uint8_t* b, Group& o);
// 1 群のブロックを、GPU 用の並びの順(Mat::parts の codes、aux、mul)に並べ直す。大きさは変わらない。
// IQ4 の番号は、IQ4_OPENED の番号に付け替える。MXFP4 と NVFP4 の -0 は 0 にする。
void gpu_block(Enc e, const uint8_t* b, uint8_t* out);
// 続いた n 群を、RAM 用の並び(ram_form)に開く。値を codes、係数を aux に書く。
void open_blocks(Enc e, const uint8_t* b, size_t n, uint8_t* codes, uint8_t* aux);
// 1 群を単精度に戻す。
void to_floats(const Group& o, float* out);

}  // namespace densil

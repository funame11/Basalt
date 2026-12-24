#pragma once
#include "common.hpp"

#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace densil {

// ページ境界にそろえた RAM。内蔵 GPU とコピーせずに共有できる。
class HostMem {
 public:
  HostMem() = default;
  explicit HostMem(size_t bytes);
  ~HostMem();
  HostMem(HostMem&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr, o.n_ = 0; }
  HostMem& operator=(HostMem&& o) noexcept {
    std::swap(p_, o.p_), std::swap(n_, o.n_);
    return *this;
  }
  uint8_t* data() const { return p_; }
  size_t size() const { return n_; }

 private:
  uint8_t* p_ = nullptr;
  size_t n_ = 0;
};

// 計算スレッド 1 本ごとに、動いてよい論理プロセッサの集合。性能の高いコアから並べる。0 は制限なし。
// P コアは同じ物理コアの 2 スレッド、E コアは E コア全体。1 つに固定すると、ほかのプロセスが同じ場所で
// 動き出したときに、空いているコアへ移れず 50〜100 ms 止まることがある(実測)。
std::vector<uint64_t> physical_cores();

// 電池で動いているか。分からなければ、電源につないでいると見なす。
bool on_battery();

// 計算用のスレッド。呼び出し元も 1 人分を受け持つ。
class Pool {
 public:
  explicit Pool(std::vector<uint64_t> cpus);
  ~Pool();
  int size() const { return int(cpus_.size()); }
  // 呼び出し元のスレッドを、先頭のコアの計算スレッドとして使う準備をする。
  void pin_caller() const;
  // awake の間は、待っているスレッドも眠らない。1 ステップの間だけ有効にする。
  void awake(bool on);
  // [0, n) を step ずつに分け、手の空いたスレッドから計算する。すべての区間が終わったら戻る。
  // 参加が遅れたスレッドは待たない。OS がスレッドを 1 本止めても、残りがその分を計算する。
  template <class F>
  void each(int n, int step, F&& f) {
    if (n <= 0) return;
    const std::function<void(int)> job = [&](int i) { f(i * step, std::min(n, (i + 1) * step)); };
    run((n + step - 1) / step, job);
  }

 private:
  void run(int parts, const std::function<void(int)>& job);
  // 区間を 1 つ取って計算する。残りがなければ false。
  bool work();

  std::vector<uint64_t> cpus_;
  std::vector<std::thread> threads_;
  // 上位 32 bit は仕事の番号、下位 32 bit はまだ誰も取っていない区間の数。
  // job_ と parts_ は区間を取れた後にだけ読む。取った区間が終わるまで run は戻らないので、必ず有効。
  alignas(64) std::atomic<uint64_t> ticket_{0};
  const std::function<void(int)>* job_ = nullptr;
  int parts_ = 0;
  alignas(64) std::atomic<int> left_{0};
  alignas(64) std::atomic<bool> awake_{false};
  std::atomic<bool> stop_{false};
};
}  // namespace densil

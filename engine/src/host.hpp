#pragma once
#include "common.hpp"

#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace basalt {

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

// 物理コアごとに 1 つずつ、性能の高いコアから並べた論理プロセッサの番号。
std::vector<int> physical_cores();

// 計算用のスレッド。呼び出し元も 1 人分を受け持つ。
class Pool {
 public:
  explicit Pool(std::vector<int> cpus);
  ~Pool();
  int size() const { return int(cpus_.size()); }
  // 呼び出し元のスレッドを、先頭のコアに固定する。
  void pin_caller() const;
  // awake の間は、待っているスレッドも眠らない。1 ステップの間だけ有効にする。
  void awake(bool on);
  // f を全スレッドで 1 回ずつ呼び、終わるのを待つ。
  void run(const std::function<void()>& f);
  // [0, n) を step ずつに分け、手の空いたスレッドから計算する。
  template <class F>
  void each(int n, int step, F&& f) {
    std::atomic<int> next{0};
    run([&] {
      for (int i; (i = next.fetch_add(step, std::memory_order_relaxed)) < n;) f(i, std::min(n, i + step));
    });
  }

 private:
  std::vector<int> cpus_;
  std::vector<std::thread> threads_;
  const std::function<void()>* job_ = nullptr;
  alignas(64) std::atomic<uint64_t> gen_{0};
  alignas(64) std::atomic<int> left_{0};
  alignas(64) std::atomic<bool> awake_{false};
  std::atomic<bool> stop_{false};
};

}  // namespace basalt

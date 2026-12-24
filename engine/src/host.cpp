#include "host.hpp"

#include <algorithm>
#include <bit>
#include <immintrin.h>
#ifdef _WIN32
#  include <windows.h>
#else
#  include <sys/mman.h>
#endif

namespace densil {

HostMem::HostMem(size_t bytes) : n_(pages(bytes)) {
#ifdef _WIN32
  p_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, n_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
  void* p = mmap(nullptr, n_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  p_ = p == MAP_FAILED ? nullptr : static_cast<uint8_t*>(p);
#endif
  if (!p_) fail(DENSIL_NO_MEMORY, tr("could not allocate RAM: ", "RAM を ") + std::to_string(n_ >> 20) + tr(" MiB", " MiB 確保できません"));
}

HostMem::~HostMem() {
  if (!p_) return;
#ifdef _WIN32
  VirtualFree(p_, 0, MEM_RELEASE);
#else
  munmap(p_, n_);
#endif
}

bool on_battery() {
#ifdef _WIN32
  SYSTEM_POWER_STATUS s;
  return GetSystemPowerStatus(&s) && s.ACLineStatus == 0;
#else
  return false;
#endif
}

std::vector<uint64_t> physical_cores() {
  std::vector<uint64_t> v;
#ifdef _WIN32
  DWORD n = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &n);
  std::vector<uint8_t> b(n);
  if (n && GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(b.data()), &n)) {
    struct Core {
      int level;  // 効率クラス。大きいほど性能が高い
      uint64_t mask;
    };
    std::vector<Core> cores;
    for (DWORD o = 0; o < n;) {
      const auto* i = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(b.data() + o);
      const auto& g = i->Processor.GroupMask[0];
      if (g.Group == 0) cores.push_back({i->Processor.EfficiencyClass, g.Mask});
      o += i->Size;
    }
    std::stable_sort(cores.begin(), cores.end(), [](const Core& a, const Core& b) { return a.level > b.level; });
    for (const Core& c : cores) {
      uint64_t m = c.mask;
      if (std::has_single_bit(m))
        for (const Core& o : cores)
          if (o.level == c.level) m |= o.mask;
      v.push_back(m);
    }
  }
#endif
  if (v.empty())
    for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency() / 2); ++i) v.push_back(0);
  return v;
}

static void pin(uint64_t cpus) {
#ifdef _WIN32
  if (cpus) SetThreadAffinityMask(GetCurrentThread(), cpus);
  // 1 本の遅れが全体を待たせるので、通常のプロセスより 1 段だけ優先する。スレッドは計算中しか動かない
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#else
  (void)cpus;
#endif
}

Pool::Pool(std::vector<uint64_t> cpus) : cpus_(std::move(cpus)) {
  for (size_t i = 1; i < cpus_.size(); ++i)
    threads_.emplace_back([this, cpu = cpus_[i]] {
      pin(cpu);
      while (!stop_.load(std::memory_order_acquire)) {
        const uint64_t t = ticket_.load(std::memory_order_acquire);
        if (uint32_t(t)) work();
        else if (awake_.load(std::memory_order_relaxed)) _mm_pause();
        else ticket_.wait(t, std::memory_order_acquire);
      }
    });
}

Pool::~Pool() {
  stop_ = true;
  ticket_.fetch_add(uint64_t(1) << 32, std::memory_order_release);
  ticket_.notify_all();
  for (auto& t : threads_) t.join();
}

void Pool::pin_caller() const { pin(cpus_[0]); }

void Pool::awake(bool on) {
  awake_ = on;
  if (!on) return;
  ticket_.fetch_add(uint64_t(1) << 32, std::memory_order_release);
  ticket_.notify_all();
}

bool Pool::work() {
  uint64_t t = ticket_.load(std::memory_order_acquire);
  do {
    if (!uint32_t(t)) return false;
  } while (!ticket_.compare_exchange_weak(t, t - 1, std::memory_order_acq_rel, std::memory_order_acquire));
  (*job_)(parts_ - int(uint32_t(t)));
  left_.fetch_sub(1, std::memory_order_release);
  return true;
}

void Pool::run(int parts, const std::function<void(int)>& job) {
  job_ = &job;
  parts_ = parts;
  left_.store(parts, std::memory_order_relaxed);
  const uint64_t next = (ticket_.load(std::memory_order_relaxed) >> 32) + 1;
  ticket_.store(next << 32 | uint32_t(parts), std::memory_order_release);
  if (!awake_.load(std::memory_order_relaxed)) ticket_.notify_all();
  while (work()) {}
  while (left_.load(std::memory_order_acquire)) _mm_pause();
}

}  // namespace densil

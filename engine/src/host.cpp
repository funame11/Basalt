#include "host.hpp"

#include <algorithm>
#include <immintrin.h>
#ifdef _WIN32
#  include <windows.h>
#else
#  include <sys/mman.h>
#endif

namespace basalt {

HostMem::HostMem(size_t bytes) : n_(pages(bytes)) {
#ifdef _WIN32
  p_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, n_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
  void* p = mmap(nullptr, n_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  p_ = p == MAP_FAILED ? nullptr : static_cast<uint8_t*>(p);
#endif
  if (!p_) fail(BASALT_NO_MEMORY, "RAM を " + std::to_string(n_ >> 20) + " MiB 確保できません");
}

HostMem::~HostMem() {
  if (!p_) return;
#ifdef _WIN32
  VirtualFree(p_, 0, MEM_RELEASE);
#else
  munmap(p_, n_);
#endif
}

std::vector<int> physical_cores() {
  std::vector<int> v;
#ifdef _WIN32
  DWORD n = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &n);
  std::vector<uint8_t> b(n);
  if (n && GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(b.data()), &n)) {
    std::vector<std::pair<int, int>> cores;  // {-効率クラス, 番号}
    for (DWORD o = 0; o < n;) {
      const auto* i = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(b.data() + o);
      const auto& g = i->Processor.GroupMask[0];
      unsigned long cpu;
      if (g.Group == 0 && _BitScanForward64(&cpu, g.Mask)) cores.emplace_back(-int(i->Processor.EfficiencyClass), int(cpu));
      o += i->Size;
    }
    std::sort(cores.begin(), cores.end());
    for (const auto& c : cores) v.push_back(c.second);
  }
#endif
  if (v.empty())
    for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency() / 2); ++i) v.push_back(-1);
  return v;
}

static void pin(int cpu) {
#ifdef _WIN32
  if (cpu >= 0) SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu);
#else
  (void)cpu;
#endif
}

Pool::Pool(std::vector<int> cpus) : cpus_(std::move(cpus)) {
  for (size_t i = 1; i < cpus_.size(); ++i)
    threads_.emplace_back([this, cpu = cpus_[i]] {
      pin(cpu);
      for (uint64_t seen = 0;; ++seen) {
        while (gen_.load(std::memory_order_acquire) == seen) {
          if (awake_.load(std::memory_order_relaxed)) _mm_pause();
          else gen_.wait(seen, std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_relaxed)) return;
        (*job_)();
        left_.fetch_sub(1, std::memory_order_release);
      }
    });
}

Pool::~Pool() {
  stop_ = true;
  gen_.fetch_add(1, std::memory_order_release);
  gen_.notify_all();
  for (auto& t : threads_) t.join();
}

void Pool::pin_caller() const { pin(cpus_[0]); }

void Pool::awake(bool on) {
  awake_ = on;
  if (on) run([] {});
}

void Pool::run(const std::function<void()>& f) {
  job_ = &f;
  left_.store(int(threads_.size()), std::memory_order_relaxed);
  gen_.fetch_add(1, std::memory_order_release);
  gen_.notify_all();
  f();
  while (left_.load(std::memory_order_acquire)) _mm_pause();
}

}  // namespace basalt

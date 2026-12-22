// P0-09: 実際の重みで、CPU、内蔵 GPU、PCIe 転送、RTX 4060 を同時に動かし、1 ステップの時間を測る。
#include "proto.hpp"
#include <windows.h>
#include <malloc.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>

using Clock = std::chrono::steady_clock;
static double now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
template <class X> static X* shared_alloc(size_t n) { return static_cast<X*>(VirtualAlloc(nullptr, (n * sizeof(X) + 4095) / 4096 * 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)); }

enum Role { RES, STR, RAM };
struct Args { std::string gguf, check; int T = 8, stream = 12, vram = 7229, threads = 10, igpu = 1, past = 2000; double secs = 20, report = 5; bool draft = true, profile = false; };

struct Engine {
  Args a; Gguf g; Pool pool; HostBufs hb{}; Gpu* gpu; Igpu ig; bool use_ig = false;
  int ix[9]; std::vector<Role> role; std::vector<Ffn> ffn; std::vector<int> blob;
  double f1 = .55, f2 = .55;  // 内蔵 GPU が受け持つ行の割合
  double t_wait = 0, t_p1 = 0, t_act = 0, t_p2 = 0, t_total = 0, t_pre = 0, t_igwait = 0; int steps = 0;

  static std::vector<int> cpus(int n) { std::vector<int> v{0, 2, 4, 6, 8, 10, 12, 13, 14, 15}; v.resize(n); return v; }
  explicit Engine(const Args& x) : a(x), g(x.gguf), pool(cpus(x.threads)) {
    const int T = a.T; double t0 = now();
    auto share = [&](auto*& p, size_t n) { using E = std::remove_reference_t<decltype(*p)>; p = shared_alloc<E>(n); host_register(p, (n * sizeof(E) + 4095) / 4096 * 4096); };
    share(hb.h0, size_t(D) * T); share(hb.x1, size_t(D) * T); share(hb.xsum1, 26 * T); share(hb.xs1, 26 * T); share(hb.y, size_t(D) * T);
    hb.g = shared_alloc<float>(size_t(FF) * T); hb.u = shared_alloc<float>(size_t(FF) * T); hb.p = shared_alloc<float>(size_t(FF) * T);
    hb.x2 = shared_alloc<int8_t>(size_t(FF) * T); hb.xsum2 = shared_alloc<float>(78 * T); hb.xs2 = shared_alloc<float>(78 * T);
    int* fl; share(fl, 1); hb.flag = fl;
    gpu = new Gpu(T, size_t(a.vram) << 20, g, pool, hb);
    if (a.igpu && !(use_ig = ig.init(T))) std::printf("Intel GPU not available, CPU only\n");
    if (!use_ig) f1 = f2 = 0;
    const int nres = std::min(N_LAYER - a.stream, int((gpu->free_budget() - (a.stream ? 2 * FFN_BYTES : 0) - (4 << 20)) / FFN_BYTES)), nram = N_LAYER - nres - a.stream;
    // 3 種類の担当を等間隔に混ぜる
    role.assign(N_LAYER, RAM); auto spread = [&](int n, Role r, double phase) { for (int i = 0; i < n; ++i) { int l = int((i + phase) * N_LAYER / n) % N_LAYER; while (role[l] != RAM) l = (l + 1) % N_LAYER; role[l] = r; } };
    spread(a.stream, STR, .5); spread(nres, RES, .25);
    std::vector<uint8_t> tmp(FFN_BYTES), conv(FFN_BYTES); std::vector<const uint8_t*> seq; ffn.resize(N_LAYER); blob.assign(N_LAYER, -1);
    for (int l = 0; l < N_LAYER; ++l) {
      uint8_t* p = role[l] == RAM ? shared_alloc<uint8_t>(FFN_BYTES) : tmp.data();
      size_t o = 0; for (auto* n : {"ffn_gate", "ffn_up", "ffn_down"}) { const Tensor& t = g["blk." + std::to_string(l) + "." + n + ".weight"]; repack(t, p + o, pool); o += mat_bytes(int(t.dims[1]), int(t.dims[0])); }
      if (role[l] == RES) { ffn_to_gpu_layout(p, conv.data(), pool); auto* v = gpu->alloc(FFN_BYTES); gpu->upload(v, conv.data(), FFN_BYTES); p = v; }
      if (role[l] == STR) { auto* v = static_cast<uint8_t*>(host_alloc_pinned(FFN_BYTES)); ffn_to_gpu_layout(p, v, pool); seq.push_back(v); p = v; }
      if (role[l] == RAM && use_ig) blob[l] = ig.add_shared(p, FFN_BYTES);
      ffn[l] = Ffn::at(p);
    }
    gpu->setup_stream(seq);
    if (use_ig) { void* ps[] = {hb.x1, hb.xsum1, hb.xs1, hb.g, hb.u, hb.x2, hb.xsum2, hb.xs2, hb.y}; size_t n[] = {size_t(D) * T, 104u * T, 104u * T, size_t(FF) * T * 4, size_t(FF) * T * 4, size_t(FF) * T, 312u * T, 312u * T, size_t(D) * T * 4}; for (int i = 0; i < 9; ++i) ix[i] = ig.add_shared(ps[i], n[i]); }
    std::printf("T=%d | FFN layers: %d resident, %d streamed, %d in RAM (%.2f GB) | VRAM budget %d MiB | %d CPU threads | iGPU %s | load %.0f s\n", T, nres, a.stream, nram, nram * FFN_BYTES / 1e9, a.vram, a.threads, use_ig ? ig.name.c_str() : "off", now() - t0);
  }
  static double adapt(double f, double cpu, double ig) { const double r = f / ig, c = (1 - f) / cpu; return std::clamp(f + .25 * (r / (r + c) - f), .05, .95); }
  void ram_ffn(int l) {
    const Ffn& f = ffn[l]; const int T = a.T; const uint8_t* base = f.gate.codes; auto off = [&](const void* p) { return size_t(static_cast<const uint8_t*>(p) - base); };
    double t0 = now(); gpu->wait_flag(); double t1 = now(); t_wait += t1 - t0;
    // 1. gate と up
    const int k = use_ig ? int(FF * (1 - f1)) / 64 * 64 : FF;
    if (use_ig) { ig.load_x(ix[0], 26); ig.submit(blob[l], off(f.gate.codes), off(f.gate.aux), 26, k, FF, ix[1], ix[2], ix[3]); ig.submit(blob[l], off(f.up.codes), off(f.up.aux), 26, k, FF, ix[1], ix[2], ix[4]); ig.mark(); }
    std::atomic<int> next{0};
    auto act = [&](int r, int e) { cpu_swiglu(e - r, T, hb.g + size_t(r) * T, hb.u + size_t(r) * T, hb.p + size_t(r) * T); };
    const std::function<void(int)> p1 = [&](int) { for (int r; (r = next.fetch_add(32)) < k;) { int e = std::min(k, r + 32); cpu_matmul(f.gate, r, e, T, hb.x1, hb.xsum1, hb.xs1, hb.g); cpu_matmul(f.up, r, e, T, hb.x1, hb.xsum1, hb.xs1, hb.u); act(r, e); } };
    pool.run(p1); double tc = now(); if (use_ig) while (!ig.done()) _mm_pause(); double t2 = now(); t_p1 += t2 - t1; t_igwait += t2 - tc;
    if (use_ig) f1 = adapt(f1, tc - t1, igpu_time(t1, tc, t2));
    // 2. 活性化関数と INT8 化(CPU)
    next = k; const std::function<void(int)> p2 = [&](int) { for (int r; (r = next.fetch_add(512)) < FF;) act(r, std::min(FF, r + 512)); };
    if (use_ig) pool.run(p2);
    next = 0; const std::function<void(int)> p3 = [&](int) { for (int i; (i = next.fetch_add(2)) < 78;) cpu_quant(i, i + 2, T, hb.p, hb.x2, hb.xsum2, hb.xs2); };
    pool.run(p3); double t3 = now(); t_act += t3 - t2;
    // 3. down
    const int k2 = use_ig ? int(D * (1 - f2)) / 64 * 64 : D;
    if (use_ig) { ig.load_x(ix[5], 78); ig.submit(blob[l], off(f.down.codes), off(f.down.aux), 78, k2, D, ix[6], ix[7], ix[8]); ig.mark(); }
    next = 0; const std::function<void(int)> p4 = [&](int) { for (int r; (r = next.fetch_add(16)) < k2;) cpu_matmul(f.down, r, std::min(k2, r + 16), T, hb.x2, hb.xsum2, hb.xs2, hb.y); };
    pool.run(p4); tc = now(); if (use_ig) while (!ig.done()) _mm_pause(); double t4 = now(); t_p2 += t4 - t3; t_igwait += t4 - tc;
    if (use_ig) f2 = adapt(f2, tc - t3, igpu_time(t3, tc, t4));
  }
  // CPU が先に終われば、内蔵 GPU の終了時刻が分かる。逆の場合は CPU の時間を少し下回ると見なす。
  static double igpu_time(double t0, double tc, double te) { return te - tc > 3e-6 ? te - t0 : (tc - t0) * .93; }
  void step(const int* tok, int p0, int* am) {
    const int T = a.T; double t0 = now(); std::vector<float> e(D);
    if (a.draft) gpu->draft();
    for (int t = 0; t < T; ++t) { dequant_row(g["token_embd.weight"], tok[t], e.data()); double s = 0; for (float v : e) s += double(v) * v; const float r = float(1 / std::sqrt(s / D + EPS)); for (int i = 0; i < D; ++i) hb.h0[i * T + t] = e[i] * r; }
    gpu->begin(); bool host = false; t_pre += now() - t0;
    for (int l = 0; l < N_LAYER; ++l) {
      gpu->attention(l, p0, host); host = role[l] == RAM;
      if (role[l] == RES) gpu->ffn(GpuFfn::at(ffn[l].gate.codes)); else if (role[l] == STR) gpu->ffn_streamed(); else { gpu->export_x(); ram_ffn(l); }
    }
    gpu->finish(host, am); t_total += now() - t0; ++steps;
  }
};

int main(int argc, char** argv) {
  Args a; SetConsoleOutputCP(CP_UTF8); setvbuf(stdout, nullptr, _IONBF, 0);
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--gguf") a.gguf = v; else if (k == "--check") a.check = v; else if (k == "--T") a.T = std::stoi(v); else if (k == "--stream") a.stream = std::stoi(v); else if (k == "--vram") a.vram = std::stoi(v);
    else if (k == "--threads") a.threads = std::stoi(v); else if (k == "--igpu") a.igpu = std::stoi(v); else if (k == "--secs") a.secs = std::stod(v); else if (k == "--report") a.report = std::stod(v); else if (k == "--draft") a.draft = v == "1"; else if (k == "--profile") a.profile = v == "1"; else if (k == "--past") a.past = std::stoi(v);
    else { std::printf("unknown option %s\n", k.c_str()); return 2; }
  }
  if (a.T != 8 && a.T != 16) { std::printf("T must be 8 or 16\n"); return 2; }
  Engine e(a); std::vector<int> am(a.T);
  if (!a.check.empty()) {  // 既知のトークン列を入力し、次のトークンの予測を llama.cpp の greedy 出力と比べる
    std::ifstream f(a.check); int ns; f >> ns; int ok = 0, all = 0; uint64_t hash = 1469598103934665603ull;
    for (int s = 0; s < ns; ++s) {
      int np, n; f >> np >> n; std::vector<int> t(n); for (auto& v : t) f >> v; int o = 0, c = 0; std::string miss;
      for (int p = 0; p + a.T <= n; p += a.T) { e.step(&t[p], p, am.data()); for (int j = 0; j < a.T; ++j) { hash = (hash ^ uint32_t(am[j])) * 1099511628211ull; if (p + j + 1 >= np && p + j + 1 < n) { ++c; const bool eq = am[j] == t[p + j + 1]; o += eq; if (!eq) miss += ' ' + std::to_string(p + j + 1); } } }
      std::printf("sequence %d: next token matches llama.cpp %d / %d, differs at%s\n", s, o, c, miss.c_str()); ok += o; all += c;
    }
    std::printf("total %d / %d = %.3f, output hash %016llx\n", ok, all, double(ok) / all, static_cast<unsigned long long>(hash)); return 0;
  }
  std::vector<int> tok(a.T); for (int i = 0; i < a.T; ++i) tok[i] = 1000 + i * 37;
  for (int i = 0; i < 6; ++i) e.step(tok.data(), a.past, am.data());  // 割合の調整が落ち着くまで
  if (a.profile) { e.gpu->sync(); e.gpu->profile(); return 0; }
  const double t0 = now(); std::vector<double> ms;
  while (now() - t0 < a.secs) {
    e.t_wait = e.t_p1 = e.t_act = e.t_p2 = e.t_total = e.t_pre = e.t_igwait = 0; e.steps = 0; e.gpu->stream_bytes = 0; const double w0 = now(); ms.clear();
    while (now() - w0 < a.report) { double s = now(); e.step(tok.data(), a.past, am.data()); ms.push_back((now() - s) * 1e3); }
    std::sort(ms.begin(), ms.end()); const double n = e.steps, k = 1e3 / n; int ram = int(std::count(e.role.begin(), e.role.end(), RAM));
    std::printf("t=%4.0fs step median %.0f ms (p90 %.0f) | wait GPU %.0f, gate+up %.0f, act %.1f, down %.0f (of which waiting iGPU %.1f), other %.0f ms | RAM side %.1f GB/s | PCIe %.1f GB/s | iGPU share %.2f/%.2f\n", now() - t0, ms[ms.size() / 2], ms[ms.size() * 9 / 10], e.t_wait * k, e.t_p1 * k, e.t_act * k, e.t_p2 * k, e.t_igwait * k,
      (e.t_total - e.t_wait - e.t_p1 - e.t_act - e.t_p2) * k, ram * FFN_BYTES * n / 1e9 / (e.t_p1 + e.t_p2), e.gpu->stream_bytes / 1e9 / e.t_total, e.f1, e.f2);
  }
  e.gpu->sync();
}

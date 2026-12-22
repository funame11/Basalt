#include "engine.hpp"

#include <algorithm>
#include <new>

using basalt::Engine;
using basalt::Error;

static thread_local std::string last_error;

// C++ の例外を戻り値に変える。
template <class F>
static basalt_status guard(F&& f) noexcept {
  try {
    f();
    return BASALT_OK;
  } catch (const Error& e) {
    last_error = e.what;
    return e.status;
  } catch (const std::bad_alloc&) {
    last_error = "RAM を確保できません";
    return BASALT_NO_MEMORY;
  } catch (const std::exception& e) {
    last_error = e.what();
    return BASALT_INVALID;
  }
}
static Engine& ref(basalt_engine* e) {
  if (!e) basalt::fail(BASALT_INVALID, "エンジンが NULL です");
  return *reinterpret_cast<Engine*>(e);
}
template <class T>
static T& need(T* p) {
  if (!p) basalt::fail(BASALT_INVALID, "NULL の引数です");
  return *p;
}

uint32_t basalt_abi_version(void) { return BASALT_ABI_VERSION; }
const char* basalt_last_error(void) { return last_error.c_str(); }

basalt_status basalt_engine_create(const basalt_config* c, basalt_engine** out) {
  return guard([&] { need(out) = reinterpret_cast<basalt_engine*>(new Engine(need(c))); });
}
void basalt_engine_destroy(basalt_engine* e) { delete reinterpret_cast<Engine*>(e); }

basalt_status basalt_tensor_begin(basalt_engine* e, const basalt_tensor* t, void** dst) {
  return guard([&] { need(dst) = ref(e).tensor_begin(need(t)); });
}
basalt_status basalt_tensor_commit(basalt_engine* e) {
  return guard([&] { ref(e).tensor_commit(); });
}
basalt_status basalt_engine_ready(basalt_engine* e) {
  return guard([&] { ref(e).ready(); });
}
basalt_status basalt_step_submit(basalt_engine* e, const basalt_step* s, uint64_t* ticket) {
  return guard([&] { need(ticket) = ref(e).submit(need(s)); });
}
basalt_status basalt_step_mask(basalt_engine* e, uint64_t ticket, const uint32_t* bits, uint32_t n) {
  return guard([&] { ref(e).mask(ticket, bits, n); });
}
basalt_status basalt_step_cancel(basalt_engine* e, uint64_t ticket) {
  return guard([&] { ref(e).cancel(ticket); });
}
basalt_status basalt_step_commit(basalt_engine* e, uint64_t ticket, const basalt_commit* c, uint32_t n) {
  return guard([&] { ref(e).commit(ticket, c, n); });
}
basalt_status basalt_draft_run(basalt_engine* e, const basalt_draft* d, uint32_t n, uint32_t* ids, float* scores) {
  return guard([&] { ref(e).draft(d, n, ids, scores); });
}
basalt_status basalt_kv_copy(basalt_engine* e, const uint32_t* g, uint32_t ng, const uint32_t* l, uint32_t nl) {
  return guard([&] { ref(e).kv_copy(g, ng, l, nl); });
}
basalt_status basalt_state_copy(basalt_engine* e, const uint32_t* pairs, uint32_t n) {
  return guard([&] { ref(e).state_copy(pairs, n); });
}
basalt_status basalt_engine_set_places(basalt_engine* e, const uint32_t* places, uint32_t n) {
  return guard([&] { ref(e).set_places(places, n); });
}
basalt_status basalt_step_wait(basalt_engine* e, uint64_t ticket, basalt_output* out, float* logits) {
  return guard([&] { ref(e).wait(ticket, out, logits); });
}
basalt_status basalt_engine_set_igpu_share(basalt_engine* e, float a, float b) {
  return guard([&] { ref(e).set_igpu_share(a, b); });
}
basalt_status basalt_engine_info(basalt_engine* e, basalt_info* out) {
  return guard([&] { need(out) = ref(e).info(); });
}
basalt_status basalt_engine_stats(basalt_engine* e, basalt_stats* out) {
  return guard([&] { need(out) = ref(e).stats(); });
}
basalt_status basalt_engine_timeline(basalt_engine* e, basalt_layer_time* out, uint32_t cap, uint32_t* n) {
  return guard([&] {
    const auto v = ref(e).timeline();
    need(n) = uint32_t(std::min<size_t>(cap, v.size()));
    if (*n) std::copy_n(v.begin(), *n, &need(out));
  });
}

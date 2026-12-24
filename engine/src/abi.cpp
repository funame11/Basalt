#include "engine.hpp"

#include <algorithm>
#include <new>

using densil::Engine;
using densil::Error;

static thread_local std::string last_error;

// C++ の例外を戻り値に変える。
template <class F>
static densil_status guard(F&& f) noexcept {
  try {
    f();
    return DENSIL_OK;
  } catch (const Error& e) {
    last_error = e.what;
    return e.status;
  } catch (const std::bad_alloc&) {
    last_error = densil::tr("could not allocate RAM", "RAM を確保できません");
    return DENSIL_NO_MEMORY;
  } catch (const std::exception& e) {
    last_error = e.what();
    return DENSIL_INVALID;
  }
}
static Engine& ref(densil_engine* e) {
  if (!e) densil::fail(DENSIL_INVALID, densil::tr("the engine is NULL", "エンジンが NULL です"));
  return *reinterpret_cast<Engine*>(e);
}
template <class T>
static T& need(T* p) {
  if (!p) densil::fail(DENSIL_INVALID, densil::tr("an argument is NULL", "NULL の引数です"));
  return *p;
}

uint32_t densil_abi_version(void) { return DENSIL_ABI_VERSION; }
void densil_set_language(uint32_t language) { densil::language = language; }
const char* densil_last_error(void) { return last_error.c_str(); }

densil_status densil_engine_create(const densil_config* c, densil_engine** out) {
  return guard([&] { need(out) = reinterpret_cast<densil_engine*>(new Engine(need(c))); });
}
void densil_engine_destroy(densil_engine* e) { delete reinterpret_cast<Engine*>(e); }

densil_status densil_tensor_begin(densil_engine* e, const densil_tensor* t, void** dst) {
  return guard([&] { need(dst) = ref(e).tensor_begin(need(t)); });
}
densil_status densil_tensor_commit(densil_engine* e) {
  return guard([&] { ref(e).tensor_commit(); });
}
densil_status densil_engine_ready(densil_engine* e) {
  return guard([&] { ref(e).ready(); });
}
densil_status densil_step_submit(densil_engine* e, const densil_step* s, uint64_t* ticket) {
  return guard([&] { need(ticket) = ref(e).submit(need(s)); });
}
densil_status densil_step_mask(densil_engine* e, uint64_t ticket, const uint32_t* bits, uint32_t n) {
  return guard([&] { ref(e).mask(ticket, bits, n); });
}
densil_status densil_step_cancel(densil_engine* e, uint64_t ticket) {
  return guard([&] { ref(e).cancel(ticket); });
}
densil_status densil_step_commit(densil_engine* e, uint64_t ticket, const densil_commit* c, uint32_t n) {
  return guard([&] { ref(e).commit(ticket, c, n); });
}
densil_status densil_draft_run(densil_engine* e, const densil_draft* d, uint32_t n, uint32_t* ids, float* scores, uint32_t* depth) {
  return guard([&] { ref(e).draft(d, n, ids, scores, depth); });
}
densil_status densil_kv_copy(densil_engine* e, const uint32_t* g, uint32_t ng, const uint32_t* l, uint32_t nl) {
  return guard([&] { ref(e).kv_copy(g, ng, l, nl); });
}
densil_status densil_state_copy(densil_engine* e, const uint32_t* pairs, uint32_t n) {
  return guard([&] { ref(e).state_copy(pairs, n); });
}
densil_status densil_engine_set_places(densil_engine* e, const uint32_t* places, uint32_t n) {
  return guard([&] { ref(e).set_places(places, n); });
}
densil_status densil_step_wait(densil_engine* e, uint64_t ticket, densil_output* out, float* logits) {
  return guard([&] { ref(e).wait(ticket, out, logits); });
}
densil_status densil_engine_set_igpu_share(densil_engine* e, float a, float b) {
  return guard([&] { ref(e).set_igpu_share(a, b); });
}
densil_status densil_engine_info(densil_engine* e, densil_info* out) {
  return guard([&] { need(out) = ref(e).info(); });
}
densil_status densil_engine_stats(densil_engine* e, densil_stats* out) {
  return guard([&] { need(out) = ref(e).stats(); });
}
densil_status densil_engine_timeline(densil_engine* e, densil_layer_time* out, uint32_t cap, uint32_t* n) {
  return guard([&] {
    const auto v = ref(e).timeline();
    need(n) = uint32_t(std::min<size_t>(cap, v.size()));
    if (*n) std::copy_n(v.begin(), *n, &need(out));
  });
}

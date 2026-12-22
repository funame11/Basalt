// Rust と C++ の境界となる唯一のヘッダー。C として読めることを保つ。
#ifndef BASALT_ABI_H
#define BASALT_ABI_H

#include <stdint.h>

// 互換性のない変更のたびに増やす。Rust 側は読み込み時に一致を確認する。
#define BASALT_ABI_VERSION 1u

#if defined(_WIN32)
#  if defined(BASALT_BUILDING_ENGINE)
#    define BASALT_API __declspec(dllexport)
#  else
#    define BASALT_API __declspec(dllimport)
#  endif
#else
#  define BASALT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

BASALT_API uint32_t basalt_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif

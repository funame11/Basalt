cmake_minimum_required(VERSION 4.0)
# RTX 20、30、40、50 シリーズ
set(CMAKE_CUDA_ARCHITECTURES 75 86 89 120 CACHE STRING "GPUs to build for")
# Visual C++ の再頒布パッケージがない PC でも動くようにする
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
project(densil_engine VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(CUDAToolkit REQUIRED)

if(MSVC)
  # 日本語 Windows では、CUDA のヘッダーが既定の文字コードで読めない(docs/SETUP.md)。
  # CUB は、規格に沿ったプリプロセッサを求める。
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus>")
  add_compile_definitions(NOMINMAX)
endif()

# テストからも内部の関数を呼べるよう、まずオブジェクトとしてまとめる。
add_library(engine_objects OBJECT src/cpu.cpp src/engine.cpp src/formats.cpp src/gpu.cu src/host.cpp src/igpu.cpp src/matmul.cu src/matmul_iq.cu src/matmul_block.cu)
target_include_directories(engine_objects PUBLIC include src)
target_compile_definitions(engine_objects PRIVATE CL_TARGET_OPENCL_VERSION=300 PUBLIC DENSIL_BUILDING_ENGINE)
# 積和への自動の縮約を止め、計算の順序と丸めを固定する(docs/NUMERICS.md)。
target_compile_options(engine_objects PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>"
  "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4;/WX;/wd4324>"
  "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror;-ffp-contract=off>")
if(MSVC)
  set_source_files_properties(src/cpu.cpp src/formats.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
else()
  set_source_files_properties(src/cpu.cpp src/formats.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavxvnni")
endif()
target_link_libraries(engine_objects PUBLIC CUDA::cudart_static CUDA::OpenCL)
if(WIN32)
  # OpenCL のない PC でも起動できるようにする。
  target_link_libraries(engine_objects PUBLIC delayimp)
  target_link_options(engine_objects PUBLIC /DELAYLOAD:OpenCL.dll)
endif()

add_library(densil_engine SHARED src/abi.cpp)
target_link_libraries(densil_engine PRIVATE engine_objects)
target_include_directories(densil_engine PUBLIC include)

option(DENSIL_BUILD_TESTS "Build the tests" ON)
if(DENSIL_BUILD_TESTS)
  include(FetchContent)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG 063de7e9578f82b369302001269680b4b1553359 # v1.18.0
    SYSTEM)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  include(GoogleTest)

  add_executable(densil_engine_tests src/abi.cpp tests/formats_test.cpp tests/blocks_test.cpp tests/linear_test.cpp tests/arch_test.cpp tests/engine_test.cpp tests/kernel_test.cpp)
  target_link_libraries(densil_engine_tests PRIVATE engine_objects GTest::gtest_main)
  target_compile_options(densil_engine_tests PRIVATE "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W3>")
  target_compile_definitions(densil_engine_tests PRIVATE _CRT_SECURE_NO_WARNINGS)
  gtest_discover_tests(densil_engine_tests DISCOVERY_TIMEOUT 60 PROPERTIES RUN_SERIAL ON)
endif()

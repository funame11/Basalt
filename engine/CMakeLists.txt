cmake_minimum_required(VERSION 4.0)
project(basalt_engine VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

if(MSVC)
  # 日本語 Windows では、CUDA のヘッダーが既定の文字コードで読めない(docs/SETUP.md)。
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>" "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
endif()

add_library(basalt_engine SHARED src/abi.cpp)
target_include_directories(basalt_engine PUBLIC include)
target_compile_definitions(basalt_engine PRIVATE BASALT_BUILDING_ENGINE)
target_compile_options(basalt_engine PRIVATE
  "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4;/WX>"
  "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall;-Wextra;-Werror>")

option(BASALT_BUILD_TESTS "テストをビルドする" ON)
if(BASALT_BUILD_TESTS)
  include(FetchContent)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG 063de7e9578f82b369302001269680b4b1553359 # v1.18.0
    SYSTEM)
  FetchContent_MakeAvailable(googletest)
  enable_testing()
  include(GoogleTest)

  add_executable(basalt_engine_tests tests/abi_test.cpp)
  target_link_libraries(basalt_engine_tests PRIVATE basalt_engine GTest::gtest_main)
  if(WIN32)
    add_custom_command(TARGET basalt_engine_tests POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:basalt_engine> $<TARGET_FILE_DIR:basalt_engine_tests>)
  endif()
  gtest_discover_tests(basalt_engine_tests)
endif()

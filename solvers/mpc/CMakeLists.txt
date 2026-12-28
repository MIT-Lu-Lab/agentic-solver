cmake_minimum_required(VERSION 3.16)
project(ampc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(ampc INTERFACE)
target_include_directories(ampc INTERFACE include)
target_compile_options(ampc INTERFACE -march=native -ffp-contract=fast -fno-math-errno
                                      -fno-trapping-math)

option(AMPC_BUILD_BENCH "Build the mcu-solver-benchmarks comparison against TinyMPC" OFF)
set(MCU_BENCH_DIR ${CMAKE_SOURCE_DIR}/third_party/mcu-solver-benchmarks CACHE PATH
    "Checkout of mcu-solver-benchmarks (bench/fetch_benchmarks.sh)")
if(AMPC_BUILD_BENCH)
  add_subdirectory(bench)
endif()

enable_testing()
add_executable(cart examples/cart.cpp)
target_link_libraries(cart PRIVATE ampc)
add_test(NAME example COMMAND cart)
if(EXISTS ${CMAKE_SOURCE_DIR}/tests/CMakeLists.txt)
  add_subdirectory(tests)
endif()

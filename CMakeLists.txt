cmake_minimum_required(VERSION 3.15...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# NOMINSIZE keeps the usual -O3 release flags instead of optimizing for size
nanobind_add_module(_topology NOMINSIZE topology_bindings.cpp
                    MorseComplex.cpp MergeTree.cpp UnionFind.cpp utils.cpp)
# utils.h relies on C++17 inline variables
target_compile_features(_topology PRIVATE cxx_std_17)

# Instrument the extension so tox -e cpp-coverage can measure which C++ lines
# the tests run; unoptimized, so every line maps to code
option(TOPOPY_COVERAGE "Build the extension with C++ coverage instrumentation"
       OFF)
if(TOPOPY_COVERAGE)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "TOPOPY_COVERAGE needs GCC or Clang")
  endif()
  target_compile_options(_topology PRIVATE --coverage -O0)
  target_link_options(_topology PRIVATE --coverage)
endif()

install(TARGETS _topology LIBRARY DESTINATION topopy)

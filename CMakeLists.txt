cmake_minimum_required(VERSION 3.15...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

# NOMINSIZE keeps the usual -O3 release flags instead of optimizing for size
nanobind_add_module(_topology NOMINSIZE topology_bindings.cpp
                    MorseComplex.cpp MergeTree.cpp UnionFind.cpp utils.cpp)

install(TARGETS _topology LIBRARY DESTINATION topopy)

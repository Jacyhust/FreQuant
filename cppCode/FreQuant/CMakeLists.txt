cmake_minimum_required(VERSION 3.16)

project(FreQuant LANGUAGES CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED)
find_path(CBLAS_INCLUDE_DIR NAMES cblas.h PATH_SUFFIXES openblas openblas-pthread)
find_library(OPENBLAS_LIBRARY NAMES openblas)

if(NOT CBLAS_INCLUDE_DIR OR NOT OPENBLAS_LIBRARY)
    message(FATAL_ERROR "OpenBLAS headers and library are required (install libopenblas-dev).")
endif()

add_library(frequant_options INTERFACE)
target_include_directories(frequant_options INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(frequant_options INTERFACE
    Eigen3::Eigen
    OpenMP::OpenMP_CXX
)
target_compile_options(frequant_options INTERFACE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-mavx2>
    $<$<AND:$<CONFIG:Release>,$<CXX_COMPILER_ID:GNU,Clang>>:-O3>
)

function(add_frequant_executable target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE frequant_options)
endfunction()

add_frequant_executable(packed_fullscan_bench src/packed_fullscan_bench.cpp)
add_frequant_executable(frequant_hash_index src/frequant_hash_index.cpp)
add_frequant_executable(frequant_graph src/frequant_hnsw_insert.cpp)
add_frequant_executable(frequant_simd_bench src/frequant_simd_bench.cpp)
add_frequant_executable(frequant_ordered_bench src/frequant_ordered_bench.cpp)
add_frequant_executable(frequant_revision_graph src/revision_graph/controlled_graph.cpp)
add_frequant_executable(frequant_revision_graph_query src/revision_graph/saved_graph_refine.cpp)

target_include_directories(frequant_graph PRIVATE ${CBLAS_INCLUDE_DIR})
target_link_libraries(frequant_graph PRIVATE ${OPENBLAS_LIBRARY})

if(BUILD_TESTING)
    add_frequant_executable(packed_4bit_test tests/packed_4bit_test.cpp)
    add_frequant_executable(normalization_test tests/normalization_test.cpp)
    add_frequant_executable(ordered_index_test tests/ordered_index_test.cpp)
    target_compile_options(normalization_test PRIVATE -UNDEBUG)
    add_test(NAME packed_4bit_test COMMAND packed_4bit_test)
    add_test(NAME normalization_test COMMAND normalization_test)
    add_test(NAME ordered_index_test COMMAND ordered_index_test)
endif()

option(FREQUANT_BUILD_LARGE "Build out-of-core PiPNN, LSH, and scan benchmarks" OFF)
if(FREQUANT_BUILD_LARGE)
    add_subdirectory(experiments/large)
endif()

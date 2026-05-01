cmake_minimum_required(VERSION 3.16)

project(cpu_cpp_baselines LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(quant_benchmark
    src/main.cpp
)

add_executable(cpu_repro_runner
    src/cpu_repro_runner.cpp
)

add_executable(ip_error_hist_runner
    src/ip_error_hist_runner.cpp
)

add_executable(frequant_runner
    src/frequant_runner.cpp
)

add_executable(frequant_graph_build
    src/frequant_graph_build.cpp
)

add_executable(frequant_attention
    src/frequant_attention.cpp
)

add_executable(frequant_hash_index
    src/frequant_hash_index.cpp
)

add_executable(frequant_hnsw_insert
    src/frequant_hnsw_insert.cpp
)

add_executable(frequant_distortion
    src/frequant_distortion.cpp
)

add_executable(frequant_recall_compare
    src/frequant_recall_compare.cpp
)

add_executable(frequant_simd_bench
    src/frequant_simd_bench.cpp
)

add_executable(frequant_recall_at_n
    src/frequant_recall_at_n.cpp
)

add_executable(frequant_frequency_self_eval
    src/frequant_frequency_self_eval.cpp
)

add_executable(frequant_bucket_ablation
    src/frequant_bucket_ablation.cpp
)

add_executable(frequant_estimator_pool
    src/frequant_estimator_pool.cpp
)

find_path(EIGEN3_INCLUDE_DIR Eigen/Dense
    PATHS
        /usr/include/eigen3
        ${CMAKE_CURRENT_SOURCE_DIR}/../Extended-RaBitQ/inc/third
)

if(NOT EIGEN3_INCLUDE_DIR)
    message(FATAL_ERROR "Eigen headers not found. Install libeigen3-dev or place Eigen under ../Extended-RaBitQ/inc/third.")
endif()

target_include_directories(quant_benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(cpu_repro_runner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(ip_error_hist_runner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../rabitq-turboquant-comparison/RaBitQ-Library/include
)

target_include_directories(frequant_runner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_graph_build PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_attention PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_hash_index PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_hnsw_insert PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_distortion PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_recall_compare PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_simd_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_recall_at_n PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_frequency_self_eval PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_bucket_ablation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_include_directories(frequant_estimator_pool PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
)

target_compile_options(quant_benchmark PRIVATE -O3 -Wall -Wextra)
target_compile_options(cpu_repro_runner PRIVATE -O3 -Wall -Wextra)
target_compile_options(ip_error_hist_runner PRIVATE -O3 -Wall -Wextra)
target_compile_options(frequant_runner PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_graph_build PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_attention PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_hash_index PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_hnsw_insert PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_distortion PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_recall_compare PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_simd_bench PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_recall_at_n PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_frequency_self_eval PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_bucket_ablation PRIVATE -O3 -Wall -Wextra -mavx2)
target_compile_options(frequant_estimator_pool PRIVATE -O3 -Wall -Wextra -mavx2)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(quant_benchmark PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(cpu_repro_runner PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(ip_error_hist_runner PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_runner PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_graph_build PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_attention PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_hash_index PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_hnsw_insert PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_distortion PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_recall_compare PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_recall_at_n PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_frequency_self_eval PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_bucket_ablation PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(frequant_estimator_pool PRIVATE OpenMP::OpenMP_CXX)
endif()
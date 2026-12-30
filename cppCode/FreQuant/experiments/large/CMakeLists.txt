if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "The out-of-core runners require Linux and GCC.")
endif()

set(PIPEANN_SOURCE_DIR "${PROJECT_SOURCE_DIR}/third_party/pipeann" CACHE PATH
    "PipeANN source prepared by scripts/prepare_pipeann.sh")
if(NOT EXISTS "${PIPEANN_SOURCE_DIR}/include/partition_cache.h")
    message(FATAL_ERROR "Run scripts/prepare_pipeann.sh or set PIPEANN_SOURCE_DIR to the patched tree.")
endif()

find_path(ZSTD_INCLUDE_DIR NAMES zstd.h)
find_library(ZSTD_LIBRARY NAMES zstd)
find_library(TCMALLOC_LIBRARY NAMES tcmalloc_minimal)
find_path(MKL_INCLUDE_DIR NAMES mkl_cblas.h HINTS "$ENV{MKLROOT}" PATH_SUFFIXES include mkl)
find_library(MKL_LP64 NAMES mkl_intel_lp64 HINTS "$ENV{MKLROOT}" PATH_SUFFIXES lib lib/intel64)
find_library(MKL_SEQUENTIAL NAMES mkl_sequential HINTS "$ENV{MKLROOT}" PATH_SUFFIXES lib lib/intel64)
find_library(MKL_CORE NAMES mkl_core HINTS "$ENV{MKLROOT}" PATH_SUFFIXES lib lib/intel64)
if(NOT ZSTD_INCLUDE_DIR OR NOT ZSTD_LIBRARY OR NOT TCMALLOC_LIBRARY OR NOT MKL_INCLUDE_DIR OR
   NOT MKL_LP64 OR NOT MKL_SEQUENTIAL OR NOT MKL_CORE)
    message(FATAL_ERROR "Install Zstandard, tcmalloc, and Intel MKL development libraries. Set MKLROOT if needed.")
endif()

add_library(frequant_large_options INTERFACE)
target_include_directories(frequant_large_options INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/blas" "${PIPEANN_SOURCE_DIR}/include"
    ${MKL_INCLUDE_DIR} ${ZSTD_INCLUDE_DIR})
target_compile_definitions(frequant_large_options INTERFACE USE_AVX2)
target_compile_options(frequant_large_options INTERFACE -mfma -ffunction-sections -fdata-sections)
target_link_options(frequant_large_options INTERFACE -Wl,--gc-sections -Wl,--no-as-needed)
target_link_libraries(frequant_large_options INTERFACE
    Eigen3::Eigen OpenMP::OpenMP_CXX "${MKL_LP64}" "${MKL_SEQUENTIAL}"
    "${MKL_CORE}" "${TCMALLOC_LIBRARY}" "${ZSTD_LIBRARY}" pthread dl m)

add_library(frequant_pipeann_core STATIC
    "${PIPEANN_SOURCE_DIR}/src/index.cpp"
    "${PIPEANN_SOURCE_DIR}/src/pipnn.cpp"
    "${PIPEANN_SOURCE_DIR}/src/utils/distance.cpp")
target_link_libraries(frequant_pipeann_core PRIVATE frequant_large_options)
target_compile_options(frequant_pipeann_core PRIVATE -mavx2)

foreach(target IN ITEMS pipnn_stage1 pipnn_encode pipnn_large validate_large
                        validate_large_offsets pipnn_query exact_gt stream_scan hash_kl_query
                        lsh_build lsh_query lsh_check)
    add_frequant_executable(${target} "${target}.cpp")
    target_link_libraries(${target} PRIVATE frequant_large_options)
    if(target MATCHES "^(pipnn_stage1|pipnn_large|validate_large)$")
        target_link_libraries(${target} PRIVATE frequant_pipeann_core)
    endif()
endforeach()

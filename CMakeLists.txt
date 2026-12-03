cmake_minimum_required(VERSION 3.16)
project(hnsw_quant_eval LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

option(HQE_NATIVE "Optimize distance kernels for the build machine" ON)
option(HQE_SIMD "Use SIMD distance kernels" ON)
option(HQE_BUILD_BENCHMARKS "Build the benchmark harness (macOS/Linux)" ON)

file(GLOB HQE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)
add_library(hqe STATIC ${HQE_SOURCES})
target_include_directories(hqe PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(hqe PUBLIC Threads::Threads)
if(NOT MSVC)
  target_compile_options(hqe PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Only the kernel implementation needs target ISA flags. Public headers have
# no SIMD intrinsics, so callers do not need to share the compiler target.
set(HQE_KERNEL_FLAGS "")
if(HQE_NATIVE AND NOT MSVC)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native HQE_HAS_MARCH_NATIVE)
  check_cxx_compiler_flag(-mcpu=native HQE_HAS_MCPU_NATIVE)
  if(HQE_HAS_MARCH_NATIVE)
    set(HQE_KERNEL_FLAGS -march=native)
  elseif(HQE_HAS_MCPU_NATIVE)
    set(HQE_KERNEL_FLAGS -mcpu=native)
  endif()
endif()
set_source_files_properties(src/distance.cpp src/distance_int8.cpp src/distance_sq8.cpp
  PROPERTIES COMPILE_OPTIONS "${HQE_KERNEL_FLAGS}")
if(NOT HQE_SIMD)
  target_compile_definitions(hqe PRIVATE HQE_SCALAR_ONLY=1)
endif()

# Every file in tools/ is a command line program.
file(GLOB HQE_TOOLS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tools/*.cpp)
foreach(tool_src ${HQE_TOOLS})
  get_filename_component(tool_name ${tool_src} NAME_WE)
  add_executable(${tool_name} ${tool_src})
  target_link_libraries(${tool_name} PRIVATE hqe)
endforeach()

if(HQE_BUILD_BENCHMARKS AND UNIX)
  add_library(hqe_bench STATIC benchmarks/bench_harness.cpp benchmarks/bench_metrics.cpp)
  target_include_directories(hqe_bench PUBLIC ${CMAKE_SOURCE_DIR}/benchmarks ${CMAKE_BINARY_DIR}/generated)
  target_link_libraries(hqe_bench PUBLIC hqe)
  find_package(Git QUIET)
  set(HQE_BUILD_COMMIT "unknown")
  if(GIT_FOUND)
    execute_process(COMMAND ${GIT_EXECUTABLE} describe --always --dirty --abbrev=40
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
      OUTPUT_VARIABLE HQE_BUILD_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE)
  endif()
  string(TOUPPER "${CMAKE_BUILD_TYPE}" HQE_CONFIG_UPPER)
  # Include untracked source additions as well as edits in the run identity.
  file(GLOB_RECURSE HQE_FINGERPRINT_INPUTS CONFIGURE_DEPENDS
    "${CMAKE_SOURCE_DIR}/include/*.h" "${CMAKE_SOURCE_DIR}/src/*.cpp"
    "${CMAKE_SOURCE_DIR}/src/*.h" "${CMAKE_SOURCE_DIR}/benchmarks/*.cpp"
    "${CMAKE_SOURCE_DIR}/benchmarks/*.h" "${CMAKE_SOURCE_DIR}/tools/*.cpp")
  list(APPEND HQE_FINGERPRINT_INPUTS "${CMAKE_SOURCE_DIR}/CMakeLists.txt")
  list(SORT HQE_FINGERPRINT_INPUTS)
  set(HQE_FINGERPRINT_TEXT "")
  foreach(input ${HQE_FINGERPRINT_INPUTS})
    file(SHA256 "${input}" input_hash)
    file(RELATIVE_PATH input_name "${CMAKE_SOURCE_DIR}" "${input}")
    string(APPEND HQE_FINGERPRINT_TEXT "${input_name}:${input_hash};")
  endforeach()
  string(SHA256 HQE_SOURCE_HASH "${HQE_FINGERPRINT_TEXT}")
  set(HQE_RECORDED_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${HQE_CONFIG_UPPER}}; kernel=${HQE_KERNEL_FLAGS}; HQE_SIMD=${HQE_SIMD}; config=${CMAKE_BUILD_TYPE}; source_sha256=${HQE_SOURCE_HASH}")
  configure_file(benchmarks/bench_build_info.h.in generated/bench_build_info.h @ONLY)
  foreach(bench_name sift_bench distance_bench)
    add_executable(${bench_name} benchmarks/${bench_name}.cpp)
    target_link_libraries(${bench_name} PRIVATE hqe_bench)
  endforeach()
endif()

# Every tests/test_*.cpp is a separate test program.
enable_testing()
file(GLOB HQE_TESTS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/test_*.cpp)
foreach(test_src ${HQE_TESTS})
  get_filename_component(test_name ${test_src} NAME_WE)
  if(test_name STREQUAL "test_bench_harness" AND NOT TARGET hqe_bench)
    continue()
  endif()
  add_executable(${test_name} ${test_src})
  target_link_libraries(${test_name} PRIVATE hqe)
  if(test_name STREQUAL "test_bench_harness")
    target_link_libraries(${test_name} PRIVATE hqe_bench)
  endif()
  add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

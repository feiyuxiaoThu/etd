cmake_minimum_required(VERSION 3.22)
project(otmpc_truck LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default architectures: sm_86 (RTX 3080 Ti) and sm_87 (Jetson Orin)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

option(OTMPC_BUILD_TESTS "Build parity test and KPI benchmark" ON)
option(OTMPC_BUILD_GAEART_COMPONENT "Build GaeaRT/CyberRT onboard component (requires GaeaRT SDK)" OFF)

add_library(otmpc SHARED
  src/bspline.cpp
  src/hitch_observer.cpp
  src/priors_cpu.cpp
  src/solver.cpp
  src/yaml_loader.cpp
  src/c_api.cpp
  cuda/corridor_sdf.cu
  cuda/rollout_eval.cu
  cuda/sinkhorn.cu
)

target_include_directories(otmpc
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(otmpc PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-Wall,-Wextra>
)

set_target_properties(otmpc PROPERTIES
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
)

if(OTMPC_BUILD_TESTS)
  add_executable(test_parity tests/test_parity.cpp)
  target_link_libraries(test_parity PRIVATE otmpc)

  add_executable(bench_kpi tests/bench_kpi.cpp)
  target_link_libraries(bench_kpi PRIVATE otmpc)
endif()

if(OTMPC_BUILD_GAEART_COMPONENT)
  add_library(otmpc_gaeart_component SHARED
    adapters/gaeart/otmpc_component.cpp
  )
  target_link_libraries(otmpc_gaeart_component PRIVATE otmpc gflags glog)
  target_include_directories(otmpc_gaeart_component PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/adapters/gaeart
  )
endif()

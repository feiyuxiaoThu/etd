cmake_minimum_required(VERSION 3.22)
project(otmpc_truck LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)

# Default architectures: sm_86 (RTX 3080 Ti) and sm_87 (Jetson Orin)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit REQUIRED)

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
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CUDAToolkit_INCLUDE_DIRS}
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
  set(RINA_ROOT "/rina" CACHE PATH "Path to GaeaRT/Rina deployment root")
  set(GAEA_DEPS_ROOT "/opt/gaea/deps" CACHE PATH "Path to /opt/gaea/deps inside Docker")
  find_library(PROTOBUF_LIB NAMES protobuf PATHS ${GAEA_DEPS_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(GFLAGS_LIB NAMES gflags PATHS ${GAEA_DEPS_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(GLOG_LIB NAMES glog PATHS ${GAEA_DEPS_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(GAEA_LIB NAMES gaea PATHS ${RINA_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(GAEA_PROTO_LIB NAMES gaea_proto PATHS ${RINA_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(RINA_COMMON_LIB NAMES rina_messages_common PATHS ${RINA_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(RINA_LOC_LIB NAMES rina_messages_localization PATHS ${RINA_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(RINA_PERC_LIB NAMES rina_messages_perception PATHS ${RINA_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(RINA_PLANNER_LIB NAMES rina_messages_planner PATHS ${RINA_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(RINA_PLANNING_LIB NAMES rina_messages_planning PATHS ${RINA_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
  find_library(RINA_MLP_LIB NAMES rina_messages_mlp PATHS ${RINA_ROOT}/lib NO_DEFAULT_PATH REQUIRED)

  add_library(otmpc_gaeart_component SHARED
    adapters/gaeart/otmpc_component.cpp
  )
  target_include_directories(otmpc_gaeart_component
    BEFORE PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/adapters/gaeart
      ${RINA_ROOT}/include
      ${RINA_ROOT}/include/rina_messages
      ${GAEA_DEPS_ROOT}/include
  )
  target_link_libraries(otmpc_gaeart_component
    PRIVATE
      otmpc
      ${GAEA_LIB}
      ${GAEA_PROTO_LIB}
      ${RINA_COMMON_LIB}
      ${RINA_LOC_LIB}
      ${RINA_PERC_LIB}
      ${RINA_PLANNER_LIB}
      ${RINA_PLANNING_LIB}
      ${RINA_MLP_LIB}
      ${PROTOBUF_LIB}
      ${GFLAGS_LIB}
      ${GLOG_LIB}
  )
  set_target_properties(otmpc_gaeart_component PROPERTIES
    BUILD_RPATH "${RINA_ROOT}/lib:${GAEA_DEPS_ROOT}/lib:\$ORIGIN"
    INSTALL_RPATH "/rina/lib:/opt/gaea/deps/lib:\$ORIGIN"
  )
endif()

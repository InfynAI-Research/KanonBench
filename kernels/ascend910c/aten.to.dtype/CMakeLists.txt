cmake_minimum_required(VERSION 3.19)
project(kanon_kernel LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
list(APPEND CMAKE_PREFIX_PATH "${KANON_TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
include("${KANON_ASCENDC_CMAKE}")
ascendc_library(device_code STATIC "${CMAKE_CURRENT_SOURCE_DIR}/cast.cpp")
ascendc_include_directories(device_code PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
ascendc_compile_options(device_code PRIVATE -mllvm -cce-aicore-dcci-before-kernel-end=false)
# Only the aligned, disjoint single-use DMA buffers use explicit synchronization.
ascendc_library(panel_code STATIC "${CMAKE_CURRENT_SOURCE_DIR}/panels.cpp")
ascendc_include_directories(panel_code PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
ascendc_compile_options(panel_code PRIVATE --cce-auto-sync=off -mllvm -cce-aicore-dcci-before-kernel-end=false)
set(op ${KANON_TARGET_NAME})
add_library(${op} SHARED host.cpp)
add_dependencies(${op} device_code panel_code)
target_include_directories(${op} PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/include/device_code" "${CMAKE_BINARY_DIR}/include/panel_code"
  "${KANON_TORCH_NPU_INCLUDE_DIR}" "${KANON_ASCEND_HOME}/include"
  "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
  ${TORCH_INCLUDE_DIRS} ${KANON_PYBIND11_INCLUDE_DIR})
target_link_directories(${op} PRIVATE "${KANON_TORCH_NPU_LIB_DIR}"
  "${KANON_ASCEND_HOME}/lib64" "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64")
find_library(torch_python torch_python PATHS "${KANON_TORCH_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
target_compile_definitions(${op} PRIVATE TORCH_EXTENSION_NAME=${op}
  _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI})
target_link_libraries(${op} PRIVATE "-Wl,--whole-archive" device_code "-Wl,--no-whole-archive" panel_code
  torch_npu ascendcl ${TORCH_LIBRARIES} ${torch_python} Python3::Python)
set_target_properties(${op} PROPERTIES PREFIX "")

cmake_minimum_required(VERSION 3.19)
project(kanon_kernel LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
list(APPEND CMAKE_PREFIX_PATH "${KANON_TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
set(ASCEND_KERNEL_LAUNCH_ONLY ON)
include("${KANON_ASCENDC_CMAKE}")
if(TARGET host_intf_pub)
  get_property(definitions TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_DEFINITIONS)
  list(FILTER definitions EXCLUDE REGEX "^(-D)?_GLIBCXX_USE_CXX11_ABI=")
  list(APPEND definitions "_GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI}")
  set_property(TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_DEFINITIONS "${definitions}")
  get_property(options TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_OPTIONS)
  list(FILTER options EXCLUDE REGEX "^-D_GLIBCXX_USE_CXX11_ABI=")
  set_property(TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_OPTIONS "${options}")
endif()
ascendc_library(device_code STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/row_kernel.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/general_kernel.cpp")
ascendc_include_directories(device_code PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
set(op ${KANON_TARGET_NAME})
add_library(${op} SHARED host.cpp)
target_include_directories(${op} PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/include/device_code"
  "${KANON_TORCH_NPU_INCLUDE_DIR}" "${KANON_ASCEND_HOME}/include"
  "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
  ${TORCH_INCLUDE_DIRS} ${KANON_PYBIND11_INCLUDE_DIR})
target_link_directories(${op} PRIVATE
  "${KANON_TORCH_NPU_LIB_DIR}" "${KANON_ASCEND_HOME}/lib64"
  "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64")
target_compile_definitions(${op} PRIVATE
  _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI} TORCH_EXTENSION_NAME=${op})
find_library(torch_python torch_python PATHS "${KANON_TORCH_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
target_link_libraries(${op} PRIVATE
  "-Wl,--whole-archive" device_code "-Wl,--no-whole-archive"
  torch_npu ascendcl ${TORCH_LIBRARIES} ${torch_python} Python3::Python)
set_target_properties(${op} PROPERTIES PREFIX "")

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
  get_property(host_defs TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_DEFINITIONS)
  list(FILTER host_defs EXCLUDE REGEX "^(-D)?_GLIBCXX_USE_CXX11_ABI=")
  list(APPEND host_defs _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI})
  set_property(TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_DEFINITIONS "${host_defs}")
endif()

ascendc_library(device_code STATIC ${CMAKE_CURRENT_SOURCE_DIR}/grouped_cube.cpp ${CMAKE_CURRENT_SOURCE_DIR}/grouped_fallback.cpp)
add_library(${KANON_TARGET_NAME} SHARED host.cpp)
add_dependencies(${KANON_TARGET_NAME} device_code)
target_include_directories(${KANON_TARGET_NAME} PRIVATE
  ${TORCH_INCLUDE_DIRS} ${KANON_PYBIND11_INCLUDE_DIR} ${KANON_TORCH_NPU_INCLUDE_DIR}
  ${KANON_TORCH_NPU_LIB_DIR}/../.. ${KANON_ASCEND_HOME}/include)
target_link_directories(${KANON_TARGET_NAME} PRIVATE
  ${KANON_TORCH_NPU_LIB_DIR} ${KANON_ASCEND_HOME}/lib64
  ${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64)
find_library(torch_python torch_python PATHS "${KANON_TORCH_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
target_link_libraries(${KANON_TARGET_NAME} PRIVATE device_code torch_npu ascendcl
  ${TORCH_LIBRARIES} ${torch_python} Python3::Python)
target_compile_definitions(${KANON_TARGET_NAME} PRIVATE
  _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI} TORCH_EXTENSION_NAME=${KANON_TARGET_NAME})
set_target_properties(${KANON_TARGET_NAME} PROPERTIES PREFIX "")

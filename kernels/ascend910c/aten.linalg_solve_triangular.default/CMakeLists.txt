cmake_minimum_required(VERSION 3.19)
project(triangular_solve LANGUAGES CXX)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
list(APPEND CMAKE_PREFIX_PATH "${KANON_TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
set(ASCEND_KERNEL_LAUNCH_ONLY ON)
include("${KANON_ASCENDC_CMAKE}")

if(TARGET host_intf_pub)
  get_target_property(defs host_intf_pub INTERFACE_COMPILE_DEFINITIONS)
  if(NOT defs)
    set(defs)
  endif()
  list(FILTER defs EXCLUDE REGEX "^(-D)?_GLIBCXX_USE_CXX11_ABI=")
  list(APPEND defs "_GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI}")
  set_property(TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_DEFINITIONS "${defs}")
  get_target_property(opts host_intf_pub INTERFACE_COMPILE_OPTIONS)
  if(opts)
    list(FILTER opts EXCLUDE REGEX "^-D_GLIBCXX_USE_CXX11_ABI=")
    set_property(TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_OPTIONS "${opts}")
  endif()
endif()

ascendc_library(device_code STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/resident.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/strided.cpp")
ascendc_include_directories(device_code PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
set(op ${KANON_TARGET_NAME})
add_library(${op} SHARED host.cpp)
add_dependencies(${op} device_code)
target_compile_definitions(${op} PRIVATE TORCH_EXTENSION_NAME=${op}
  _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI})
target_include_directories(${op} PRIVATE
  "${CMAKE_BINARY_DIR}/include/device_code"
  ${TORCH_INCLUDE_DIRS} ${KANON_PYBIND11_INCLUDE_DIR}
  "${KANON_TORCH_NPU_INCLUDE_DIR}"
  "${KANON_ASCEND_HOME}/include"
  "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/include")
target_link_directories(${op} PRIVATE
  "${KANON_TORCH_NPU_LIB_DIR}" "${KANON_ASCEND_HOME}/lib64"
  "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64")
find_library(torch_python torch_python PATHS "${KANON_TORCH_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
target_link_libraries(${op} PRIVATE
  "-Wl,--whole-archive" device_code "-Wl,--no-whole-archive"
  torch_npu ascendcl ${TORCH_LIBRARIES} ${torch_python} Python3::Python)
set_target_properties(${op} PROPERTIES PREFIX "")

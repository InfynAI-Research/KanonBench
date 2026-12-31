cmake_minimum_required(VERSION 3.19)
project(kanon_square LANGUAGES CXX)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
list(APPEND CMAKE_PREFIX_PATH "${KANON_TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
include("${KANON_ASCENDC_CMAKE}")
if(TARGET host_intf_pub)
  get_property(defs TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_DEFINITIONS)
  list(FILTER defs EXCLUDE REGEX "^(-D)?_GLIBCXX_USE_CXX11_ABI=")
  list(APPEND defs "_GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI}")
  set_property(TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_DEFINITIONS "${defs}")
  get_property(opts TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_OPTIONS)
  list(FILTER opts EXCLUDE REGEX "^-D_GLIBCXX_USE_CXX11_ABI=")
  set_property(TARGET host_intf_pub PROPERTY INTERFACE_COMPILE_OPTIONS "${opts}")
endif()
ascendc_library(device_code STATIC square_kernel.cpp generic_kernel.cpp)
ascendc_include_directories(device_code PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
if(TARGET device_code_host AND CMAKE_CURRENT_SOURCE_DIR MATCHES "/[.][^/]+/")
  add_custom_target(stage_host_objects
    COMMAND ${CMAKE_COMMAND} -DOBJECT_ROOT=${CMAKE_BINARY_DIR}/device_code_host_dir
      -P ${CMAKE_CURRENT_SOURCE_DIR}/stage_objects.cmake VERBATIM)
  add_dependencies(stage_host_objects device_code_host)
  add_dependencies(device_code stage_host_objects)
endif()
set(op ${KANON_TARGET_NAME})
add_library(${op} SHARED host.cpp)
target_include_directories(${op} PRIVATE "${CMAKE_BINARY_DIR}/include/device_code"
  "${KANON_TORCH_NPU_INCLUDE_DIR}" "${KANON_ASCEND_HOME}/include"
  "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/include"
  ${TORCH_INCLUDE_DIRS} ${KANON_PYBIND11_INCLUDE_DIR})
target_link_directories(${op} PRIVATE "${KANON_TORCH_NPU_LIB_DIR}"
  "${KANON_ASCEND_HOME}/lib64" "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64")
target_compile_definitions(${op} PRIVATE TORCH_EXTENSION_NAME=${op}
  _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI})
find_library(torch_python torch_python PATHS "${KANON_TORCH_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
target_link_libraries(${op} PRIVATE "-Wl,--whole-archive" device_code "-Wl,--no-whole-archive"
  torch_npu ascendcl ${TORCH_LIBRARIES} ${torch_python} Python3::Python)
set_target_properties(${op} PROPERTIES PREFIX "")

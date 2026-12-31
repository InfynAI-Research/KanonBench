cmake_minimum_required(VERSION 3.19)
project(kanon_kernel LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
list(APPEND CMAKE_PREFIX_PATH "${KANON_TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_library(torch_python torch_python PATHS "${KANON_TORCH_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
set(ASCEND_KERNEL_LAUNCH_ONLY ON CACHE BOOL "Use generated ACL launch stubs" FORCE)
include("${KANON_ASCENDC_CMAKE}")
set(ASCEND_KERNEL_LAUNCH_ONLY ON)
ascendc_library(device_code STATIC neg_kernel.cpp)
set(op ${KANON_TARGET_NAME})
add_library(${op} SHARED host.cpp)
set_target_properties(${op} PROPERTIES PREFIX "")
target_compile_definitions(${op} PRIVATE TORCH_EXTENSION_NAME=${op} _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI})
target_include_directories(${op} PRIVATE "${CMAKE_BINARY_DIR}/include/device_code"
    ${TORCH_INCLUDE_DIRS} ${KANON_PYBIND11_INCLUDE_DIR} "${KANON_TORCH_NPU_INCLUDE_DIR}"
    "${KANON_ASCEND_HOME}/include" "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/include")
target_link_directories(${op} PRIVATE "${KANON_TORCH_NPU_LIB_DIR}" "${KANON_ASCEND_HOME}/lib64"
    "${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64")
target_link_libraries(${op} PRIVATE "-Wl,--whole-archive" device_code "-Wl,--no-whole-archive"
    ${TORCH_LIBRARIES} ${torch_python} Python3::Python torch_npu ascendcl)

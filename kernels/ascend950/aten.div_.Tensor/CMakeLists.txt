cmake_minimum_required(VERSION 3.19)
project(kanon_kernel LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
list(APPEND CMAKE_PREFIX_PATH "${KANON_TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
include("${KANON_ASCENDC_CMAKE}")

# No scalar global-memory accesses in the DMA library. The scalar kernels
# are compiled separately with the default cache maintenance policy.
ascendc_library(vector_dma STATIC short_dma.cpp)
ascendc_compile_options(vector_dma PRIVATE -mllvm -cce-aicore-dcci-before-kernel-end=false --cce-auto-sync=off)
ascendc_include_directories(vector_dma PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
ascendc_library(device_code STATIC div_fp32.cpp div_fallback.cpp scalar_aic.cpp)
ascendc_include_directories(device_code PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
set(op ${KANON_TARGET_NAME})
add_library(${op} SHARED host.cpp)
add_dependencies(${op} vector_dma device_code)
target_compile_definitions(${op} PRIVATE TORCH_EXTENSION_NAME=${op} _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI})
target_include_directories(${op} PRIVATE ${TORCH_INCLUDE_DIRS} ${KANON_PYBIND11_INCLUDE_DIR}
    ${KANON_TORCH_NPU_INCLUDE_DIR} ${KANON_ASCEND_HOME}/include ${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
    ${CMAKE_BINARY_DIR}/include/vector_dma ${CMAKE_BINARY_DIR}/include/device_code)
target_link_directories(${op} PRIVATE ${KANON_TORCH_NPU_LIB_DIR} ${KANON_ASCEND_HOME}/lib64
    ${KANON_ASCEND_HOME}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64)
find_library(torch_python torch_python PATHS "${KANON_TORCH_LIB_DIR}" REQUIRED NO_DEFAULT_PATH)
target_link_libraries(${op} PRIVATE vector_dma device_code
    ascendc_runtime torch_npu ascendcl ${TORCH_LIBRARIES} ${torch_python} Python3::Python)
set_target_properties(${op} PROPERTIES PREFIX "" SUFFIX "${KANON_PYTHON_EXT_SUFFIX}")

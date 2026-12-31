cmake_minimum_required(VERSION 3.18)
project(kanon_mean LANGUAGES C CXX ASM)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION Ascend910_9382)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
        "import importlib.util, pathlib, sys; print(pathlib.Path(importlib.util.find_spec(sys.argv[1]).origin).parent)" torch
    OUTPUT_VARIABLE torch_dir OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
        "import importlib.util, pathlib, sys; print(pathlib.Path(importlib.util.find_spec(sys.argv[1]).origin).parent)" torch_npu
    OUTPUT_VARIABLE torch_npu_dir OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)

get_filename_component(cann_cmake_file "${KANON_ASCENDC_CMAKE}" REALPATH)
get_filename_component(cann_arch_dir "${cann_cmake_file}/../../.." ABSOLUTE)
if(NOT ASCEND_CANN_PACKAGE_PATH)
    if(IS_DIRECTORY "$ENV{ASCEND_HOME_PATH}")
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(IS_DIRECTORY "$ENV{ASCEND_TOOLKIT_HOME}")
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
    else()
        get_filename_component(ASCEND_CANN_PACKAGE_PATH "${cann_arch_dir}" DIRECTORY)
    endif()
endif()
include("${KANON_ASCENDC_CMAKE}")
ascendc_library(row_mean_device STATIC row_mean.cpp)
ascendc_compile_definitions(row_mean_device PRIVATE ASCENDC_DUMP=0)

set(row_mean_elf "${CMAKE_CURRENT_BINARY_DIR}/row_mean_device_merge_obj_dir/device_aiv.o")
configure_file(row_mean_image.S.in row_mean_image.S @ONLY)
set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/row_mean_image.S" PROPERTIES
    OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/row_mean.cpp"
)
Python3_add_library(${KANON_TARGET_NAME} MODULE WITH_SOABI
    mean_binding.cpp "${CMAKE_CURRENT_BINARY_DIR}/row_mean_image.S"
)
set_target_properties(${KANON_TARGET_NAME} PROPERTIES OUTPUT_NAME kanon_op)
add_dependencies(${KANON_TARGET_NAME} row_mean_device_merge_obj)
target_compile_definitions(${KANON_TARGET_NAME} PRIVATE
    _GLIBCXX_USE_CXX11_ABI=${KANON_TORCH_CXX11_ABI}
)
set(cann_roots
    "${cann_arch_dir}"
    "${ASCEND_CANN_PACKAGE_PATH}"
    "${ASCENDC_DEVKIT_PATH}"
    "$ENV{ASCEND_HOME_PATH}"
    "$ENV{ASCEND_TOOLKIT_HOME}"
)
set(ascendcl_candidates)
foreach(cann_root IN LISTS cann_roots)
    if(cann_root)
        list(APPEND ascendcl_candidates
            "${cann_root}/libascendcl.so"
            "${cann_root}/lib64/libascendcl.so"
            "${cann_root}/aarch64-linux/lib64/libascendcl.so"
            "${cann_root}/x86_64-linux/lib64/libascendcl.so"
        )
    endif()
endforeach()
find_library(ascendcl_library NAMES ascendcl PATHS ${cann_roots}
    PATH_SUFFIXES aarch64-linux/lib64 x86_64-linux/lib64 lib64
    NO_DEFAULT_PATH
)
if(NOT ascendcl_library)
    foreach(candidate IN LISTS ascendcl_candidates)
        if(EXISTS "${candidate}")
            set(ascendcl_library "${candidate}")
            break()
        endif()
    endforeach()
endif()
if(NOT ascendcl_library)
    message(FATAL_ERROR "Could not locate libascendcl.so under the CANN SDK roots")
endif()
find_path(cann_acl_include_dir acl/acl_rt.h HINTS
    ${cann_roots}
    PATH_SUFFIXES ${CMAKE_SYSTEM_PROCESSOR}-linux/include include
    REQUIRED
)
target_include_directories(${KANON_TARGET_NAME} PRIVATE
    "${torch_dir}/include"
    "${torch_dir}/include/torch/csrc/api/include"
    "${torch_npu_dir}/include"
    "${cann_acl_include_dir}"
)
target_link_libraries(${KANON_TARGET_NAME} PRIVATE
    "${torch_npu_dir}/lib/libtorch_npu.so"
    "${torch_dir}/lib/libtorch_python.so"
    "${torch_dir}/lib/libtorch.so"
    "${torch_dir}/lib/libtorch_cpu.so"
    "${torch_dir}/lib/libc10.so"
    "${ascendcl_library}"
)

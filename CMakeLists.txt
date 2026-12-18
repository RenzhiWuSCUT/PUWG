cmake_minimum_required(VERSION 3.24)
project(PUWG LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

add_executable(puwg
    src/main.cu
    src/cudaMain.cu
    src/PUWGManager.cpp
    src/UtilGeom/geom.cpp
    src/UtilSimple/simple.cpp
    third_party/fmt/format.cc
    third_party/lib_json/json_reader.cpp
    third_party/lib_json/json_value.cpp
    third_party/lib_json/json_writer.cpp
)
target_include_directories(puwg PRIVATE src third_party)
target_compile_features(puwg PRIVATE cxx_std_17 cuda_std_17)
target_link_libraries(puwg PRIVATE CUDA::cudart_static)
set_target_properties(puwg PROPERTIES CUDA_RUNTIME_LIBRARY Static
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
if(MSVC)
    target_compile_options(puwg PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
endif()

include(CTest)
if(BUILD_TESTING)
    add_test(NAME cli_help COMMAND puwg --help)
    find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME gpu_smoke
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/smoke.py" "$<TARGET_FILE:puwg>")
        set_tests_properties(gpu_smoke PROPERTIES TIMEOUT 600 LABELS GPU)
    endif()
endif()

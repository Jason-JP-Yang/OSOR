# Portable OSOR-FLUX runtime: one executable on top of the ggml C API.
# ggml itself is not built here: build.ps1 links against llama.cpp's prebuilt DLLs
# (Vulkan + CPU-variant backends, loaded at run time with ggml_backend_load_all_from_path).
cmake_minimum_required(VERSION 3.20)
project(osor_portable CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(GGML_INCLUDE_DIR "" CACHE PATH "ggml include directory (llama.cpp/ggml/include)")
set(GGML_LIB_DIR "" CACHE PATH "directory with ggml.lib and ggml-base.lib import libraries")

add_executable(osor
    src/main.cpp
    src/common.cpp
    src/image_io.cpp
    src/weights.cpp
    src/flux.cpp
    src/vae.cpp
)
target_include_directories(osor PRIVATE ${GGML_INCLUDE_DIR})
# GGML_SHARED / GGML_BACKEND_SHARED: the headers declare the API as dllimport
target_compile_definitions(osor PRIVATE _CRT_SECURE_NO_WARNINGS GGML_SHARED GGML_BACKEND_SHARED NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
target_link_libraries(osor PRIVATE ${GGML_LIB_DIR}/ggml.lib ${GGML_LIB_DIR}/ggml-base.lib windowscodecs ole32)
if (MSVC)
    target_compile_options(osor PRIVATE /W3 /utf-8 /EHsc /O2)
endif()

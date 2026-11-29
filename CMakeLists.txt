cmake_minimum_required(VERSION 3.20)
project(veldr-ai-runtime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:/utf-8>" "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
endif()

set(VELDR_LLAMA_DIR "${CMAKE_SOURCE_DIR}/third_party/llama.cpp" CACHE PATH "Path to pinned llama.cpp source tree")
set(VELDR_SHERPA_LIB_DIR "${CMAKE_SOURCE_DIR}/third_party/sherpa-onnx/lib" CACHE PATH "Path to pinned sherpa-onnx shared libraries")
set(VELDR_SHERPA_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/sherpa-onnx/include" CACHE PATH "Path to pinned sherpa-onnx C API header")
set(VELDR_NLOHMANN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/nlohmann/include" CACHE PATH "Path to pinned nlohmann/json header")
set(VELDR_AI_RUNTIME_ABI "1" CACHE STRING "veldr-ai-runtime wire ABI version")
set(VELDR_AI_RUNTIME_VERSION "0.1.0" CACHE STRING "veldr-ai-runtime version string")

option(VELDR_ENABLE_CUDA "Build ggml CUDA dynamic backend plugin" OFF)
if (APPLE)
    option(VELDR_ENABLE_METAL "Build ggml Metal dynamic backend plugin" ON)
else()
    option(VELDR_ENABLE_METAL "Build ggml Metal dynamic backend plugin" OFF)
endif()

# Place executables and shared libraries side by side in ${CMAKE_BINARY_DIR}/bin
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
foreach (cfg Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${cfg}" CFG_UPPER)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFG_UPPER} "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CFG_UPPER} "${CMAKE_BINARY_DIR}/bin")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${CFG_UPPER} "${CMAKE_BINARY_DIR}/lib")
endforeach()

set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path")
    set(CMAKE_MACOSX_RPATH ON)
elseif (UNIX)
    set(CMAKE_INSTALL_RPATH "\$ORIGIN")
endif()

find_package(Threads REQUIRED)

# Configure minimal llama.cpp build (libraries + dynamic backends only; no tools, server, HTTP, or OpenSSL).
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CUDA_NCCL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(LLAMA_FATAL_WARNINGS OFF CACHE BOOL "" FORCE)

if (APPLE)
    set(GGML_METAL ${VELDR_ENABLE_METAL} CACHE BOOL "" FORCE)
    set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
    set(GGML_ACCELERATE ON CACHE BOOL "" FORCE)
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
else()
    set(GGML_METAL OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA ${VELDR_ENABLE_CUDA} CACHE BOOL "" FORCE)
endif()

if (NOT EXISTS "${VELDR_LLAMA_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Pinned llama.cpp not found at ${VELDR_LLAMA_DIR}; run scripts/fetch-deps.sh first")
endif()
if (NOT EXISTS "${VELDR_NLOHMANN_INCLUDE_DIR}/nlohmann/json.hpp")
    message(FATAL_ERROR "Pinned nlohmann/json.hpp not found at ${VELDR_NLOHMANN_INCLUDE_DIR}; run scripts/fetch-deps.sh first")
endif()
if (NOT EXISTS "${VELDR_SHERPA_INCLUDE_DIR}/sherpa-onnx/c-api/c-api.h")
    message(FATAL_ERROR "Pinned sherpa-onnx c-api.h not found at ${VELDR_SHERPA_INCLUDE_DIR}; run scripts/fetch-deps.sh first")
endif()

add_subdirectory("${VELDR_LLAMA_DIR}" "${CMAKE_BINARY_DIR}/llama.cpp")

# ---------------------------------------------------------------------------
# 1. veldr-llama-worker
# ---------------------------------------------------------------------------
add_executable(veldr-llama-worker
    src/llama_worker/main.cpp
)
target_include_directories(veldr-llama-worker PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
    "${VELDR_NLOHMANN_INCLUDE_DIR}"
)
target_compile_definitions(veldr-llama-worker PRIVATE
    VELDR_AI_RUNTIME_ABI=${VELDR_AI_RUNTIME_ABI}
    VELDR_AI_RUNTIME_VERSION="${VELDR_AI_RUNTIME_VERSION}"
)
if (VELDR_ENABLE_CUDA)
    target_compile_definitions(veldr-llama-worker PRIVATE VELDR_WITH_CUDA=1)
endif()
if (APPLE AND VELDR_ENABLE_METAL)
    target_compile_definitions(veldr-llama-worker PRIVATE VELDR_WITH_METAL=1)
endif()
target_link_libraries(veldr-llama-worker PRIVATE llama ggml Threads::Threads)

# ---------------------------------------------------------------------------
# 2. veldr-speech-worker
# ---------------------------------------------------------------------------
find_library(SHERPA_ONNX_C_API_LIB
    NAMES sherpa-onnx-c-api libsherpa-onnx-c-api
    PATHS "${VELDR_SHERPA_LIB_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
)

add_executable(veldr-speech-worker
    src/speech_worker/main.cpp
)
target_include_directories(veldr-speech-worker PRIVATE
    "${CMAKE_SOURCE_DIR}/src"
    "${VELDR_NLOHMANN_INCLUDE_DIR}"
    "${VELDR_SHERPA_INCLUDE_DIR}"
)
target_compile_definitions(veldr-speech-worker PRIVATE
    VELDR_AI_RUNTIME_ABI=${VELDR_AI_RUNTIME_ABI}
    VELDR_AI_RUNTIME_VERSION="${VELDR_AI_RUNTIME_VERSION}"
)
target_link_libraries(veldr-speech-worker PRIVATE "${SHERPA_ONNX_C_API_LIB}" Threads::Threads)

if (NOT MSVC)
    foreach (t veldr-llama-worker veldr-speech-worker)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic)
    endforeach()
endif()

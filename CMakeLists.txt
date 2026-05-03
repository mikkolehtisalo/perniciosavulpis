cmake_minimum_required(VERSION 3.20)
project(perniciosavulpis VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()

# Hard fail on non-x86-64 — this build is x86-64 only by design.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    message(FATAL_ERROR "perniciosavulpis is x86-64 only. Detected: ${CMAKE_SYSTEM_PROCESSOR}")
endif()

add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion)

# Determinism: pin SIMD baseline and disable FMA contraction.
add_compile_options(-march=x86-64-v2 -ffp-contract=off)

# Disable everything we don't need from llama.cpp.
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(GGML_CUDA            OFF CACHE BOOL "" FORCE)
set(GGML_METAL           OFF CACHE BOOL "" FORCE)
set(GGML_BLAS            OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP          OFF CACHE BOOL "" FORCE)
set(GGML_ACCELERATE      OFF CACHE BOOL "" FORCE)
# Disable -march=native so the explicit -march=x86-64-v2 below controls SIMD.
set(GGML_NATIVE          OFF CACHE BOOL "" FORCE)

# Smoke-test model size: 1B (default, fast iteration) or 3B.
set(PV_TEST_MODEL_SIZE   "1B" CACHE STRING "Model size for llama smoke test: 1B or 3B")

add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)

add_subdirectory(src)
add_subdirectory(cli)

enable_testing()
add_subdirectory(tests)

# Install rules
install(TARGETS perniciosavulpis-cli RUNTIME DESTINATION bin)
install(FILES ${CMAKE_SOURCE_DIR}/third_party/models/Llama-3.2-1B-Instruct-Q5_K_M.gguf
        DESTINATION share/perniciosavulpis)

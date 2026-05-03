# Tests will go here

function(pv_add_test name)
    add_executable(${name} ${name}.c)
    target_link_libraries(${name} PRIVATE perniciosavulpis)
    target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/include)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

pv_add_test(test_arithmetic_coder_roundtrip)
pv_add_test(test_meteor_roundtrip)
target_link_libraries(test_meteor_roundtrip PRIVATE m)
# Text roundtrip test uses llama backend and can be slow on large inputs.
set_tests_properties(test_meteor_roundtrip PROPERTIES TIMEOUT 1200)
pv_add_test(test_distribution)
pv_add_test(test_meteor_framing)

# Honest-sampling + round-trip sanity checks (not part of ctest; build only).
add_executable(test_generate test_generate.c)
target_link_libraries(test_generate PRIVATE perniciosavulpis)
target_include_directories(test_generate PRIVATE ${CMAKE_SOURCE_DIR}/include)

add_executable(test_meteor_token_roundtrip test_meteor_token_roundtrip.c)
target_link_libraries(test_meteor_token_roundtrip PRIVATE perniciosavulpis)
target_include_directories(test_meteor_token_roundtrip PRIVATE ${CMAKE_SOURCE_DIR}/include)

# Llama smoke test: runs unconditionally; skips gracefully if model not present.
add_executable(test_llama_smoke test_llama_smoke.c)
target_link_libraries(test_llama_smoke PRIVATE perniciosavulpis m)
target_include_directories(test_llama_smoke PRIVATE ${CMAKE_SOURCE_DIR}/include)
# PV_TEST_MODEL_SIZE selects which bundled model to use (1B = fast, 3B = full).
if(PV_TEST_MODEL_SIZE STREQUAL "3B")
    target_compile_definitions(test_llama_smoke PRIVATE PV_SMOKE_USE_3B=1)
endif()
add_test(NAME test_llama_smoke COMMAND test_llama_smoke)
# A skip (exit 0 with no model) is not a failure.
set_tests_properties(test_llama_smoke PROPERTIES TIMEOUT 1200)

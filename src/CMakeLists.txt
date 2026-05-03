add_library(perniciosavulpis
    meteor.c
    arithmetic_coder.c
    mock_model.c
    distribution.c
    llama_model.c
)
target_include_directories(perniciosavulpis
    PUBLIC ${CMAKE_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(perniciosavulpis PRIVATE m llama)

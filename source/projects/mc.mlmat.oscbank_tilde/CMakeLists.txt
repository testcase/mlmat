cmake_minimum_required(VERSION 3.10...3.31)
set(AUTHOR_DOMAIN "org.tenuous")
set(COPYRIGHT_STRING "Copyright (c) 2026 Todd Ingalls")

set(C74_MIN_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../min-api)
include(${C74_MIN_API_DIR}/script/min-pretarget.cmake)

#############################################################
# MAX EXTERNAL
#############################################################

set( SOURCE_FILES
	${PROJECT_NAME}.cpp
)

add_library(
	${PROJECT_NAME}
	MODULE
	${SOURCE_FILES}
)

include_directories(SYSTEM
	"${C74_INCLUDES}"
	"../shared"
)

target_link_libraries(${PROJECT_NAME} PRIVATE ${MAX_SDK_MSP_LIBRARIES})

if (MSVC)
	target_compile_options(${PROJECT_NAME} PRIVATE /bigobj)
endif ()


#############################################################
# REFERENCE PAGE GENERATOR
#
# Regenerates docs/mc.mlmat.oscbank~.maxref.xml at build time,
# outside of Max: stock doc_generate against the min-api mock kernel,
# then the mlmat enhancements (attribute defaults, enum lists for
# the Inspector, list sizes, class discussion) -- the same output the
# old "better docs" min-api patch used to produce, with no min-api
# modification. Runs as a POST_BUILD step of the external, so the
# refpage always ends up newer than the .mxo and doc_update inside
# Max leaves the enhanced page alone.
#############################################################

if (NOT TARGET mock_kernel)
    set(C74_MOCK_TARGET_DIR "${CMAKE_BINARY_DIR}/docgen")
    add_subdirectory(${C74_MIN_API_DIR}/test/mock ${CMAKE_BINARY_DIR}/mock)
endif ()

add_executable(${PROJECT_NAME}_docgen
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tools/docgen/mc.mlmat.oscbank_tilde_docgen.cpp
    # headless link completion (see the file for why)
    ${CMAKE_CURRENT_SOURCE_DIR}/../../tools/docgen/docgen_win_stubs.cpp
)
# the docgen includes the object source via #include: track it
# for rebuilds without compiling it separately (a custom target with
# SOURCES makes CMake watch the file but never build it)
add_custom_target(${PROJECT_NAME}_docgen_src
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/mc.mlmat.oscbank_tilde.cpp
)
add_dependencies(${PROJECT_NAME}_docgen ${PROJECT_NAME}_docgen_src)
add_dependencies(${PROJECT_NAME} ${PROJECT_NAME}_docgen)

# the mock kernel is a shared library, so its dll must sit next to the
# docgen exe when the POST_BUILD step runs it: all docgen exes and the
# mock dll share one output directory (the dll location is the
# C74_MOCK_TARGET_DIR set below)
set_target_properties(${PROJECT_NAME}_docgen PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/docgen"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/docgen"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/docgen")

target_include_directories(${PROJECT_NAME}_docgen SYSTEM PRIVATE
    "${C74_INCLUDES}"
    "${C74_MIN_API_DIR}/test"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/docgen"
    "${CMAKE_CURRENT_SOURCE_DIR}/../shared"
)
target_link_libraries(${PROJECT_NAME}_docgen PRIVATE mock_kernel)
target_compile_definitions(${PROJECT_NAME}_docgen PRIVATE MIN_TEST)
set_property(TARGET ${PROJECT_NAME}_docgen PROPERTY CXX_STANDARD 17)
set_property(TARGET ${PROJECT_NAME}_docgen PROPERTY CXX_STANDARD_REQUIRED ON)

if (APPLE)
    # jit and MSP symbols referenced by the compiled-in code are
    # never called; resolve them weakly against the SDK's frameworks
    # like the min object unit tests do.
    # ORDER MATTERS: these come AFTER mock_kernel in the link line
    # (LINK_FLAGS would put them first, and ld would then bind
    # sys_getsr / sys_getblksize to the real MaxAudioAPI -- weakly,
    # null at docgen runtime, a segfault -- instead of to the mock
    # dylib's implementations)
    target_link_libraries(${PROJECT_NAME}_docgen PRIVATE
        "-Wl,-F'${MAX_SDK_JIT_INCLUDES}'"
        "-Wl,-F'${MAX_SDK_MSP_INCLUDES}'"
        "-Wl,-weak_framework,JitterAPI"
        "-Wl,-weak_framework,MaxAudioAPI")
endif ()


include(${C74_MIN_API_DIR}/script/min-posttarget.cmake)

# run the reference page generator LAST in the post-build sequence: the
# codesign step (registered by min-posttarget above) rewrites the
# external, so the page must be written after it to stay newer

add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND $<TARGET_FILE:${PROJECT_NAME}_docgen> "${CMAKE_SOURCE_DIR}/docs/mc.mlmat.oscbank~.maxref.xml"
    COMMENT "generating enhanced reference page for mc.mlmat.oscbank~"
)

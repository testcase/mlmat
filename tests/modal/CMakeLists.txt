# Regression tests for the shared modal-physics core
# (source/projects/shared/mlmat_modal_physics.hpp).
#
# modal_test.cpp checks the FEM assembly and eigensolve against the
# closed-form solutions: cantilever and free-free beam frequencies
# from the characteristic roots, the membrane spectrum against the
# exact eigenvalues of the discrete system, the constant damping
# ratio, and the shape resampling.

add_executable(mlmat_modal_test
    modal_test.cpp
)

target_link_libraries(mlmat_modal_test PRIVATE mlmat::deps)

# MSVC's <cmath> only defines M_PI with _USE_MATH_DEFINES
target_compile_definitions(mlmat_modal_test PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_USE_MATH_DEFINES>)

set_property(TARGET mlmat_modal_test PROPERTY CXX_STANDARD 17)
set_property(TARGET mlmat_modal_test PROPERTY CXX_STANDARD_REQUIRED ON)

add_test(NAME mlmat.modal COMMAND mlmat_modal_test)

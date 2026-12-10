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

# The interaction-engine tests (windowed shape gains + the contact
# models): pure C++, grades the contact physics headlessly against
# closed forms (bounce flight time, elastic transfer, energy bounds,
# bow sustain) on the same two-pole resonator form mlmat.modal~ runs.
add_executable(mlmat_modal_excite_test
    modal_excite_test.cpp
)

target_link_libraries(mlmat_modal_excite_test PRIVATE mlmat::deps)

target_compile_definitions(mlmat_modal_excite_test PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_USE_MATH_DEFINES>)

set_property(TARGET mlmat_modal_excite_test PROPERTY CXX_STANDARD 17)
set_property(TARGET mlmat_modal_excite_test PROPERTY CXX_STANDARD_REQUIRED ON)

add_test(NAME mlmat.modal.excite COMMAND mlmat_modal_excite_test)

# The modal-fit estimation tests: pure C++, grades the
# decaying-sinusoid identification (the ln-amplitude slope over
# the ring-down) against synthetic partials with known answers --
# recovery of frequency and decay rate, the gate rejections
# (lifetime, frequency wander, growth), merge and trim behavior,
# dropout spanning, and mode-index ordering.
add_executable(mlmat_modal_fit_test
    modal_fit_test.cpp
)

target_link_libraries(mlmat_modal_fit_test PRIVATE mlmat::deps)

target_compile_definitions(mlmat_modal_fit_test PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_USE_MATH_DEFINES>)

set_property(TARGET mlmat_modal_fit_test PROPERTY CXX_STANDARD 17)
set_property(TARGET mlmat_modal_fit_test PROPERTY CXX_STANDARD_REQUIRED ON)

add_test(NAME mlmat.modal.fit COMMAND mlmat_modal_fit_test)

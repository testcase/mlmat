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

# The round-B drive-calibration harness (shared/mlmat_modal_drive.hpp):
# modal~'s bank + the strike reference + the contact exciters through
# the drive view, on the exctest structures -- pins the drive
# constants so every exciter's defaults land at the strike's level on
# EVERY structure, headlessly (CI holds the exctest table).
add_executable(mlmat_modal_drive_test
    modal_drive_test.cpp
)

target_link_libraries(mlmat_modal_drive_test PRIVATE mlmat::deps)

target_compile_definitions(mlmat_modal_drive_test PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_USE_MATH_DEFINES>)

set_property(TARGET mlmat_modal_drive_test PROPERTY CXX_STANDARD 17)
set_property(TARGET mlmat_modal_drive_test PROPERTY CXX_STANDARD_REQUIRED ON)

add_test(NAME mlmat.modal.drive COMMAND mlmat_modal_drive_test)

# The drum-chain reproduction (the snare/tom fit round): a
# synthetic circular tom through the REAL analysis chain -- the
# physics, STFT, spectral_find_peaks, the MQ tracker, the fit's
# gates, the family ranking -- pinning the analysis settings'
# partial yield on dense drum material and the family selection
# (the two-parameter lattice threading must not steal a
# resolvable circular drum). Links mlmat::fft for the STFT core.
add_executable(mlmat_modal_drum_test
    modal_drum_test.cpp
)

# the stub c74_min.h in this directory (copied from the spectral
# suite) must shadow the real min header for the shared STFT core
target_include_directories(mlmat_modal_drum_test
    BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(mlmat_modal_drum_test PRIVATE mlmat::deps mlmat::fft)

target_compile_definitions(mlmat_modal_drum_test PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:_USE_MATH_DEFINES>)

set_property(TARGET mlmat_modal_drum_test PROPERTY CXX_STANDARD 17)
set_property(TARGET mlmat_modal_drum_test PROPERTY CXX_STANDARD_REQUIRED ON)

add_test(NAME mlmat.modal.drum COMMAND mlmat_modal_drum_test)

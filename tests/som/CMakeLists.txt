# Regression test for the mlmat.som SOM implementation.
#
# som_test.cpp compares the optimized implementation
# (source/projects/shared/mlmat_som.hpp) against som_reference.hpp, a
# frozen copy of the original implementation, with identical starting maps
# and seeds. The optimization changes floating point evaluation order, so
# trained maps are compared within a tight tolerance; determinism of the
# new implementation itself is checked bit-for-bit.
#
# Run with ctest from the build directory, or directly:
#   ./mlmat_som_test         parity checks only
#   ./mlmat_som_test bench   also print training timings

add_executable(mlmat_som_test
    som_test.cpp
)

target_link_libraries(mlmat_som_test PRIVATE mlmat::deps)

# the FROZEN reference (som_reference.hpp) predates 64-bit-safety
# lint and its warnings are silenced per-target rather than edited --
# the contract is bit-for-bit parity, and touching frozen code for
# lint would violate it. clang-only: the bare flag reaches MSVC as
# /Wno-shorten-64-to-32 and D8021s the build (the v0.7.2 windows
# release round)
target_compile_options(mlmat_som_test PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang>:-Wno-shorten-64-to-32>)

set_property(TARGET mlmat_som_test PROPERTY CXX_STANDARD 17)
set_property(TARGET mlmat_som_test PROPERTY CXX_STANDARD_REQUIRED ON)

add_test(NAME mlmat.som COMMAND mlmat_som_test)

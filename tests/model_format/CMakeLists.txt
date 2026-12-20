# Regression test for the model-file format gate
# (source/projects/shared/mlmat_model_format.hpp).
#
# The gate refuses model files that predate the current serialization
# format BEFORE mlpack::Load ever runs, because a format-mismatched
# file can crash the host mid-deserialization (mlpack's model classes
# are not exception-safe there -- the 2022 demo file killed Max).
#
# Run with ctest from the build directory, or directly.

add_executable(mlmat_model_format_test
    model_format_test.cpp
)

set_property(TARGET mlmat_model_format_test PROPERTY CXX_STANDARD 17)
set_property(TARGET mlmat_model_format_test PROPERTY CXX_STANDARD_REQUIRED ON)

add_test(NAME mlmat.model_format COMMAND mlmat_model_format_test)

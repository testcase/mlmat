// Regression tests for the model-file format gate
// (source/projects/shared/mlmat_model_format.hpp -- pure standard C++,
// so this grades the gate headlessly with no min, no mlpack, no Max).
//
// The gate exists because a model file from an older build of the
// package can fail MID-DESERIALIZATION, and mlpack's model classes are
// not exception-safe there: the unwind destroys partially-constructed
// trees and SEGFAULTS the host (the 2022 demo file killed Max at
// patcher open). Every load path pre-scans for the stamp BEFORE
// mlpack::Load ever runs, so these tests pin the scanner's behavior:
// stamped text, stamped binary (raw length-prefixed bytes), missing
// stamp, empty file, nonexistent file.

#include "../../source/projects/shared/mlmat_model_format.hpp"

#include <cstdio>
#include <fstream>
#include <string>

static int g_failures = 0;

static void check(bool ok, const char* what)
{
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

static void write_file(const std::string& path, const std::string& content)
{
    std::ofstream f(path, std::ios::binary);
    f << content;
}

int main()
{
    const std::string stamped = "model_format_test_stamped.json";
    const std::string bare = "model_format_test_bare.bin";
    const std::string stale = "model_format_test_stale.json";
    const std::string empty = "model_format_test_empty.json";

    // the stamped text format (cereal JSON: the token quoted)
    write_file(stamped,
        "{\"model\": {\"format\": \"mlmat-2\", \"model\": {}}}");
    // the binary format (cereal binary: raw length-prefixed bytes,
    // no quotes anywhere -- the scanner must be format-agnostic)
    write_file(bare, std::string("junk\x07mlmat-2morejunk", 5 + 7 + 8));
    // a stamp-less file (the 2022 demo file's condition)
    write_file(stale,
        "{\"mlmat.knn\": {\"cereal_class_version\": 0, \"model\": {}}}");
    write_file(empty, "");

    check(std::string(mlmat::model_format_stamp) == "mlmat-2",
          "the stamp constant");
    check(mlmat::model_file_is_current(stamped),
          "a stamped text file passes the gate");
    check(mlmat::model_file_is_current(bare),
          "a stamped binary file passes the gate (bare substring)");
    check(!mlmat::model_file_is_current(stale),
          "a stamp-less file is refused (the stale-file crash class)");
    check(!mlmat::model_file_is_current(empty),
          "an empty file is refused");
    check(!mlmat::model_file_is_current("model_format_test_nonexistent"),
          "a nonexistent path is refused");
    check(std::string(mlmat::model_file_stale_message("/x")).find(
              "predates the current serialization format")
              != std::string::npos,
          "the refusal message says what to do");

    std::remove(stamped.c_str());
    std::remove(bare.c_str());
    std::remove(stale.c_str());
    std::remove(empty.c_str());

    if (g_failures > 0) {
        std::printf("model_format: %d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("model_format: all checks passed\n");
    return 0;
}

/// @file
/// @copyright Copyright 2026 Todd Ingalls. All rights reserved.
/// @license  Use of this source code is governed by the MIT License found in the License.md file.
///
/// The model-file format stamp, shared by every model-bearing object
/// (mlmat_object.hpp's writable base and the objects with local file
/// handlers). Pure standard C++ on purpose: headless-testable with no
/// min, no mlpack, no Max.

#pragma once

#include <fstream>
#include <iterator>
#include <string>

namespace mlmat {

/// the current model-file format era. written into every model file by
/// the serialize pass (as a plain field); REQUIRED by every load path
/// via model_file_is_current BEFORE mlpack::Load ever runs.
///
/// why a gate at all: a model file from an older build of the package
/// carries an older mlpack serializer's field layout, and the current
/// loader can fail MID-DESERIALIZATION -- mlpack's model classes are
/// not exception-safe there, so the unwind destroys partially-constructed
/// trees and SEGFAULTS the host. the field evidence: the 2022 demo file
/// (mlmat-serialization-knn.json, saved by a four-year-old build) killed
/// Max at patcher open, in the destructor chain under cereal's
/// unique_ptr handling. the std::exception catches around the load
/// paths cannot catch a segv, so the refusal must happen before any
/// model object is ever constructed -- which is exactly what the raw
/// pre-scan does.
inline constexpr const char* model_format_stamp = "mlmat-2";

/// does the model file carry the current format stamp? a raw substring
/// scan over the whole file: the token appears quoted inside the text
/// formats (cereal JSON/XML string fields) and as raw length-prefixed
/// bytes in the binary format -- a bare-substring search covers all
/// three. cheap, allocation-free, and it must never touch a
/// deserializer.
inline bool model_file_is_current(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    std::string buf((std::istreambuf_iterator<char>(f)),
                    std::istreambuf_iterator<char>());
    return buf.find(model_format_stamp) != std::string::npos;
}

/// the refusal message every load path throws when the scan fails
/// (the callers' std::exception catches report it to the console).
/// BY VALUE -- a function-local static would bake the FIRST refused
/// path into the message forever.
inline std::string model_file_stale_message(const std::string& path)
{
    return std::string("Refused to load '") + path
        + "': the model file predates the current serialization format"
          " (or was written by another version of the package)."
          " Re-save the model with this version.";
}

} // namespace mlmat

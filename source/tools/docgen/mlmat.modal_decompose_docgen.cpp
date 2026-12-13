/// @file
/// Reference-page generator for mlmat.modal_decompose.
///
/// Runs outside of Max against the min-api mock kernel (the object unit
/// test pattern): constructs the object, calls stock
/// c74::min::doc_generate() to write the base page, then enhances it
/// (attribute defaults, enum lists, list sizes, class discussion -- see
/// mlmat_docgen.hpp) without any modification to min-api. Wired as a
/// POST_BUILD step of the external so the refpage always ends up newer
/// than the .mxo: doc_update inside Max then leaves the enhanced page
/// alone.

#include "c74_min.h"

// the Windows C74 SDK headers map hypot to the legacy CRT name _hypot
// (mlmat.hpp neutralizes this for the externals; the docgen pulls in
// armadillo through the object below and needs the same)
#ifdef _WIN32
#undef hypot
#endif
#include "mlmat_docgen.hpp"
#include "../../projects/mlmat.modal_decompose/mlmat.modal_decompose.cpp"

#include <filesystem>

int main(int argc, char** argv)
{
    std::string refpage = argc > 1 ? argv[1] : "docs/mlmat.modal_decompose.maxref.xml";

    // a fresh checkout has no docs/ (it is generated, not tracked)
    if (const size_t slash = refpage.rfind('/'); slash != std::string::npos) {
        std::error_code ec;
        std::filesystem::create_directories(refpage.substr(0, slash), ec);
    }

    mlmat_modal_decompose instance;

    // stock generation writes the base page ...
    c74::min::doc_generate(instance, refpage, "mlmat.modal_decompose", "mlmat_modal_decompose");

    // ... and this adds the parts the old min-api patch used to
    // emit, PLUS the bang method entry (bang arrives as the
    // usurped "outputmatrix" mop method, so min's method map never
    // contains it -- the page's primary trigger, injected from the
    // object's c_methods() metadata table)
    mlmat::doc_enhance(instance, refpage);
    std::vector<mlmat::c_method_t> c_meths;
    for (const auto& m : mlmat_modal_decompose::c_methods())
        c_meths.push_back({ m.name, m.digest, m.description });
    mlmat::doc_inject_methods(refpage, c_meths);

    return 0;
}

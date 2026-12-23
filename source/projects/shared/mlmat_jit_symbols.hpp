/// @file
/// Jitter-symbol readiness and jit-class registration for objects
/// that create jit matrices without being jit classes themselves.
///
/// jit.symbols.h declares the _jit_sym_* globals as plain externs,
/// so every external binds directly to the JitterAPI shim's
/// storage. Those values are populated only when Jitter
/// initializes -- which Max 9 does lazily, and the wake-up call is
/// jit_class_new, the first thing every jit object's setup makes.
/// min's wrapper only registers a jit class for matrix_operator
/// classes (c74_min_object_wrapper.h), so every jit-wrapped object
/// in the package wakes the shim at bundle load -- a PLAIN min
/// object that touches jit symbols never does. the one consumer
/// is mlmat.modal~ (a plain audio object reading _jit_sym_* for
/// its "jit_matrix <name>" intake): in a fresh Max session with
/// no jit content the symbols read NULL and every matrix intake
/// fails (hit 2026-12). the jit-wrapped objects (the decompose,
/// the fit) need none of this -- their own jitclass_setup is the
/// wake-up; the decompose keeps the jit_symbols_ready() backstop
/// only as a no-cost guard on its symbol-touching path (modal_fit's
/// former include of this header was vestigial, removed).
///
/// register_jit_class() makes the same wake-up call with a
/// never-instantiated class: call it once from a maxclass_setup
/// message. jit_symbols_ready() is the cheap guard (plus backstop)
/// for the places that read the symbols.
///
/// @license    Use of this source code is governed by the MIT License found in the License.md file.

#pragma once

#include "c74_min.h"

namespace mlmat {

/// register a (never-instantiated) jit class under the given name.
/// The jit_class_new call is what wakes the JitterAPI shim's lazy
/// init -- the same first call every jit object's setup makes --
/// populating the _jit_sym_* globals. call once from a
/// maxclass_setup message (min calls that hook for every object,
/// plain or matrix_operator, at bundle load).
inline void register_jit_class(const char* name)
{
    if (c74::max::jit_class_findbyname(c74::max::gensym(name)))
        return;
    auto* c = c74::max::jit_class_new(name, nullptr, nullptr, 0, 0);
    if (c)
        c74::max::jit_class_register(c);
}

/// true when the JitterAPI symbol globals are usable. main thread
/// only. normally guaranteed by register_jit_class at setup; this
/// backstop forces the init if that has not happened yet.
inline bool jit_symbols_ready()
{
    if (c74::max::_jit_sym_float64 && c74::max::_jit_sym_jit_matrix)
        return true;

    // backstop: force the shim's lazy init if the setup-time
    // registration has not happened for some reason
    register_jit_class("mlmat_modal_init");

    return (c74::max::_jit_sym_float64 && c74::max::_jit_sym_jit_matrix);
}

} // namespace mlmat

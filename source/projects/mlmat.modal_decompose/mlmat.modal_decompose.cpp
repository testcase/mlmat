/// @file
/// mlmat.modal_decompose: build the mass/stiffness matrices of a
/// parameterized resonant structure (free-free bar, cantilever beam,
/// fixed rectangular membrane), solve the generalized eigenproblem
/// K phi = omega^2 M phi (Cholesky reduction + symmetric eigensolve,
/// armadillo), and output two float64 jit matrices on bang through
/// two MATRIX outlets -- a jit mop generator, following the
/// buffer_stft pattern (custom mop, MAX_JIT_MOP_FLAGS_OWN_OUTPUTMATRIX:
/// bang arrives as the "outputmatrix" method, usurped to start the
/// solve):
///   outlet 0 (matrix) -- modal parameters: jit dim (modes, 1),
///     plane 0 = frequency (Hz), plane 1 = decay rate (1/s),
///     plane 2 = modal mass (kg, in the published max-abs-normalized
///     shape convention -- the physical anchor mlmat.modal~'s contact
///     objects use to drive the bank with real forces)
///   outlet 1 (matrix) -- mode shapes: a 1D position scan for the
///     line structures (jit dim (modes, positions), max-abs
///     normalized), or the raw 2D node grid for membrane and plate
///     (jit dim (x nodes, y nodes, modes))
/// mlmat.modal~ consumes both directly (its jit_matrix intake);
/// any Jitter object can inspect them. The physics core lives in
/// shared/mlmat_modal_physics.hpp (shared with the regression tests,
/// which check the numerics against the closed-form solutions).
///
/// The solve runs on a WORKER THREAD (armadillo only, no Max/jit
/// calls): large meshes take seconds. The worker posts its results
/// back with a deferring timer; on the main thread the output
/// matrices are filled (dimstride is in BYTES -- step on uchar*,
/// see the AGENTS.md trap) and pushed out with
/// max_jit_mop_outputmatrix, which sends "jit_matrix <name>" from
/// each matrix outlet.
///
/// @license    Use of this source code is governed by the MIT License found in the License.md file.

#include "c74_min.h"

#ifdef _WIN32
#undef hypot
#endif
#include "../shared/mlmat_jit_symbols.hpp"
#include "../shared/mlmat_modal_physics.hpp"

#include <armadillo>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef MIN_DISCUSSION
#define MIN_DISCUSSION static constexpr const char* class_discussion
#endif

using namespace c74;
using namespace c74::min;

// trampolines into the class (defined after MIN_EXTERNAL, like the
// buffer objects)
max::t_jit_err mlmat_modal_matrix_calc(max::t_object* x, max::t_object* inputs, max::t_object* outputs);
void mlmat_modal_outputmatrix(max_jit_wrapper* x);
void mlmat_modal_assist(void* x, void* b, long io, long index, char* s);

// max wrapper from the jit object (the "maxwrapper" obex key, see
// max.jit.mop.h; the same helper as shared/mlmat_object.hpp, which
// this object does not otherwise include)
static max::t_object* maxob_from_jitob(max::t_object* job)
{
    max::t_object* mwrap = nullptr;
    max::object_obex_lookup(job, max::gensym("maxwrapper"), &mwrap);
    return mwrap;
}

class mlmat_modal_decompose : public object<mlmat_modal_decompose>, public matrix_operator<>
{
    // everything the worker needs, snapshotted on the main thread
    // (no default member initializers: the snapshot handler sets
    // every field; declared at the top because member function
    // signatures need the types complete)
    struct request_t {
        bool is_bar, is_beam, is_membrane, is_string, is_rod, is_tube, is_plate, is_circular;
        double length, youngs, density, area, inertia, width, height,
               tension, damping;
        double dampalpha, dampbeta;
        double radius, temperature, thickness, poisson;
        bool sealed;
        int elements, nx, ny, count, shapepositions;
        // tone holes (the tube): (position, openness) pairs and the
        // holes' own geometry
        std::vector<std::pair<double, double>> holes;
        double hole_radius, hole_depth, hole_loss;
    };

    // the worker's result, handed to the main thread through the timer
    struct result_t {
        std::string type_name;
        std::string error;
        std::vector<double> freqs;
        std::vector<double> sigmas;
        std::vector<double> masses;  ///< modal mass per mode, kg (published-shape convention)
        arma::mat shapes;      // 1D: (shapepositions x modes), resampled;
                               // 2D (grid_x/grid_y set): the raw node grid
        size_t grid_x = 0;     // 0 for 1D scans; the x node count for 2D grids
        size_t grid_y = 0;     // the y node count for 2D grids
        double pitch_hz = 0.0; ///< the perceived pitch out the dumpout (0 = none)
        std::vector<double> loss; ///< per-mode tone-hole dissipation contribution
                                   ///< (the tube; empty = none) -- published on
                                   ///< parameter plane 3 so mlmat.modal~ can
                                   ///< separate the structure's own damping from
                                   ///< the holes' and derive the reed's calib
    };

public:
    MIN_DESCRIPTION    { "Solve the modes of a resonant structure (bar, beam or membrane) and output the modal parameters and mode shapes as matrices." };
    MIN_TAGS        { "jitter, mlmat, analysis" };
    MIN_AUTHOR        { "Todd Ingalls" };
    MIN_RELATED        { "mlmat.modal~, mlmat.buffer_stft, jit.matrix" };
    MIN_DISCUSSION  {"Send bang to solve the current structure's modes and output two matrices from the two matrix outlets. Choose the structure with <at>structure</at>: bar (a free-free flexural beam, marimba-style), beam (a fixed-free cantilever), membrane (a rectangle fixed on all edges), string (a wire under tension, fixed at both ends), rod (longitudinal waves, free-free), tube (an air column, naturally driven by a flow signal; <at>sealed</at> 1 for a stopped pipe), plate (a simply-supported rectangle, Kirchhoff) or circular (a round drum head, fixed rim; <at>nx</at> radial rings, <at>ny</at> angular sectors, <at>radius</at> the head radius). A pluck releases a static displacement and a strike injects velocity (a hammer blow); lateral plucks excite flexural bar modes, not a rod's longitudinal ones. For bar and beam the physical parameters are <at>length</at> (m), <at>elements</at>, <at>youngs</at> (GPa), <at>density</at> (kg/m^3), <at>area</at> (mm^2) and <at>inertia</at> (mm^4). A string is <at>length</at> (m), <at>tension</at> (N), <at>density</at> (kg/m^3) and <at>area</at> (mm^2, the wire cross-section: mu = rho A); a nonzero <at>inertia</at> adds bending stiffness, the stiff-string shimmer (a round wire of diameter d in mm uses pi d^4 over 64); a rod is the beam's set minus <at>inertia</at>. For membrane they are <at>nx</at>, <at>ny</at>, <at>width</at> (m), <at>height</at> (m), <at>tension</at> (N/m) and <at>density</at> (kg/m^2, mass per area); <at>nx</at> and <at>ny</at> set both the solve grid and the striking resolution. A tube is <at>length</at> (m), <at>radius</at> (m, end correction) and <at>temperature</at> (degrees Celsius); a plate is <at>nx</at>, <at>ny</at>, <at>width</at> (m), <at>height</at> (m), <at>thickness</at> (m), <at>youngs</at> (GPa), <at>density</at> (kg/m^3) and <at>poisson</at>. A tube carries tone holes -- the chromatic woodwind: place them with the <at>holes</at> message (holes pos openness; holes clear), or load a whole fingering from a named 1-plane single-row matrix with the fingering message (the openness sampled along the tube, drawable and MIDI-automatable from anything that writes a jit matrix). An open hole is an acoustic vent at its grid node: the first open hole from the sealed end sets the effective length, a partial hole shades in between (cross-fingering), and the pitch always sits a little below the hard-truncation value because the hole's chimney inertance keeps it from being a perfect node -- real woodwind behavior. Each open hole also DISSIPATES: its chimney's thermo-viscous boundary-layer loss adds to every mode's decay in proportion to its squared shape at the hole, so modes with an antinode at an open hole damp fast while the fundamental (whose node sits at its first open hole) is spared -- the open-hole-lattice cutoff of real woodwinds. <at>holeloss</at> scales the loss (1 the clean-hole estimate, more for dirty holes). Tube solves are sub-millisecond: every holes or fingering message re-solves immediately, and mlmat.modal~ carries its ringing state across the matrix flip, so a held note glides to the new fingering. The hole loss rides in the parameter matrix, not just the sound: plane 3 of outlet 0 carries each mode's tone-hole dissipation contribution (plane 1 holds the total decay), from which mlmat.modal~ derives the reed's calibration constant -- the loss-free fundamental's impedance -- so the reed's loop gain stays physical across fingerings with no extra wiring. Damping is a constant modal ratio in percent of critical (<at>damping</at> 0.1 is a bell, 0.2 a steel bar, 2 wood, 3 to 8 a drum head) plus optional Rayleigh terms: <at>dampalpha</at> falls with frequency (boundary and clamp losses) and <at>dampbeta</at> grows with frequency (air and internal losses -- drum heads want 1 to 10); each is the additional damping percent at 1 kHz. Outlet 0 sends the modal parameter matrix (plane 0 = frequency in Hz, plane 1 = decay rate, plane 2 = modal mass in kg -- the physical anchor for mlmat.modal~'s contact objects; plane 3 = the tone-hole dissipation contribution, 0 without holes); outlet 1 sends the mode shapes: a 1D position scan for the line structures, or the full 2D node grid for membrane and plate (every mode strikeable anywhere on the surface). mlmat.modal~ expects them as its two matrix inputs. The matrices are plain jit data -- process them between this object and mlmat.modal~: jit.xfade crossfades two solved structures (a bar dissolving into a string, mode by mode), jit.op edits planes per mode (plane 0 = individual mode transposition, plane 1 = decay-vs-frequency curves, the shapes matrix is spatial data for jit.fft or jit.noise), and anything that writes a matrix is an instrument editor. Every successful solve also reports the model's perceived pitch from the dumpout as a pitch message followed by the frequency in raw Hz: the first partial for the line structures, bars and beams (struck-bar pitch perception is the first partial), and 0 for the membrane, plate and circular structures, which have no pitch percept. Large meshes take seconds to solve: bang explicitly rather than on attribute changes. A new bang while solving re-solves when the current one finishes -- last-write-wins, so dragged parameters converge on their final value."};

    // --- structure ---
    // (the attribute is named "structure", not "type": the mop wrap
    // installs the standard jit-matrix "type" attribute on the max
    // wrapper, and a same-named attribute would be swallowed by it)
    attribute<min::symbol> type { this, "structure", "bar",
        description {
            "Structure to solve: bar, beam, membrane, string, rod, tube, plate or circular. Bar is a free-free flexural beam (marimba-style), beam a fixed-free cantilever, membrane a rectangle fixed on all edges, string a wire under tension fixed at both ends, rod a free-free longitudinal wave guide excited by axial strikes, tube an air column (stopped with @sealed), plate a simply-supported rectangle, circular a round drum head."
        },
        range {"bar", "beam", "membrane", "string", "rod", "tube", "plate", "circular"}
    };

    // --- beam / bar parameters ---
    attribute<double> length { this, "length", 0.6,
        description {
            "Bar, beam, string, rod or tube length in meters."
        },
        range {0.01, 100.0}
    };

    attribute<int, threadsafe::no, limit::clamp> elements { this, "elements", 32,
        description {
            "Number of 1D elements for bar, beam, string or rod (more is more accurate and slower)."
        },
        range {4, 128}
    };

    attribute<double> youngs { this, "youngs", 200.0,
        description {
            "Young's modulus in GPa (bar, beam, rod and plate): steel 200, aluminum 70, glass 70, wood 10, rubber 0.01."
        },
        range {1.0e-4, 1000.0}
    };

    attribute<double> density { this, "density", 7850.0,
        description {
            "Density in kg per cubic meter (bar, beam, rod, string wire and plate) or kg per square meter (membrane and circular membrane)."
        },
        range {1.0, 20000.0}
    };

    attribute<double> area { this, "area", 180.0,
        description {
            "Cross-section area in square millimeters (bar, beam and rod; for a string the wire cross-section, e.g. 0.008 for a 0.010 inch steel wire)."
        },
        range {0.001, 1.0e6}
    };

    attribute<double> inertia { this, "inertia", 0.0,
        description {
            "Second moment of area in mm to the fourth. 0 (the default) is the ideal string or rod; nonzero adds bending stiffness (the stiff-string shimmer; a round wire of diameter d in mm uses pi d^4 over 64). For bar and beam, 0 uses the built-in steel-bar default (540 mm^4); set your own for a specific profile (a rectangle of width w and thickness t in mm uses w times t cubed over 12)."
        },
        range {0.0, 1.0e9}
    };

    // --- membrane / plate grid ---
    attribute<int, threadsafe::no, limit::clamp> nx { this, "nx", 12,
        description {
            "Membrane or plate interior nodes along x, or circular-membrane radial rings (grid resolution; more is more accurate and slower)."
        },
        range {2, 40}
    };

    attribute<int, threadsafe::no, limit::clamp> ny { this, "ny", 8,
        description {
            "Membrane or plate interior nodes along y, or circular-membrane angular sectors (grid resolution; more is more accurate and slower)."
        },
        range {2, 40}
    };

    attribute<double> width { this, "width", 0.5,
        description {
            "Membrane or plate width in meters (x direction)."
        },
        range {0.01, 100.0}
    };

    attribute<double> height { this, "height", 0.3,
        description {
            "Membrane or plate height in meters (y direction)."
        },
        range {0.01, 100.0}
    };

    attribute<double> tension { this, "tension", 500.0,
        description {
            "Membrane and circular-membrane tension in N per meter; string tension in N."
        },
        range {0.1, 1.0e6}
    };

    // --- solve parameters ---
    attribute<double> damping { this, "damping", 0.2,
        description {
            "Constant modal damping ratio in percent of critical: 0.1 rings like a bell, 0.2 a steel bar, 2 wood, 3 to 8 a drum head, 20 heavily damped."
        },
        range {0.0001, 100.0}
    };

    attribute<double> dampalpha { this, "dampalpha", 0.0,
        description {
            "Rayleigh damping that falls with frequency (boundary and clamp losses, e.g. a bar on a soft mount): the additional damping percent at 1 kHz, ten times larger at 100 Hz. 0 disables."
        },
        range {0.0, 100.0}
    };

    attribute<double> dampbeta { this, "dampbeta", 0.0,
        description {
            "Rayleigh damping that grows with frequency (air and internal losses, dominant in drum heads): the additional damping percent at 1 kHz, ten times smaller at 100 Hz. 0 disables."
        },
        range {0.0, 100.0}
    };

    // --- tube parameters ---
    attribute<double> radius { this, "radius", 0.01,
        description {
            "Tube inner radius (for the end correction) or circular membrane radius, in meters."
        },
        range {0.0001, 1.0}
    };

    attribute<double> temperature { this, "temperature", 20.0,
        description {
            "Air temperature in degrees Celsius for a tube: the speed of sound is 331.3 + 0.606 times the temperature."
        },
        range {-50.0, 100.0}
    };

    attribute<bool, threadsafe::no> sealed { this, "sealed", false,
        description {
            "For a tube: seal one end (a stopped pipe -- odd harmonics only)."
        }
    };

    // --- tube tone holes (the chromatic woodwind) ---
    attribute<double> holeradius { this, "holeradius", 0.003,
        description {
            "Tone hole radius in meters (with @holedepth, the hole's acoustic inertance -- how hard it vents). A hole near the bore radius with a shallow chimney vents hard; the first open hole from the sealed end sets the effective length. Holes are placed with the holes message."
        },
        range {0.0001, 0.1}
    };

    attribute<double> holedepth { this, "holedepth", 0.002,
        description {
            "Tone hole chimney depth in meters. The hole's inertance uses the chimney plus both end corrections (1.7 radii), so the pitch always sits a little below the hard-truncation value -- real woodwind behavior."
        },
        range {0.0, 0.5}
    };

    attribute<double> holeloss { this, "holeloss", 1.0,
        description {
            "Tone hole dissipation multiplier on the chimney's thermo-viscous boundary-layer loss (1 = the clean-hole estimate). Open holes are a first-order loss term: each mode's decay gains a contribution proportional to its squared shape at the hole, so a hole near a mode's pressure node costs that mode little while a hole near its antinode damps it hard -- the register key mechanism. Raise this for dirty or leaky holes."
        },
        range {0.0, 100.0}
    };

    // the current fingering: (position, openness) pairs, main thread
    std::vector<std::pair<double, double>> m_holes;

    // the holes message: holes <pos> <openness> places or updates a
    // tone hole (position 0-1, 0 = the open end, 1 = the sealed
    // mouthpiece end; openness 0 closed to 1 the full hole area);
    // holes <pos> closes it; holes clear removes all. the tube
    // solves are sub-millisecond, so each message triggers a fresh
    // async solve directly (the same last-write-wins stream a
    // dragged parameter produces)
    message<> holes { this, "holes",
        "Place, update, close or clear the tube's tone holes: holes pos openness (0-1, 1 = the full hole), holes pos closes that hole, holes clear removes all. Each message re-solves the tube immediately (sub-millisecond), and mlmat.modal~ carries its ringing state across the flip, so the note holds while fingering.",
        MIN_FUNCTION {
            if (args.empty())
                return {};
            if (atom(args[0]) == "clear") {
                m_holes.clear();
            } else {
                const double pos = std::max(0.0, std::min(1.0, static_cast<double>(args[0])));
                double open = 0.0;
                if (args.size() > 1)
                    open = std::max(0.0, std::min(1.0, static_cast<double>(args[1])));
                // update-or-insert at that position
                bool found = false;
                for (auto& h : m_holes) {
                    if (std::abs(h.first - pos) < 1e-9) {
                        h.second = open;
                        found = true;
                        break;
                    }
                }
                if (!found)
                    m_holes.push_back({ pos, open });
            }
            if (type != min::symbol("tube")) {
                cerr << "tone holes apply to the tube structure." << endl;
                return {};
            }
            start_solve();
            return {};
        }
    };

    // the fingering matrix: a 1-plane 2d matrix with a single row
    // -- the openness sampled along the tube (position space, like
    // every position: 0 = the open end, 1 = the mouthpiece). the
    // drawable, MIDI-automatable fingering: fill a jit.matrix
    // from anything (matrixctrl, pattr, jit.gl...), name it, send
    // fingering <name>. replaces the whole fingering (use holes
    // messages for incremental updates)
    message<> fingering { this, "fingering",
        "Load the whole fingering from a named 1-plane single-row matrix: the tone-hole openness sampled along the tube (index 0 = the open end, the last index = the mouthpiece end, values 0 closed to 1 fully open). Replaces the current fingering and re-solves. Use with the holes message for incremental updates.",
        MIN_FUNCTION {
            if (args.empty())
                return {};
            const auto err = fingering_matrix_input(static_cast<max::t_symbol*>(args[0]));
            if (!err.empty())
                cerr << err.c_str() << endl;
            return {};
        }
    };

    // --- plate parameters ---
    attribute<double> thickness { this, "thickness", 0.003,
        description {
            "Plate thickness in meters."
        },
        range {0.0001, 0.1}
    };

    attribute<double> poisson { this, "poisson", 0.3,
        description {
            "Poisson's ratio of the plate material; most metals 0.3."
        },
        range {0.0, 0.49}
    };

    attribute<int, threadsafe::no, limit::clamp> count { this, "count", 32,
        description {
            "Number of modes to output (the lowest ones)."
        },
        range {1, 1024}
    };

    attribute<int, threadsafe::no, limit::clamp> shapepositions { this, "shapepositions", 128,
        description {
            "Number of position samples for the line structures, or the rectangular grid resolution of the circular membrane's output (one side of the bounding square). Ignored by membrane and plate, whose grids are @nx by @ny."
        },
        range {2, 1024}
    };

    // jit class: a generator mop with no matrix inputs and two
    // float64 matrix outputs (this replaces min's default mop setup)
    message<> jitclass_setup { this, "jitclass_setup",
        MIN_FUNCTION {
            max::t_class* c = args[0];
            auto* mop = static_cast<max::t_object*>(max::jit_object_new(max::_jit_sym_jit_mop, -1, 2));
            max::jit_mop_single_type(mop, max::_jit_sym_float64);
            max::jit_class_addadornment(c, mop);
            // a generator never runs matrix_calc; registered
            // defensively so nothing can crash if it is invoked
            max::jit_class_addmethod(c, reinterpret_cast<max::method>(mlmat_modal_matrix_calc),
                                     "matrix_calc", max::A_CANT, 0);
            return {};
        }
    };

    message<> maxclass_setup { this, "maxclass_setup",
        MIN_FUNCTION {
            max::t_class* c = args[0];
            const long flags = max::MAX_JIT_MOP_FLAGS_OWN_OUTPUTMATRIX
                             | max::MAX_JIT_MOP_FLAGS_OWN_JIT_MATRIX;
            max::max_jit_class_mop_wrap(c, this_jit_class, flags);
            max::max_jit_class_wrap_standard(c, this_jit_class, 0);
            max::class_addmethod(c, reinterpret_cast<max::method>(mlmat_modal_assist),
                                 "assist", max::A_CANT, 0);
            // with OWN_OUTPUTMATRIX, bang arrives as the
            // "outputmatrix" method: usurp it to start the async
            // solve (the results are pushed out by the delivery
            // timer, not here)
            char outputmatrix[] = "outputmatrix";
            max::max_jit_class_addmethod_usurp_low(c,
                reinterpret_cast<max::method>(mlmat_modal_outputmatrix), outputmatrix);
            return {};
        }
    };

    // the canonical custom-mop sequence (see AGENTS.md and
    // max.jit.mop.h): max_jit_mop_new appends the max wrapper as the
    // final message argument, and inside the jit object maxobj() is
    // the jit object -- link the two FIRST or the wrapper and the
    // jit object are never connected (no outlets, no attribute
    // forwarding, crash in jit_error_code)
    message<> mop_setup { this, "mop_setup",
        MIN_FUNCTION {
            max::t_object* x = args.empty()
                ? maxob_from_jitob(min::object_base::maxobj())
                : static_cast<max::t_object*>(args.back());
            max::t_object* o = min::object_base::maxobj();
            max::max_jit_obex_jitob_set(x, o);

            m_max_wrapper = x;   // the delivery timer's output path needs it

            // the dumpout outlet: we keep the pointer ourselves and
            // emit DIRECTLY with outlet_anything -- the obex
            // indirection (object_obex_dumpout) was silently losing
            // the "pitch" message (the user's [print] test on this
            // outlet showed nothing at all, while the emission code
            // demonstrably ran -- it sits after the console summary
            // that prints). the outlet is still registered with the
            // obex too, for jit conventions
            m_dumpout = max::outlet_new(x, nullptr);
            max::max_jit_obex_dumpout_set(x, m_dumpout);
            const max::t_jit_err e1 = max::max_jit_mop_setup(x);
            const max::t_jit_err e2 = max::max_jit_mop_inputs(x);
            const max::t_jit_err e3 = max::max_jit_mop_outputs(x);
            if (e1 || e2 || e3)
                cerr << "mop setup error " << e1 << "/" << e2 << "/" << e3 << endl;
            return {};
        }
    };

    // required by the matrix_operator templates; this object drives
    // its output matrices itself (never per-cell)
    template<typename matrix_type>
    matrix_type calc_cell(matrix_type input, const min::matrix_info& info, min::matrix_coord& position)
    {
        matrix_type output;
        return output;
    }

    // main-thread delivery of worker results: fill the mop's output
    // matrices and push them out of the matrix outlets
    timer<timer_options::defer_delivery> m_publish_timer { this,
        MIN_FUNCTION {
            publish_results();
            return {};
        }
    };

    mlmat_modal_decompose() = default;

    ~mlmat_modal_decompose()
    {
        // wait for any in-flight solve (it touches `this` via the stash)
        if (m_worker.joinable())
            m_worker.join();
    }

    // read the named fingering matrix: a 1-plane 2d single-row
    // float32/64 matrix, the openness sampled along the tube.
    // replaces m_holes with the nonzero samples (each sample is
    // one hole at its position; adjacent samples accumulate as a
    // distributed vent -- a crossfade UI works)
    std::string fingering_matrix_input(max::t_symbol* name)
    {
        if (!mlmat::jit_symbols_ready())
            return "Jitter is not initialized; the matrix type cannot be checked.";
        auto matrix = static_cast<max::t_object*>(max::jit_object_findregistered(name));
        if (!matrix)
            return "matrix " + std::string(name->s_name) + " not found.";
        max::t_jit_matrix_info info;
        max::object_method(matrix, max::_jit_sym_getinfo, &info);
        if (info.type != max::_jit_sym_float32 && info.type != max::_jit_sym_float64)
            return "matrix " + std::string(name->s_name) + " must be float32 or float64.";
        if (info.planecount != 1 || info.dimcount != 2 || info.dim[1] != 1)
            return "matrix " + std::string(name->s_name)
                 + " must be 1-plane 2d with a single row (the openness scan along the tube).";
        max::uchar* data = nullptr;
        max::object_method(matrix, max::_jit_sym_getdata, &data);
        if (!data)
            return "matrix " + std::string(name->s_name) + " has no data.";
        const long n = info.dim[0];
        if (n < 2)
            return "matrix " + std::string(name->s_name) + " needs at least 2 samples.";

        std::vector<std::pair<double, double>> holes;
        const bool is64 = (info.type == max::_jit_sym_float64);
        for (long i = 0; i < n; ++i) {
            double v = is64
                ? reinterpret_cast<const double*>(data)[i]
                : static_cast<double>(reinterpret_cast<const float*>(data)[i]);
            if (v > 1e-9)
                holes.push_back({ double(i) / double(n - 1),
                                  std::min(v, 1.0) });
        }
        m_holes = std::move(holes);
        if (type != min::symbol("tube")) {
            cerr << "tone holes apply to the tube structure." << endl;
            return {};
        }
        start_solve();
        return {};
    }

    // main thread only: snapshot the current parameters. returns
    // false if the structure selection is invalid
    bool snapshot_request(request_t& req)
    {
        req.is_bar = (type == min::symbol("bar"));
        req.is_beam = (type == min::symbol("beam"));
        req.is_membrane = (type == min::symbol("membrane"));
        req.is_string = (type == min::symbol("string"));
        req.is_rod = (type == min::symbol("rod"));
        req.is_tube = (type == min::symbol("tube"));
        req.is_plate = (type == min::symbol("plate"));
        req.is_circular = (type == min::symbol("circular"));
        if (!req.is_bar && !req.is_beam && !req.is_membrane && !req.is_string
            && !req.is_rod && !req.is_tube && !req.is_plate && !req.is_circular)
            return false;

        req.length = length;
        req.elements = elements;
        // the attribute reads in human units; the physics stays SI --
        // the same boundary convention as @youngs GPa: area in mm^2,
        // inertia in mm^4
        req.youngs = youngs * 1.0e9;
        req.density = density;
        req.area = area * 1.0e-6;
        // @inertia defaults to 0: the ideal string/rod, matching the
        // attribute docs' convention. the old default was the BAR's
        // 540 mm^4, which silently made every string patch that
        // didn't explicitly zero it a wildly stiff, inharmonic
        // string (the masspatch wire solved at 520 Hz instead of
        // 169 -- found from the decompose's own console summary
        // line, after the user reported a "thud that does not sound
        // like a string"). a flexural bar with zero inertia is
        // meaningless, so bar and beam fall back to the built-in
        // steel-bar default
        req.inertia = inertia * 1.0e-12;
        if ((req.is_bar || req.is_beam) && req.inertia <= 0.0)
            req.inertia = 5.4e-10;
        req.nx = nx;
        req.ny = ny;
        req.width = width;
        req.height = height;
        req.tension = tension;
        // the damping attributes read in percent of critical; the
        // physics stays in ratios
        req.damping = damping / 100.0;
        req.dampalpha = dampalpha / 100.0;
        req.dampbeta = dampbeta / 100.0;
        req.radius = radius;
        req.temperature = temperature;
        req.sealed = sealed;
        req.thickness = thickness;
        req.poisson = poisson;
        req.count = count;
        req.shapepositions = shapepositions;
        req.holes = m_holes;
        req.hole_radius = holeradius;
        req.hole_depth = holedepth;
        req.hole_loss = holeloss;
        return true;
    }

    // bang: snapshot all parameters on the main thread; the worker
    // never touches min attributes. called from the usurped
    // "outputmatrix" method (see maxclass_setup)
    void start_solve()
    {
        request_t req;
        if (!snapshot_request(req)) {
            cerr << "structure must be bar, beam, membrane, string, rod, tube or plate." << endl;
            return;
        }

        // one solve at a time; a previous worker is guaranteed
        // finished (it clears the flag last), so join is instant. a
        // bang arriving during a solve re-triggers from
        // publish_results with a fresh snapshot when it finishes --
        // last-write-wins, so dragged parameters converge on their
        // final value
        if (m_solving.exchange(true)) {
            m_retrigger.store(true);
            return;
        }
        if (m_worker.joinable())
            m_worker.join();
        m_worker = std::thread([this, req]() { solve_worker(req); });
    }

private:
    std::thread m_worker;
    std::atomic<bool> m_solving { false };
    std::atomic<bool> m_retrigger { false };
    std::mutex m_result_mutex;
    result_t m_result;

    // the max wrapper (stored during mop_setup; the delivery timer
    // outputs through it)
    max::t_object* m_max_wrapper = nullptr;
    void* m_dumpout = nullptr;   // the dumpout outlet (mop_setup), emitted on directly

    // the worker: PURE armadillo, no Max/jit calls whatsoever
    static void solve_worker_impl(const request_t& req, result_t& res)
    {
        arma::mat K, M;
        mlmat::modal::modal_solution_t solution;

        if (req.is_bar || req.is_beam) {
            mlmat::modal::beam_params_t p;
            p.elements = static_cast<size_t>(req.elements);
            p.length = req.length;
            p.youngs = req.youngs;
            p.density = req.density;
            p.area = req.area;
            p.inertia = req.inertia;
            p.free_free = req.is_bar;
            mlmat::modal::build_beam(p, K, M);
            res.error = mlmat::modal::solve_modal(K, M, static_cast<size_t>(req.count),
                                                  req.damping, req.dampalpha, req.dampbeta,
                                                  solution, 2);   // even rows = deflections
            if (!res.error.empty())
                return;
            res.type_name = req.is_bar ? "bar" : "beam";
            res.shapes = mlmat::modal::resample_beam_shapes(
                solution.shapes, static_cast<size_t>(req.shapepositions));
        } else if (req.is_string) {
            mlmat::modal::string_params_t p;
            p.nodes = static_cast<size_t>(req.elements);
            p.length = req.length;
            p.tension = req.tension;
            p.density = req.density;
            p.area = req.area;
            // bending stiffness (the stiff-string / cable model) when
            // @inertia is nonzero; 0 keeps the ideal string
            p.youngs = req.youngs;
            p.inertia = req.inertia;
            mlmat::modal::build_string(p, K, M);
            res.error = mlmat::modal::solve_modal(K, M, static_cast<size_t>(req.count),
                                                  req.damping, req.dampalpha, req.dampbeta,
                                                  solution);
            if (!res.error.empty())
                return;
            res.type_name = "string";
            res.shapes = mlmat::modal::resample_node_shapes(
                solution.shapes, static_cast<size_t>(req.shapepositions));
        } else if (req.is_rod) {
            mlmat::modal::rod_params_t p;
            p.springs = static_cast<size_t>(req.elements);
            p.length = req.length;
            p.youngs = req.youngs;
            p.density = req.density;
            p.area = req.area;
            mlmat::modal::build_rod(p, K, M);
            res.error = mlmat::modal::solve_modal(K, M, static_cast<size_t>(req.count),
                                                  req.damping, req.dampalpha, req.dampbeta,
                                                  solution);
            if (!res.error.empty())
                return;
            res.type_name = "rod";
            res.shapes = mlmat::modal::resample_node_shapes(
                solution.shapes, static_cast<size_t>(req.shapepositions));
        } else if (req.is_tube) {
            mlmat::modal::tube_params_t p;
            p.nodes = static_cast<size_t>(req.elements);
            p.length = req.length;
            p.radius = req.radius;
            p.temperature = req.temperature;
            p.sealed = req.sealed;
            p.holes = req.holes;
            p.hole_radius = req.hole_radius;
            p.hole_depth = req.hole_depth;
            mlmat::modal::build_tube(p, K, M);
            res.error = mlmat::modal::solve_modal(K, M, static_cast<size_t>(req.count),
                                                  req.damping, req.dampalpha, req.dampbeta,
                                                  solution);
            if (!res.error.empty())
                return;
            // the holes' DISSIPATION: the chimney's boundary-layer
            // loss, per mode, from the solved shapes (an open tone
            // hole near a mode's node costs it little; near its
            // antinode it damps hard -- the register key emerges
            // from the solve itself)
            //
            // the holes' DISSIPATION: the chimney's boundary-layer
            // loss, per mode, from the solved shapes (an open tone
            // hole near a mode's node costs it little; near its
            // antinode it damps hard). the CONTRIBUTION is
            // snapshotted separately (res.loss) and published on
            // parameter plane 3, so mlmat.modal~ can subtract the
            // holes' loss from the total decay and derive the
            // reed's calibration constant -- the loss-free f1's
            // impedance, roughly fingering-independent (within
            // ~40%: sigma grows as the pipe shortens while the
            // mass falls, and the holed f1's shape support shifts
            // the mass besides). modal~ must NOT recalibrate
            // against each fingering's post-loss bank -- a
            // per-flip reference renormalizes the inter-mode gain
            // differences away, and no damping-based register
            // mechanism (touch or hole loss) can push the
            // fundamental below the next mode when the calibration
            // chases whichever mode is hottest (found across the
            // whole register-key saga)
            {
                const arma::vec ray = arma::conv_to<arma::vec>::from(solution.sigmas);
                mlmat::modal::hole_loss_sigmas(p, solution, req.hole_loss);
                res.loss.resize(solution.sigmas.size());
                for (size_t i = 0; i < res.loss.size(); ++i)
                    res.loss[i] = solution.sigmas[i] - ray[i];
            }
            res.type_name = req.sealed ? "tube (stopped)" : "tube";
            res.shapes = mlmat::modal::resample_node_shapes(
                solution.shapes, static_cast<size_t>(req.shapepositions));
            // the perceived pitch: for a HOLED sealed tube the
            // eigensolve's mode 0 can be a bell-side segment mode
            // (a "dead" mode with no pressure at the mouthpiece
            // -- the reed cannot drive it, and modal~ skips it by
            // its zero excite gain). the musical pitch is the
            // first MOUTHPIECE-side mode: the first mode whose
            // shape at the sealed end carries real amplitude. for
            // the un-holed tube that is exactly mode 0 (its
            // antinode IS the sealed end), so the criterion
            // changes nothing there -- the hole tests pin both
            if (req.sealed && !req.holes.empty() && !solution.freqs.empty()) {
                const size_t ndof = solution.shapes.n_rows;
                double pitch = solution.freqs[0];
                for (size_t k = 0; k < solution.freqs.size(); ++k) {
                    double colmax = 0.0;
                    for (size_t r = 0; r < ndof; ++r)
                        colmax = std::max(colmax,
                                          std::abs(solution.shapes(r, k)));
                    const double at_end = std::abs(solution.shapes(ndof - 1, k));
                    if (colmax > 0.0 && at_end > 0.2 * colmax) {
                        pitch = solution.freqs[k];
                        break;
                    }
                }
                res.pitch_hz = pitch;
            }
        } else if (req.is_plate) {
            mlmat::modal::plate_params_t p;
            p.nx = static_cast<size_t>(req.nx);
            p.ny = static_cast<size_t>(req.ny);
            p.width = req.width;
            p.height = req.height;
            p.thickness = req.thickness;
            p.youngs = req.youngs;
            p.density = req.density;
            p.poisson = req.poisson;
            mlmat::modal::build_plate(p, K, M);
            res.error = mlmat::modal::solve_modal(K, M, static_cast<size_t>(req.count),
                                                  req.damping, req.dampalpha, req.dampbeta,
                                                  solution);
            if (!res.error.empty())
                return;
            res.type_name = "plate";
            // the full 2D node grid (modal~ strikes it anywhere on
            // the surface): grid_x/grid_y tell the publisher
            res.shapes = std::move(solution.shapes);
            res.grid_x = p.nx;
            res.grid_y = p.ny;
        } else if (req.is_circular) {
            mlmat::modal::circular_params_t p;
            p.rings = static_cast<size_t>(req.nx);
            p.sectors = static_cast<size_t>(req.ny);
            p.radius = req.radius;
            p.tension = req.tension;
            p.density = req.density;
            mlmat::modal::build_circular(p, K, M);
            res.error = mlmat::modal::solve_modal(K, M, static_cast<size_t>(req.count),
                                                  req.damping, req.dampalpha, req.dampbeta,
                                                  solution);
            if (!res.error.empty())
                return;
            res.type_name = "circular";
            // the output is the rectangular resample over the bounding
            // square, so the publish path is the same as membrane/plate
            const size_t grid = std::min<size_t>(256,
                std::max<size_t>(16, static_cast<size_t>(req.shapepositions)));
            res.shapes = mlmat::modal::resample_circular_shapes(
                solution.shapes, p.rings, p.sectors, grid, grid);
            res.grid_x = grid;
            res.grid_y = grid;
        } else {
            mlmat::modal::membrane_params_t p;
            p.nx = static_cast<size_t>(req.nx);
            p.ny = static_cast<size_t>(req.ny);
            p.width = req.width;
            p.height = req.height;
            p.tension = req.tension;
            p.density = req.density;
            mlmat::modal::build_membrane(p, K, M);
            res.error = mlmat::modal::solve_modal(K, M, static_cast<size_t>(req.count),
                                                  req.damping, req.dampalpha, req.dampbeta,
                                                  solution);
            if (!res.error.empty())
                return;
            res.type_name = "membrane";
            // the full 2D node grid, like the plate
            res.shapes = std::move(solution.shapes);
            res.grid_x = p.nx;
            res.grid_y = p.ny;
        }

        res.freqs = std::move(solution.freqs);
        res.sigmas = std::move(solution.sigmas);
        res.masses = std::move(solution.masses);
        // the pitch default: the first partial for the line
        // structures, 0 for the 2D grids (no pitch percept); the
        // holed sealed tube overrides this above (the mouthpiece
        // criterion -- the eigensolve's mode 0 can be a bell-side
        // dead mode there)
        if (res.pitch_hz == 0.0)
            res.pitch_hz = (res.grid_x > 0) ? 0.0 : res.freqs[0];
    }

    void solve_worker(const request_t& req)
    {
        result_t res;
        solve_worker_impl(req, res);
        {
            std::lock_guard<std::mutex> lock(m_result_mutex);
            m_result = std::move(res);   // newest result wins
        }
        m_publish_timer.delay(0.0);       // hand off to the main thread
        m_solving.store(false);           // worker's very last act
    }

    // lock one of the mop's output matrices, resize it to `want`
    // when needed, and return its data pointer (read `actual` for
    // the strides: dimstride is in BYTES). main thread only; the
    // caller must restore the lock
    static max::uchar* prepare_output(max::t_object* matrix,
                                      const max::t_jit_matrix_info& want,
                                      max::t_jit_matrix_info& actual,
                                      void*& savelock)
    {
        savelock = max::object_method(matrix, max::_jit_sym_lock, reinterpret_cast<void*>(1));
        max::t_jit_matrix_info cur{};
        max::object_method(matrix, max::_jit_sym_getinfo, &cur);
        if (cur.type != want.type || cur.planecount != want.planecount
            || cur.dimcount != want.dimcount || cur.dim[0] != want.dim[0]
            || cur.dim[1] != want.dim[1] || cur.dim[2] != want.dim[2]) {
            max::t_jit_matrix_info set = want;
            max::object_method(matrix, max::_jit_sym_setinfo, &set);
        }
        max::object_method(matrix, max::_jit_sym_getinfo, &actual);
        max::uchar* data = nullptr;
        max::object_method(matrix, max::_jit_sym_getdata, &data);
        return data;
    }

    // main thread only: consume the worker's result, fill the mop's
    // output matrices and push them out
    void publish_results()
    {
        // a bang that arrived during the previous solve re-triggers
        // now with a fresh snapshot (last-write-wins: a dragged
        // slider converges on its final position)
        if (m_retrigger.exchange(false))
            start_solve();

        result_t res;
        {
            std::lock_guard<std::mutex> lock(m_result_mutex);
            res = std::move(m_result);
        }
        if (!res.error.empty()) {
            cerr << res.error.c_str() << endl;
            return;
        }

        const size_t n_modes = res.freqs.size();
        const long n_positions = static_cast<long>(res.shapes.n_rows);

        // a successful solve always yields at least one mode
        // (solve_modal reports "no non-rigid modes found." otherwise)
        if (n_modes == 0 || n_positions < 2) {
            cerr << "empty modal result (" << n_modes << " modes, "
                 << n_positions << " positions); not publishing." << endl;
            return;
        }

        if (!m_max_wrapper) {
            cerr << "the mop is not set up yet." << endl;
            return;
        }
        auto* mop = static_cast<max::t_object*>(
            max::max_jit_obex_adornment_get(m_max_wrapper, max::_jit_sym_jit_mop));
        auto* outputs = static_cast<max::t_object*>(
            max::object_method(mop, max::gensym("getoutputlist")));
        auto* modal_io = static_cast<max::t_object*>(
            max::object_method(outputs, max::gensym("getindex"), 0));
        auto* shapes_io = static_cast<max::t_object*>(
            max::object_method(outputs, max::gensym("getindex"), 1));
        auto* modal_m = modal_io
            ? static_cast<max::t_object*>(max::object_method(modal_io, max::gensym("getmatrix")))
            : nullptr;
        auto* shapes_m = shapes_io
            ? static_cast<max::t_object*>(max::object_method(shapes_io, max::gensym("getmatrix")))
            : nullptr;
        if (!modal_m || !shapes_m) {
            cerr << "the output matrices are not ready." << endl;
            return;
        }

        bool ok = true;

        // --- modal parameter matrix: 4-plane, jit dim (modes, 1) ---
        // plane 3 (the tone-hole dissipation contribution) is 0 for
        // the structures without holes -- a uniform contract
        {
            max::t_jit_matrix_info want{};
            want.type = max::_jit_sym_float64;
            want.planecount = 4;
            want.dimcount = 2;
            want.dim[0] = static_cast<long>(n_modes);
            want.dim[1] = 1;
            max::t_jit_matrix_info info;
            void* savelock = nullptr;
            max::uchar* data = prepare_output(modal_m, want, info, savelock);
            if (!data) {
                cerr << "the modal parameter matrix has no data." << endl;
                ok = false;
            } else {
                // dimstride is in BYTES: step on uchar* and cast per cell
                for (size_t i = 0; i < n_modes; ++i) {
                    auto* cell = reinterpret_cast<double*>(data + i * info.dimstride[0]);
                    cell[0] = res.freqs[i];
                    cell[1] = res.sigmas[i];
                    cell[2] = (i < res.masses.size()) ? res.masses[i] : 1.0;
                    cell[3] = (i < res.loss.size()) ? res.loss[i] : 0.0;
                }
            }
            max::object_method(modal_m, max::_jit_sym_lock, savelock);
        }

        // --- mode-shape matrix ---
        if (res.grid_x > 0) {
            // membrane / plate: the raw 2D node grid, jit dim
            // (x nodes, y nodes, modes); the node grid is row-major
            // i*ny + j from the assembly (byte strides)
            max::t_jit_matrix_info want{};
            want.type = max::_jit_sym_float64;
            want.planecount = 1;
            want.dimcount = 3;
            want.dim[0] = static_cast<long>(res.grid_x);
            want.dim[1] = static_cast<long>(res.grid_y);
            want.dim[2] = static_cast<long>(n_modes);
            max::t_jit_matrix_info info;
            void* savelock = nullptr;
            max::uchar* data = prepare_output(shapes_m, want, info, savelock);
            if (!data) {
                cerr << "the mode-shape matrix has no data." << endl;
                ok = false;
            } else {
                for (size_t x = 0; x < res.grid_x; ++x) {
                    for (size_t y = 0; y < res.grid_y; ++y) {
                        max::uchar* cell = data + x * info.dimstride[0] + y * info.dimstride[1];
                        for (size_t m = 0; m < n_modes; ++m) {
                            auto* v = reinterpret_cast<double*>(cell + m * info.dimstride[2]);
                            *v = res.shapes(x * res.grid_y + y, m);
                        }
                    }
                }
            }
            max::object_method(shapes_m, max::_jit_sym_lock, savelock);
        } else {
            // line structures: the 1D position scan, jit dim
            // (modes, positions); rows scan the position (byte strides)
            max::t_jit_matrix_info want{};
            want.type = max::_jit_sym_float64;
            want.planecount = 1;
            want.dimcount = 2;
            want.dim[0] = static_cast<long>(n_modes);
            want.dim[1] = n_positions;
            max::t_jit_matrix_info info;
            void* savelock = nullptr;
            max::uchar* data = prepare_output(shapes_m, want, info, savelock);
            if (!data) {
                cerr << "the mode-shape matrix has no data." << endl;
                ok = false;
            } else {
                for (long p = 0; p < n_positions; ++p) {
                    auto* row = reinterpret_cast<double*>(data + p * info.dimstride[1]);
                    for (size_t m = 0; m < n_modes; ++m)
                        row[m] = res.shapes(static_cast<arma::uword>(p),
                                            static_cast<arma::uword>(m));
                }
            }
            max::object_method(shapes_m, max::_jit_sym_lock, savelock);
        }

        if (!ok)
            return;

        // push both matrices out of the matrix outlets: each sends
        // "jit_matrix <name>" -- what mlmat.modal~ and any Jitter
        // object expects
        max::max_jit_mop_outputmatrix(m_max_wrapper);

        // console summary (T60 from the envelope decay rate)
        const double T60 = (res.freqs[0] > 0.0 && res.sigmas[0] > 0.0)
            ? std::log(1000.0) / res.sigmas[0]
            : 0.0;
        cout << res.type_name.c_str() << ", " << n_modes
             << " modes, fundamental " << res.freqs[0] << " Hz, T60 "
             << T60 << " s, "
             << (res.grid_x > 0
                     ? "2D grid " + std::to_string(res.grid_x) + " x " + std::to_string(res.grid_y)
                     : "1D scan " + std::to_string(n_positions) + " positions")
             << endl;

        // the model's perceived pitch, out the DUMPOUT (set by the
        // worker: the first partial for the line structures, bars
        // and beams -- struck-bar pitch perception is the first
        // partial, marimba and celesta the classic case; 0 for the
        // 2D structures, which have no pitch percept; for a holed
        // sealed tube the first MOUTHPIECE-side mode -- the reed
        // cannot drive the bell-side segment modes). raw Hz,
        // unrounded -- consumers can round. emitted DIRECTLY on the
        // outlet pointer captured at mop_setup (see there)
        const double pitch = res.pitch_hz;
        max::t_atom a;
        max::atom_setfloat(&a, static_cast<max::t_atom_float>(pitch));
        max::outlet_anything(m_dumpout, max::gensym("pitch"), 1, &a);
    }
};

MIN_EXTERNAL(mlmat_modal_decompose);

// the mop machinery never drives matrix_calc (a generator with no
// matrix inputs); registered defensively in jitclass_setup
max::t_jit_err mlmat_modal_matrix_calc(max::t_object* x, max::t_object* inputs, max::t_object* outputs)
{
    return max::JIT_ERR_NONE;
}

// bang arrives here: with MAX_JIT_MOP_FLAGS_OWN_OUTPUTMATRIX the
// max wrapper's "outputmatrix" method is usurped by maxclass_setup,
// so a bang starts the async solve. the worker's results are pushed
// out by the delivery timer (publish_results)
void mlmat_modal_outputmatrix(max_jit_wrapper* x)
{
    auto* jitob = static_cast<minwrap<mlmat_modal_decompose>*>(max::max_jit_obex_jitob_get(x));
    jitob->m_min_object.start_solve();
}

void mlmat_modal_assist(void* x, void* b, long io, long index, char* s)
{
    if (io == 1)
        snprintf(s, 64, "messages");
    else {
        switch (index) {
            case 0: snprintf(s, 64, "(matrix) params: freq Hz, decay 1/s, modal mass kg"); break;
            case 1: snprintf(s, 64, "(matrix) mode shapes: 1D scan, or a 2D grid (x, y, modes)"); break;
            default: snprintf(s, 64, "dumpout (pitch)"); break;
        }
    }
}

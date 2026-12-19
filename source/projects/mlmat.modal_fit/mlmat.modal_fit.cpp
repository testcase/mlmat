/// @file
/// mlmat.modal_fit: fit a bank of decaying sinusoids -- a modal
/// model -- to the PARTIAL TRACKS mlmat.spectral_peaks extracts,
/// and emit mlmat.modal~'s matrices directly. The recorded
/// object becomes a playable instrument: a struck bar, a plucked
/// string, a bell -- analysis to model, one matrix hop.
///
/// The chain: buffer~ holds one isolated struck or plucked note;
/// mlmat.buffer_stft analyzes it; mlmat.spectral_peaks @track 1
/// tracks the partials (column k = one partial's trajectory,
/// amplitude / frequency / phase); THIS object fits each
/// trajectory's ring-down (the negative slope of
/// ln-amplitude) and emits:
///   outlet 0 (matrix) -- the modal parameters, jit dim (modes, 1),
///     float64: plane 0 = frequency (Hz), plane 1 = the envelope
///     decay rate (1/s) -- exactly mlmat.modal~'s parameter
///     input, so the outlets connect directly
///   outlet 1 (matrix) -- a CONSTANT mode-shape matrix (all
///     ones): with no spatial information in a recording, every
///     pickup and input position reads the same gain -- the
///     model is an honest bank of resonators (structure matching
///     replaces these with REAL shapes from the matched solve)
///   outlet 2 (matrix) -- the fit report, jit dim (tracks, 1),
///     float64, one row per input track: plane 0 the measured
///     frequency (Hz), plane 1 the measured decay rate, plane 2
///     the peak amplitude, plane 3 the mode index in outlet 0
///     (-1 if the track was not emitted), plane 4 the lifetime in
///     frames, plane 5 the fit points, plane 6 the frequency
///     drift fraction -- plottable (jit.cellblock, jit.plot):
///     the fit quality is visible track by track
/// The estimation core lives in shared/mlmat_modal_fit.hpp (pure
/// C++, shared with the regression tests).
///
/// @license    Use of this source code is governed by the MIT License found in the License.md file.

#include "c74_min.h"

#ifdef _WIN32
#undef hypot
#endif
#include "../shared/mlmat_jit_symbols.hpp"
#include "../shared/mlmat_modal_fit.hpp"
// the v2 structure match: the family fit is pure (the shared fit
// header); the final SOLVE rides the package's own physics
// (armadillo-backed, same as the decompose -- the emitted model
// and a getfit-derived decompose reproduce each other exactly)
#include "../shared/mlmat_modal_physics.hpp"

#include <armadillo>
#include <array>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef MIN_DISCUSSION
#define MIN_DISCUSSION static constexpr const char* class_discussion
#endif

using namespace c74;
using namespace c74::min;

// trampolines into the class (defined after MIN_EXTERNAL)
max::t_jit_err mlmat_modal_fit_matrix_calc(max::t_object* x, max::t_object* inputs, max::t_object* outputs);
void mlmat_modal_fit_assist(void* x, void* b, long io, long index, char* s);

// the max wrapper from the jit object (the "maxwrapper" obex
// key, max.jit.mop.h -- the same helper the decompose carries)
static max::t_object* maxob_from_jitob(max::t_object* job)
{
    max::t_object* mwrap = nullptr;
    max::object_obex_lookup(job, max::gensym("maxwrapper"), &mwrap);
    return mwrap;
}

// the family canonical damping (percent of critical), shared by
// the decompose's structure-change defaults and the fit's absent-
// key dict fills: the values the attribute's own description names
// for each instrument class (0.05 a bright string, 0.2 a steel
// bar, 0.5 a struck rod, 1 real woodwind bores, 1 a plate, 3 a
// drum head). the tube also carries its canonical dampbeta (the
// rising air loss of a real bore -- pinned by the register-key
// round: "real woodwind bores sit at 1-3%")
static double family_default_damping(mlmat::modal::match_family fam)
{
    using mf = mlmat::modal::match_family;
    switch (fam) {
        case mf::string: return 0.05;
        case mf::rod: return 0.5;
        case mf::tube_open:
        case mf::tube_stopped: return 1.0;
        case mf::membrane:
        case mf::circular: return 3.0;
        case mf::plate: return 1.0;
        default: return 0.2;   // bar, beam
    }
}

static double family_default_dampbeta(mlmat::modal::match_family fam)
{
    using mf = mlmat::modal::match_family;
    if (fam == mf::tube_open || fam == mf::tube_stopped)
        return 1.0;   // the bore's rising high-frequency loss
    return 0.0;
}

class mlmat_modal_fit : public object<mlmat_modal_fit>, public matrix_operator<>
{
public:
    MIN_DESCRIPTION    { "Fit a modal model (frequencies and decay rates) to the tracked partials mlmat.spectral_peaks extracts from a recording." };
    MIN_TAGS          { "jitter, mlmat, analysis" };
    MIN_AUTHOR        { "Todd Ingalls" };
    MIN_RELATED       { "mlmat.spectral_peaks, mlmat.buffer_stft, mlmat.modal~, mlmat.modal_decompose" };

    MIN_DISCUSSION  {"The chain: a buffer~ holds one isolated struck or plucked note; mlmat.buffer_stft analyzes it; mlmat.spectral_peaks tracks the partials (turn its track attribute on -- the columns must be one stable partial each, or the fits mix partials). This object fits each partial's ring-down and speaks mlmat.modal~'s matrix format: connect the two leftmost outlets to mlmat.modal~'s matrix inlets and the recording plays. The fit needs a ring-down -- an impulsive strike or pluck, not a sustained bow or breath -- and a recording carries no mode shapes or modal masses, so outlet 1 emits a constant shape matrix (the model is a bank of resonators; the wind exciters run at nominal calibration). Structure matching changes that: the fit solves the package's own physics -- physical frequencies with the fitted damping, real modal masses and real mode shapes -- so pickups, exciters, the touch and the Mass object all work spatially on your recording. The dumpout speaks when asked (pull only): getfit emits the last analysis as the message fit followed by its dictionary's registered name, and the model announcements (model plus a name when a dictionary applies, model cleared when one retires) are its only other voice -- [route fit model] is the whole bus. An applied model dictionary IS the model: present keys are used as-is, absent keys take the canonical defaults, and the object builds and emits it immediately (pure physics, no recording involved). getfit's output only grades the model against the recording; a getfit dictionary fed straight back rebuilds the same model, and the values are hard-typeable into a mlmat.modal_decompose for a fully editable instrument; clearmodel returns to fitting the recording. Structure matching fits the line families and the two-parameter structures alike: membrane and plate recover the scale and the aspect (height over width, swept square to 4:1), and circular recovers the scale and the AIR LOADING -- a real drum head's enclosed cavity bends the ideal Bessel ratios, and the swept strength lets a real head's deviant partials land on-ladder instead of being capped (the vacuum-ladder fit that real drums used to beat). The selection carries an evidence bar: a family is only chosen when it claims more partials than twice its parameter count (a few partials cannot test a ladder, and a two-parameter lattice can thread almost any small set to machine precision), so thin evidence falls back to the measured partials with a console explanation. The line structures' frequency-degenerate pairs (string versus rod, both harmonic) are indistinguishable from frequencies alone -- pick by intent."};

    // the APPLIED MODEL DICTIONARY: present keys are the model
    // (used as-is), absent keys the canonical defaults -- the
    // object solves these parameters directly and the claims
    // merely GRADE the result against the recording. this
    // replaced the v2.2 "pin" semantics (edit-and-keep meant
    // evaluation, pruning meant fit, and one lucky claim could
    // gut the model to a single mode): the user's questions --
    // "why is it pins? why do I need to prune the dict?" --
    // were the design review. edit a value, hear the change
    struct model_dict_t {
        bool valid = false;
        mlmat::modal::match_family family = mlmat::modal::match_family::bar;
        mlmat::modal::structure_params_t params;
        double damping_pct = 0.2;
        double dampalpha_pct = 0.0;
        double dampbeta_pct = 0.0;
        long modes = 0;   ///< 0 = the max_modes cap
    };
    model_dict_t m_model;

    // the STFT analysis parameters, so the frame times are right
    // (frame f sits at f * fftsize / overlap / samplerate -- set
    // these to match the mlmat.buffer_stft that made the input)
    attribute<number> fftsize { this, "fftsize", 4096,
        description {
            "The analysis fftsize of the mlmat.buffer_stft that produced the input (with overlap it sets the frame spacing, so the decay-rate slopes land in seconds)."
        },
        range {64, 65536}
    };
    attribute<number> overlap { this, "overlap", 4,
        description {
            "The analysis overlap factor (match mlmat.buffer_stft): the frame spacing is fftsize divided by overlap."
        },
        range {1, 32}
    };
    attribute<number> samplerate { this, "samplerate", 0,
        description {
            "The analysis sample rate: 0 (the default) follows Max's current rate, resolved on every analysis so a mid-session device change propagates. Set it explicitly only when mlmat.buffer_stft's output rate differs from the MSP rate -- an unresampled analysis of a buffer whose file rate differs. These three (fftsize, overlap, samplerate) must match the mlmat.buffer_stft that produced the input: they set the frame spacing in seconds, and a mismatch scales every decay rate the fit reports."
        },
        range {0.0, 192000.0}
    };

    // the fit gates
    attribute<number> min_lifetime { this, "min_lifetime", 5,
        description {
            "Minimum frames a partial track must exist to become a mode (shorter tracks are window sidelobes and tracking glitches)."
        },
        range {1, 10000}
    };
    attribute<number> fit_floor_db { this, "fit_floor_db", 60,
        description {
            "The fit region's amplitude floor in dB below the track's peak: the regression stops where the ring-down meets the noise floor (the plateau would flatten the slope)."
        },
        range {6.0, 200.0}
    };
    attribute<number> max_freq_drift { this, "max_freq_drift", 0.5,
        description {
            "The frequency stability gate: the standard deviation over the fit region divided by the median frequency. The 0.5 default is loose enough to admit beating pairs -- two unresolved close modes amplitude-modulating as one track, which enters the fit as one partial at roughly the pair's amplitude-weighted mean frequency -- while wildly wandering noise peaks still fail. The real noise filter is spectral_peaks' threshold: set it above your recording's noise floor, or noise peaks enter the tracker and this gate is their last defense."
        },
        range {0.0, 10.0}
    };
    attribute<number> merge_hz { this, "merge_hz", 0.0,
        description {
            "Merge fitted tracks closer than this many Hz (0, the default, is half the analysis bin -- automatic): a partial that vanished and was re-born by the tracker lands in a new column, and the louder survivor wins. Half a bin sits below any real mode spacing by construction, so the automatic value never merges two genuine modes."
        },
        range {0.0, 10000.0}
    };
    attribute<number> max_modes { this, "max_modes", 32,
        description {
            "The mode count cap: the loudest surviving tracks become the model's modes, in ascending-frequency order."
        },
        range {1, 512}
    };

    // the 2D solve grids (the decompose's @nx/@ny semantics): the
    // resolution of the structure-mode solve AND of the emitted 2D
    // shape grid. the fit's own solve, not the recording's -- the
    // line families use the dict's elements key
    attribute<number> nx { this, "nx", 12,
        description {
            "Membrane or plate solve-grid nodes along x, or the circular's radial rings: the resolution of the structure-mode solve and of the emitted 2D shape grid. More is more accurate at the upper modes and slower to solve. The line families ignore this (their element count rides the dictionary's elements key)."
        },
        range {2, 40}
    };
    attribute<number> ny { this, "ny", 8,
        description {
            "Membrane or plate solve-grid nodes along y, or the circular's angular sectors: the resolution of the structure-mode solve and of the emitted 2D shape grid. More is more accurate at the upper modes and slower to solve."
        },
        range {2, 40}
    };

    // the v2 hooks (structure matching): declared now so patches
    // stay forward-compatible. partials (the default) is the
    // direct model; the structure families arrive with the
    // matching solve
    attribute<symbol> structure { this, "structure", "auto",
        description {
            "The model family: auto (the default) fits every line family and emits the best, with the residual ranking on demand via getfit. partials fits the measured partials directly -- the recording re-rung, constant shapes, nominal masses. bar, beam, rod and tube fit the family's one-scalar ladder against the partials and emit a real solve (physical frequencies with the fitted damping, real modal masses, real mode shapes -- a playable instrument with spatial pickups and exciters). The tube tries both sealed variants. The back-solve anchors the STANDARD quantity and solves the instrument's: a string fit anchors youngs at the canonical steel (the material is standard, the gauge is the instrument's) and solves the wire's cross-section from the measured stretch -- constrain youngs for another material, or area with a measured gauge to solve the material instead; a tube fit anchors the air at the canonical 20 C and solves the pipe's length -- pin the length to solve the air temperature instead. Note that maker-TUNED idiophones (a marimba's 1:4 mode tuning) break the ideal ladders -- auto names them by their measured ratios, usually the string family. Changing structure CLEARS an applied model dictionary (the dict is a model within the current mode -- switching modes retires it, with a model cleared announcement on the dumpout). The string, membrane, plate and circular fit two-parameter lattices: the string recovers the scale and the BENDING INHARMONICITY -- a real wire is not a string without stiffness, and the bending stretches the ideal harmonic ratios (the piano's stretched partials), so a real wire's deviant partials land on-ladder and get claimed instead of capped; membrane and plate recover the scale and the aspect (height over width, swept square to 4:1); circular recovers the scale and the AIR LOADING -- a real drum head is not a membrane in vacuum, and the enclosed cavity bends the ideal Bessel ratios (the swept strength spans the vacuum ladder to a strongly air-loaded drum, so a real head's deviant partials land on-ladder and get claimed instead of capped). Structure matching needs evidence: a family is only chosen when it claims more partials than twice the parameter count its fit actually used (one-parameter fits need 3, the two-parameter lattices 5 -- the string's inharmonicity at its ideal endpoint counts as one), and the two-parameter families pay a small toll sized by the overfitting reach of their second parameter -- a few partials cannot test a lattice, and when no family clears its bar the recording is re-rung as measured partials with a console explanation (the per-family scores stay in the getfit dictionary)."
        },
        range {"partials", "auto", "bar", "beam", "string", "rod", "tube", "membrane", "plate", "circular"},
        setter { MIN_FUNCTION {
            // a deliberate mode switch retires the applied
            // dictionary: the attribute is the mode selector the
            // user touches, and a stale dict silently vetoing it
            // was the "no matter what structure I set" trap. the
            // construction-time default pass takes this setter
            // too -- m_model is declared BEFORE this attribute
            // (the min construction-order trap) so it reads a
            // valid fresh state there and the guard short-circuits
            // before any emit
            if (m_model.valid) {
                m_model.valid = false;
                emit_status("model", { atom(symbol("cleared")) });
            }
            return args;
        } }
    };
    attribute<bool> hybrid { this, "hybrid", false,
        description {
            "In the structure modes: append the UNCLAIMED measured partials (residual beyond match tolerance) as raw modes after the fitted structure's modes -- measured frequency and decay, nominal mass, constant shape. Off by default: an unclaimed partial is simply dropped."
        }
    };
    attribute<number> match_tolerance { this, "match_tolerance", 10.0,
        description {
            "The structure-claim gate in percent: a measured partial whose nearest-mode frequency residual exceeds this is not claimed by the fitted family. Loose by default -- real recordings deviate 1 to 5 percent from the ideal ladders at the upper partials, and an unclaimed partial is dropped when hybrid is off. Tighten (3 to 5) once the report shows the fit's shape, with hybrid on to catch the fallers."
        },
        range {0.01, 100.0}
    };

    // --- the dictionary interface: TWO dictionaries. the fit
    // message's model dictionary IS the model (present keys
    // used as-is, absent keys the canonical defaults, the
    // object solves them directly and the claims merely grade
    // the result -- the v2.2 edit-and-prune pin semantics were
    // replaced by this, and the "pins" word retired with them);
    // the constraints message's SECTIONED dictionary holds
    // physical constants for the search (a present key is
    // constrained, an absent one is back-solved or stays
    // canonical -- the engine's own *_pinned flags); the tube's
    // sealed key selects the stopped variant in a model
    // dictionary
    // the shared solve: family + parameters + damping + mode
    // count -> the solved (f, sigma, mass) arrays and the mode
    // shapes. used by matrix_calc's match path AND by
    // emit_model_now (the immediate dict emission -- the model
    // comes from the dict alone, pure physics, no recording
    // involved). the shapes out-param carries EITHER a 1D
    // position scan (128 rows, grid_x == 0 -- the line families)
    // OR the full 2D shape grid (grid_x x grid_y rows, the
    // decompose's output contract: raw node grid for membrane
    // and plate, the rectangular resample for circular -- flat
    // index x*grid_y + y) so the 2D models land in mlmat.modal~
    // SPATIALLY: pickups, exciters and the touch address (x, y)
    // points on the real surface. the first cut collapsed every
    // family to the 1D scan (membrane/plate got a serpentine
    // walk through the flattened grid; circular's 16384-row
    // resample failed the n_rows == 128 check and silently fell
    // back to constant 1.0 shapes -- positions did nothing)
    bool solve_structure(mlmat::modal::match_family fam,
                         const mlmat::modal::structure_params_t& p,
                         double zeta, double alpha, double beta,
                         size_t count,
                         std::vector<double>& sf, std::vector<double>& ss,
                         std::vector<double>& sm, arma::mat& shapes_scan,
                         size_t& grid_x, size_t& grid_y)
    {
        grid_x = 0;
        grid_y = 0;
        arma::mat K, M;
        mlmat::modal::modal_solution_t solution;
        std::string solve_err;
        switch (fam) {
            case mlmat::modal::match_family::bar:
            case mlmat::modal::match_family::beam: {
                mlmat::modal::beam_params_t bp;
                bp.elements = static_cast<size_t>(p.elements);
                bp.length = p.length;
                bp.youngs = p.youngs;
                bp.density = p.density;
                bp.area = p.area;
                bp.inertia = p.inertia;
                bp.free_free = fam == mlmat::modal::match_family::bar;
                mlmat::modal::build_beam(bp, K, M);
                solve_err = mlmat::modal::solve_modal(K, M, count,
                    zeta, alpha, beta, solution, 2);
                if (solve_err.empty())
                    shapes_scan = mlmat::modal::resample_beam_shapes(
                        solution.shapes, 128);
                break;
            }
            case mlmat::modal::match_family::string: {
                mlmat::modal::string_params_t sp;
                sp.nodes = static_cast<size_t>(p.elements);
                sp.length = p.length;
                sp.tension = p.tension;
                sp.density = p.density;
                sp.area = p.string_area;
                // the stiffness is live (the stiff-string round):
                // youngs 0 = the ideal string, and the fit's
                // back-solve carries the wire's DERIVED inertia
                // (I = A^2 / 4 pi -- 0 with youngs for the ideal
                // annotation)
                sp.youngs = p.youngs;
                sp.inertia = p.inertia;
                mlmat::modal::build_string(sp, K, M);
                solve_err = mlmat::modal::solve_modal(K, M, count,
                    zeta, alpha, beta, solution);
                if (solve_err.empty())
                    shapes_scan = mlmat::modal::resample_node_shapes(
                        solution.shapes, 128);
                break;
            }
            case mlmat::modal::match_family::rod: {
                mlmat::modal::rod_params_t rp;
                rp.springs = static_cast<size_t>(p.elements);
                rp.length = p.length;
                rp.youngs = p.youngs;
                rp.density = p.density;
                rp.area = p.area;
                mlmat::modal::build_rod(rp, K, M);
                solve_err = mlmat::modal::solve_modal(K, M, count,
                    zeta, alpha, beta, solution);
                if (solve_err.empty())
                    shapes_scan = mlmat::modal::resample_node_shapes(
                        solution.shapes, 128);
                break;
            }
            case mlmat::modal::match_family::tube_open:
            case mlmat::modal::match_family::tube_stopped: {
                mlmat::modal::tube_params_t tp;
                tp.nodes = static_cast<size_t>(p.elements);
                tp.length = p.tube_length;
                tp.radius = p.radius;
                tp.temperature = p.temperature;
                tp.sealed = fam == mlmat::modal::match_family::tube_stopped;
                mlmat::modal::build_tube(tp, K, M);
                solve_err = mlmat::modal::solve_modal(K, M, count,
                    zeta, alpha, beta, solution);
                if (solve_err.empty())
                    shapes_scan = mlmat::modal::resample_node_shapes(
                        solution.shapes, 128);
                break;
            }
            case mlmat::modal::match_family::membrane: {
                mlmat::modal::membrane_params_t mp;
                mp.nx = static_cast<size_t>(nx);
                mp.ny = static_cast<size_t>(ny);
                mp.width = std::max(p.width, p.height);
                mp.height = std::min(p.width, p.height);
                mp.tension = p.tension;
                mp.density = p.density;
                mlmat::modal::build_membrane(mp, K, M);
                solve_err = mlmat::modal::solve_modal(K, M, count,
                    zeta, alpha, beta, solution);
                if (solve_err.empty()) {
                    // the RAW node grid (row-major x*ny + y, the
                    // assembly's own convention -- the decompose
                    // publishes exactly this)
                    shapes_scan = solution.shapes;
                    grid_x = mp.nx;
                    grid_y = mp.ny;
                }
                break;
            }
            case mlmat::modal::match_family::plate: {
                mlmat::modal::plate_params_t pp;
                pp.nx = static_cast<size_t>(nx);
                pp.ny = static_cast<size_t>(ny);
                pp.width = std::max(p.width, p.height);
                pp.height = std::min(p.width, p.height);
                pp.thickness = p.thickness;
                pp.youngs = p.youngs;
                pp.density = p.density;
                pp.poisson = p.poisson;
                mlmat::modal::build_plate(pp, K, M);
                solve_err = mlmat::modal::solve_modal(K, M, count,
                    zeta, alpha, beta, solution);
                if (solve_err.empty()) {
                    shapes_scan = solution.shapes;   // the raw node grid
                    grid_x = pp.nx;
                    grid_y = pp.ny;
                }
                break;
            }
            case mlmat::modal::match_family::circular: {
                mlmat::modal::circular_params_t cp;
                cp.rings = static_cast<size_t>(nx);
                cp.sectors = static_cast<size_t>(ny);
                cp.radius = p.radius;
                cp.tension = p.tension;
                cp.density = p.density;
                mlmat::modal::build_circular(cp, K, M);
                solve_err = mlmat::modal::solve_modal(K, M, count,
                    zeta, alpha, beta, solution);
                if (solve_err.empty())
                    // the rectangular resample over the bounding
                    // square (the decompose's convention -- grid
                    // x = grid y; flat index x*128 + y)
                    shapes_scan = mlmat::modal::resample_circular_shapes(
                        solution.shapes, cp.rings, cp.sectors, 128, 128);
                if (solve_err.empty()) {
                    grid_x = 128;
                    grid_y = 128;
                }
                break;
            }
        }
        if (!solve_err.empty()) {
            cerr << "mlmat.modal_fit: solve failed: " << solve_err << endl;
            return false;
        }
        sf = solution.freqs;
        ss = solution.sigmas;
        sm = solution.masses;
        return sf.size() > 0;
    }


    // the immediate emission: the model comes from the dict
    // alone (pure physics -- no recording involved), so an
    // applied dict builds and pushes it RIGHT NOW; the peaks
    // matrix, when it next arrives, only GRADES it. (this is
    // why the object does not need the analysis re-banged after
    // a dict: the model was never data-dependent)
    void emit_model_now()
    {
        if (!m_model.valid)
            return;
        // THE MAX WRAPPER, not maxobj(): on jit-wrapped matrix
        // operators object_base::maxobj() returns the JIT object
        // (the decompose's mop_setup passes it to
        // max_jit_obex_jitob_set as the jitob -- that is its
        // role), so the wrapper comes from the obex lookup.
        // the first version fetched maxobj() and the obex chain
        // silently bailed BEFORE solving, pushing or emitting
        // -- no cerr, no matrices, no model message, the whole
        // immediate-emit feature dead ("no model message is
        // output", the user's report)
        auto* jitob = static_cast<max::t_object*>(min::object_base::maxobj());
        auto* x = maxob_from_jitob(jitob);
        if (!x) {
            cerr << "mlmat.modal_fit: the max wrapper is not reachable."
                 << endl;
            return;
        }
        auto* mop = static_cast<max::t_object*>(
            max::max_jit_obex_adornment_get(x, max::_jit_sym_jit_mop));
        if (!mop) {
            cerr << "mlmat.modal_fit: the mop adornment is not reachable."
                 << endl;
            return;
        }
        auto* outputs = static_cast<max::t_object*>(
            max::object_method(mop, max::gensym("getoutputlist")));
        auto* p_io = static_cast<max::t_object*>(
            max::object_method(outputs, max::gensym("getindex"), 0));
        auto* s_io = static_cast<max::t_object*>(
            max::object_method(outputs, max::gensym("getindex"), 1));
        auto* out_params = p_io
            ? static_cast<max::t_object*>(max::object_method(p_io, max::gensym("getmatrix")))
            : nullptr;
        auto* out_shapes = s_io
            ? static_cast<max::t_object*>(max::object_method(s_io, max::gensym("getmatrix")))
            : nullptr;
        if (!out_params || !out_shapes) {
            cerr << "mlmat.modal_fit: the output matrices are not ready yet."
                 << endl;
            return;
        }
        std::vector<double> sf, ss, sm;
        arma::mat shapes_scan;
        size_t grid_x = 0, grid_y = 0;
        const size_t count = static_cast<size_t>(m_model.modes > 0
            ? m_model.modes : static_cast<long>(max_modes));
        if (!solve_structure(m_model.family, m_model.params,
                m_model.damping_pct / 100.0, m_model.dampalpha_pct / 100.0,
                m_model.dampbeta_pct / 100.0, count, sf, ss, sm, shapes_scan,
                grid_x, grid_y))
            return;
        const long n = static_cast<long>(sf.size());

        // the params: 4-plane (f, sigma, mass, loss 0)
        auto p_savelock = max::object_method(out_params, max::_jit_sym_lock, (void*)1);
        max::t_jit_matrix_info pin{};
        pin.type = max::_jit_sym_float64;
        pin.planecount = 4;
        pin.dimcount = 2;
        pin.dim[0] = n;
        pin.dim[1] = 1;
        max::object_method(out_params, max::_jit_sym_setinfo, &pin);
        max::t_jit_matrix_info pinfo;
        max::object_method(out_params, max::_jit_sym_getinfo, &pinfo);
        max::uchar* pdata = nullptr;
        max::object_method(out_params, max::_jit_sym_getdata, &pdata);
        const bool p_ok = pdata != nullptr;
        if (p_ok)
            for (long m = 0; m < n; ++m) {
                max::uchar* cell = pdata + static_cast<size_t>(m) * pinfo.dimstride[0];
                auto* v = reinterpret_cast<double*>(cell);
                v[0] = sf[static_cast<size_t>(m)];
                v[1] = ss[static_cast<size_t>(m)];
                v[2] = sm.empty() ? 1.0 : sm[static_cast<size_t>(m)];
                v[3] = 0.0;
            }
        max::object_method(out_params, max::_jit_sym_lock, p_savelock);

        // the shapes: the 2D grid (the decompose's contract, 1-
        // plane 3d -- modal~ routes it by content) or the line
        // families' 128-position scan
        auto s_savelock = max::object_method(out_shapes, max::_jit_sym_lock, (void*)1);
        max::t_jit_matrix_info sin{};
        sin.type = max::_jit_sym_float64;
        sin.planecount = 1;
        bool s_ok = false;
        if (grid_x > 0) {
            sin.dimcount = 3;
            sin.dim[0] = static_cast<long>(grid_x);
            sin.dim[1] = static_cast<long>(grid_y);
            sin.dim[2] = n;
            max::object_method(out_shapes, max::_jit_sym_setinfo, &sin);
            max::t_jit_matrix_info sinfo;
            max::object_method(out_shapes, max::_jit_sym_getinfo, &sinfo);
            max::uchar* sdata = nullptr;
            max::object_method(out_shapes, max::_jit_sym_getdata, &sdata);
            s_ok = sdata != nullptr
                && static_cast<size_t>(sinfo.dim[0]) == grid_x
                && static_cast<size_t>(sinfo.dim[1]) == grid_y
                && shapes_scan.n_rows >= grid_x * grid_y;
            if (s_ok)
                for (long x = 0; x < static_cast<long>(grid_x); ++x)
                    for (long y = 0; y < static_cast<long>(grid_y); ++y) {
                        max::uchar* cell = sdata
                            + static_cast<size_t>(x) * sinfo.dimstride[0]
                            + static_cast<size_t>(y) * sinfo.dimstride[1];
                        for (long m = 0; m < n; ++m) {
                            auto* v = reinterpret_cast<double*>(
                                cell + static_cast<size_t>(m) * sinfo.dimstride[2]);
                            *v = shapes_scan(
                                static_cast<arma::uword>(
                                    x * static_cast<long>(grid_y) + y),
                                static_cast<arma::uword>(m));
                        }
                    }
        } else {
            sin.dimcount = 2;
            sin.dim[0] = n;
            sin.dim[1] = 128;
            max::object_method(out_shapes, max::_jit_sym_setinfo, &sin);
            max::t_jit_matrix_info sinfo;
            max::object_method(out_shapes, max::_jit_sym_getinfo, &sinfo);
            max::uchar* sdata = nullptr;
            max::object_method(out_shapes, max::_jit_sym_getdata, &sdata);
            s_ok = sdata != nullptr && sinfo.dim[1] == 128;
            if (s_ok)
                for (long pp = 0; pp < 128; ++pp) {
                    max::uchar* rowp = sdata + static_cast<size_t>(pp) * sinfo.dimstride[1];
                    for (long m = 0; m < n; ++m) {
                        auto* v = reinterpret_cast<double*>(rowp + static_cast<size_t>(m) * sinfo.dimstride[0]);
                        *v = (shapes_scan.n_rows == 128)
                            ? shapes_scan(static_cast<arma::uword>(pp),
                                           static_cast<arma::uword>(m))
                            : 1.0;
                    }
                }
        }
        max::object_method(out_shapes, max::_jit_sym_lock, s_savelock);

        if (p_ok && s_ok) {
            // store + push: each matrix outlet sends
            // "jit_matrix <name>"
            m_last_modes = n;
            max::max_jit_mop_outputmatrix(x);
            // the routable model notification -- the graded
            // numbers (score, claims) arrive with the next `fit`
            // message when the peaks matrix does
            atoms m { atom(symbol(mlmat::modal::family_name(m_model.family))),
                      atom(static_cast<double>(n)),
                      atom(n > 0 ? sf[0]
                                 : mlmat::modal::evaluate_f1(m_model.family,
                                                             m_model.params)) };
            emit_status("model", m);   // model <family> <modes> <f0>
        } else {
            cerr << "mlmat.modal_fit: the output matrices had no data."
                 << endl;
        }
    }

    void apply_fit_dict(max::t_dictionary* d)
    {
        if (!d)
            return;
        long ac = 0;
        max::t_atom* av = nullptr;
        auto get1 = [&](const char* key, double& out) -> bool {
            if (max::dictionary_getatoms(d, max::gensym(key), &ac, &av)
                    == c74::max::MAX_ERR_NONE && ac > 0) {
                atom a;
                a = av[0];
                out = static_cast<double>(a);
                return true;
            }
            return false;
        };
        model_dict_t m;
        double v;
        if (max::dictionary_getatoms(d, max::gensym("structure"), &ac, &av)
                == c74::max::MAX_ERR_NONE && ac > 0) {
            atom a;
            a = av[0];
            const std::string nm = std::string(static_cast<symbol>(a));
            if (nm == "partials") {
                m_model.valid = false;
                emit_status("model", { atom(symbol("cleared")) });
                return;
            }
            if (!mlmat::modal::family_from_name(nm, m.family)) {
                cerr << "modal_fit: unknown structure \"" << nm
                     << "\" in the dictionary (bar, beam, string, rod, tube, membrane, plate, circular)."
                     << endl;
                return;
            }
        } else {
            cerr << "modal_fit: the model dictionary needs a structure key."
                 << endl;
            return;
        }
        if (get1("sealed", v) && v > 0.5
            && m.family == mlmat::modal::match_family::tube_open)
            m.family = mlmat::modal::match_family::tube_stopped;
        // KEY-PRESENCE tracking, not value sniffing: "absent keys
        // take the canonical defaults" must distinguish a key the
        // dict left out from one it set to a value that happens to
        // equal the shared struct's default. the first cut guessed
        // absence from the VALUE (radius <= 0.011 -> 0.2), which
        // silently hijacked any deliberate small drum head; the
        // presence flag honors a present key exactly, and the
        // canonical fill announces itself in the console
        bool have_radius = false, have_damping = false;
        bool have_dampalpha = false, have_dampbeta = false;
        bool have_youngs = false, have_inertia = false;
        if (get1("elements", v)) m.params.elements = static_cast<long>(v);
        // the PLAIN names route by structure (the same routing
        // the constraints sections use): length is the active
        // family's long dimension -- the tube's pipe; area is its
        // cross-section -- the string's wire. the qualified
        // spellings are RETIRED and refused with an announcement,
        // never a silent no-op
        if (get1("length", v)) {
            if (m.family == mlmat::modal::match_family::tube_open
                || m.family == mlmat::modal::match_family::tube_stopped)
                m.params.tube_length = v;
            else
                m.params.length = v;
        }
        if (get1("youngs", v)) {
            m.params.youngs = mlmat::modal::youngs_from_display(v);
            have_youngs = true;
        }
        if (get1("tension", v)) m.params.tension = v;
        if (get1("density", v)) m.params.density = v;
        if (get1("area", v)) {
            if (m.family == mlmat::modal::match_family::string)
                m.params.string_area =
                    mlmat::modal::area_from_display(v);
            else
                m.params.area = mlmat::modal::area_from_display(v);
        }
        if (get1("tube_length", v)) {
            cerr << "fit: the key tube_length is retired -- the"
                    " tube's length is the length key (structure"
                    " tube routes it); the dictionary was refused."
                 << endl;
            return;
        }
        if (get1("string_area", v)) {
            cerr << "fit: the key string_area is retired -- the"
                    " string's cross-section is the area key"
                    " (structure string routes it); the dictionary"
                    " was refused." << endl;
            return;
        }
        if (get1("inertia", v)) {
            m.params.inertia = mlmat::modal::inertia_from_display(v);
            have_inertia = true;
        }
        if (get1("radius", v)) { m.params.radius = v; have_radius = true; }
        if (get1("air", v)) { m.params.air = v; m.params.air_pinned = true; }
        if (get1("temperature", v)) m.params.temperature = v;
        if (get1("width", v)) m.params.width = v;
        if (get1("height", v)) m.params.height = v;
        if (get1("thickness", v)) m.params.thickness = v;
        if (get1("poisson", v)) m.params.poisson = v;
        if (get1("damping", v)) { m.damping_pct = v; have_damping = true; }
        if (get1("dampalpha", v)) { m.dampalpha_pct = v; have_dampalpha = true; }
        if (get1("dampbeta", v)) { m.dampbeta_pct = v; have_dampbeta = true; }
        if (get1("modes", v)) m.modes = static_cast<long>(v);
        // the ABSENT keys take the FAMILY's canonical defaults (the
        // shared fields carry the line families' values: the
        // circular's radius reuses the tube's bore field, the
        // membrane's and circular's densities are area densities).
        // one console line lists what was filled, so a hand-typed
        // dict sees its own defaults
        {
            std::vector<std::string> filled;
            if (m.family == mlmat::modal::match_family::circular
                && !have_radius) {
                m.params.radius = 0.2;   // the drum head's own
                                         // canonical (the shared
                                         // field's 0.01 is the
                                         // tube's bore)
                filled.push_back("radius 0.2");
            }
            if (m.family == mlmat::modal::match_family::string) {
                // the stiffness defaults to the IDEAL string
                // (youngs 0): the shared field's 2e11 is the
                // bar's material, and an inherited stiff wire
                // would silently detune every model dict
                if (!have_youngs) {
                    m.params.youngs = 0.0;
                    filled.push_back("youngs 0 (the ideal string)");
                }
                // absent inertia derives from the wire's (round)
                // cross-section -- I = A^2 / (4 pi), the fit's own
                // convention; a getfit round trip carries it and
                // a hand-typed dict gets the physics for free
                if (!have_inertia) {
                    m.params.inertia = mlmat::modal::string_inertia(
                        m.params.string_area);
                    filled.push_back("inertia (derived from area)");
                }
            }
            if (!have_damping) {
                m.damping_pct = family_default_damping(m.family);
                filled.push_back("damping "
                    + std::to_string(m.damping_pct));
            }
            if (!have_dampalpha) {
                m.dampalpha_pct = 0.0;
                filled.push_back("dampalpha 0");
            }
            if (!have_dampbeta) {
                m.dampbeta_pct = family_default_dampbeta(m.family);
                filled.push_back("dampbeta "
                    + std::to_string(m.dampbeta_pct));
            }
            if (!filled.empty()) {
                std::string list = filled[0];
                for (size_t i = 1; i < filled.size(); ++i)
                    list += ", " + filled[i];
                cout << "model dict (" << mlmat::modal::family_name(m.family)
                     << "): absent keys filled with the family's"
                        " canonical defaults -- " << list << endl;
            }
        }
        m.valid = true;
        m_model = m;

        // the model comes from the dict alone: build and push it
        // RIGHT NOW (edit a value, hear the change -- no re-bang
        // needed); the peaks matrix, when it next arrives, only
        // grades it
        emit_model_now();
    }

    // --- the CONSTRAINT SECTIONS (the constraints dictionary) --
    //
    // per-family held constants for the fit search: a present key
    // pins its value (the engine's own vocabulary -- the
    // *_pinned flags; the Max surface is the
    // constraints/getconstraints pair), the fit back-solves the
    // rest against it. the "tube" section applies to BOTH sealed
    // variants (identical pin sets); the array is indexed by
    // match_family (the enum's own order, bar through circular)
    std::array<mlmat::modal::pin_section_t, 9> m_pins{};

    // the display-side conversion for a pinned (name, value) pair
    // -- the boundary's outbound half (youngs GPa, area mm^2,
    // inertia mm^4; everything else already Max-sized)
    static double pin_value_to_display(const char* name, double v)
    {
        const std::string k(name);
        if (k == "youngs")
            return mlmat::modal::youngs_to_display(v);
        if (k == "area")
            return mlmat::modal::area_to_display(v);
        if (k == "inertia")
            return mlmat::modal::inertia_to_display(v);
        return v;
    }

    // the constraints dictionary: one top-level key per family,
    // each a sub-dictionary of that family's physical schema.
    // the dict REPLACES the whole constraint state (an empty one
    // clears every constraint); unknown keys anywhere refuse the
    // whole dict -- a hand-authored constraints dictionary must
    // never silently no-op
    void apply_pins_dict(max::t_dictionary* d)
    {
        if (!d)
            return;
        long nk = 0;
        max::t_symbol** keys = nullptr;
        if (max::dictionary_getkeys(d, &nk, &keys) != c74::max::MAX_ERR_NONE)
            return;
        if (nk == 0) {
            // count BY VALUE (the dict-API trap)
            max::dictionary_freekeys(d, nk, keys);
            m_pins = {};
            cout << "constraints: cleared (every family back to"
                    " its canonical defaults)." << endl;
            emit_status("constraints", { atom(symbol("cleared")) });
            return;
        }
        std::array<mlmat::modal::pin_section_t, 9> next{};
        bool refused = false;
        for (long i = 0; i < nk && !refused; ++i) {
            const std::string nm(keys[i]->s_name);
            mlmat::modal::match_family fam;
            if (!mlmat::modal::family_from_name(nm, fam)) {
                cerr << "constraints: unknown section \"" << nm
                     << "\" (bar, beam, string, rod, tube, membrane,"
                        " plate, circular) -- the dictionary was"
                        " refused." << endl;
                refused = true;
                break;
            }
            max::t_object* sub = nullptr;
            if (max::dictionary_getdictionary(d, keys[i], &sub)
                    != c74::max::MAX_ERR_NONE || !sub) {
                cerr << "constraints: the " << nm << " section must be a"
                        " dictionary -- the dictionary was refused."
                     << endl;
                refused = true;
                break;
            }
            // the entry handle is t_object*; the key/value calls
            // take the dictionary type
            auto* subd = reinterpret_cast<max::t_dictionary*>(sub);
            long sk = 0;
            max::t_symbol** skeys = nullptr;
            std::vector<std::pair<std::string, double>> entries;
            if (max::dictionary_getkeys(subd, &sk, &skeys)
                    != c74::max::MAX_ERR_NONE) {
                cerr << "constraints: the " << nm << " section could not"
                        " be read -- the dictionary was refused."
                     << endl;
                refused = true;
                break;
            }
            for (long s = 0; s < sk; ++s) {
                long ac = 0;
                max::t_atom* av = nullptr;
                if (max::dictionary_getatoms(subd, skeys[s], &ac, &av)
                        != c74::max::MAX_ERR_NONE || ac == 0) {
                    cerr << "constraints: the " << nm << " key \""
                         << skeys[s]->s_name << "\" has no"
                            " value -- the dictionary was refused."
                         << endl;
                    refused = true;
                    break;
                }
                double v = 0.0;
                if (av[0].a_type == c74::max::A_FLOAT)
                    v = av[0].a_w.w_float;
                else if (av[0].a_type == c74::max::A_LONG)
                    v = static_cast<double>(av[0].a_w.w_long);
                else {
                    cerr << "constraints: the " << nm << " key \""
                         << skeys[s]->s_name << "\" must be a"
                            " number -- the dictionary was refused."
                         << endl;
                    refused = true;
                    break;
                }
                // THE DISPLAY UNITS at the boundary: youngs GPa,
                // area mm^2, inertia mm^4 -> SI for the engine
                // (every other key is already Max-sized: meters,
                // kg/m^3, N, percent)
                const std::string kn(skeys[s]->s_name);
                if (kn == "youngs")
                    v = mlmat::modal::youngs_from_display(v);
                else if (kn == "area")
                    v = mlmat::modal::area_from_display(v);
                else if (kn == "inertia")
                    v = mlmat::modal::inertia_from_display(v);
                entries.emplace_back(kn, v);
            }
            max::dictionary_freekeys(subd, sk, skeys);
            if (refused)
                break;
            mlmat::modal::pin_section_t sec;
            std::vector<std::string> unknown;
            if (!mlmat::modal::parse_pin_section(fam, entries, sec,
                                                 unknown)) {
                for (const auto& u : unknown)
                    cerr << "constraints: unknown key \"" << u << "\" in"
                            " the " << nm << " section (the family's"
                            " keys are the physical ones getfit"
                            " reports, plus the damping triple) --"
                            " the dictionary was refused." << endl;
                refused = true;
                break;
            }
            next[static_cast<size_t>(fam)] = sec;
            if (fam == mlmat::modal::match_family::tube_open)
                next[static_cast<size_t>(
                    mlmat::modal::match_family::tube_stopped)] = sec;
        }
        max::dictionary_freekeys(d, nk, keys);
        if (refused)
            return;   // atomic: nothing applied
        m_pins = next;
        // the console note + the routable status bus: one line
        // naming every section and its pinned keys
        atoms sections;
        std::ostringstream line;
        const mlmat::modal::match_family order[] = {
            mlmat::modal::match_family::bar,
            mlmat::modal::match_family::beam,
            mlmat::modal::match_family::string,
            mlmat::modal::match_family::rod,
            mlmat::modal::match_family::tube_open,
            mlmat::modal::match_family::membrane,
            mlmat::modal::match_family::plate,
            mlmat::modal::match_family::circular,
        };
        for (auto fam : order) {
            const auto& sec =
                next[static_cast<size_t>(fam)];
            if (!sec.any())
                continue;
            sections.push_back(atom(symbol(
                mlmat::modal::family_name(fam))));
            if (!sections.empty() && sections.size() > 1)
                line << ", ";
            line << mlmat::modal::family_name(fam) << " (";
            const auto ents = mlmat::modal::pin_entries(sec);
            for (size_t e = 0; e < ents.size(); ++e) {
                if (e > 0)
                    line << ", ";
                line << ents[e].first << " "
                     << pin_value_to_display(ents[e].first,
                                             ents[e].second);
            }
            line << ")";
        }
        if (sections.empty()) {
            cout << "constraints: cleared (every family back to"
                    " its canonical defaults)." << endl;
            emit_status("constraints", { atom(symbol("cleared")) });
        } else {
            cout << "constraints: " << line.str() << "." << endl;
            emit_status("constraints", sections);
        }
    }

    // getconstraints' dictionary: one sub-dictionary per
    // constrained family, carrying only the held keys -- the
    // same grammar the constraints message accepts, so the
    // dumpout line relays straight back in (the state contract,
    // fixed name re-registered per call)
    void emit_pins_dict(max::t_object* x)
    {
        std::ostringstream nm;
        nm << "mlmat_modal_fit_constraints_"
           << std::hex << reinterpret_cast<std::uintptr_t>(static_cast<void*>(x));
        max::t_symbol* name = max::gensym(nm.str().c_str());
        bool existed = false;
        auto inst = max::dictobj_findregistered_retain(name);
        if (inst)
            existed = true;
        else {
            inst = max::dictionary_new();
            inst = max::dictobj_register(inst, &name);
        }
        max::dictionary_clear(inst);
        const mlmat::modal::match_family order[] = {
            mlmat::modal::match_family::bar,
            mlmat::modal::match_family::beam,
            mlmat::modal::match_family::string,
            mlmat::modal::match_family::rod,
            mlmat::modal::match_family::tube_open,
            mlmat::modal::match_family::membrane,
            mlmat::modal::match_family::plate,
            mlmat::modal::match_family::circular,
        };
        for (auto fam : order) {
            const auto& sec = m_pins[static_cast<size_t>(fam)];
            if (!sec.any())
                continue;
            max::t_dictionary* sub = max::dictionary_new();
            for (const auto& e : mlmat::modal::pin_entries(sec)) {
                max::t_atom a;
                max::atom_setfloat(&a,
                    static_cast<max::t_atom_float>(
                        pin_value_to_display(e.first, e.second)));
                max::dictionary_appendatoms(sub, max::gensym(e.first), 1, &a);
            }
            max::dictionary_appenddictionary(inst,
                max::gensym(mlmat::modal::family_name(fam)),
                reinterpret_cast<max::t_object*>(sub));
        }
        max::t_atom da[2];
        max::atom_setsym(&da[0], max::gensym("dictionary"));
        max::atom_setsym(&da[1], name);
        max::outlet_anything(m_dumpout, max::gensym("constraints"), 2, da);
        if (existed)
            max::dictobj_release(inst);
    }

    message<> clearmodel { this, "clearmodel",
        "Clears the applied model dictionary: back to fitting the recording (no dictionary = the fit; a dictionary = build that model, immediately). Changing the structure attribute clears it too -- the dict is a model within the current mode, and switching modes retires it. Announces itself on the dumpout as model cleared.",
        MIN_FUNCTION {
            m_model.valid = false;
            emit_status("model", { atom(symbol("cleared")) });
            return {};
        }
    };

    // the inbound dictionary (the atom form from a [dict]
    // object's outlet, or the name form from the dict message)
    // the fit dictionary apply (getfit's mirror): BOTH forms -- the
    // dict ATOM from a [dict] object's outlet, or fit <name> (a
    // registered dictionary -- every Max dict object's name form).
    // structure partials IS clearmodel (the evidence bar's refusal
    // dict round-trips: its model is the measured partials)
    message<> fit_msg { this, "fit",
        "Applies a model dictionary and emits it immediately. The fit message takes fit dictionary plus the name (the relayed getfit line), a bare registered name, a dict object's outlet straight into this inlet, or the getfit output fed back. The dict IS the model -- present keys are used as-is, absent keys take the canonical defaults, and the object solves those parameters directly (pure physics: no recording involved, so no re-bang is needed -- edit a value, hear the change). structure selects the family (sealed the tube's stopped variant, modes the emitted mode count), and structure partials is clearmodel -- the evidence bar's refusal dict round-trips, back to fitting the recording. The spectral_peaks output, when it arrives, only GRADES the model against the recording (the claims, the residual column) -- it never rebuilds it. The schema is the same one getfit emits, so a getfit output fed straight back rebuilds the same model. The units are the engineering-datasheet convention (youngs GPa, area square millimeters, inertia mm to the fourth, lengths meters, densities kg per cubic or square meter, damping percent). A type key naming a different object is refused. Send it as fit plus a registered name (a message box), or relay the getfit dumpout line straight back into the inlet -- a dict object's bare outlet wire is not an entry point (its dictionary selector is not a message here).",
        MIN_FUNCTION {
            if (args.empty())
                return {};
            // the relayed line is "fit dictionary <name>" (the Max
            // dict convention, so [route fit] feeds a dict object
            // directly); a bare name is accepted too
            atoms as(args);
            if (as[0].a_type == c74::max::A_SYM
                && static_cast<symbol>(as[0]) == symbol("dictionary")) {
                if (as.size() < 2)
                    return {};
                as.erase(as.begin());
            }
            max::t_dictionary* inst = nullptr;
            bool retained = false;
            const auto raw = const_cast<max::t_atom*>(
                static_cast<const max::t_atom*>(&as[0]));
            if (max::atomisdictionary(raw)) {
                inst = static_cast<max::t_dictionary*>(max::atom_getobj(raw));
            } else {
                // the STRIPPED first atom (the relayed line is
                // "fit dictionary <name>" -- args[0] would be the
                // literal word "dictionary" here; modal~'s
                // settings round is the verified pattern)
                const auto nm = static_cast<symbol>(as[0]);
                inst = max::dictobj_findregistered_retain(nm);
                if (!inst) {
                    cerr << "fit: no dictionary named \""
                         << std::string(nm) << "\" is registered" << endl;
                    return {};
                }
                retained = true;
            }
            // the TYPE CARD
            long tac = 0;
            max::t_atom* tav = nullptr;
            if (max::dictionary_getatoms(inst, max::gensym("type"),
                                         &tac, &tav)
                    == c74::max::MAX_ERR_NONE && tac > 0) {
                atom a;
                a = tav[0];
                const auto t = static_cast<symbol>(a);
                if (t != symbol("modal_fit")) {
                    cerr << "fit: refused -- this dictionary's type is \""
                         << std::string(t) << "\" (not modal_fit)." << endl;
                    if (retained)
                        max::dictobj_release(inst);
                    return {};
                }
            }
            apply_fit_dict(inst);
            if (retained)
                max::dictobj_release(inst);
            return {};
        }
    };

    // the constraints dictionary (the fit's held constants): the
    // same dict grammar as fit -- "constraints dictionary <name>"
    // (the relayed getconstraints line), a bare registered name,
    // or a dict object's outlet straight into this inlet
    message<> constraints_msg { this, "constraints",
        "Holds physical parameters constant during the fit, per structure family, from a sectioned dictionary. Each top-level key is a structure name whose sub-dictionary constrains that family: present keys are held at their values while the fit back-solves the rest against them, and the accepted keys are the physical ones getfit reports for that family, plus the damping triple (each member independently: present holds, absent fits). The units are the engineering-datasheet convention everywhere: youngs in GPa (steel 200), cross-section area in square millimeters (a bar profile 180, a 0.8 mm wire 0.5), inertia in mm to the fourth, lengths in meters, densities in kg per cubic or square meter, tension in newtons, damping in percent of critical. A key pinned at its family's canonical value is a no-op -- removing it changes nothing. A family without a section stays at the canonical defaults. In auto every candidate family reads its own section, so one dictionary anchors every candidate at once and each section's keys mean what that family means -- the membrane section's density is areal, the bar section's volumetric. Constraining both members of a family's solve pairs (a bar's length and youngs, a string's length, tension, area and youngs, a tube's length and temperature, a membrane's width, height and tension) evaluates that family as given instead of searching it. The dictionary replaces the whole constraint state, and an empty one clears every constraint. An applied model dictionary from the fit message takes precedence while it is applied. Send it as constraints plus a registered name (a message box), or relay the getconstraints dumpout line straight back into the inlet.",
        MIN_FUNCTION {
            if (args.empty())
                return {};
            // the relayed line is "constraints dictionary <name>"
            // (the getconstraints round trip); a bare name is
            // accepted too
            atoms as(args);
            if (as[0].a_type == c74::max::A_SYM
                && static_cast<symbol>(as[0]) == symbol("dictionary")) {
                if (as.size() < 2)
                    return {};
                as.erase(as.begin());
            }
            max::t_dictionary* inst = nullptr;
            bool retained = false;
            const auto raw = const_cast<max::t_atom*>(
                static_cast<const max::t_atom*>(&as[0]));
            if (max::atomisdictionary(raw)) {
                inst = static_cast<max::t_dictionary*>(max::atom_getobj(raw));
            } else {
                // the STRIPPED first atom (the relayed
                // getconstraints line is "constraints dictionary
                // <name>" -- modal~'s settings round is the
                // verified pattern)
                const auto nm = static_cast<symbol>(as[0]);
                inst = max::dictobj_findregistered_retain(nm);
                if (!inst) {
                    cerr << "constraints: no dictionary named \""
                         << std::string(nm) << "\" is registered" << endl;
                    return {};
                }
                retained = true;
            }
            apply_pins_dict(inst);
            if (retained)
                max::dictobj_release(inst);
            return {};
        }
    };

    // getfit: the fit's identity as a dictionary out the
    // dumpout ("dictionary" followed by its registered name, the
    // same convention the modal~ dict round settled): the fitted
    // parameterization (hard-type it into a modal_decompose for
    // an editable instrument), the fitted damping, the score,
    // and -- in auto mode -- the full residual ranking (the
    // classification: what the sound IS)
    void emit_fit_dict(max::t_object* x,
                       const std::vector<mlmat::modal::match_result_t>& fits,
                       long best, long n_modes)
    {
        if (fits.empty())
            return;
        std::ostringstream nm;
        nm << "mlmat_modal_fit_state_"
           << std::hex << reinterpret_cast<std::uintptr_t>(static_cast<void*>(x));
        max::t_symbol* name = max::gensym(nm.str().c_str());
        bool existed = false;
        auto inst = max::dictobj_findregistered_retain(name);
        if (inst)
            existed = true;
        else {
            inst = max::dictionary_new();
            inst = max::dictobj_register(inst, &name);
        }
        max::dictionary_clear(inst);
        auto put = [&](const char* key, double val) {
            max::t_atom a;
            max::atom_setfloat(&a, static_cast<max::t_atom_float>(val));
            max::dictionary_appendatoms(inst, max::gensym(key), 1, &a);
        };
        auto putsym = [&](const char* key, const char* val) {
            max::t_atom a;
            max::atom_setsym(&a, max::gensym(val));
            max::dictionary_appendatoms(inst, max::gensym(key), 1, &a);
        };
        // the SELECTION's number: the raw score plus the parameter
        // toll (select_family's decision basis -- the reported
        // ranking must match the decision, or a family's own
        // score reads better than the family that beat it)
        auto tolled_score = [&](const mlmat::modal::match_result_t& f) {
            // the USED-parameter toll at the family's own rate
            // (select_family's decision basis -- the reported
            // ranking must match the decision, or a family's own
            // score reads better than the family that beat it)
            return f.score + mlmat::modal::family_toll_rate(f.family)
                * m_last_dist_cap
                * static_cast<double>(
                    mlmat::modal::family_used_params(f) - 1);
        };
        // best < 0: the evidence bar refused every family (the
        // measured-partials fallback) -- the dict carries the
        // partials summary plus the ranking, the partials mode's
        // own schema, so a dump round-trips as the partials model
        if (best < 0) {
            putsym("structure", "partials");
            putsym("type", "modal_fit");
            put("modes", static_cast<double>(n_modes));
            put("fitted", static_cast<double>(m_last_fitted));
            put("rejected", static_cast<double>(m_last_rejected));
            max::t_dictionary* rank0 = max::dictionary_new();
            for (const auto& f : fits) {
                max::t_atom a;
                max::atom_setfloat(&a,
                    static_cast<max::t_atom_float>(tolled_score(f)));
                max::dictionary_appendatoms(rank0,
                    max::gensym(mlmat::modal::family_name(f.family)), 1, &a);
            }
            max::dictionary_appenddictionary(inst, max::gensym("ranking"),
                                             reinterpret_cast<max::t_object*>(rank0));
            // "fit dictionary <name>" -- the Max dict convention
            // under the get* verb: [route fit] feeds a dict object
            // directly
            max::t_atom da0[2];
            max::atom_setsym(&da0[0], max::gensym("dictionary"));
            max::atom_setsym(&da0[1], name);
            max::outlet_anything(m_dumpout, max::gensym("fit"), 2, da0);
            if (existed)
                max::dictobj_release(inst);
            return;
        }
        const mlmat::modal::match_result_t& r = fits[static_cast<size_t>(best)];
        const mlmat::modal::structure_params_t& p = r.params;
        const bool stopped = r.family == mlmat::modal::match_family::tube_stopped;
        putsym("structure", stopped ? "tube" : mlmat::modal::family_name(r.family));
        if (r.family == mlmat::modal::match_family::tube_open
            || r.family == mlmat::modal::match_family::tube_stopped)
            put("sealed", stopped ? 1.0 : 0.0);
        if (r.family == mlmat::modal::match_family::tube_open
            || r.family == mlmat::modal::match_family::tube_stopped) {
            put("length", p.tube_length);   // the active family's long
                                            // dimension -- the pipe
            put("radius", p.radius);
            put("temperature", p.temperature);
        } else {
            put("length", p.length);
            put("elements", static_cast<double>(p.elements));
            if (r.family == mlmat::modal::match_family::string) {
                put("tension", p.tension);
                put("density", p.density);
                // the DISPLAY UNITS: the wire's cross-section mm^2,
                // youngs GPa, inertia mm^4 (the decompose's own
                // attribute convention -- hard-typing is
                // unit-for-unit)
                put("area", mlmat::modal::area_to_display(p.string_area));
                put("youngs", mlmat::modal::youngs_to_display(p.youngs));
                put("inertia", mlmat::modal::inertia_to_display(p.inertia));
            } else if (r.family == mlmat::modal::match_family::bar
                || r.family == mlmat::modal::match_family::beam) {
                put("youngs", mlmat::modal::youngs_to_display(p.youngs));
                put("density", p.density);
                put("area", mlmat::modal::area_to_display(p.area));
                put("inertia", mlmat::modal::inertia_to_display(p.inertia));
            } else if (r.family == mlmat::modal::match_family::membrane) {
                put("width", p.width);
                put("height", p.height);
                put("tension", p.tension);
                put("density", p.density);
            } else if (r.family == mlmat::modal::match_family::plate) {
                put("width", p.width);
                put("height", p.height);
                put("thickness", p.thickness);
                put("youngs", mlmat::modal::youngs_to_display(p.youngs));
                put("density", p.density);
                put("poisson", p.poisson);
            } else if (r.family == mlmat::modal::match_family::circular) {
                put("radius", p.radius);
                put("tension", p.tension);
                put("density", p.density);
                put("air", p.air);
            } else {
                // the rod (and any line family without its own
                // branch): the display units as everywhere
                put("youngs", mlmat::modal::youngs_to_display(p.youngs));
                put("density", p.density);
                put("area", mlmat::modal::area_to_display(p.area));
            }
        }
        putsym("type", "modal_fit");
        put("damping", r.damping_pct);
        put("dampalpha", r.dampalpha_pct);
        put("dampbeta", r.dampbeta_pct);
        put("f1", r.f1);
        put("score", tolled_score(r));
        put("fitted", static_cast<double>(m_last_fitted));
        put("rejected", static_cast<double>(m_last_rejected));
        put("claimed", static_cast<double>(m_last_claimed));
        put("modes", static_cast<double>(n_modes));   // the round
        // trip rebuilds THIS model, not the max_modes cap
        // the ranking (auto: every family tried; a single family:
        // just its own score), tolled like the selection
        max::t_dictionary* rank = max::dictionary_new();
        for (const auto& f : fits) {
            max::t_atom a;
            max::atom_setfloat(&a, static_cast<max::t_atom_float>(tolled_score(f)));
            max::dictionary_appendatoms(rank,
                max::gensym(mlmat::modal::family_name(f.family)), 1, &a);
        }
        max::dictionary_appenddictionary(inst, max::gensym("ranking"),
                                         reinterpret_cast<max::t_object*>(rank));
        max::t_atom da[2];
        max::atom_setsym(&da[0], max::gensym("dictionary"));
        max::atom_setsym(&da[1], name);
        max::outlet_anything(m_dumpout, max::gensym("fit"), 2, da);
        if (existed)
            max::dictobj_release(inst);   // drop our retain
    }

    // the LAST analysis (getfit is the ONLY emission point --
    // the dumpout carries only what you ask for, the same
    // convention as modal~'s getsettings): the match stores its
    // fits, the partials mode stores its summary
    // has ANY model been written to the output matrices? (the
    // zero-push guard: the mop pushes after every calc, so a
    // 0-mode analysis on a fresh object must emit EMPTY matrices,
    // not the never-written zero-fill)
    bool m_had_model = false;
    std::vector<mlmat::modal::match_result_t> m_last_fits;
    long m_last_best = 0;
    double m_last_dist_cap = 0.0;   ///< the selection's cap (the
                                    ///< toll's scale), stored with
                                    ///< the fits so getfit's
                                    ///< ranking matches the decision
    long m_last_modes = 0;
    long m_last_fitted = 0;    ///< tracks that cleared the gates
    long m_last_rejected = 0;  ///< tracks the gates rejected
    long m_last_claimed = 0;   ///< partials the winning family claimed
    bool m_have_summary = false;
    long m_summary_modes = 0;
    double m_summary_f0 = 0.0, m_summary_t60 = 0.0;

    // the partials summary dict: {structure, modes, fundamental,
    // t60} -- the console line as data, for batch workflows that
    // collect one dict per recording (round-trips harmlessly:
    // the pin set ignores every summary key)
    void emit_summary_dict(max::t_object* x)
    {
        std::ostringstream nm;
        nm << "mlmat_modal_fit_state_"
           << std::hex << reinterpret_cast<std::uintptr_t>(static_cast<void*>(x));
        max::t_symbol* name = max::gensym(nm.str().c_str());
        bool existed = false;
        auto inst = max::dictobj_findregistered_retain(name);
        if (inst)
            existed = true;
        else {
            inst = max::dictionary_new();
            inst = max::dictobj_register(inst, &name);
        }
        max::dictionary_clear(inst);
        auto put = [&](const char* key, double val) {
            max::t_atom a;
            max::atom_setfloat(&a, static_cast<max::t_atom_float>(val));
            max::dictionary_appendatoms(inst, max::gensym(key), 1, &a);
        };
        max::t_atom sa;
        max::atom_setsym(&sa, max::gensym("partials"));
        max::dictionary_appendatoms(inst, max::gensym("structure"), 1, &sa);
        put("modes", static_cast<double>(m_summary_modes));
        put("fundamental", m_summary_f0);
        put("t60", m_summary_t60);
        max::t_atom da[2];
        max::atom_setsym(&da[0], max::gensym("dictionary"));
        max::atom_setsym(&da[1], name);
        max::outlet_anything(m_dumpout, max::gensym("fit"), 2, da);
        if (existed)
            max::dictobj_release(inst);   // drop our retain
    }

    // `getstate` is a BUILT-IN Max message, and this object
    // deliberately owns no message by that name: the built-in
    // (the wrapped-object attribute dump) answers it, exactly as
    // it does for every other wrapped object in Max. this
    // object's state IS the fit dictionary -- getfit is the one
    // verb (the message below documents that in its description)

    message<> getfit_msg { this, "getfit",
        "Reports the last analysis out the dumpout as one dictionary, emitted as fit dictionary followed by the registered name. The Max dict convention under the getfit verb ([route fit] feeds a dict object directly), and the pull-only dumpout carries nothing else per analysis. In the structure modes the dictionary carries the fitted parameterization (structure and its family keys, the damping triple, the fitted and claimed counts -- the engineering-datasheet units throughout: youngs GPa, area square millimeters, inertia mm to the fourth, matching the decompose's attributes so hard-typing is unit-for-unit), the score, the mode count and the tolled per-family ranking -- hard-type it into a modal_decompose for an editable instrument, or feed it back to build that model. When the evidence bar refused every family, it carries structure partials plus the ranking. In partials mode: the summary (structure, modes, fundamental, t60, the fitted and rejected counts). The registered name is fixed per object and re-registered on every getfit, so copy it into your own named dict to keep a version.",
        MIN_FUNCTION {
            if (!m_last_fits.empty()) {
                emit_fit_dict(min::object_base::maxobj(), m_last_fits,
                              m_last_best, m_last_modes);
            } else if (m_have_summary) {
                emit_summary_dict(min::object_base::maxobj());
            } else {
                cerr << "getfit: no analysis yet (send the tracked peaks matrix first)." << endl;
            }
            return {};
        }
    };

    // getconstraints: the constraint state out the dumpout, the
    // same state contract as getfit (self-recalling -- the line
    // relays straight back into the inlet)
    message<> getconstraints_msg { this, "getconstraints",
        "Reports the current constraint sections out the dumpout as one dictionary, emitted as constraints dictionary followed by the registered name. One sub-dictionary per constrained family carrying only its held keys -- the same grammar the constraints message accepts, so the line relays straight back into the inlet to recall or stores through a coll. A state with no constraints reports an empty dictionary, which recalls as a clear. The registered name is fixed per object and re-registered on every getconstraints, so copy it into your own named dict to keep a version.",
        MIN_FUNCTION {
            emit_pins_dict(min::object_base::maxobj());
            return {};
        }
    };

    message<> jitclass_setup { this, "jitclass_setup",
        MIN_FUNCTION {
            max::t_class* c = args[0];
            auto* mop = static_cast<max::t_object*>(max::jit_object_new(max::_jit_sym_jit_mop, 1, 3));
            max::jit_mop_single_type(mop, max::_jit_sym_float64);
            max::jit_class_addadornment(c, mop);
            max::jit_class_addmethod(c, reinterpret_cast<max::method>(mlmat_modal_fit_matrix_calc),
                                     "matrix_calc", max::A_CANT, 0);
            return {};
        }
    };

    message<> maxclass_setup { this, "maxclass_setup",
        MIN_FUNCTION {
            max::t_class* c = args[0];
            max::max_jit_class_mop_wrap(c, this_jit_class, 0);
            max::max_jit_class_wrap_standard(c, this_jit_class, 0);
            max::class_addmethod(c, reinterpret_cast<max::method>(mlmat_modal_fit_assist),
                                 "assist", max::A_CANT, 0);
            return {};
        }
    };

    // the canonical custom-mop sequence (see the decompose and
    // AGENTS.md): create the dumpout outlet OURSELVES, register
    // it with the obex and CAPTURE the pointer -- getfit
    // emits directly on it. the getter forms do NOT work: the
    // decompose's object_obex_dumpout indirection silently lost
    // the pitch message, and this object's first version used
    // max_jit_obex_dumpout_get at emit time, which returned
    // null -- outlet_anything(null) is a silent no-op and the
    // fit dict never appeared (the trap's second bite)
    void* m_dumpout = nullptr;

    // the routable status stream: the dumpout carries
    // selector-tagged messages (fit, model) so [route] separates
    // them from the fit dictionary -- the informational console
    // prints became this bus (errors stay on the console, the
    // Max convention); the dictionary message rides the same
    // outlet as before
    void emit_status(const char* sel, const atoms& as)
    {
        if (!m_dumpout)
            return;   // a null outlet is a no-op (an object with
                      // no box, e.g. instantiated from JS)
        max::outlet_anything(m_dumpout, max::gensym(sel),
            static_cast<short>(as.size()),
            const_cast<max::t_atom*>(static_cast<const max::t_atom*>(as.data())));
    }

    message<> mop_setup { this, "mop_setup",
        MIN_FUNCTION {
            max::t_object* x = args.empty()
                ? maxob_from_jitob(min::object_base::maxobj())
                : static_cast<max::t_object*>(args.back());
            max::t_object* o = min::object_base::maxobj();
            max::max_jit_obex_jitob_set(x, o);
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

    max::t_jit_err matrix_calc(max::t_object* x, max::t_object* in_matrix,
                               max::t_object* out_params, max::t_object* out_shapes,
                               max::t_object* out_report)
    {
        max::t_jit_err err = max::JIT_ERR_NONE;
        max::t_jit_matrix_info in_minfo;

        auto in_savelock = max::object_method(in_matrix, max::_jit_sym_lock, (void*)1);
        auto p_savelock = max::object_method(out_params, max::_jit_sym_lock, (void*)1);
        auto s_savelock = max::object_method(out_shapes, max::_jit_sym_lock, (void*)1);
        auto r_savelock = max::object_method(out_report, max::_jit_sym_lock, (void*)1);
        max::object_method(in_matrix, max::_jit_sym_getinfo, &in_minfo);

        const bool is64 = (in_minfo.type == max::_jit_sym_float64);
        if (!is64 && in_minfo.type != max::_jit_sym_float32) {
            cerr << "mlmat.modal_fit: input matrix must be float32 or float64 (feed it mlmat.spectral_peaks' output)." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }
        if (in_minfo.dimcount != 2) {
            cerr << "mlmat.modal_fit: input matrix must be 2d (frames x tracks), received "
                 << in_minfo.dimcount << "d." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }
        if (in_minfo.planecount != 3) {
            cerr << "mlmat.modal_fit: input matrix must be mlmat.spectral_peaks' 3-plane output "
                 << "(amplitude, frequency, phase), received " << in_minfo.planecount
                 << " planes." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }
        if (in_minfo.dim[0] < 2 || in_minfo.dim[1] < 1) {
            cerr << "mlmat.modal_fit: at least 2 frames and 1 track are needed to fit a decay." << endl;
            err = max::JIT_ERR_INVALID_INPUT;
            goto out;
        }

        // all locals live in this block: no goto crosses an initialization
        {
            const long frames = in_minfo.dim[0];
            const long tracks = in_minfo.dim[1];

            // read the trajectories: frame-major amp/freq arrays
            // (plane 2, the phases, is not used by the fit)
            max::uchar* in_data = nullptr;
            max::object_method(in_matrix, max::_jit_sym_getdata, &in_data);
            if (in_data == nullptr) {
                err = max::JIT_ERR_INVALID_INPUT;
                goto out;
            }
            std::vector<double> amps(static_cast<size_t>(frames * tracks));
            std::vector<double> freqs(static_cast<size_t>(frames * tracks));
            for (long f = 0; f < frames; ++f) {
                const max::uchar* row = in_data + static_cast<size_t>(f) * in_minfo.dimstride[0];
                for (long c = 0; c < tracks; ++c) {
                    const max::uchar* cell = row + static_cast<size_t>(c) * in_minfo.dimstride[1];
                    double a, fr;
                    if (is64) {
                        a = reinterpret_cast<const double*>(cell)[0];
                        fr = reinterpret_cast<const double*>(cell)[1];
                    } else {
                        a = static_cast<double>(reinterpret_cast<const float*>(cell)[0]);
                        fr = static_cast<double>(reinterpret_cast<const float*>(cell)[1]);
                    }
                    amps[static_cast<size_t>(f * tracks + c)] = (a > 0.0 && std::isfinite(a)) ? a : 0.0;
                    freqs[static_cast<size_t>(f * tracks + c)] = fr;
                }
            }

            // the fit (shared/mlmat_modal_fit.hpp, graded by the
            // regression tests headlessly)
            mlmat::modal::fit_config_t cfg;
            cfg.hop_samples = static_cast<double>(fftsize)
                / static_cast<double>(overlap);
            // @samplerate 0 (the default) follows Max's CURRENT
            // rate, resolved per analysis (a device change
            // mid-session propagates); an explicit value is the
            // override for resampled/buffer-rate workflows
            cfg.samplerate = (static_cast<double>(samplerate) > 0.0)
                ? static_cast<double>(samplerate)
                : static_cast<double>(max::sys_getsr());
            cfg.min_lifetime = static_cast<long>(min_lifetime);
            cfg.fit_floor_db = static_cast<double>(fit_floor_db);
            cfg.max_freq_drift = static_cast<double>(max_freq_drift);
            // merge_hz auto: 0 = half the analysis bin -- surviving
    // duplicate tracks merge before the fit (a phantom survivor
    // pair from a lobe that fragmented past the cluster still
    // merges), and half a bin sits below any real mode spacing
    // by construction (the bin width IS the resolution limit)
    cfg.merge_hz = (merge_hz > 0.0)
        ? static_cast<double>(merge_hz)
        : 0.5 * static_cast<double>(samplerate) / static_cast<double>(fftsize);
            cfg.max_modes = static_cast<long>(max_modes);
            cfg.match_tolerance = static_cast<double>(match_tolerance) / 100.0;
            const std::vector<mlmat::modal::fit_track_t> rows =
                mlmat::modal::fit_partial_tracks(amps, freqs, frames, tracks, cfg);

            // the dispatch: an APPLIED MODEL DICTIONARY takes
            // precedence (the dict IS the model: its parameters
            // are solved directly, the claims merely grade it);
            // then partials (the direct v1 model) or the
            // structure match (the family ladders and the real solve)
            const symbol struct_sym = static_cast<symbol>(structure.get());
            const bool use_model = m_model.valid;
            const bool do_match = use_model || !(struct_sym == symbol("partials"));
            std::vector<mlmat::modal::match_family> fams;
            if (use_model) {
                fams = { m_model.family };
            } else if (do_match) {
                if (struct_sym == symbol("auto")) {
                    fams = { mlmat::modal::match_family::bar,
                             mlmat::modal::match_family::beam,
                             mlmat::modal::match_family::string,
                             mlmat::modal::match_family::rod,
                             mlmat::modal::match_family::tube_open,
                             mlmat::modal::match_family::tube_stopped,
                             mlmat::modal::match_family::membrane,
                             mlmat::modal::match_family::plate,
                             mlmat::modal::match_family::circular };
                } else if (struct_sym == symbol("tube")) {
                    // both sealed variants: the ranking tells them
                    // apart (an applied model dictionary carries
                    // its own sealed choice -- see apply_fit_dict)
                    fams = { mlmat::modal::match_family::tube_open,
                             mlmat::modal::match_family::tube_stopped };
                } else {
                    const std::string fam_name = std::string(struct_sym);
                    mlmat::modal::match_family fam;
                    if (mlmat::modal::family_from_name(fam_name, fam))
                        fams = { fam };
                    else
                        cerr << "mlmat.modal_fit: unknown structure \""
                             << fam_name << "\" (partials, auto, bar, "
                                "beam, string, rod, tube, membrane, plate, " "circular)." << endl;
                }
            }

            // fit every candidate family (pure: the closed-form
            // ladders). an applied model dictionary skips the
            // search entirely -- the parameters ARE the model;
            // its score still grades it against the recording
            std::vector<mlmat::modal::match_result_t> fits;
            for (auto fam : fams) {
                if (use_model) {
                    mlmat::modal::match_result_t r;
                    r.family = m_model.family;
                    r.params = m_model.params;
                    r.damping_pct = m_model.damping_pct;
                    r.dampalpha_pct = m_model.dampalpha_pct;
                    r.dampbeta_pct = m_model.dampbeta_pct;
                    r.evaluated = true;
                    r.f1 = mlmat::modal::evaluate_f1(m_model.family, m_model.params);
                    // the grade: the same capped Chamfer score the
                    // families compete with (and the claims in the
                    // report use it implicitly through the solve)
                    std::vector<size_t> fitted_idx;
                    double fmin = 1.0e30;
                    for (size_t i = 0; i < rows.size(); ++i)
                        if (rows[i].fitted) {
                            fitted_idx.push_back(i);
                            fmin = std::min(fmin, rows[i].freq);
                        }
                    if (!fitted_idx.empty()) {
                        const auto ladder = mlmat::modal::family_ladder(fam,
                            static_cast<size_t>(std::max(2L, cfg.max_modes)),
                            mlmat::modal::family_aspect(fam, m_model.params),
                            m_model.params.air);
                        const double cap = std::pow(std::log(1.0
                            + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
                        r.score = mlmat::modal::ladder_score(r.f1, ladder,
                            rows, fitted_idx, cap);
                        // the ladder claims for the report's
                        // predicted columns before the solve refines
                        r.claimed.assign(rows.size(), -1);
                        r.predicted_f.assign(rows.size(), 0.0);
                        r.predicted_sigma.assign(rows.size(), 0.0);
                        r.residual.assign(rows.size(), 0.0);
                        for (size_t i = 0; i < rows.size(); ++i) {
                            if (!rows[i].fitted)
                                continue;
                            double bd = 1.0e30;
                            int bm = -1;
                            for (size_t m = 0; m < ladder.size(); ++m) {
                                const double d = std::fabs(std::log(rows[i].freq
                                    / (r.f1 * ladder[m])));
                                if (d < bd) { bd = d; bm = static_cast<int>(m); }
                            }
                            r.predicted_f[i] = r.f1 * ladder[static_cast<size_t>(bm)];
                            r.residual[i] = rows[i].freq / r.predicted_f[i] - 1.0;
                        }
                    }
                    fits.push_back(r);
                } else {
                    // the per-family CANONICALS for the free
                    // parameters. the shared struct's defaults are
                    // the line families'; the 2d families carry
                    // their own densities (the decompose's
                    // convention: kg/m^2 AREA densities -- the
                    // shared 7850 default is the bar's volumetric
                    // value and back-solves a membrane tension
                    // four orders of magnitude hot), and the
                    // circular's radius reuses the tube's field,
                    // so it needs its own 0.2 m head. (the first
                    // cut's canon-density edit silently never
                    // landed -- a no-op str.replace -- and the
                    // object's membrane fits ran with 7850 kg/m^2;
                    // the frequencies are density-free, which is
                    // why it played correctly while getfit's
                    // tension was absurd)
                    mlmat::modal::structure_params_t canon;
                    if (fam == mlmat::modal::match_family::circular) {
                        canon.radius = 0.2;
                        canon.density = 0.25;
                    }
                    if (fam == mlmat::modal::match_family::membrane)
                        canon.density = 0.2;
                    // the CONSTRAINT SECTIONS (the constraints
                    // dictionary): the family's present keys held
                    // constant + the back-solve routing flags --
                    // the engine's own machinery, only ever fed
                    // canonicals before this
                    mlmat::modal::apply_pin_section(
                        m_pins[static_cast<size_t>(fam)], canon);
                    fits.push_back(
                        mlmat::modal::fit_structure(fam, rows, canon, cfg));
                }
            }
            // the SELECTION: the evidence bar and the parameter
            // toll (select_family -- see the header). -1 means
            // every family sat under its bar: the flexible
            // lattices were the only claimants and their claims
            // are too thin to test any ladder (the drum round:
            // two tracked partials threaded to 4e-11 by a 2d
            // lattice while every one-scalar family sat at the
            // capped-miss floor). the honest fallback is the
            // measured-partials model -- the recording re-rung
            const double dist_cap = std::pow(std::log(1.0
                + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
            const long best = mlmat::modal::select_family(fits, dist_cap);
            if (do_match && !fits.empty() && best < 0)
                cerr << "mlmat.modal_fit: structure matching refused --"
                        " too few partials claimed to test any ladder"
                        " (the evidence bar). The recording is re-rung"
                        " as measured partials; the per-family scores"
                        " are in the getfit dictionary. Loosen the"
                        " spectral gates (min_lifetime, max_freq_drift,"
                        " threshold) or try a longer ring." << endl;

            // --- the emitted model ---
            // partials: the measured rows (mode_index >= 0), 2-plane
            // params, constant shapes. match: the family's SOLVE
            // (the package's own physics -- a getfit-derived
            // decompose reproduces this exactly) with claims
            // recomputed against the solved spectrum, plus the
            // hybrid appends
            long n_modes = 0;
            long n_params_planes = 2;
            long n_shape_positions = 8;
            long n_grid_x = 0, n_grid_y = 0;   // > 0: the shapes
                                                // emit as a 1-plane
                                                // 3d grid (the 2d
                                                // families' spatial
                                                // contract, the
                                                // decompose's own)
            std::vector<double> ef, es, em;   // params planes
            std::vector<double> shapes_flat;  // (position, mode) row-major
            std::vector<long> report_mode_idx(static_cast<size_t>(tracks), -1);
            std::vector<double> report_pred_f(static_cast<size_t>(tracks), 0.0);
            std::vector<double> report_pred_s(static_cast<size_t>(tracks), 0.0);
            std::vector<double> report_resid(static_cast<size_t>(tracks), 0.0);
            std::vector<char> report_claimed(static_cast<size_t>(tracks), 0);

            if (!do_match || fits.empty() || best < 0) {
                // ---- the direct model (v1 semantics: also the
                // evidence bar's fallback -- best < 0 -- the
                // recording re-rung) ----
                for (const auto& r : rows)
                    if (r.mode_index >= 0)
                        n_modes = std::max(n_modes, r.mode_index + 1);
                ef.assign(static_cast<size_t>(n_modes), 0.0);
                es.assign(static_cast<size_t>(n_modes), 0.0);
                for (const auto& r : rows) {
                    if (r.mode_index < 0)
                        continue;
                    ef[static_cast<size_t>(r.mode_index)] = r.freq;
                    es[static_cast<size_t>(r.mode_index)] = r.sigma;
                    report_mode_idx[static_cast<size_t>(&r - rows.data())] =
                        r.mode_index;
                    report_pred_f[static_cast<size_t>(&r - rows.data())] = r.freq;
                    report_pred_s[static_cast<size_t>(&r - rows.data())] = r.sigma;
                }
                n_shape_positions = 8;
                shapes_flat.assign(static_cast<size_t>(n_modes * n_shape_positions),
                                   1.0);
            }

            std::string family_report;
            const mlmat::modal::match_result_t* mr = nullptr;
            if (do_match && !fits.empty() && best >= 0)
                mr = &fits[static_cast<size_t>(best)];

            if (mr) {
                const mlmat::modal::match_result_t& r = *mr;
                const mlmat::modal::structure_params_t& p = r.params;
                // the damping handed to the solve (fitted or, in
                // the model-dict path, exactly as the dict says)
                const double zeta = r.damping_pct / 100.0;
                const double alpha = r.dampalpha_pct / 100.0;
                const double beta = r.dampbeta_pct / 100.0;

                // the emitted span: the FIT is evidence-bounded
                // BOTH ways -- modes [lowest claimed .. highest
                // claimed] -- nothing below the first evidenced
                // partial (a marimba fit against the bar family
                // claimed ladder modes 4, 10, 19; the old
                // highest+1 rule then emitted the whole LOW
                // ladder including the unmeasured 50 Hz flap --
                // pitched low and flappy), nothing above the
                // last. the APPLIED MODEL dict emits the FULL
                // requested ladder (the dict IS the model; the
                // claims only grade it -- a claimed-span
                /// restriction gutted a graded model to a
                /// single lucky mode once)
                long highest = -1, lowest = 1000000;
                size_t span_lo = 0, count = 0;
                if (use_model) {
                    count = static_cast<size_t>(m_model.modes > 0
                        ? m_model.modes : cfg.max_modes);
                } else {
                    for (int c : r.claimed) {
                        if (c < 0)
                            continue;
                        highest = std::max(highest, static_cast<long>(c));
                        lowest = std::min(lowest, static_cast<long>(c));
                    }
                    span_lo = (highest >= 0) ? static_cast<size_t>(lowest) : 0;
                    count = (highest >= 0) ? static_cast<size_t>(highest) + 1 : 0;
                }
                if (count == 0)
                    cerr << "mlmat.modal_fit: no partials claimed by "
                         << mlmat::modal::family_name(r.family)
                         << " -- the PREVIOUS MODEL STANDS (the outputs are not "
                            "replaced). Loosen match tolerance, try auto, or "
                            "clearmodel if an applied dictionary is steering the fit."
                         << endl;

                if (count > 0) {
                    // ---- the solve (the package's own physics,
                    // via the shared helper) ----
                    std::vector<double> sol_f, sol_s, sol_m;
                    arma::mat shapes_scan;
                    size_t out_grid_x = 0, out_grid_y = 0;
                    const bool ok = solve_structure(r.family, p, zeta, alpha,
                        beta, count, sol_f, sol_s, sol_m, shapes_scan,
                        out_grid_x, out_grid_y);
                    n_shape_positions = out_grid_x > 0
                        ? static_cast<long>(out_grid_x * out_grid_y) : 128;
                    n_grid_x = static_cast<long>(out_grid_x);
                    n_grid_y = static_cast<long>(out_grid_y);
                    struct Solved { std::vector<double> freqs, sigmas, masses; };
                    Solved solution;
                    solution.freqs = sol_f;
                    solution.sigmas = sol_s;
                    solution.masses = sol_m;
                    if (!ok)
                        cerr << "mlmat.modal_fit: the solve produced no modes; "
                                "the previous model stands." << endl;
                    else {
                        const size_t ns = solution.freqs.size();
                        // the EMITTED span: solved modes
                        // [span_lo .. ns) -- nothing below the
                        // lowest claimed partial (the flap rule;
                        // see the span computation above). the
                        // emitted index shifts by span_lo
                        const size_t ne = (ns > span_lo) ? ns - span_lo : 0;
                        // claims recomputed against the SOLVED
                        // spectrum (the discrete chain sits slightly
                        // under the continuum ladder at the upper
                        // modes -- the solved values are what the
                        // model actually emits, so they are the
                        // honest predicted columns)
                        struct hyb_t { size_t row; double f, s; };
                        std::vector<hyb_t> hyb;
                        for (size_t i = 0; i < rows.size(); ++i) {
                            if (!rows[i].fitted)
                                continue;
                            long bm = -1;
                            double bd = 1.0e30;
                            for (size_t m = span_lo; m < ns; ++m) {
                                const double d = std::fabs(std::log(rows[i].freq
                                    / solution.freqs[m]));
                                if (d < bd) { bd = d; bm = static_cast<long>(m); }
                            }
                            if (bm < 0)
                                continue;
                            const size_t sm = static_cast<size_t>(bm);
                            const double pf = solution.freqs[sm];
                            const double resid = rows[i].freq / pf - 1.0;
                            if (std::fabs(resid) <= cfg.match_tolerance) {
                                report_claimed[i] = 1;
                                report_mode_idx[i] = bm - static_cast<long>(span_lo);
                                report_pred_f[i] = pf;
                                report_pred_s[i] = solution.sigmas[sm];
                                report_resid[i] = resid;
                            } else if (hybrid) {
                                hyb.push_back({ i, rows[i].freq, rows[i].sigma });
                                report_pred_f[i] = rows[i].freq;
                                report_pred_s[i] = rows[i].sigma;
                                report_resid[i] = 0.0;
                            } else {
                                report_pred_f[i] = pf;
                                report_pred_s[i] = solution.sigmas[sm];
                                report_resid[i] = resid;
                            }
                        }

                        // the params: the emitted span of solved
                        // modes (real masses, the fitted damping)
                        // then the hybrid appends (measured,
                        // nominal)
                        n_params_planes = 4;
                        n_modes = static_cast<long>(ne) + static_cast<long>(hyb.size());
                        ef.assign(static_cast<size_t>(n_modes), 0.0);
                        es.assign(static_cast<size_t>(n_modes), 0.0);
                        em.assign(static_cast<size_t>(n_modes), 0.0);
                        for (size_t m = span_lo; m < ns; ++m) {
                            const size_t e = m - span_lo;
                            ef[e] = solution.freqs[m];
                            es[e] = solution.sigmas[m];
                            em[e] = solution.masses[m];
                        }
                        std::sort(hyb.begin(), hyb.end(),
                            [](const hyb_t& a, const hyb_t& b) { return a.f < b.f; });
                        for (size_t h = 0; h < hyb.size(); ++h) {
                            const size_t m = ne + h;
                            ef[m] = hyb[h].f;
                            es[m] = hyb[h].s;
                            em[m] = 1.0;
                            report_mode_idx[hyb[h].row] = static_cast<long>(m);
                        }

                        // the shapes: the solved scan, then
                        // constant rows for the hybrid modes
                        shapes_flat.assign(static_cast<size_t>(n_modes)
                            * static_cast<size_t>(n_shape_positions), 1.0);
                        if (shapes_scan.n_rows == static_cast<arma::uword>(n_shape_positions))
                            for (long pp = 0; pp < n_shape_positions; ++pp)
                                for (size_t m = span_lo; m < ns; ++m) {
                                    const size_t e = m - span_lo;
                                    shapes_flat[static_cast<size_t>(pp) * n_modes + e]
                                        = shapes_scan(static_cast<arma::uword>(pp),
                                                       static_cast<arma::uword>(m));
                                }

                        // the fit's identity for the console + dict
                        std::ostringstream fr;
                        fr << mlmat::modal::family_name(r.family);
                        family_report = fr.str();
                    }
                }
            }

            // ---- fill the three output matrices ----
            // THE EMPTY-MODEL GUARD: a fit with zero modes never
            // replaces the outputs (an empty params matrix used
            // to publish dead silence over a working model in
            // mlmat.modal~ -- a fully pinned evaluation whose
            // structure sits far off the recording claims
            // nothing, and "no matter what I do" silence was the
            // result; the previous matrices stand and are simply
            // re-sent)
            const bool emit_model = n_modes > 0;
            if (!emit_model) {
                cerr << "mlmat.modal_fit: 0 modes -- the previous model stands "
                        "(the report still updates)." << endl;
                // THE ZERO-PUSH BUG (the drum round): the mop
                // pushes the output matrices after EVERY calc,
                // written or not -- on a fresh object a 0-mode
                // analysis pushed jit's ZERO-FILL, and modal~ read
                // frequency 0 out of plane 0 ("modal matrix
                // contains a non-positive frequency" -- the user's
                // report). with no model ever written, emit EMPTY
                // (0-mode) matrices instead: modal~'s own 0-mode
                // guard rejects them quietly
                if (!m_had_model) {
                    max::t_jit_matrix_info z{};
                    z.type = max::_jit_sym_float64;
                    z.planecount = n_params_planes;
                    z.dimcount = 2;
                    z.dim[0] = 0;
                    z.dim[1] = 1;
                    max::object_method(out_params, max::_jit_sym_setinfo, &z);
                    max::t_jit_matrix_info zs{};
                    zs.type = max::_jit_sym_float64;
                    zs.planecount = 1;
                    zs.dimcount = 2;
                    zs.dim[0] = 0;
                    zs.dim[1] = 1;
                    max::object_method(out_shapes, max::_jit_sym_setinfo, &zs);
                }
            }
            max::t_jit_matrix_info pin{};
            if (emit_model) {
            pin.type = max::_jit_sym_float64;
            pin.planecount = n_params_planes;
            pin.dimcount = 2;
            pin.dim[0] = n_modes;
            pin.dim[1] = 1;
            max::object_method(out_params, max::_jit_sym_setinfo, &pin);
            max::t_jit_matrix_info pinfo;
            max::object_method(out_params, max::_jit_sym_getinfo, &pinfo);
            max::uchar* pdata = nullptr;
            max::object_method(out_params, max::_jit_sym_getdata, &pdata);
            if (pdata == nullptr) {
                cerr << "mlmat.modal_fit: the parameter matrix has no data." << endl;
                err = max::JIT_ERR_INVALID_OUTPUT;
                goto out;
            }
            for (long m = 0; m < n_modes; ++m) {
                max::uchar* cell = pdata + static_cast<size_t>(m) * pinfo.dimstride[0];
                auto* v = reinterpret_cast<double*>(cell);
                v[0] = ef[static_cast<size_t>(m)];
                v[1] = es[static_cast<size_t>(m)];
                if (n_params_planes >= 3)
                    v[2] = em.empty() ? 1.0 : em[static_cast<size_t>(m)];
                if (n_params_planes >= 4)
                    v[3] = 0.0;   // no tone-hole loss in a fitted model
            }

            max::t_jit_matrix_info sin{};
            sin.type = max::_jit_sym_float64;
            sin.planecount = 1;
            if (n_grid_x > 0) {
                // the 2D families: the spatial grid, 1-plane 3d
                // (x, y, modes) -- the decompose's own output
                // contract, which mlmat.modal~ routes by content.
                // shapes_flat's row index IS the flat grid index
                // x*grid_y + y (the assembly's row-major order)
                sin.dimcount = 3;
                sin.dim[0] = n_grid_x;
                sin.dim[1] = n_grid_y;
                sin.dim[2] = n_modes;
                max::object_method(out_shapes, max::_jit_sym_setinfo, &sin);
                max::t_jit_matrix_info sinfo;
                max::object_method(out_shapes, max::_jit_sym_getinfo, &sinfo);
                max::uchar* sdata = nullptr;
                max::object_method(out_shapes, max::_jit_sym_getdata, &sdata);
                if (sdata == nullptr) {
                    cerr << "mlmat.modal_fit: the shape matrix has no data." << endl;
                    err = max::JIT_ERR_INVALID_OUTPUT;
                    goto out;
                }
                for (long x = 0; x < n_grid_x; ++x)
                    for (long y = 0; y < n_grid_y; ++y) {
                        max::uchar* cell = sdata
                            + static_cast<size_t>(x) * sinfo.dimstride[0]
                            + static_cast<size_t>(y) * sinfo.dimstride[1];
                        const size_t pp = static_cast<size_t>(x) * n_grid_y + y;
                        for (long m = 0; m < n_modes; ++m) {
                            auto* v = reinterpret_cast<double*>(
                                cell + static_cast<size_t>(m) * sinfo.dimstride[2]);
                            *v = shapes_flat.empty() ? 1.0
                                : shapes_flat[pp * static_cast<size_t>(n_modes)
                                              + static_cast<size_t>(m)];
                        }
                    }
            } else {
                sin.dimcount = 2;
                sin.dim[0] = n_modes;
                sin.dim[1] = n_shape_positions;
                max::object_method(out_shapes, max::_jit_sym_setinfo, &sin);
                max::t_jit_matrix_info sinfo;
                max::object_method(out_shapes, max::_jit_sym_getinfo, &sinfo);
                max::uchar* sdata = nullptr;
                max::object_method(out_shapes, max::_jit_sym_getdata, &sdata);
                if (sdata == nullptr) {
                    cerr << "mlmat.modal_fit: the shape matrix has no data." << endl;
                    err = max::JIT_ERR_INVALID_OUTPUT;
                    goto out;
                }
                for (long pp = 0; pp < n_shape_positions; ++pp) {
                    max::uchar* rowp = sdata + static_cast<size_t>(pp) * sinfo.dimstride[1];
                    for (long m = 0; m < n_modes; ++m) {
                        auto* v = reinterpret_cast<double*>(rowp + static_cast<size_t>(m) * sinfo.dimstride[0]);
                        *v = shapes_flat.empty() ? 1.0
                            : shapes_flat[static_cast<size_t>(pp) * n_modes + m];
                    }
                }
            }
            }   // emit_model
            if (emit_model)
                m_had_model = true;   // a real model now stands
            // (the 0-mode case above handles the never-written
            // outputs; a previous model simply stands and is
            // re-sent)

            // the report: 10 planes, one row per input track.
            // planes 0-6 the v1 semantics (measured f, measured
            // sigma, peak amp, mode index, lifetime, fit points,
            // drift); planes 7-9 the match columns (predicted f,
            // predicted sigma, residual -- zeros in partials mode
            // where measured IS the model)
            max::t_jit_matrix_info rin{};
            rin.type = max::_jit_sym_float64;
            rin.planecount = 10;
            rin.dimcount = 2;
            rin.dim[0] = tracks;
            rin.dim[1] = 1;
            max::object_method(out_report, max::_jit_sym_setinfo, &rin);
            max::t_jit_matrix_info rinfo;
            max::object_method(out_report, max::_jit_sym_getinfo, &rinfo);
            max::uchar* rdata = nullptr;
            max::object_method(out_report, max::_jit_sym_getdata, &rdata);
            if (rdata == nullptr) {
                cerr << "mlmat.modal_fit: the report matrix has no data." << endl;
                err = max::JIT_ERR_INVALID_OUTPUT;
                goto out;
            }
            for (long c = 0; c < tracks; ++c) {
                const mlmat::modal::fit_track_t& r = rows[static_cast<size_t>(c)];
                max::uchar* cell = rdata + static_cast<size_t>(c) * rinfo.dimstride[0];
                auto* v = reinterpret_cast<double*>(cell);
                v[0] = r.freq;
                v[1] = r.sigma;
                v[2] = r.peak_amp;
                v[3] = static_cast<double>(report_mode_idx[static_cast<size_t>(c)]);
                v[4] = static_cast<double>(r.lifetime);
                v[5] = static_cast<double>(r.fit_points);
                v[6] = r.freq_drift;
                v[7] = report_pred_f[static_cast<size_t>(c)];
                v[8] = report_pred_s[static_cast<size_t>(c)];
                v[9] = report_resid[static_cast<size_t>(c)];
            }

            // ---- the `fit` status message (the routable
            // dumpout bus; the informational console prints are
            // gone -- the full parameterization rides the
            // getfit dictionary) ----
            long n_fitted = 0, n_rejected = 0;
            for (const auto& r : rows) {
                if (r.fitted)
                    ++n_fitted;
                else if (r.lifetime > 0)
                    ++n_rejected;
            }
            // PULL ONLY (the state round): the dumpout carries
            // only what you ask for -- no auto-report per
            // analysis; the result waits in the fit dictionary
            // (getfit), and the counts ride it
            m_last_fitted = n_fitted;
            m_last_rejected = n_rejected;
            m_last_claimed = 0;
            if (do_match && mr) {
                for (long i = 0; i < tracks; ++i)
                    if (report_claimed[static_cast<size_t>(i)])
                        ++m_last_claimed;
            }
            (void)family_report;

            // ---- the UNPHYSICAL-PARAMETER WARNINGS: a back-solve
            // that lands outside physical reality is the fit saying
            // it threaded nonsense through the family's parameter
            // space (the user's snare: the tube (stopped) anchored
            // f1 on a wandering 58 Hz thump and back-solved a
            // TEMPERATURE OF -354 C -- a confident absurdity)
            if (best >= 0) {
                const auto& pr = fits[static_cast<size_t>(best)].params;
                const auto fam_sel = fits[static_cast<size_t>(best)].family;
                if (fam_sel == mlmat::modal::match_family::tube_open
                    || fam_sel == mlmat::modal::match_family::tube_stopped) {
                    // the anchored solve implies the PIPE LENGTH now,
                    // so the threading shows up as an absurd pipe (a
                    // pinned length still back-solves the air -- both
                    // sides guarded)
                    if (pr.temperature < -50.0 || pr.temperature > 100.0
                        || pr.tube_length < 0.01 || pr.tube_length > 100.0)
                        cerr << "mlmat.modal_fit: WARNING -- the fitted"
                                " tube is physically impossible (air"
                                " at "
                             << pr.temperature << " C, pipe length "
                             << pr.tube_length
                             << " m). The fit threaded unrelated"
                                " partials through the tube ladder;"
                                " treat this family's result as noise"
                                " (the ranking is on the dumpout)."
                             << endl;
                }
                if (fam_sel == mlmat::modal::match_family::string
                    && (pr.string_area < 1.0e-9
                        || pr.string_area > 1.0e-4))
                    cerr << "mlmat.modal_fit: WARNING -- the fitted"
                            " wire gauge is physically impossible"
                            " (area "
                         << mlmat::modal::area_to_display(pr.string_area)
                         << " mm^2): the fit threaded unrelated"
                            " partials through the stiff-string"
                            " lattice; treat this family's result as"
                            " noise (the ranking is on the dumpout)."
                         << endl;
                if (pr.density <= 0.0 || pr.tension <= 0.0
                    || (fam_sel != mlmat::modal::match_family::membrane
                        && fam_sel != mlmat::modal::match_family::circular
                        && fam_sel != mlmat::modal::match_family::string
                        && pr.youngs <= 0.0))
                    cerr << "mlmat.modal_fit: WARNING -- the fit"
                            " back-solved a non-positive physical"
                            " parameter; treat this family's result"
                            " as noise." << endl;
            }

            // ---- store the last analysis (getfit is the only
            // emission point; no auto-emit on the dumpout) ----
            m_last_fits = fits;
            m_last_best = best;
            m_last_dist_cap = dist_cap;
            m_last_modes = n_modes;
            if (!do_match) {
                m_summary_modes = n_modes;
                m_summary_f0 = 0.0;
                m_summary_t60 = 0.0;
                for (const auto& r : rows)
                    if (r.mode_index == 0) {
                        m_summary_f0 = r.freq;
                        m_summary_t60 = (r.sigma > 0.0) ? std::log(1000.0) / r.sigma : 0.0;
                        break;
                    }
                m_have_summary = true;
            }
        }

    out:
        max::object_method(in_matrix, max::_jit_sym_lock, in_savelock);
        max::object_method(out_params, max::_jit_sym_lock, p_savelock);
        max::object_method(out_shapes, max::_jit_sym_lock, s_savelock);
        max::object_method(out_report, max::_jit_sym_lock, r_savelock);
        return err;
    }

    // required by the matrix_operator templates; this object
    // drives its output matrices itself (never per-cell)
    template<typename matrix_type>
    matrix_type calc_cell(matrix_type input, const min::matrix_info& info, min::matrix_coord& position)
    {
        matrix_type output;
        return output;
    }
};

MIN_EXTERNAL(mlmat_modal_fit);

max::t_jit_err mlmat_modal_fit_matrix_calc(max::t_object* x, max::t_object* inputs, max::t_object* outputs)
{
    if (!x || !inputs || !outputs)
        return max::JIT_ERR_INVALID_PTR;
    auto in_matrix = (max::t_object*)max::object_method(inputs, max::_jit_sym_getindex, 0);
    auto out_params = (max::t_object*)max::object_method(outputs, max::_jit_sym_getindex, 0);
    auto out_shapes = (max::t_object*)max::object_method(outputs, max::_jit_sym_getindex, 1);
    auto out_report = (max::t_object*)max::object_method(outputs, max::_jit_sym_getindex, 2);
    if (!in_matrix || !out_params || !out_shapes || !out_report)
        return max::JIT_ERR_INVALID_PTR;
    minwrap<mlmat_modal_fit>* job = (minwrap<mlmat_modal_fit>*)(x);
    return job->m_min_object.matrix_calc(x, in_matrix, out_params, out_shapes, out_report);
}

void mlmat_modal_fit_assist(void* x, void* b, long io, long index, char* s)
{
    switch (io) {
        case 1:
            switch (index) {
                case 0:
                    snprintf(s, 64, "(matrix) tracked partials (amplitude, frequency, phase)");
                    break;
                default:
                    break;
            }
            break;
        case 2:
            switch (index) {
                case 0:
                    snprintf(s, 64, "(matrix) modal parameters: frequency, decay rate");
                    break;
                case 1:
                    snprintf(s, 64, "(matrix) constant mode shapes (position-independent)");
                    break;
                case 2:
                    snprintf(s, 64, "(matrix) fit report (one row per track)");
                    break;
                default:
                    snprintf(s, 64, "dumpout");
                    break;
            }
    }
}

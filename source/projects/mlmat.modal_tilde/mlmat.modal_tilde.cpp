/// @file
/// mlmat.modal~: a real-time modal resonator bank. Receives the modal
/// parameter matrix (plane 0 = frequency Hz, plane 1 = decay rate) and
/// the mode-shape matrix as jit_matrix messages: mlmat.modal_decompose's
/// two outlets connect directly to its two matrix inlets (routing is by
/// content: a 2-plane 2d matrix is the parameters; a 1-plane 2d matrix
/// is a 1D shape scan; a 1-plane 3d matrix (x, y, modes) is a 2D node
/// grid, for membrane and plate). Excitation: a force signal
/// into the left inlet (distributed across modes by the mode shapes at
/// @strikepos / @strikey), pluck / strike messages (initial-condition
/// injection), and the output is the pickup-weighted sum of the
/// ringing modes at @pickpos / @picky. Each mode is an exact two-pole
/// resonator (coefficients precomputed per matrix update and sample-rate
/// change), with the oscbank engine's conventions: triple-snapshot
/// publication (the matrices arrive on the main thread while audio
/// runs), a per-block compacted active list, and denormal-safe state
/// skipping.
///
/// @license    Use of this source code is governed by the MIT License found in the License.md file.

#include "c74_min.h"
#include "../shared/mlmat_jit_symbols.hpp"
#include "../shared/mlmat_modal_excite.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <memory>
#include <atomic>

#ifndef MIN_DISCUSSION
#define MIN_DISCUSSION static constexpr const char* class_discussion
#endif

using namespace c74;
using namespace c74::min;

// the interaction engine (shared/mlmat_modal_excite.hpp) -- targeted
// aliases rather than the whole mlmat::modal namespace, since min's
// namespaces are wide open here
using mlmat::modal::excite_type;
using mlmat::modal::excite_fire;
using mlmat::modal::excite_step;
using mlmat::modal::shape_gains_point;
using mlmat::modal::shape_gains_windowed;
using mlmat::modal::shape_grid_view_t;

class mlmat_modal : public object<mlmat_modal>, public vector_operator<>
{
public:
    MIN_DESCRIPTION    { "A modal resonator bank driven by a signal, pluck and strike messages, and a physical contact object (bouncing mass, hammer, barrier or bow), reading its modes from the matrices produced by mlmat.modal_decompose." };
    MIN_TAGS        { "audio, analysis" };
    MIN_AUTHOR        { "Todd Ingalls" };
    MIN_RELATED        { "mlmat.modal_decompose, mlmat.oscbank~, resonator~, oscbank~" };
    MIN_DISCUSSION  {"Feed the left (signal) inlet an excitation force: each mode is driven proportionally to the mode shape at <at>strikepos</at>. The pluck message (pluck position amplitude [tilt]) releases a static displacement at that position: amp is the fundamental's displacement and higher modes start (f1/fk)^tilt down. tilt 2.0 (the default) is the interior-displacement release (the physical 1/n^2 spectrum, soft and fingertip-dark); 1.0 is the bridge-transduction balance real string instruments have (their body is driven by the shape slope at the bridge, one power brighter); 0.0 is flat. The strike message injects velocity (a hammer blow) whose modal content is flat in frequency. The output is the sum of the ringing modes weighted by the mode shapes at <at>pickpos</at>. The modes themselves come as matrices from mlmat.modal_decompose: connect its parameter and shape outlets directly to this object's two matrix inlets -- either matrix into either inlet, routing is by content (a 2-plane 2d matrix is the parameters; a 1-plane 2d matrix is a 1D shape scan; a 1-plane 3d matrix is a 2D node grid). Membrane and plate shapes are the full 2D node grid, so every mode is strikeable anywhere on the surface: the strike, pick and touch positions are 1 or 2 values -- along the length for 1D structures, (x, y) points on membrane and plate (one value sets x and keeps y, two values set both). Damping lives in the parameter matrix (plane 1), so damping changes mean re-solving or editing the matrix. A live touch (<at>touchpos</at>, <at>touchdepth</at>) emulates a finger resting on the structure: each mode's decay rate gains touchdepth times its squared shape value there, so modes with an antinode at the touch are choked and modes with a node keep ringing -- a harmonic touch. <at>transpose</at> retunes the whole bank uniformly, what a tension change does, applied to the ringing sound. Modes whose shape amplitude at the strike position is (near) zero are skipped from synthesis, and decayed modes fall out of the active list: cost tracks the actual ring. The parameter matrix carries the modal masses on plane 2 (mlmat.modal_decompose publishes them), which anchor the physical objects: <at>ex1type</at> places a contact object on the structure -- bounce (a free mass resting on it, rattling under gravity), hammer (fired by the strike message, amplitude as velocity in m/s, with felt stiffness <at>ex1stiff</at> in N/mm and losses <at>ex1damp</at>), gravstrike (a hammer that falls back after the blow), disturb / disturb2 (fixed barriers at <at>ex1dist</at> mm off the rest plane -- a buzz, one- or two-sided) and bow (friction-coupled, <at>ex1speed</at> m/s and <at>ex1pressure</at> N; the self-oscillation lives near slip speed, so bow speed around 0.02 to 0.1 works). The object couples through the mode shapes at <at>ex1pos</at> averaged over a spatial window <at>ex1width</at> (a felt face, a fingertip: modes shorter than the window are suppressed). With a 2-plane parameter matrix (no mass plane) the objects still run but the physical units are nominal. A second pickup reads the same resonators at <at>pickpos2</at> from the second signal outlet -- two pickup positions make the clavinet-style phase comb, and each pickup has a window (<at>pickwidth</at>, <at>pick2width</at>) like a wide pickup face. The Mass object (<at>masspos</at>, <at>mass</at> in grams, <at>masswidth</at>) is the touch's frequency-domain twin: a mass loading the structure detunes each mode by its squared shape value there, so antinode modes sag flat while node modes stay put -- inharmonic, and a rich sound when masspos is modulated along the ringing structure."};

    // --- attributes ---
    // positions are 1 or 2 values: along the length for 1D
    // structures, (x, y) points on membrane and plate. the setters
    // mirror into plain doubles (main thread writes, audio reads at
    // vector boundaries -- reading the vector attributes directly
    // would race reallocation)
    attribute<std::vector<number>> strikepos { this, "strikepos", {0.25, 0.5},
        description {
            "Excitation position: along the length for 1D structures, an (x, y) point for membrane and plate. One value sets x and keeps y; two values set both."
        },
        range {0.0, 1.0},
        setter { MIN_FUNCTION {
            const double x = args.size() > 0
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[0]))) : m_strike_x;
            const double y = args.size() > 1
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[1]))) : m_strike_y;
            m_strike_x = x;
            m_strike_y = y;
            return {atom(x), atom(y)};
        } }
    };

    attribute<std::vector<number>> pickpos { this, "pickpos", {0.5, 0.5},
        description {
            "Pickup position: along the length for 1D structures, an (x, y) point for membrane and plate. One value sets x and keeps y; two values set both."
        },
        range {0.0, 1.0},
        setter { MIN_FUNCTION {
            const double x = args.size() > 0
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[0]))) : m_pick_x;
            const double y = args.size() > 1
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[1]))) : m_pick_y;
            m_pick_x = x;
            m_pick_y = y;
            return {atom(x), atom(y)};
        } }
    };

    attribute<double> gain { this, "gain", 1.0,
        description {
            "Output gain."
        }
    };

    attribute<std::vector<number>> touchpos { this, "touchpos", {0.5, 0.5},
        description {
            "Position of a live touch (a local absorber, e.g. a finger resting on the structure): along the length for 1D structures, an (x, y) point for membrane and plate. One value sets x and keeps y; two values set both."
        },
        range {0.0, 1.0},
        setter { MIN_FUNCTION {
            const double x = args.size() > 0
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[0]))) : m_touch_x;
            const double y = args.size() > 1
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[1]))) : m_touch_y;
            m_touch_x = x;
            m_touch_y = y;
            return {atom(x), atom(y)};
        } }
    };

    attribute<double, threadsafe::no, limit::clamp> touchdepth { this, "touchdepth", 0.0,
        description {
            "Depth of the live touch in 1/s. Each mode's decay rate gains touchdepth times its squared shape value at the touch position: modes with an antinode there are choked, modes with a node are spared (a harmonic touch); 0 releases, 100 a fast choke, 5 a light finger."
        },
        range {0.0, 10000.0}
    };

    // --- the Mass object: touch's frequency-domain twin ---
    attribute<std::vector<number>> masspos { this, "masspos", {0.5, 0.5},
        description {
            "Position of the Mass object: along the length for 1D structures, an (x, y) point for membrane and plate. One value sets x and keeps y; two values set both."
        },
        range {0.0, 1.0},
        setter { MIN_FUNCTION {
            const double x = args.size() > 0
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[0]))) : m_massobj_x;
            const double y = args.size() > 1
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[1]))) : m_massobj_y;
            m_massobj_x = x;
            m_massobj_y = y;
            return {atom(x), atom(y)};
        } }
    };

    attribute<double, threadsafe::no, limit::clamp> mass { this, "mass", 0.0,
        description {
            "The Mass object's mass in grams, loading the structure at masspos. Each mode's frequency falls by the first-order perturbation: modes with an antinode there sag flat (inharmonic), modes with a node stay put. Modulate masspos along the structure while it rings for the moving-mass glissando. 0 removes the object."
        },
        range {0.0, 10000.0}
    };

    attribute<double, threadsafe::no, limit::clamp> masswidth { this, "masswidth", 0.0,
        description {
            "Width of the Mass object in normalized position units -- a strip of lead tape instead of a point. 0 is a point."
        },
        range {0.0, 1.0}
    };

    attribute<double> transpose { this, "transpose", 1.0,
        description {
            "Uniform frequency ratio for the whole bank -- what a tension change does to every structure, applied to the ringing sound. 1.0 is untransposed."
        },
        range {0.05, 20.0}
    };

    // --- spatial windows (phase 0 machinery): a pickup face, a
    // fingertip, a felt hammer contact -- widths in normalized
    // position units like every position ---
    attribute<double, threadsafe::no, limit::clamp> pickwidth { this, "pickwidth", 0.0,
        description {
            "Width of the first pickup's face in normalized position units: the pickup reads the mode shapes averaged over a smooth window, so modes shorter than the window are suppressed -- a wide pickup face. 0 is a point."
        },
        range {0.0, 1.0}
    };

    attribute<double, threadsafe::no, limit::clamp> touchwidth { this, "touchwidth", 0.0,
        description {
            "Width of the live touch in normalized position units -- a fingertip instead of a point. Each mode's extra decay is scaled by its windowed shape value at the touch. 0 is a point."
        },
        range {0.0, 1.0}
    };

    // --- pickup B: the second signal outlet ---
    attribute<std::vector<number>> pickpos2 { this, "pickpos2", {0.75, 0.5},
        description {
            "Second pickup position: along the length for 1D structures, an (x, y) point for membrane and plate. One value sets x and keeps y; two values set both. Sounds from the second signal outlet."
        },
        range {0.0, 1.0},
        setter { MIN_FUNCTION {
            const double x = args.size() > 0
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[0]))) : m_pick2_x;
            const double y = args.size() > 1
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[1]))) : m_pick2_y;
            m_pick2_x = x;
            m_pick2_y = y;
            return {atom(x), atom(y)};
        } }
    };

    attribute<double, threadsafe::no, limit::clamp> pick2width { this, "pick2width", 0.0,
        description {
            "Width of the second pickup's face in normalized position units (like pickwidth, for the second outlet). 0 is a point."
        },
        range {0.0, 1.0}
    };

    // --- the excite object (one slot; a second would be additive).
    // scalars are read at vector boundaries like touchdepth; the
    // vector position and the symbol type mirror through setters ---
    attribute<min::symbol> ex1type { this, "ex1type", "off",
        description {
            "The contact object placed on the structure at ex1pos. Bounce is a free mass resting under gravity, rattling chaotically. Hammer is fired by the strike message (amplitude as velocity). Gravstrike is a hammer that keeps falling back for repeated strikes. Disturb is a fixed barrier at ex1dist off the rest plane; disturb2 has barriers on both sides -- a rattle. Bow is a friction-coupled moving surface."
        },
        range {"off", "bounce", "hammer", "gravstrike", "disturb", "disturb2", "bow"},
        setter { MIN_FUNCTION {
            const auto s = static_cast<min::symbol>(args[0]);
            if (s == min::symbol("off")) m_ex_type_mirror = static_cast<int>(excite_type::off);
            else if (s == min::symbol("bounce")) m_ex_type_mirror = static_cast<int>(excite_type::bounce);
            else if (s == min::symbol("hammer")) m_ex_type_mirror = static_cast<int>(excite_type::hammer);
            else if (s == min::symbol("gravstrike")) m_ex_type_mirror = static_cast<int>(excite_type::gravstrike);
            else if (s == min::symbol("disturb")) m_ex_type_mirror = static_cast<int>(excite_type::disturb);
            else if (s == min::symbol("disturb2")) m_ex_type_mirror = static_cast<int>(excite_type::disturb2);
            else if (s == min::symbol("bow")) m_ex_type_mirror = static_cast<int>(excite_type::bow);
            return args;
        } }
    };

    attribute<std::vector<number>> ex1pos { this, "ex1pos", {0.5, 0.5},
        description {
            "Contact object position: along the length for 1D structures, an (x, y) point for membrane and plate. One value sets x and keeps y; two values set both."
        },
        range {0.0, 1.0},
        setter { MIN_FUNCTION {
            const double x = args.size() > 0
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[0]))) : m_ex_x;
            const double y = args.size() > 1
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[1]))) : m_ex_y;
            m_ex_x = x;
            m_ex_y = y;
            return {atom(x), atom(y)};
        } }
    };

    attribute<double, threadsafe::no, limit::clamp> ex1width { this, "ex1width", 0.0,
        description {
            "Width of the contact in normalized position units -- the object couples through the mode shapes averaged over a smooth window (a felt face, a fingertip), suppressing modes shorter than the window. 0 is a point."
        },
        range {0.0, 1.0}
    };

    attribute<double, threadsafe::no, limit::clamp> ex1mass { this, "ex1mass", 5.0,
        description {
            "Contact object mass in grams (bounce, hammer, gravstrike): a coin 2, a marble 5, a heavy beater 20."
        },
        range {0.001, 10000.0}
    };

    attribute<double, threadsafe::no, limit::clamp> ex1stiff { this, "ex1stiff", 100.0,
        description {
            "Contact stiffness in N per mm (felt hardness for a hammer, rigidity for a barrier): soft felt 1, hard 500. Stiffer than the sample rate can express degrades to the resolution-limit spring, still elastic."
        },
        range {0.01, 2000.0}
    };

    attribute<double, threadsafe::no, limit::clamp> ex1damp { this, "ex1damp", 0.0,
        description {
            "Contact damping in N s per m -- the felt's or barrier's own losses. 0 is a perfectly elastic contact."
        },
        range {0.0, 1000.0}
    };

    attribute<double, threadsafe::no, limit::clamp> ex1stroke { this, "ex1stroke", 3.0,
        description {
            "Fired object travel in mm: a hammer or gravstrike starts this far off the structure when the strike message fires it, so the blow lands a few milliseconds later."
        },
        range {0.0, 500.0}
    };

    attribute<double, threadsafe::no, limit::clamp> ex1dist { this, "ex1dist", 2.0,
        description {
            "Barrier distance in mm off the rest plane (disturb, disturb2) -- how far the structure can swing before it rattles."
        },
        range {0.0, 500.0}
    };

    attribute<double, threadsafe::no, limit::clamp> ex1speed { this, "ex1speed", 0.05,
        description {
            "Bow speed in m per s. 0 lifts the bow (exactly silent); the self-oscillation lives in the friction curve's negative-slope zone, so musical bow speeds are around the stick-slip scale, roughly 0.01 to 0.2."
        },
        range {0.0, 5.0}
    };

    attribute<double, threadsafe::no, limit::clamp> ex1pressure { this, "ex1pressure", 0.3,
        description {
            "Bow pressure in N: how hard the bow presses the structure. Too little and it never sticks; too much and it drags the structure along without slipping."
        },
        range {0.0, 100.0}
    };

    // --- inlets and outlets ---
    inlet<>  m_signal_inlet { this, "(signal) excitation force", "signal" };
    inlet<>  m_modal_inlet { this, "(matrix: modal parameters) mlmat.modal_decompose's left outlet: planes = frequency Hz, decay 1/s, modal mass kg" };
    inlet<>  m_shapes_inlet { this, "(matrix: mode shapes) mlmat.modal_decompose's right outlet: a 1-plane 2d matrix is a 1D position scan; a 1-plane 3d matrix (x, y, modes) is a 2D node grid" };
    outlet<> m_signal_outlet { this, "(signal) the resonating modes at pickpos (pickup A)", "signal" };
    outlet<> m_signal_outlet2 { this, "(signal) the same resonators at pickpos2 (pickup B)", "signal" };

    // --- the matrices arrive jit-style, "jit_matrix <name>" (the
    // same convention as mlmat.oscbank~): args[0] is the registered
    // matrix name, so mlmat.modal_decompose's outlets connect
    // directly -- no [prepend] chain needed. either matrix may go
    // into either inlet: routing is by content (2-plane = the
    // modal parameters, 1-plane = the shapes)
    message<> jit_matrix { this, "jit_matrix",
        MIN_FUNCTION {
            if (args.empty())
                return {};
            const auto err = matrix_input(static_cast<max::t_symbol*>(args[0]));
            if (!err.empty())
                cerr << err.c_str() << endl;
            return {};
        }
    };

    message<> maxclass_setup { this, "maxclass_setup",
        MIN_FUNCTION {
            // plain objects never register a jit class (min's wrapper
            // only does that for matrix_operators), and this object
            // reads the JitterAPI symbol globals -- registering a
            // (never-instantiated) class wakes Jitter's lazy init at
            // bundle load, like every jit object's setup does
            mlmat::register_jit_class("mlmat_modal");
            return {};
        }
    };

    // --- initial-condition events (applied by the audio thread at
    // the next vector boundary) ---
    message<> pluck { this, "pluck",
        MIN_FUNCTION {
            const double pos = args.size() > 0 ? static_cast<double>(args[0]) : m_strike_x;
            const double amp = args.size() > 1 ? static_cast<double>(args[1]) : 1.0;
            // optional spectral tilt: 2.0 (default) = the interior
            // displacement release (physical 1/n^2); 1.0 = the
            // bridge-transduction balance; 0.0 = flat
            const double tilt = args.size() > 2 ? static_cast<double>(args[2]) : 2.0;
            m_pending_pos = pos;
            m_pending_amp = amp;
            m_pending_tilt = tilt;
            m_pending_type.store(1, std::memory_order_release);
            return {};
        }
    };

    message<> strike { this, "strike",
        MIN_FUNCTION {
            const double pos = args.size() > 0 ? static_cast<double>(args[0]) : m_strike_x;
            const double amp = args.size() > 1 ? static_cast<double>(args[1]) : 1.0;
            // an armed one-shot object takes the strike as its fire
            // command: the amplitude is the hammer's impact velocity
            // (m/s) and ALL the excitation comes from the engine's
            // contact (the legacy velocity injection would double it)
            const int ext = m_ex_type_mirror;
            if (ext == static_cast<int>(excite_type::hammer)
                || ext == static_cast<int>(excite_type::gravstrike)) {
                m_ex_fire_vel = amp;
                m_ex_fire.store(1, std::memory_order_release);
                return {};
            }
            m_pending_pos = pos;
            m_pending_amp = amp;
            m_pending_type.store(2, std::memory_order_release);
            return {};
        }
    };

    // convenience: set both touch parameters in one message. touch
    // pos depth places the finger; touch depth changes the pressure
    // at the current touchpos; a bare touch lifts it
    message<> touch { this, "touch",
        MIN_FUNCTION {
            if (args.size() >= 2) {
                // touch pos depth: set the touch x (y unchanged)
                touchpos = atoms{ atom(static_cast<double>(args[0])) };
                touchdepth = static_cast<double>(args[1]);
            } else if (args.size() == 1) {
                touchdepth = static_cast<double>(args[0]);
            } else {
                touchdepth = 0.0;
            }
            return {};
        }
    };

    // NOTE: there is deliberately NO "mass" message. a message<>
    // registered under the same name as an attribute CLOBBERS the
    // attribute's method slot in min's registration -- the corrupted
    // slot silently dropped every @mass and "mass N" set in one build
    // and crashed attr_args_process at instantiation in the next
    // (found via the crash report: wrapper_method_generic with a
    // garbage symbol, from wrapper_new's @args processing). "mass N"
    // messages route to the attribute automatically, the same way
    // ex1mass / touchdepth do; set masspos with its own message.

    // --- the audio processing ---
    void operator()(audio_bundle input, audio_bundle output)
    {
        const long vecsize = input.frame_count();
        const double sr = samplerate();
        const double T = 1.0 / sr;

        if (output.channel_count() < 1)
            return;
        sample* const out = output.samples(0);
        sample* const out2 = output.channel_count() >= 2 ? output.samples(1) : nullptr;
        auto in = input.samples(0);

        // grab the published snapshot once and mark it in use
        const int si = m_active_snap.load(std::memory_order_acquire);
        m_in_use_snap.store(si, std::memory_order_release);
        Snapshot& S = m_snap[si];

        // silence until a complete modal set has been published:
        // S.data is null before the first matrices arrive, and
        // dereferencing it crashed Max the instant audio started
        // (dac~ on before any bang)
        if (!S.data || S.data->n_modes == 0 || !S.data->complete) {
            std::fill(out, out + vecsize, static_cast<sample>(0.0));
            if (out2)
                std::fill(out2, out2 + vecsize, static_cast<sample>(0.0));
            return;
        }
        const ModalData& D = *(S.data);

        // resonator coefficients: recompute when the snapshot, sample
        // rate, live touch (x, y, depth, width), the Mass object
        // (x, y, grams, width) or transpose changes (per mode:
        // exp/cos, on the audio thread but only at transitions --
        // cheap)
        const double tpos = m_touch_x;
        const double tdepth = static_cast<double>(touchdepth);
        const double twidth = static_cast<double>(touchwidth);
        const double mval = static_cast<double>(mass) * 1.0e-3;   // grams -> kg
        const double mwid = static_cast<double>(masswidth);
        const double tr = static_cast<double>(transpose);
        if (S.data.get() != m_last_data || sr != m_last_sr
            || tpos != m_last_touch_pos || m_touch_y != m_last_touch_y
            || tdepth != m_last_touch_depth || twidth != m_last_touch_width
            || mval != m_last_massobj_val
            || m_massobj_x != m_last_massobj_x || m_massobj_y != m_last_massobj_y
            || mwid != m_last_massobj_width
            || tr != m_last_transpose) {
            m_last_touch_pos = tpos;
            m_last_touch_y = m_touch_y;
            m_last_touch_depth = tdepth;
            m_last_touch_width = twidth;
            m_last_massobj_val = mval;
            m_last_massobj_x = m_massobj_x;
            m_last_massobj_y = m_massobj_y;
            m_last_massobj_width = mwid;
            m_last_transpose = tr;
            recompute_coefficients(D, sr);
            m_last_data = S.data.get();
            m_last_sr = sr;
            m_last_strike = -1.0; // force a gain refresh too
            m_last_pick = -1.0;
            m_last_pick2 = -1.0;
            m_ex_refresh = true;  // the ex gains and eff_mass ride the
                                  // data AND the perturbed modal masses
        }

        // excitation/pickup gains from the mode shapes: recompute when
        // the position mirrors or widths changed
        if (m_strike_x != m_last_strike || m_strike_y != m_last_strike_y) {
            m_last_strike = m_strike_x;
            m_last_strike_y = m_strike_y;
            shape_gains_point(grid_of(D), m_last_strike, m_last_strike_y, m_strike_gain);
        }
        const double pw = static_cast<double>(pickwidth);
        if (m_pick_x != m_last_pick || m_pick_y != m_last_pick_y
            || pw != m_last_pick_width) {
            m_last_pick = m_pick_x;
            m_last_pick_y = m_pick_y;
            m_last_pick_width = pw;
            shape_gains_windowed(grid_of(D), m_last_pick, m_last_pick_y, pw, m_pick_gain);
        }
        const double pw2 = static_cast<double>(pick2width);
        if (m_pick2_x != m_last_pick2 || m_pick2_y != m_last_pick2_y
            || pw2 != m_last_pick2_width) {
            m_last_pick2 = m_pick2_x;
            m_last_pick2_y = m_pick2_y;
            m_last_pick2_width = pw2;
            shape_gains_windowed(grid_of(D), m_last_pick2, m_last_pick2_y, pw2, m_pick2_gain);
        }

        // the contact object: rebuild its parameter block when the
        // type, position, width, any scalar attribute or the data
        // changed (the scalars are read here at the vector boundary,
        // the same benign-race pattern as touchdepth). the human-unit
        // attributes convert to SI here -- the @youngs GPa precedent:
        // grams, N/mm and mm at the boundary, kg / N/m / m in the
        // engine
        const int ext = m_ex_type_mirror;
        const double exw = static_cast<double>(ex1width);
        const double ex_mass = static_cast<double>(ex1mass) * 1.0e-3;
        const double ex_stiff = static_cast<double>(ex1stiff) * 1.0e6;
        const double ex_damp = static_cast<double>(ex1damp);
        const double ex_stroke = static_cast<double>(ex1stroke) * 1.0e-3;
        const double ex_dist = static_cast<double>(ex1dist) * 1.0e-3;
        const double ex_speed = static_cast<double>(ex1speed);
        const double ex_press = static_cast<double>(ex1pressure);
        if (m_ex_refresh || ext != m_ex_last_type
            || m_ex_x != m_ex_last_x || m_ex_y != m_ex_last_y
            || exw != m_ex_last_width
            || ex_mass != m_ex_last_mass
            || ex_stiff != m_ex_last_stiff
            || ex_damp != m_ex_last_damp
            || ex_stroke != m_ex_last_stroke
            || ex_dist != m_ex_last_dist
            || ex_speed != m_ex_last_speed
            || ex_press != m_ex_last_pressure
            || S.data.get() != m_ex_last_data) {
            m_ex_refresh = false;
            m_ex_last_type = ext;
            m_ex_last_x = m_ex_x;
            m_ex_last_y = m_ex_y;
            m_ex_last_width = exw;
            m_ex_last_mass = ex_mass;
            m_ex_last_stiff = ex_stiff;
            m_ex_last_damp = ex_damp;
            m_ex_last_stroke = ex_stroke;
            m_ex_last_dist = ex_dist;
            m_ex_last_speed = ex_speed;
            m_ex_last_pressure = ex_press;
            m_ex_last_data = S.data.get();
            m_ex_params.type = static_cast<excite_type>(ext);
            m_ex_params.width = exw;
            m_ex_params.mass = m_ex_last_mass;
            m_ex_params.stiff = m_ex_last_stiff;
            m_ex_params.damp = m_ex_last_damp;
            m_ex_params.stroke = m_ex_last_stroke;
            m_ex_params.distance = m_ex_last_dist;
            m_ex_params.speed = m_ex_last_speed;
            m_ex_params.pressure = m_ex_last_pressure;
            // the coupling gains: the mode shapes at the contact
            // averaged over the spatial window (the felt face)
            shape_gains_windowed(grid_of(D), m_ex_last_x, m_ex_last_y, exw, m_ex_gain);
            // the structure's effective mass at the contact, as the
            // engine's stability caps want it: 1 / sum(sg^2 / M_k)
            // over the ACTIVE modes (above-Nyquist modes cannot
            // carry the contact). M_k is the LOADED modal mass -- a
            // Mass object near the contact stiffens it correctly
            double inv = 0.0;
            for (size_t k = 0; k < D.n_modes; ++k) {
                if (!m_mode_active[k])
                    continue;
                const double g = m_ex_gain[k];
                const double mk = k < m_mode_mass.size() ? m_mode_mass[k] : 1.0;
                if (mk > 0.0)
                    inv += g * g / mk;
            }
            m_ex_params.eff_mass = inv > 0.0 ? 1.0 / inv : 1.0;
        }

        // consume a pending fire (the strike message on an armed
        // one-shot object): amplitude as impact velocity, m/s
        if (m_ex_fire.exchange(0, std::memory_order_acquire) != 0)
            excite_fire(m_ex_params, m_ex_state, m_ex_fire_vel);

        // consume a pending pluck/strike at the vector boundary (the
        // event's y position is the current strike position's y)
        const int ev = m_pending_type.exchange(0, std::memory_order_acquire);
        if (ev != 0)
            apply_event(D, S, ev, m_pending_pos, m_strike_y, m_pending_amp, m_pending_tilt);

        // per-block active list (the oscbank convention): a mode runs
        // while it is ringing or while it receives excitation (a
        // near-zero shape gain means the strike point or the CONTACT
        // OBJECT sits at a node of that mode: it can never be driven
        // or heard through that position, so it only runs while
        // residual state is above the silence floor)
        constexpr long BLOCK = 32;
        const size_t n = D.n_modes;
        double* const a1 = m_a1.data();
        double* const a2 = m_a2.data();
        double* const b0 = m_b0.data();
        double* const sg = m_strike_gain.data();
        double* const pg = m_pick_gain.data();
        double* const pg2 = m_pick2_gain.data();
        double* const sgx = m_ex_gain.data();
        double* const fex = m_ex_force.data();
        const bool ex_on = m_ex_params.type != excite_type::off;

        for (long i0 = 0; i0 < vecsize; i0 += BLOCK) {
            const long i1 = std::min(i0 + BLOCK, vecsize);

            m_block_list.clear();
            for (size_t k = 0; k < n; ++k) {
                auto& st = S.state[k];
                const bool ringing = (std::abs(st.y1) + std::abs(st.y2)) > 1e-15;
                const bool drivable = std::abs(sg[k]) > 1e-10
                    || (ex_on && std::abs(sgx[k]) > 1e-10);
                if (m_mode_active[k] && (ringing || drivable))
                    m_block_list.push_back(k);
            }
            const size_t block_count = m_block_list.size();

            for (long i = i0; i < i1; ++i) {
                const double F = in[i];
                double Fex = 0.0;
                if (ex_on) {
                    // the structure's displacement and velocity at the
                    // contact point: two dot products over the active
                    // list, from the pre-update resonator states (the
                    // engine's contract -- and the same backward
                    // difference its coupled tests use)
                    double d = 0.0, v = 0.0;
                    for (size_t j = 0; j < block_count; ++j) {
                        const size_t k = m_block_list[j];
                        auto& st = S.state[k];
                        d += sgx[k] * st.y1;
                        v += sgx[k] * (st.y1 - st.y2) * sr;
                    }
                    Fex = excite_step(m_ex_params, m_ex_state, d, v, T);
                }
                double result = 0.0;
                double result2 = 0.0;
                for (size_t j = 0; j < block_count; ++j) {
                    const size_t k = m_block_list[j];
                    auto& st = S.state[k];
                    // the contact object's force enters with the
                    // PHYSICAL per-mode gain: a static Newton force
                    // settles each mode at its exact modal-mass-scaled
                    // compliance (recompute_coefficients), so the
                    // engine's Newtons are real
                    const double y = a1[k] * st.y1 + a2[k] * st.y2 + b0[k] * sg[k] * F
                                   + fex[k] * sgx[k] * Fex;
                    st.y2 = st.y1;
                    st.y1 = y;
                    result += pg[k] * y;
                    result2 += pg2[k] * y;
                }
                out[i] = static_cast<sample>(result * gain);
                if (out2)
                    out2[i] = static_cast<sample>(result2 * gain);
            }
        }
    }

private:
    // immutable staged modal data, shared between snapshots (each
    // matrix message republishes the unchanged half). the bank only
    // runs when complete: both the parameters and the shapes have
    // arrived with matching mode counts.
    struct ModalData {
        size_t n_modes = 0;
        std::vector<double> freqs;    // Hz
        std::vector<double> sigmas;   // 1/s
        std::vector<double> masses;   // kg per mode (published-shape
                                      // convention; 1.0 for legacy
                                      // 2-plane parameter matrices)
        size_t n_positions = 0;      // 1D: the position scan; 2D: the x node count
        size_t n_y = 0;               // 0 for 1D scans; the y node count for 2D grids
        std::vector<double> shapes;   // 1D: (positions x modes) row-major;
                                      // 2D: (x*n_y + y) * n_modes + m
        bool complete = false;
    };

    struct ModeState {
        double y1 = 0.0;
        double y2 = 0.0;
    };

    // everything the audio thread touches lives in the snapshot: the
    // main thread stages a complete replacement and flips one atomic
    // index (the same triple-buffer machinery as the oscbank engine)
    struct Snapshot {
        std::shared_ptr<const ModalData> data;
        std::vector<ModeState> state;   // audio-owned, carried across flips
    };
    Snapshot m_snap[3];
    std::atomic<int> m_active_snap { 0 };
    std::atomic<int> m_in_use_snap { -1 };

    // pending pluck/strike: main writes pos/amp then the type
    // (release); audio consumes the type (acquire) at the next vector
    std::atomic<int> m_pending_type { 0 };
    double m_pending_pos = 0.0;
    double m_pending_amp = 0.0;
    double m_pending_tilt = 2.0;

    // pending contact-object fire (the strike message on an armed
    // hammer/gravstrike): main writes the velocity then the flag
    std::atomic<int> m_ex_fire { 0 };
    double m_ex_fire_vel = 0.0;

    // audio-side derived state (recomputed only at transitions)
    std::vector<double> m_a1, m_a2, m_b0;   // resonator coefficients
    std::vector<double> m_ex_force;        // per-mode PHYSICAL force input gain
    std::vector<unsigned char> m_mode_active;  // Nyquist guard: above-Nyquist modes are dropped
    std::vector<double> m_strike_gain, m_pick_gain, m_pick2_gain, m_ex_gain;
    const ModalData* m_last_data = nullptr;
    double m_last_sr = 0.0;
    double m_last_strike = -1.0;
    double m_last_strike_y = -1.0;
    double m_last_pick = -1.0;
    double m_last_pick_y = -1.0;
    double m_last_pick_width = -1.0;
    double m_last_pick2 = -1.0;
    double m_last_pick2_y = -1.0;
    double m_last_pick2_width = -1.0;
    double m_last_touch_pos = -2.0;
    double m_last_touch_y = -2.0;
    double m_last_touch_depth = -1.0;
    double m_last_touch_width = -1.0;
    double m_last_massobj_val = -1.0;   // kg (the audio-side copy)
    double m_last_massobj_x = -1.0;
    double m_last_massobj_y = -1.0;
    double m_last_massobj_width = -1.0;
    double m_last_transpose = -1.0;
    std::vector<size_t> m_block_list;
    std::vector<double> m_mode_mass;   // the LOADED modal masses (the
                                       // Mass object included), from
                                       // recompute_coefficients: the
                                       // physical force path and the
                                       // excite eff_mass use these

    // the contact object: parameters rebuilt at vector boundaries,
    // state audio-owned (it must survive matrix flips, like the
    // resonator states)
    mlmat::modal::excite_params_t m_ex_params;
    mlmat::modal::excite_state_t m_ex_state;
    bool m_ex_refresh = true;       // audio-thread flag: refresh the ex gains
    int m_ex_last_type = -1;
    double m_ex_last_x = -1.0, m_ex_last_y = -1.0, m_ex_last_width = -1.0;
    double m_ex_last_mass = -1.0, m_ex_last_stiff = -1.0, m_ex_last_damp = -1.0;
    double m_ex_last_stroke = -1.0, m_ex_last_dist = -1.0;
    double m_ex_last_speed = -1.0, m_ex_last_pressure = -1.0;
    const ModalData* m_ex_last_data = nullptr;

    // position mirrors: the list-valued position attributes' setters
    // (main thread) copy into these plain doubles, which the audio
    // thread reads at vector boundaries (the same benign-race
    // pattern the scalar attributes always used; reading the vector
    // attributes directly would race reallocation)
    double m_strike_x = 0.25;
    double m_strike_y = 0.5;
    double m_pick_x = 0.5;
    double m_pick_y = 0.5;
    double m_pick2_x = 0.75;
    double m_pick2_y = 0.5;
    double m_touch_x = 0.5;
    double m_touch_y = 0.5;
    double m_massobj_x = 0.5;
    double m_massobj_y = 0.5;
    double m_ex_x = 0.5;
    double m_ex_y = 0.5;
    int m_ex_type_mirror = 0;   // excite_type as int (ex1type's setter maps it)

    // main thread only: stage a complete snapshot, then flip
    void publish(std::shared_ptr<const ModalData> m)
    {
        const int active = m_active_snap.load(std::memory_order_relaxed);
        const int in_use = m_in_use_snap.load(std::memory_order_acquire);
        int target = -1;
        for (int t = 0; t < 3; ++t)
            if (t != active && t != in_use) { target = t; break; }

        Snapshot& s = m_snap[target];
        s.data = std::move(m);
        // carry the resonator state across the flip so a live matrix
        // change doesn't silence the ring (overlap copy; a torn double
        // is at worst a momentary wobble, never a crash)
        const size_t n = s.data->n_modes;
        s.state.assign(n, ModeState{});
        const std::vector<ModeState>& old = m_snap[active].state;
        const size_t copy = std::min(old.size(), n);
        for (size_t k = 0; k < copy; ++k)
            s.state[k] = old[k];

        m_active_snap.store(target, std::memory_order_release);
    }

    std::shared_ptr<const ModalData> current_data() const
    {
        const int a = m_active_snap.load(std::memory_order_relaxed);
        return m_snap[a].data;
    }

    // the ModalData as a non-owning grid view for the shared
    // interaction engine (mlmat_modal_excite.hpp): point and
    // windowed gains without copying the shapes. the engine's point
    // interpolation IS this object's original math (it was moved
    // there verbatim), so the swap is behavior-identical
    static shape_grid_view_t grid_of(const ModalData& D)
    {
        shape_grid_view_t g;
        g.n_modes = D.n_modes;
        g.n_positions = D.n_positions;
        g.n_y = D.n_y;
        g.shapes = D.shapes.data();
        return g;
    }

    // exact two-pole resonator per mode: the continuous system
    // x'' + 2 sigma x' + omega^2 x = f discretized pole-exactly.
    // modes at or above Nyquist are dropped (their resonators would
    // alias to meaningless frequencies; with high @count values the
    // upper modes of a fine structure are ultrasonic anyway)
    void recompute_coefficients(const ModalData& D, double sr)
    {
        const size_t n = D.n_modes;
        m_a1.assign(n, 0.0);
        m_a2.assign(n, 0.0);
        m_b0.assign(n, 0.0);
        m_ex_force.assign(n, 0.0);
        m_mode_active.assign(n, 1);
        const double T = 1.0 / sr;
        const double nyq = 0.4995 * sr;
        // uniform transpose: what a tension change does to every
        // structure, applied to the ringing sound
        const double ratio = std::max(1.0e-9, static_cast<double>(transpose));
        // a live touch: the modal projection of a local absorber --
        // each mode's decay rate gains touchdepth * windowedshape^2,
        // so modes with an antinode at the touch are choked and
        // modes with a node keep ringing (a harmonic touch). the
        // touchwidth window makes it a fingertip instead of a point
        std::vector<double> tg;
        const double tdepth = static_cast<double>(touchdepth);
        if (tdepth > 0.0)
            shape_gains_windowed(grid_of(D), m_touch_x, m_touch_y,
                                  static_cast<double>(touchwidth), tg);
        // the Mass object: a point (or windowed) mass loading the
        // structure -- touch's frequency-domain twin. the
        // first-order perturbation detunes each mode by its (windowed)
        // shape value at the mass position, and the loaded modal mass
        // M_k + m*shape^2 feeds the physical force path (a hammer
        // near the mass feels it)
        std::vector<double> msg;
        const double mval = static_cast<double>(mass) * 1.0e-3;   // grams -> kg
        if (mval > 0.0)
            shape_gains_windowed(grid_of(D), m_massobj_x, m_massobj_y,
                                  static_cast<double>(masswidth), msg);
        m_mode_mass.assign(n, 1.0);
        for (size_t k = 0; k < n; ++k) {
            const double sg_m = (mval > 0.0) ? msg[k] : 0.0;
            const double mk = k < D.masses.size() ? D.masses[k] : 1.0;
            if (!(mk > 0.0))
                continue;
            m_mode_mass[k] = mk + mval * sg_m * sg_m;   // the loaded modal mass
            const double omega = 2.0 * M_PI * D.freqs[k] * ratio
                * mlmat::modal::mass_detune_factor(mval, mk, sg_m);
            // the Nyquist guard uses the DETUNED frequency: a mode
            // squeezed below Nyquist by a heavy Mass object is
            // legitimately back in range
            if (omega >= 2.0 * M_PI * nyq || omega <= 0.0) {
                m_mode_active[k] = 0;
                continue;
            }
            // sigmas are the envelope decay rates (sigma = zeta *
            // omega), so zeta = sigma / omega
            double sigma = D.sigmas[k];
            if (tdepth > 0.0)
                sigma += tdepth * tg[k] * tg[k];
            double zeta = sigma / omega;
            if (zeta >= 0.999) zeta = 0.999;   // over/critically damped: clamp
            const double omegad = omega * std::sqrt(1.0 - zeta * zeta);
            const double r = std::exp(-zeta * omega * T);
            m_a1[k] = 2.0 * r * std::cos(omegad * T);
            m_a2[k] = -r * r;
            // impulse-peak normalization, divided by the bank size:
            // a full-scale click rings each mode at ~its shape-gain
            // amplitude, and the /sqrt(n) keeps the SUMMED bank output
            // roughly full-scale regardless of the mode count (a
            // dense 40-mode membrane otherwise clips hard). pluck /
            // strike MESSAGES are unaffected: their amp is a direct
            // per-mode initial amplitude.
            m_b0[k] = std::sin(omegad * T) / std::sqrt(double(n));
            // the PHYSICAL force input gain for the contact objects:
            // a static Newton force at the contact must settle each
            // mode at its exact modal-mass-scaled compliance
            // q_k = sg_k F / (M_k omega^2), which needs the input
            // gain (1 - a1 - a2) / (M_k omega^2) -- (1 - a1 - a2) is
            // this resonator's own DC gain denominator, so statics
            // are exact under held force (the FOH convention the
            // coupled engine tests run). M_k is the LOADED modal mass
            // (the Mass object included): a hammer near the mass
            // feels it. the masses come from the parameter matrix's
            // plane 2 (1.0 for legacy 2-plane matrices -- the objects
            // still run, in nominal units)
            const double denom = m_mode_mass[k] * omega * omega;
            m_ex_force[k] = (denom > 0.0)
                ? (1.0 - m_a1[k] - m_a2[k]) / denom
                : 0.0;
        }
    }

    // apply a pending event: compute the event's per-mode gains and
    // set the initial conditions (pluck = displacement, strike = velocity)
    void apply_event(const ModalData& D, Snapshot& S, int type, double pos, double ypos,
                     double amp, double tilt)
    {
        std::vector<double> g;
        shape_gains_point(grid_of(D), pos, ypos, g);
        for (size_t k = 0; k < D.n_modes; ++k) {
            if (!m_mode_active[k])
                continue;
            auto& st = S.state[k];
            if (type == 1) {
                // pluck: a static displacement released from rest.
                // the modal content of a point pull falls as
                // 1/omega^2 (the compliance projection) -- but real
                // string instruments transduce at the BRIDGE, where
                // the shape SLOPE drives the body, one power of
                // omega brighter. the tilt argument covers that
                // range: 2.0 = the interior-displacement release
                // (softest, fingertip-dark), 1.0 = the bridge
                // balance, 0.0 = flat. amp is the fundamental's
                // displacement.
                const double f0 = D.freqs.front();
                const double w = (D.freqs[k] > 0.0 && f0 > 0.0)
                    ? std::pow(f0 / D.freqs[k], tilt)
                    : 0.0;
                st.y1 = amp * g[k] * w;
                st.y2 = st.y1;
            } else {
                // strike: velocity injection -- the modal content of
                // an impulse is flat in frequency, which g[k] already
                // gives
                st.y2 = 0.0;
                st.y1 = amp * g[k];
            }
        }
    }

    // --- matrix intake (main thread) ---
    static bool matrix_info_and_data(max::t_symbol* name, max::t_jit_matrix_info& info,
                                     max::uchar*& data, std::string& err)
    {
        // the type comparisons below read the JitterAPI symbol
        // globals, which stay null until Jitter initializes --
        // Max 9 does that lazily (see shared/mlmat_jit_symbols.hpp)
        if (!mlmat::jit_symbols_ready()) {
            err = "Jitter is not initialized; the matrix type cannot be checked.";
            return false;
        }
        auto matrix = static_cast<max::t_object*>(max::jit_object_findregistered(name));
        if (!matrix) {
            err = "matrix " + std::string(name->s_name) + " not found.";
            return false;
        }
        max::object_method(matrix, max::_jit_sym_getinfo, &info);
        if (info.type != max::_jit_sym_float32 && info.type != max::_jit_sym_float64) {
            err = "matrix " + std::string(name->s_name) + " must be float32 or float64.";
            return false;
        }
        data = nullptr;
        max::object_method(matrix, max::_jit_sym_getdata, &data);
        if (!data) {
            err = "matrix " + std::string(name->s_name) + " has no data.";
            return false;
        }
        return true;
    }

    // intake for "jit_matrix <name>": route by content so the two
    // matrix inlets are interchangeable
    std::string matrix_input(max::t_symbol* name)
    {
        max::t_jit_matrix_info info;
        max::uchar* data = nullptr;
        std::string err;
        if (!matrix_info_and_data(name, info, data, err))
            return err;
        if (info.dimcount == 3 && info.planecount == 1)
            return load_shapes_matrix_2d(name, info, data);
        if ((info.planecount == 2 || info.planecount == 3) && info.dimcount == 2)
            return load_modal_matrix(name, info, data);
        if (info.planecount == 1 && info.dimcount == 2)
            return load_shapes_matrix(name, info, data);
        return "matrix " + std::string(name->s_name)
             + " must be 2- or 3-plane 2d (the modal parameters), 1-plane 2d (a 1D shape scan)"
               " or 1-plane 3d (a 2D node grid).";
    }

    std::string load_modal_matrix(max::t_symbol* name, const max::t_jit_matrix_info& info,
                                  max::uchar* data)
    {
        if (info.dimcount != 2) {
            return "modal matrix " + std::string(name->s_name)
                 + " must be 2d (frequency, decay, mass).";
        }
        const size_t n = static_cast<size_t>(info.dim[0]);
        const bool is64 = (info.type == max::_jit_sym_float64);
        // plane 2 carries the modal masses (kg, published-shape
        // convention -- mlmat.modal_decompose's current output); a
        // 2-plane matrix is legacy and runs with nominal masses
        const bool has_mass = info.planecount >= 3;

        auto nd = std::make_shared<ModalData>();
        nd->n_modes = n;
        nd->freqs.assign(n, 0.0);
        nd->sigmas.assign(n, 0.0);
        nd->masses.assign(n, 1.0);
        for (size_t i = 0; i < n; ++i) {
            const max::uchar* cell = data + i * info.dimstride[0];
            if (is64) {
                nd->freqs[i] = reinterpret_cast<const double*>(cell)[0];
                nd->sigmas[i] = reinterpret_cast<const double*>(cell)[1];
                if (has_mass)
                    nd->masses[i] = reinterpret_cast<const double*>(cell)[2];
            } else {
                nd->freqs[i] = static_cast<double>(reinterpret_cast<const float*>(cell)[0]);
                nd->sigmas[i] = static_cast<double>(reinterpret_cast<const float*>(cell)[1]);
                if (has_mass)
                    nd->masses[i] = static_cast<double>(reinterpret_cast<const float*>(cell)[2]);
            }
            if (nd->freqs[i] <= 0.0)
                return "modal matrix contains a non-positive frequency.";
            if (!(nd->masses[i] > 0.0))
                nd->masses[i] = 1.0;   // a massless mode cannot be force-driven
        }
        // keep the shapes from the active snapshot (complete only when
        // both halves agree on the mode count)
        auto old = current_data();
        if (old && old->n_modes == n && old->n_positions > 1) {
            nd->n_positions = old->n_positions;
            nd->n_y = old->n_y;
            nd->shapes = old->shapes;
            nd->complete = true;
        }
        publish(std::move(nd));
        return {};
    }

    std::string load_shapes_matrix(max::t_symbol* name, const max::t_jit_matrix_info& info,
                                   max::uchar* data)
    {
        if (info.dimcount != 2) {
            return "shapes matrix " + std::string(name->s_name)
                 + " must be 2d (positions x modes).";
        }
        // jit dim[0] = modes (columns), dim[1] = positions (rows):
        // rows scan the position -- the same convention the decompose
        // fills with (its loop also steps rows by position)
        const size_t n_modes = static_cast<size_t>(info.dim[0]);
        const size_t n_pos = static_cast<size_t>(info.dim[1]);
        const bool is64 = (info.type == max::_jit_sym_float64);

        auto nd = std::make_shared<ModalData>();
        nd->n_modes = n_modes;
        nd->n_positions = n_pos;
        nd->shapes.assign(n_pos * n_modes, 0.0);
        for (size_t p = 0; p < n_pos; ++p) {
            const max::uchar* row = data + p * info.dimstride[1];
            double* dst = nd->shapes.data() + p * n_modes;
            for (size_t m = 0; m < n_modes; ++m) {
                dst[m] = is64 ? reinterpret_cast<const double*>(row)[m]
                              : static_cast<double>(reinterpret_cast<const float*>(row)[m]);
            }
        }
        // keep the modal parameters from the active snapshot
        auto old = current_data();
        if (old && old->n_modes == n_modes && old->freqs.size() == n_modes) {
            nd->freqs = old->freqs;
            nd->sigmas = old->sigmas;
            nd->masses = old->masses;
            nd->complete = true;
        }
        publish(std::move(nd));
        return {};
    }

    // a 2D shapes matrix: dim (x nodes, y nodes, modes), 1 plane --
    // the full node grid of a membrane or plate (no centerline
    // projection: every mode is strikeable anywhere on the surface)
    std::string load_shapes_matrix_2d(max::t_symbol* name, const max::t_jit_matrix_info& info,
                                      max::uchar* data)
    {
        const size_t nx = static_cast<size_t>(info.dim[0]);
        const size_t ny = static_cast<size_t>(info.dim[1]);
        const size_t n_modes = static_cast<size_t>(info.dim[2]);
        if (nx < 2 || ny < 2 || n_modes < 1) {
            return "2d shapes matrix " + std::string(name->s_name)
                 + " must be at least 2 x 2 nodes with at least one mode.";
        }
        const bool is64 = (info.type == max::_jit_sym_float64);

        auto nd = std::make_shared<ModalData>();
        nd->n_modes = n_modes;
        nd->n_positions = nx;
        nd->n_y = ny;
        nd->shapes.assign(nx * ny * n_modes, 0.0);
        for (size_t x = 0; x < nx; ++x) {
            for (size_t y = 0; y < ny; ++y) {
                const max::uchar* cell = data + x * info.dimstride[0] + y * info.dimstride[1];
                double* dst = nd->shapes.data() + (x * ny + y) * n_modes;
                for (size_t m = 0; m < n_modes; ++m) {
                    const max::uchar* v = cell + m * info.dimstride[2];
                    dst[m] = is64 ? *reinterpret_cast<const double*>(v)
                                  : static_cast<double>(*reinterpret_cast<const float*>(v));
                }
            }
        }
        // keep the modal parameters from the active snapshot
        auto old = current_data();
        if (old && old->n_modes == n_modes && old->freqs.size() == n_modes) {
            nd->freqs = old->freqs;
            nd->sigmas = old->sigmas;
            nd->masses = old->masses;
            nd->complete = true;
        }
        publish(std::move(nd));
        return {};
    }
};

MIN_EXTERNAL(mlmat_modal);

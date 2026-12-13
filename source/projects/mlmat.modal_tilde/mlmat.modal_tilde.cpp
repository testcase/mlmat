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
#include "../shared/mlmat_modal_drive.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <memory>
#include <atomic>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_set>
#include <cstdlib>
#include <cstdio>
#include <cstdint>

#ifndef MIN_DISCUSSION
#define MIN_DISCUSSION static constexpr const char* class_discussion
#endif

using namespace c74;
using namespace c74::min;

// the exciters attribute's C callbacks (declared before the
// class, defined after MIN_EXTERNAL -- the spike pattern from
// mlmat.scratch_symattr)
max::t_max_err mlmat_modal_ex_get(max::t_object* self, max::t_object* attr,
                                  long* ac, max::t_atom** av);
max::t_max_err mlmat_modal_ex_set(max::t_object* self, max::t_object* attr,
                                  long ac, max::t_atom* av);

// the interaction engine (shared/mlmat_modal_excite.hpp) -- targeted
// aliases rather than the whole mlmat::modal namespace, since min's
// namespaces are wide open here
using mlmat::modal::excite_type;
using mlmat::modal::excite_fire;
using mlmat::modal::excite_step;
using mlmat::modal::shape_gains_point;
using mlmat::modal::shape_gains_windowed;
using mlmat::modal::shape_grid_view_t;
using mlmat::modal::drive_view_t;
using mlmat::modal::drive_contact_view;
using mlmat::modal::drive_mass;
using mlmat::modal::drive_stiff;
using mlmat::modal::drive_damp;
using mlmat::modal::drive_speed;
using mlmat::modal::drive_pressure;
using mlmat::modal::drive_gravity;
using mlmat::modal::drive_slip;
using mlmat::modal::wind_constants_t;

// =====================================================================
// the exciters. ONE attribute -- @exciters, a list of types -- plus
// the index-addressed ex message (the one source of truth is the
// slot mirror; the unit conversions live in the router) and the
// dumpexciters dumpout report. this replaced the ex1type..ex4*
// macro attribute families (forty inspector attributes for what is
// one list and messages -- designed with the user; the old design
// also fixed the slot count at 4 and split the unit conversions
// between the attribute boundary and the refresh)
// =====================================================================

// the type symbols <-> engine ints
inline int ex_type_from_symbol(const min::symbol& s)
{
    if (s == min::symbol("off")) return static_cast<int>(excite_type::off);
    if (s == min::symbol("bounce")) return static_cast<int>(excite_type::bounce);
    if (s == min::symbol("hammer")) return static_cast<int>(excite_type::hammer);
    if (s == min::symbol("gravstrike")) return static_cast<int>(excite_type::gravstrike);
    if (s == min::symbol("disturb")) return static_cast<int>(excite_type::disturb);
    if (s == min::symbol("disturb2")) return static_cast<int>(excite_type::disturb2);
    if (s == min::symbol("bow")) return static_cast<int>(excite_type::bow);
    if (s == min::symbol("reed")) return static_cast<int>(excite_type::reed);
    if (s == min::symbol("lips")) return static_cast<int>(excite_type::lips);
    if (s == min::symbol("jet")) return static_cast<int>(excite_type::jet);
    return -1;   // unknown
}

inline const char* ex_type_name(int t)
{
    switch (static_cast<excite_type>(t)) {
    case excite_type::off: return "off";
    case excite_type::bounce: return "bounce";
    case excite_type::hammer: return "hammer";
    case excite_type::gravstrike: return "gravstrike";
    case excite_type::disturb: return "disturb";
    case excite_type::disturb2: return "disturb2";
    case excite_type::bow: return "bow";
    case excite_type::reed: return "reed";
    case excite_type::lips: return "lips";
    case excite_type::jet: return "jet";
    }
    return "off";
}

class mlmat_modal : public object<mlmat_modal>, public vector_operator<>
{
public:
    MIN_DESCRIPTION    { "A modal resonator bank driven by a signal, pluck and strike messages, and physical exciters (bounce, hammer, gravstrike, disturb, disturb2, bow, reed, lips or jet), reading its modes from the matrices produced by mlmat.modal_decompose." };
    MIN_TAGS        { "audio, analysis" };
    MIN_AUTHOR        { "Todd Ingalls" };
    MIN_RELATED        { "mlmat.modal_decompose, mlmat.oscbank~, resonator~, oscbank~" };

    // the instantiation arguments, declared for the reference
    // page's ARGUMENTS section (min's own docs: "An argument
    // declaration will be passive, meaning it only provides
    // documentation, if your class defines a custom constructor"
    // -- which this class does; the constructor parses the box
    // args itself because the inlet and outlet creation must
    // happen inside the constructor body)
    argument<long> arg_pickups { this, "pickups",
        description {
            "The number of pickup outputs (minimum 1, the default): mlmat.modal~ 4 makes four. Each pickup is a transducer reading the resonators at its own position -- configure by index with the pickup message (pickup 2 pos 0.7 0.5, pickup 2 width 0.05)."
        }
    };
    argument<long> arg_inputs { this, "inputs",
        description {
            "The number of signal inputs (minimum 1, the default): each signal inlet drives the model at its own position, configured with the input message (input 2 pos 0.3, input 2 width 0.05) -- the model as a filter with multiple drive points. Input 1 defaults to position 0.25."
        }
    };
    MIN_DISCUSSION  {"A bank of damped resonators fed from mlmat.modal_decompose: connect its parameter and shape outlets here (either matrix into either inlet; routing is by content). "
    "Sound arrives three ways: the signal inlets (the model as a filter, each driving the structure at its own position), the pluck and strike one-shots, and the physical exciters taken in <at>exciters</at> and configured per index with the ex message. "
    "Sound leaves at the pickup outlets, one transducer per position (the pickup message). Positions are one value along 1D structures, an (x, y) point on membrane and plate. "
    "Damping lives in the parameter matrix; the live performance controls are the touch (a finger resting on the structure), the Mass object, and transpose (uniform retuning). "
    "The complete state reports out the dumpout -- dump as relayable messages, dumpdict as one dictionary -- and recalls verbatim through the inlet."};

    // --- the pickup state. DECLARED HERE, BEFORE THE ATTRIBUTES:
    // min runs each attribute's DEFAULT through its setter at
    // member-construction time, so pickpos/pickpos2's setters touch
    // these vectors before the constructor body runs (the historical
    // scalar mirrors survived as benign uninitialized writes; a
    // vector's operator[] on unconstructed storage segfaults --
    // found by the modal~ docgen, which constructs the object
    // headlessly and crashed in pickpos's setter before the
    // constructor body). pre-sized for the alias pair (pickpos /
    // pickpos2); the constructor extends them for pickup counts
    // above 2. the OUTLETS themselves are all created in the
    // constructor -- min's outlet registration is runtime
    // (self-registration with the owner; the wrapper counts signal
    // outlets from that list at instantiation, and
    // performer::perform builds the output bundle from Max's
    // runtime numouts -- see AGENTS.md), so an instantiation
    // argument can size them. the inlets are static members. ---
    size_t m_n_pickups = 1;
    std::vector<std::unique_ptr<outlet<>>> m_pickup_outlets;
    std::vector<double> m_pick_x { 0.5, 0.75 };   // pickup 2's default = pickpos2's
    std::vector<double> m_pick_y { 0.5, 0.5 };
    std::vector<double> m_pick_w { 0.0, 0.0 };
    std::vector<std::vector<double>> m_pick_gain { 2 };
    std::vector<double*> m_pick_gain_ptr { 2, nullptr };
    std::vector<double> m_last_pick_x { -1.0, -1.0 };
    std::vector<double> m_last_pick_y { -1.0, -1.0 };
    std::vector<double> m_last_pick_w { -1.0, -1.0 };
    std::vector<double> m_pick_out { 0.0, 0.0 };
    // the per-pickup OUTPUT TRIM (the inputs' gain sibling):
    // main-thread doubles read at the output write. pre-sized for
    // the alias pair like the rest, the constructor extends it
    std::vector<double> m_pick_user { 1.0, 1.0 };

    // --- the contact-object slots (16, addressed by index through
    // the ex message; slot 1 is the ex1* attribute family). all
    // slots exist from construction -- an unused slot is type off
    // and costs nothing per sample; growth by message would race the
    // audio thread's iteration. the mirrors are main-thread state
    // (SI units; the ex message and the ex1* attribute reads write
    // them), the built copies are the audio thread's last-built
    // snapshot, and per-slot pending fires are one-shot flags like
    // the pluck/strike events ---
    static constexpr size_t k_ex_slots = 16;   // the CAP; the live
                                               // count is m_ex_count
    struct ex_slot_t {
        int type = 0;    // excite_type as int
        double pos_x = 0.5, pos_y = 0.5;
        double width = 0.0;
        double mass = 0.005;      // kg
        double stiff = 1.0e5;     // N/m
        double damp = 0.0;        // N s/m
        double stroke = 0.003;    // m
        double dist = 0.002;      // m
        double speed = 0.05;      // m/s
        double pressure = 0.3;    // N
    };
    // field-by-field compare (a memcmp would read padding bytes)
    static bool ex_slot_changed(const ex_slot_t& a, const ex_slot_t& b)
    {
        return a.type != b.type || a.pos_x != b.pos_x || a.pos_y != b.pos_y
            || a.width != b.width || a.mass != b.mass || a.stiff != b.stiff
            || a.damp != b.damp || a.stroke != b.stroke || a.dist != b.dist
            || a.speed != b.speed || a.pressure != b.pressure;
    }
    // the live count (main thread writes LAST -- the audio reads it
    // FIRST and only touches [0, count); the mirror arrays stay
    // cap-sized so a list change never reallocates under the audio)
    std::atomic<size_t> m_ex_count { 0 };
    std::vector<ex_slot_t> m_ex_slot { k_ex_slots };       // mirrors (main thread)
    std::vector<ex_slot_t> m_ex_built { k_ex_slots };      // last-built (audio thread)
    std::vector<mlmat::modal::excite_params_t> m_ex_params { k_ex_slots };
    std::vector<mlmat::modal::excite_state_t> m_ex_state { k_ex_slots };
    std::vector<std::vector<double>> m_ex_gain { k_ex_slots };
    std::vector<size_t> m_ex_active_list;
    std::vector<double> m_ex_fex { k_ex_slots };
    std::atomic<int> m_ex_fire_flag[k_ex_slots];   // consumed at vector boundaries
    double m_ex_fire_vel[k_ex_slots] = { 0.0 };
    std::atomic<bool> m_ex_mute { false };   // the mute gate: muted slots stay built but leave the active list
    // per-slot gates (the active 0/1 messages): default on. a gated-off
    // slot leaves the active list exactly like the global mute --
    // type, params and state untouched, instant restore
    std::atomic<bool> m_ex_gate[k_ex_slots];
    // the DRIVE view (round B): the contact exciters' engine-unit
    // scaling, per slot, rebuilt with the slot (audio-side, written
    // in the build block, read in the sample loop). fgain multiplies
    // the engine's returned force at injection; vscale converts the
    // user's trigger velocity. the wind exciters keep fgain 1 (their
    // d_scale calibration is physical until round C)
    double m_ex_fgain[k_ex_slots] = { 1.0 };
    double m_ex_vscale[k_ex_slots] = { 1.0 };

    // the dumpout outlet (created in the constructor AFTER the
    // pickup outlets, so it lands rightmost -- member-declared
    // outlets register first and end up leftmost)
    std::unique_ptr<outlet<>> m_dumpout;

    // --- attributes ---
    // positions are 1 or 2 values: along the length for 1D
    // structures, (x, y) points on membrane and plate. the setters
    // mirror into plain doubles (main thread writes, audio reads at
    // vector boundaries -- reading the vector attributes directly
    // would race reallocation)
    attribute<std::vector<number>> strikepos { this, "strikepos", {0.25, 0.5},
        description {
            "The strike event's position: along the length for 1D structures, an (x, y) point for membrane and plate. One value sets x and keeps y; two values set both. The strike message fires here."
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

    // the pluck event's own position (the user's design: each event
    // owns its position attribute -- a favorite pluck point and a
    // separate strike point, no attribute traffic between events).
    // the mirrors are DECLARED BEFORE the attribute (min runs the
    // default through the setter at member-construction time)
    double m_pluck_x = 0.25;
    double m_pluck_y = 0.5;
    attribute<std::vector<number>> pluckpos { this, "pluckpos", {0.25, 0.5},
        description {
            "The pluck event's position: along the length for 1D structures, an (x, y) point for membrane and plate. One value sets x and keeps y; two values set both. The pluck message fires here."
        },
        range {0.0, 1.0},
        setter { MIN_FUNCTION {
            const double x = args.size() > 0
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[0]))) : m_pluck_x;
            const double y = args.size() > 1
                ? std::max(0.0, std::min(1.0, static_cast<double>(args[1]))) : m_pluck_y;
            m_pluck_x = x;
            m_pluck_y = y;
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
    attribute<double, threadsafe::no, limit::clamp> touchwidth { this, "touchwidth", 0.0,
        description {
            "Width of the live touch in normalized position units -- a fingertip instead of a point. Each mode's extra decay is scaled by its windowed shape value at the touch. 0 is a point."
        },
        range {0.0, 1.0}
    };

    // --- the exciters: ONE attribute -- @exciters, a list of
    // type symbols (@exciters bow reed disturb2), declared with
    // the MAX C API below (attr_offset_new + getter/setter
    // callbacks in maxclass_setup) -- NOT a min attribute.
    // (min's template layer cannot host a symbol LIST: eight
    // compile tests proved the generic compare needs
    // operator==(atom, T), which no vector satisfies, and only
    // numbers/ints have hand-written specializations. the
    // original workaround -- a single symbol, space-parsed --
    // served for the whole @exciters round. the C layer had the
    // capability all along: the spike object
    // mlmat.scratch_symattr proved attr_offset_new with custom
    // callbacks receives MULTI-SYMBOL values from the @-args
    // parser (N = 3 of 3), so the list is now a real attribute
    // with no min-api changes.) the list creates the exciters AT
    // INSTANTIATION and the roster is then FIXED: no adding, no
    // removing, no retyping, by any means (the user's roster-lock
    // design). the ex message configures the slots' parameters and
    // gates (active 0/1) only; a slot's type comes from this list and
    // nowhere else; the dict carries the list as an identity card and
    // is refused when it does not match the object
    //
    // the setter logic, shared by the C callback -- the NEW form
    // only: the list arrives as one symbol ATOM PER TYPE (the
    // pre-C-attribute workaround -- a single quoted symbol,
    // space-parsed -- was removed at the user's direction; the
    // four patches that used it were migrated to the unquoted
    // list the same round). fresh slots are born at their TYPE's
    // defaults (see birth_defaults -- pressure 0 everywhere it
    // exists, so a fresh roster is silent until driven)
    bool m_exciters_locked = false;

    // the lock timer: fires on the next scheduler pass after
    // construction (zero delay), which is AFTER the wrapper's
    // attr_args_process has consumed the box's @exciters -- so
    // the box declaration is the roster's only home, and every
    // later exciters message gets the cerr above. (the flow:
    // constructor -> postinitialize -> setup -> attr_args_process
    // sets exciters -> timer fires on the next pass -> locked)
    timer<timer_options::defer_delivery> m_lock_exciters { this,
        MIN_FUNCTION {
            m_exciters_locked = true;
            return {};
        }
    };

    // the per-type BIRTH defaults: a fresh slot's parameters when
    // the @exciters list is parsed. the principle: any parameter
    // that MAKES sound defaults to silent -- pressure 0 everywhere
    // it exists (the bow lifted, the reed un-blown, the lips
    // un-blown, the jet off); everything else starts at the type's
    // working values (the demo patches' numbers). the contacts
    // (bounce, hammer, gravstrike, disturb, disturb2) already live
    // on the ex_slot_t defaults
    static ex_slot_t birth_defaults(int type)
    {
        ex_slot_t m {};
        m.type = type;
        switch (static_cast<excite_type>(type)) {
        case excite_type::bow:
            m.speed = 0.05;     // m/s
            m.pressure = 0.0;   // lifted -- silent until pressed
            break;
        case excite_type::bounce:
            // the ring-rider's seat: hard with light loss (the
            // modal-bounce patch's working recipe in drive units).
            // the idle rattle is quiet BY PHYSICS (see the gravity
            // constant's note) -- never chase it with gravity
            m.stiff = 5.0e7;    // user 50: a hard seat
            m.damp = 0.05;
            m.pos_x = 0.95;     // the bridge: the jawari home (the
                                // old patch's convention -- where the
                                // string's swing is SMALL the coin's
                                // own hop dynamics dominate; at an
                                // antinode against a full strike it
                                // rides as a passenger, -8% vs the
                                // free ring, measured)
            break;
        case excite_type::reed:
            m.stiff = 8.0;      // kPa closing pressure (soft cane)
            m.mass = 1.0e-6;    // kg: the 0.001 g floor reads STATIC
            m.pressure = 0.0;   // un-blown
            break;
        case excite_type::lips:
            m.stiff = 480.0;    // Hz lip resonance (the trumpet's)
            m.mass = 1.0e-4;    // kg (0.1 g, the trumpet's)
            m.damp = 0.03;      // damping ratio
            m.pressure = 0.0;   // un-blown
            break;
        case excite_type::disturb:
        case excite_type::disturb2:
            m.dist = 0.05;      // drive thousandths: a rattle gap at 5%
                                // of full swing (the mm reading is gone
                                // -- see mlmat_modal_drive.hpp)
            m.stiff = 5.0e7;    // user 50: a hard barrier (the patch's)
            m.damp = 10.0;      // buzzing but lossy -- a lossless barrier
                                // rings against the structure (the
                                // one-sided pump, +24 dB on the bar in
                                // the interaction round)
            break;
        case excite_type::jet:
            m.speed = 8.0;      // m/s (the flute's)
            m.dist = 0.01;      // m: the 10 mm embouchure (the flute's)
            m.pressure = 0.0;   // off
            break;
        default:
            break;
        }
        return m;
    }

    void set_exciters_from_atoms(long ac, const max::t_atom* av)
    {
        if (m_exciters_locked) {
            cerr << "exciters is set at instantiation only -- the "
                    "roster is fixed (types come from the box "
                    "declaration; the ex message configures the "
                    "slots' parameters and gates)" << endl;
            return;
        }
        std::vector<symbol> toks;
        for (long i = 0; i < ac; ++i) {
            if (av[i].a_type == max::A_SYM)
                toks.push_back(symbol(av[i].a_w.w_sym));
            else
                cerr << "exciters takes symbols (atom " << i
                     << " is not a symbol)" << endl;
        }
        size_t n = 0;
        for (const auto& ts : toks) {
            if (n >= k_ex_slots)
                break;
            const int t = ex_type_from_symbol(ts);
            if (t < 0) {
                cerr << "exciters: unknown type \"" << std::string(ts)
                     << "\" (off, bounce, hammer, gravstrike, disturb, "
                     << "disturb2, bow, reed, lips, jet)" << endl;
            }
            const int tt = t < 0 ? static_cast<int>(excite_type::off) : t;
            // fresh slots are born at the TYPE's defaults; existing
            // slots keep their configured state
            if (n >= m_ex_count)
                m_ex_slot[n] = birth_defaults(tt);
            m_ex_slot[n].type = tt;
            ++n;
        }
        m_ex_count = n;   // LAST (the audio reads it first)
    }

    // the getter logic, shared by the C callback: the roster as
    // symbol atoms (the same source the dump emits)
    void exciters_as_atoms(atoms& out)
    {
        for (size_t s = 0; s < m_ex_count; ++s)
            out.push_back(atom(ex_type_name(m_ex_slot[s].type)));
    }

    // the C-declared attribute's reference-page metadata (the
    // docgen's c_attributes hook -- the min layer cannot see this
    // attribute, so the refpage entry is injected by
    // mlmat::doc_enhance from this table)
    struct c_attribute_meta_t {
        const char* name;
        const char* type;
        const char* digest;
        const char* description;
    };
    static std::vector<c_attribute_meta_t> c_attributes()
    {
        return {
            { "exciters", "symbol",
              "The exciter types, a list in index order (off, bounce, hammer, gravstrike, disturb, disturb2, bow, reed, lips, jet).",
              "The exciter types, a list in index order, one symbol per type: @exciters bow reed disturb2. "
              "The types are off, bounce, hammer, gravstrike, disturb, disturb2, bow, reed, lips, jet. "
              "The list is set at instantiation and the roster is then FIXED: no adding, removing or retyping exciters afterwards, by message, dictionary or attribute. "
              "Each slot is born at its type's defaults (pressure 0 everywhere it exists -- a fresh roster is silent until driven); the ex message configures parameters and gates per index." },
        };
    }

    // --- inlets and outlets: ALL inlets are created in the
    // constructor (signal inlets first, then the two matrix inlets)
    // so the order is [signal 1..N, parameters, shapes] -- declared
    // member inlets would register first and land the matrices
    // BEFORE the extra signal inlets. min's inlet registration is
    // runtime (the same self-registration the outlets use), and the
    // jit_matrix routing is content-based (either matrix into
    // either inlet), so the ordering is UX only -- but it is the UX
    // the user asked for. the input STATE (positions, windows,
    // gains) lives in the vectors below; the signal inlets
    // themselves ride m_signal_inlets
    std::vector<std::unique_ptr<inlet<>>> m_signal_inlets;
    std::unique_ptr<inlet<>> m_modal_inlet;
    std::unique_ptr<inlet<>> m_shapes_inlet;
    size_t m_n_inputs = 1;
    std::vector<double> m_input_x;   // default 0.25 (the old strikepos
                                     // default -- migrated patches
                                     // sound identical)
    std::vector<double> m_input_y;   // default 0.5
    std::vector<double> m_input_w;   // default 0 (a point)
    std::vector<double> m_input_g;   // default 1 (a per-input trim, the
                                     // balance knob between signal
                                     // sources; folded into the per-mode
                                     // input gains at recompute)
    std::vector<std::vector<double>> m_input_gain;
    std::vector<double> m_input_last_x, m_input_last_y, m_input_last_w;
    std::vector<double> m_input_last_g;
    std::vector<double*> m_input_gain_ptr;
    // the signal OUTLETS are created in the constructor (their count
    // is the instantiation argument; see the constructor and the
    // pickup-state comment at the top of the class)



    // --- instantiation: the optional first argument is the number
    // of PICKUP OUTPUTS (minimum 1, the default). the count must be
    // a bare integer argument, not an @attribute: min processes
    // @attribute values after the constructor runs, too late to
    // create outlets. the outlets register with the wrapper exactly
    // like static members would (the outlet constructor
    // self-registers with its owner, and the vector_operator wrapper
    // counts signal outlets from that list at runtime -- verified
    // against the vendored min-api: c74_min_outlet.h,
    // c74_min_impl.h create_outlets, c74_min_operator_vector.h
    // performer::perform builds the output bundle from Max's runtime
    // numouts) ---
    mlmat_modal(const atoms& args = {})
    {
        long count = 1;
        if (!args.empty()
            && (args[0].type() == message_type::int_argument
                || args[0].type() == message_type::float_argument))
            count = std::max(1L, static_cast<long>(args[0]));
        m_n_pickups = static_cast<size_t>(count);

        // the second argument: the number of SIGNAL INPUTS (each
        // drives the model at its own position -- input <i> pos).
        // default 1 (the classic single force drive)
        long inputs = 1;
        if (args.size() > 1
            && (args[1].type() == message_type::int_argument
                || args[1].type() == message_type::float_argument))
            inputs = std::max(1L, static_cast<long>(args[1]));
        m_n_inputs = static_cast<size_t>(inputs);

        // the inlets, in order: signal 1..N, then the two matrix
        // inlets (the jit_matrix routing is content-based, so the
        // matrix inlets are cord targets with their assist text)
        for (long j = 0; j < inputs; ++j) {
            m_signal_inlets.push_back(std::make_unique<inlet<>>(
                this, j == 0
                    ? "(signal) excitation force at input 1's position (also: all messages)"
                    : "(signal) excitation force at input " + std::to_string(j + 1)
                      + "'s position", "signal"));
        }
        m_modal_inlet = std::make_unique<inlet<>>(
            this, "(matrix: modal parameters) mlmat.modal_decompose's left outlet: planes = frequency Hz, decay 1/s, modal mass kg");
        m_shapes_inlet = std::make_unique<inlet<>>(
            this, "(matrix: mode shapes) mlmat.modal_decompose's right outlet: a 1-plane 2d matrix is a 1D position scan; a 1-plane 3d matrix (x, y, modes) is a 2D node grid");

        // the input state defaults
        m_input_x.assign(m_n_inputs, 0.25);
        m_input_y.assign(m_n_inputs, 0.5);
        m_input_w.assign(m_n_inputs, 0.0);
        m_input_g.assign(m_n_inputs, 1.0);
        m_input_gain.assign(m_n_inputs, std::vector<double>{});
        // pre-sized sentinels: the setter-free mirrors are only
        // touched from the audio thread, but the recompute-on-change
        // pattern compares them on every vector -- an unresized
        // vector here is an empty compare (the gains would never
        // compute)
        m_input_last_x.assign(m_n_inputs, -1.0);
        m_input_last_y.assign(m_n_inputs, -1.0);
        m_input_last_w.assign(m_n_inputs, -1.0);
        m_input_last_g.assign(m_n_inputs, -1.0);  // != 1.0: the first
                                                   // vector folds the trim in

        for (long p = 0; p < count; ++p) {
            m_pickup_outlets.push_back(std::make_unique<outlet<>>(
                this, "(signal) pickup " + std::to_string(p + 1), "signal"));
        }

        // the exciter-state dumpout (rightmost: created after the
        // pickup outlets)
        m_dumpout = std::make_unique<outlet<>>(
            this, "(anything) the state dumpout (dump)", "anything");

        // the pickup state vectors are pre-sized for the alias pair
        // (min fires attribute defaults through their setters at
        // member-construction time -- see the comment above); extend
        // only upward for counts above 2
        if (m_n_pickups > 2) {
            m_pick_x.resize(m_n_pickups, 0.5);
            m_pick_y.resize(m_n_pickups, 0.5);
            m_pick_w.resize(m_n_pickups, 0.0);
            m_pick_gain.resize(m_n_pickups);
            m_pick_gain_ptr.resize(m_n_pickups, nullptr);
            m_last_pick_x.resize(m_n_pickups, -1.0);
            m_last_pick_y.resize(m_n_pickups, -1.0);
            m_last_pick_w.resize(m_n_pickups, -1.0);
            m_pick_out.resize(m_n_pickups, 0.0);
            m_pick_user.resize(m_n_pickups, 1.0);
        }

        for (auto& f : m_ex_fire_flag)
            f.store(0, std::memory_order_relaxed);
        for (auto& g : m_ex_gate)
            g.store(true, std::memory_order_relaxed);   // slots are born on

        // lock the exciters roster after the box args are
        // consumed (the zero-delay timer fires on the next
        // scheduler pass, after attr_args_process)
        m_lock_exciters.delay(0);
    }

    // --- the matrices arrive jit-style, "jit_matrix <name>" (the
    // same convention as mlmat.oscbank~): args[0] is the registered
    // matrix name, so mlmat.modal_decompose's outlets connect
    // directly -- no [prepend] chain needed. either matrix may go
    // into either inlet: routing is by content (2-plane = the
    // modal parameters, 1-plane = the shapes)
    message<> jit_matrix { this, "jit_matrix",
        "Receives a modal data matrix from mlmat.modal_decompose (connect its outlets directly here; routing is by content: a 2- or 3-plane 2d matrix is the parameters, a 1-plane 2d matrix a 1D shape scan, a 1-plane 3d matrix a 2D shape grid).",
        MIN_FUNCTION {
            if (args.empty())
                return {};
            const auto err = matrix_input(static_cast<max::t_symbol*>(args[0]));
            if (!err.empty())
                cerr << err.c_str() << endl;
            return {};
        }
    };

    // the reed's calibration constant, DERIVED from the parameter
    // matrix's plane 3 (the tone-hole dissipation separation,
    // mlmat.modal_decompose's 4-plane tube output): the loss-free
    // fundamental's impedance 1/(2 (sigma_0 - loss_0) M_0). the
    // reed's d_scale uses THIS as its reference -- the instrument
    // constant (the sigma-M product is roughly fingering-
    // independent, within ~40%) -- so each mode's loop gain keeps
    // its physical size relative to the fundamental, and damping
    // (a touch, a register hole's losses) actually moves modes
    // below threshold. recalibrating against each bank's hottest
    // mode instead would renormalize the inter-mode gain
    // differences away, and no damping-based register mechanism
    // could push the fundamental below the next mode (the
    // register-key saga's root cause)
    double m_reed_calib = 0.0;

    message<> maxclass_setup { this, "maxclass_setup",
        MIN_FUNCTION {
            max::t_class* c = args[0];
            // plain objects never register a jit class (min's wrapper
            // only does that for matrix_operators), and this object
            // reads the JitterAPI symbol globals -- registering a
            // (never-instantiated) class wakes Jitter's lazy init at
            // bundle load, like every jit object's setup does
            mlmat::register_jit_class("mlmat_modal");
            // the symbol-LIST exciters attribute, declared with the
            // C API (see the spike note above): custom callbacks, no
            // struct offsets -- the (ac, av) protocol carries the
            // multi-symbol values both ways
            max::t_object* attr = max::attr_offset_new("exciters",
                max::gensym("symbol"), 0,
                reinterpret_cast<max::method>(mlmat_modal_ex_get),
                reinterpret_cast<max::method>(mlmat_modal_ex_set), 0);
            max::class_addattr(c, attr);
            return {};
        }
    };

    // --- initial-condition events (applied by the audio thread at
    // the next vector boundary). the POSITION lives in the
    // attributes (strikepos / pluckpos -- x, or the (x, y) point on
    // 2D structures); the events carry only the LOUDNESS (and the
    // pluck's tilt). the position arguments moved out of the
    // messages at the user's direction: on 2D structures a
    // "maybe-x maybe-y maybe-amp" argument list is unresolvable
    // ambiguity, and one position attribute per event is the
    // recallable home ---
    message<> pluck { this, "pluck",
        "Releases a static displacement at the current pluckpos: pluck amplitude [tilt]. Bare pluck is amp 1, tilt 2. The amplitude is normalized by the coupling sum (the coherent mode content at the event and pickup positions, weighted by the tilt): amp 1 produces peak output of approximately 1.0 (0 dB) at the loudest pickup on any structure. The tilt argument shapes the spectral content: 2 (the default) is the interior static release, 1 the bridge-transduction balance, 0 flat. Extra arguments are an error (the position lives in <at>pluckpos</at>).",
        MIN_FUNCTION {
            if (args.size() > 2) {
                cerr << "pluck takes an optional amplitude and tilt "
                        "(the position lives in pluckpos)" << endl;
                return {};
            }
            m_pending_amp = args.size() > 0 ? static_cast<double>(args[0]) : 1.0;
            // optional spectral tilt: 2.0 (default) = the interior
            // displacement release (physical 1/n^2); 1.0 = the
            // bridge-transduction balance; 0.0 = flat
            m_pending_tilt = args.size() > 1 ? static_cast<double>(args[1]) : 2.0;
            m_pending_pos = m_pluck_x;
            m_pending_type.store(1, std::memory_order_release);
            return {};
        }
    };

    message<> strike { this, "strike",
        "A hammer blow at the current <at>strikepos</at>: strike amplitude. Bare strike is amp 1. The amplitude is normalized by the coupling sum (the coherent mode content at the event and pickup positions): amp 1 produces peak output of approximately 1.0 (0 dB) at the loudest pickup on ANY structure. Extra arguments are an error (the position lives in <at>strikepos</at>).",
        MIN_FUNCTION {
            if (args.size() > 1) {
                cerr << "strike takes one optional amplitude "
                        "(the position lives in strikepos)" << endl;
                return {};
            }
            m_pending_amp = args.size() > 0 ? static_cast<double>(args[0]) : 1.0;
            m_pending_pos = m_strike_x;
            m_pending_type.store(2, std::memory_order_release);
            return {};
        }
    };

    // convenience: set both touch parameters in one message. touch
    // pos depth places the finger; touch depth changes the pressure
    // at the current touchpos; a bare touch lifts it
    message<> touch { this, "touch",
        "Places the live touch (a finger resting on the structure): touch position depth. A single value sets the depth at the current touchpos; a bare touch lifts the finger.",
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

    // mute: a hard gate on every EXCITER, without touching any
    // state -- audio-side the muted slots simply leave the active
    // list (their mirrors, gains and contact models keep building,
    // so unmute is instant and nothing falls out of date). the
    // signal inputs and the pluck/strike messages stay live: this
    // gates the physical objects, not the object
    message<> mute_msg { this, "mute",
        "Silences every exciter without touching their state: unmute restores instantly. The signal inputs and the pluck and strike messages stay live.",
        MIN_FUNCTION {
            m_ex_mute.store(true, std::memory_order_relaxed);
            return {};
        }
    };
    message<> unmute_msg { this, "unmute",
        "Restores the exciters after mute (slot state and parameters are untouched).",
        MIN_FUNCTION {
            m_ex_mute.store(false, std::memory_order_relaxed);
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

    // index-addressed pickup configuration: pickup <i> pos <x> <y>,
    // pickup <i> width <w> -- the message is the one truth (the old
    // pickpos/pickpos2/pickwidth/pick2width attribute aliases came
    // out with the @exciters redesign's second pass; the mirrors
    // ARE the state)
    message<> pickup_msg { this, "pickup",
        "Configures a pickup output by index. pickup index pos x y sets its position (one value sets x and keeps y, two set both); pickup index width w its window (0 is a point); pickup index gain g its output trim (1 is unity -- balance a hot pickup against a quiet one). The pickup count is the first instantiation argument.",
        MIN_FUNCTION {
            if (args.size() < 2)
                return {};
            const long i = static_cast<long>(args[0]);
            if (i < 1 || static_cast<size_t>(i) > m_n_pickups) {
                cerr << "pickup index " << i << " is out of range (this object has "
                     << m_n_pickups << (m_n_pickups == 1 ? " pickup)" : " pickups)") << endl;
                return {};
            }
            const auto what = static_cast<symbol>(args[1]);
            const size_t idx = static_cast<size_t>(i) - 1;
            if (what == symbol("pos")) {
                if (args.size() > 2)
                    m_pick_x[idx] = std::max(0.0, std::min(1.0, static_cast<double>(args[2])));
                if (args.size() > 3)
                    m_pick_y[idx] = std::max(0.0, std::min(1.0, static_cast<double>(args[3])));
            } else if (what == symbol("width")) {
                if (args.size() > 2)
                    m_pick_w[idx] = std::max(0.0, std::min(1.0, static_cast<double>(args[2])));
            } else if (what == symbol("gain")) {
                // the per-pickup output trim: the inputs' gain
                // sibling. main-thread double, read at the output
                // write (the same benign-race pattern as the
                // position mirrors)
                if (args.size() > 2)
                    m_pick_user[idx] = std::max(0.0,
                        std::min(100.0, static_cast<double>(args[2])));
            }
            return {};
        }
    };

    // index-addressed signal-input configuration: input <i> pos
    // <x> <y>, input <i> width <w> -- where signal inlet i drives
    // the model. input 1 defaults to 0.25 (the old @strikepos
    // default, so migrated patches sound identical); @strikepos
    // remains the pluck/strike MESSAGES' position, a separate
    // concern that today shared one attribute with the signal path
    message<> input_msg { this, "input",
        "Configures a signal input by index. input index pos x y sets where that signal inlet drives the model (one value sets x and keeps y, two set both), input index width w its spatial window (0 is a point), and input index gain g its level trim -- the balance knob when several sources share one model, a click beside continuous noise or a loud self-oscillating exciter. The input count is the second instantiation argument (default 1).",
        MIN_FUNCTION {
            if (args.size() < 2)
                return {};
            const long i = static_cast<long>(args[0]);
            if (i < 1 || static_cast<size_t>(i) > m_n_inputs) {
                cerr << "input index " << i << " is out of range (this object has "
                     << m_n_inputs << (m_n_inputs == 1 ? " input)" : " inputs)") << endl;
                return {};
            }
            const auto what = static_cast<symbol>(args[1]);
            const size_t idx = static_cast<size_t>(i) - 1;
            if (what == symbol("pos")) {
                if (args.size() > 2)
                    m_input_x[idx] = std::max(0.0, std::min(1.0, static_cast<double>(args[2])));
                if (args.size() > 3)
                    m_input_y[idx] = std::max(0.0, std::min(1.0, static_cast<double>(args[3])));
            } else if (what == symbol("width")) {
                if (args.size() > 2)
                    m_input_w[idx] = std::max(0.0, std::min(1.0, static_cast<double>(args[2])));
            } else if (what == symbol("gain")) {
                if (args.size() > 2) {
                    const double g = static_cast<double>(args[2]);
                    m_input_g[idx] = (g >= 0.0) ? g : 0.0;  // a trim: no
                              // negative gains (inverting a driver
                              // phase-flips the input; not a mix knob)
                }
            }
            return {};
        }
    };

    // index-addressed exciter configuration: ex <i> <param> <value>
    // writes the slot mirror directly (the ONE source of truth; the
    // unit conversions and the value clamps live HERE -- the old
    // design routed through forty macro attributes whose ranges
    // and boundary conversions were invisible to the message
    // path's documentation; the jet's speed clamp lived as an
    // attribute range and cost a debugging session). addressing a
    // the slot CONFIGURATOR: the roster (count and types) is fixed at
    // instantiation by @exciters; this message owns the parameters,
    // the per-slot gates (active 0/1) and the trigger event. types are
    // not settable here (the old type branch and the auto-extend came
    // out with the roster-lock round)
    message<> ex_msg { this, "ex",
        "Configures one exciter by index: ex 1 is the first slot, and the roster itself is fixed at instantiation by <at>exciters</at>. Universal, on every type: ex index active 0 or 1 gates the slot's processing (0 silences it without touching its parameters, 1 restores it instantly); ex index pos x y places the contact (one value sets x, two set both); ex index width w is its spatial window (0 is a point). Type-specific parameters, one meaning per type. The contact exciters (bounce, hammer, gravstrike, disturb, disturb2, bow) take structure-relative drive units, like strike's amp -- the same numbers land at the same level on ANY structure: mass (relative to the structure at the contact; 5 is a mallet), stiff (relative felt hardness, thud to click), damp, stroke and dist (thousandths of the full swing), speed (the bow's loudness: the sustained amplitude is roughly speed times 2 pi), pressure (the bow's grip; 0 lifts it), and the trigger velocity is in the same drive units. The wind exciters keep physical units: mass grams for the reed and lips (0 selects the static reed), stiff the kPa closing pressure for the reed and the lip resonance in Hz for the lips, damp N s/m (the lips read it as a damping ratio), dist mm the jet's embouchure length, speed m/s, and pressure the kPa mouth pressure for reed and lips, the blowing drive for the jet. The one event: ex index trigger velocity fires a hammer or gravstrike once (bare trigger fires at velocity 1; inactive or muted slots refuse it with a console notice). Indices past the roster are an error (no adding or removing exciters), unrecognized messages are an error, and every value is clamped and unit-converted here identically however it arrives (message, dictionary, or dump recall). See the dump message to read the full state.",
        MIN_FUNCTION {
            if (args.size() < 2)
                return {};
            const long i = static_cast<long>(args[0]);
            if (i < 1 || i > static_cast<long>(k_ex_slots)) {
                cerr << "ex index " << i << " is out of range (1 to "
                     << k_ex_slots << ")" << endl;
                return {};
            }
            const size_t s = static_cast<size_t>(i) - 1;
            const auto what = static_cast<symbol>(args[1]);
            // the roster is FIXED: no auto-extend, no adding (the old
            // auto-extend created dead off slots and let the roster
            // drift from the box declaration)
            if (s >= m_ex_count) {
                cerr << "exciters: no slot " << i
                     << " (the list is set at instantiation: @exciters ...)"
                     << endl;
                return {};
            }
            ex_slot_t& m = m_ex_slot[s];
            // type-safe: convert only numeric atoms. a bare
            // static_cast<double>(args[2]) on a SYMBOL atom runs
            // atom_getfloat on it, which posts "bad number" to the
            // console for every symbol-valued argument -- including
            // the type message, whose third argument is ALWAYS a
            // symbol (found in the exciter calibration round: every
            // ex N type change posted a spurious error while
            // silently working)
            const auto numeric_arg = [](const atom& a, double dflt) {
                return (a.a_type == c74::max::A_FLOAT || a.a_type == c74::max::A_LONG)
                    ? static_cast<double>(a) : dflt;
            };
            const double v = args.size() > 2 ? numeric_arg(args[2], 0.0) : 0.0;
            auto clampv = [](double x, double lo, double hi) {
                return std::max(lo, std::min(hi, x));
            };
            if (what == symbol("active")) {
                // the per-slot GATE (0/1): deactivating silences the
                // slot's processing without touching its type,
                // parameters or state -- the slot simply leaves the
                // audio active list, so reactivating is instant
                if (args.size() < 3) {
                    cerr << "ex: active needs a value (0 or 1)" << endl;
                    return {};
                }
                m_ex_gate[s].store(v != 0.0, std::memory_order_relaxed);
            } else if (what == symbol("pos")) {
                if (args.size() > 2)
                    m.pos_x = clampv(static_cast<double>(args[2]), 0.0, 1.0);
                if (args.size() > 3)
                    m.pos_y = clampv(static_cast<double>(args[3]), 0.0, 1.0);
            } else if (what == symbol("width")) {
                m.width = clampv(v, 0.0, 1.0);
            } else if (what == symbol("mass")) {
                m.mass = clampv(v, 0.001, 10000.0) * 1.0e-3;   // g -> kg
            } else if (what == symbol("stiff")) {
                // TYPE-AWARE (the wind exciters reinterpret it):
                // kPa for the reed, Hz for the lips, N/mm -> N/m
                // for the contacts
                const double user = clampv(v, 0.01, 2000.0);
                m.stiff = user * (m.type == static_cast<int>(excite_type::reed)
                                      || m.type == static_cast<int>(excite_type::lips)
                                  ? 1.0 : 1.0e6);
            } else if (what == symbol("damp")) {
                m.damp = clampv(v, 0.0, 1000.0);
            } else if (what == symbol("stroke")) {
                m.stroke = clampv(v, 0.0, 500.0) * 1.0e-3;   // mm -> m
            } else if (what == symbol("dist")) {
                m.dist = clampv(v, 0.0, 500.0) * 1.0e-3;   // mm -> m
            } else if (what == symbol("speed")) {
                m.speed = clampv(v, 0.0, 100.0);
            } else if (what == symbol("pressure")) {
                m.pressure = clampv(v, 0.0, 100.0);
            } else if (what == symbol("trigger")) {
                // one-shots only (hammer, gravstrike). bare trigger
                // fires at 1 m/s -- the old bare fire launched the
                // object at 0 m/s and a gravityless hammer at rest
                // never moved: total silence (the exctest round)
                if (m.type != static_cast<int>(excite_type::hammer)
                    && m.type != static_cast<int>(excite_type::gravstrike)) {
                    cerr << "trigger ignored: ex " << i
                         << " is not a one-shot (hammer, gravstrike)" << endl;
                    return {};
                }
                if (m_ex_mute.load(std::memory_order_relaxed)) {
                    cerr << "trigger ignored: the exciters are muted (unmute first)"
                         << endl;
                    return {};
                }
                if (!m_ex_gate[s].load(std::memory_order_relaxed)) {
                    cerr << "trigger ignored: ex " << i << " is not active (ex "
                         << i << " active 1 first)" << endl;
                    return {};
                }
                m_ex_fire_vel[s] = args.size() > 2 ? v : 1.0;
                m_ex_fire_flag[s].store(1, std::memory_order_release);
            } else {
                // the catch-all: an unrecognized submessage is an
                // ERROR, never a silent no-op (ex 1 foo bar used to
                // fall through the chain without a word -- and the
                // removed type branch taught users that errors on
                // ex N type were cosmetic; unknown is unknown)
                cerr << "ex: unknown message \"" << std::string(what)
                     << "\" (pos, width, mass, stiff, damp, stroke, "
                        "dist, speed, pressure, active, trigger -- the "
                        "types live in @exciters)" << endl;
            }
            return {};
        }
    };

    // the dump: the COMPLETE state out the dumpout as self-recalling
    // messages, every line prefixed state so the patch can route the
    // dumpout's two traffics at one router ([route state dictionary]:
    // the state stream back into the inlet or into coll, the dict into
    // a dict object). the inlet accepts the prefix back (the state
    // message strips and re-dispatches), so relay recall works
    // through the router. the roster (types) is NOT here: it is fixed
    // at instantiation by the box declaration, so it is not
    // recallable -- the list's home is the object box and the output
    // dictionary (dumpdict). covers: the per-slot active gate (0/1)
    // and every ex parameter, the pickups, the signal inputs, and the
    // global attributes (touch, Mass object, transpose, gain,
    // strikepos)
    message<> dump { this, "dump",
        "Reports the complete state out the dumpout, every line prefixed with state: state ex i active 0/1, state ex i pos x y, state pickup i pos x y, state input i gain g, state touchpos x y, and so on. The prefix makes the dumpout routable: [route state dictionary] splits the state stream from dumpdict's dictionary line, and the inlet accepts the state prefix back, so relaying the dumpout through a router into the inlet recalls the state; route through coll to store it. Everything is in the relayable ex/pickup/input grammar or as attribute messages: every exciter's active gate (0/1) and ex parameters, every pickup's position and window, every input's position, window and gain trim, and the global attributes (touch, Mass, transpose, gain, strikepos). The exciters themselves (types, count) are fixed at instantiation and are not part of the dump -- they live in the object box and in the output dictionary (dumpdict).",
        MIN_FUNCTION {
            const size_t n = m_ex_count;
            for (size_t s = 0; s < n; ++s) {
                const ex_slot_t& m = m_ex_slot[s];
                const long idx = static_cast<long>(s) + 1;
                const bool windish = m.type == static_cast<int>(excite_type::reed)
                                  || m.type == static_cast<int>(excite_type::lips);
                auto send_line = [&](atoms line) {
                    line.insert(line.begin(),
                        { atom("state"), atom("ex"), atom(idx) });
                    m_dumpout->send(line);
                };
                send_line({ atom("active"),
                            atom(m_ex_gate[s].load(std::memory_order_relaxed)
                                     ? 1.0 : 0.0) });
                send_line({ atom("pos"), atom(m.pos_x), atom(m.pos_y) });
                send_line({ atom("width"), atom(m.width) });
                send_line({ atom("mass"), atom(m.mass * 1.0e3) });          // kg -> g
                send_line({ atom("stiff"),
                            atom(windish ? m.stiff : m.stiff * 1.0e-6) });  // N/m -> N/mm
                send_line({ atom("damp"), atom(m.damp) });
                send_line({ atom("stroke"), atom(m.stroke * 1.0e3) });     // m -> mm
                send_line({ atom("dist"), atom(m.dist * 1.0e3) });         // m -> mm
                send_line({ atom("speed"), atom(m.speed) });
                send_line({ atom("pressure"), atom(m.pressure) });
            }
            // the pickups (position + window; the count is fixed at
            // instantiation, so it is not dumped -- the patch's own
            // argument is the recall)
            for (size_t p = 0; p < m_n_pickups; ++p) {
                const long idx = static_cast<long>(p) + 1;
                m_dumpout->send({ atom("state"), atom("pickup"), atom(idx),
                                  atom("pos"), atom(m_pick_x[p]), atom(m_pick_y[p]) });
                m_dumpout->send({ atom("state"), atom("pickup"), atom(idx),
                                  atom("width"), atom(m_pick_w[p]) });
                m_dumpout->send({ atom("state"), atom("pickup"), atom(idx),
                                  atom("gain"), atom(m_pick_user[p]) });
            }
            // the signal inputs (same: the count is the second
            // instantiation argument)
            for (size_t j = 0; j < m_n_inputs; ++j) {
                const long idx = static_cast<long>(j) + 1;
                m_dumpout->send({ atom("state"), atom("input"), atom(idx),
                                  atom("pos"), atom(m_input_x[j]), atom(m_input_y[j]) });
                m_dumpout->send({ atom("state"), atom("input"), atom(idx),
                                  atom("width"), atom(m_input_w[j]) });
                m_dumpout->send({ atom("state"), atom("input"), atom(idx),
                                  atom("gain"), atom(m_input_g[j]) });
            }
            // the globals, as their attribute messages (each is
            // settable by message -- relay restores them)
            m_dumpout->send({ atom("state"), atom("touchpos"),
                              atom(m_touch_x), atom(m_touch_y) });
            m_dumpout->send({ atom("state"), atom("touchdepth"),
                              atom(static_cast<double>(touchdepth)) });
            m_dumpout->send({ atom("state"), atom("touchwidth"),
                              atom(static_cast<double>(touchwidth)) });
            m_dumpout->send({ atom("state"), atom("masspos"),
                              atom(m_massobj_x), atom(m_massobj_y) });
            m_dumpout->send({ atom("state"), atom("mass"),
                              atom(static_cast<double>(mass)) });
            m_dumpout->send({ atom("state"), atom("masswidth"),
                              atom(static_cast<double>(masswidth)) });
            m_dumpout->send({ atom("state"), atom("transpose"),
                              atom(static_cast<double>(transpose)) });
            m_dumpout->send({ atom("state"), atom("gain"),
                              atom(static_cast<double>(gain)) });
            m_dumpout->send({ atom("state"), atom("strikepos"),
                              atom(m_strike_x), atom(m_strike_y) });
            m_dumpout->send({ atom("state"), atom("pluckpos"),
                              atom(m_pluck_x), atom(m_pluck_y) });
            return {};
        }
    };

    // the dump lines' prefix, accepted back: strips "state" and
    // re-dispatches the rest through the same message machinery the
    // dictionary front-end uses, so every clamp and unit conversion
    // applies identically however the line arrives (bare message,
    // relayed dump line, or coll recall)
    message<> state_msg { this, "state",
        "Accepts a dump line back: state ex 2 active 1 behaves exactly like ex 2 active 1 sent to the inlet. The dump message prefixes every line with state so [route state dictionary] can split the dumpout's state stream from the dict; relay the state outlet back into the inlet to recall the state.",
        MIN_FUNCTION {
            if (args.empty())
                return {};
            const symbol what = static_cast<symbol>(args[0]);
            atoms rest(args.begin() + 1, args.end());
            try_call(std::string(what), rest);
            return {};
        }
    };

    // --- the dictionary interface: the COMPLETE state as one data
    // structure (the machine counterpart of the dump message
    // stream). the handlers are a pure FRONT-END: every entry
    // routes into the same ex/pickup/input message machinery and
    // the attribute setters, so the unit clamps and conversions
    // are identical to the message grammar -- a dict can never
    // bypass a clamp or reinterpret a unit. sections are
    // optional: a dict with only "inputs" sets only the inputs,
    // so a base instrument dict and a small override dict can be
    // merged upstream (dict.join) or sent separately
    void apply_state_dict(max::t_dictionary* d)
    {
        if (!d)
            return;
        max::t_dictionary* sub = nullptr;

        // read the atoms stored under a key of a (nested) dict
        auto get_atoms = [](max::t_dictionary* dd, const char* key, atoms& out) {
            long ac = 0;
            max::t_atom* av = nullptr;
            if (max::dictionary_getatoms(dd, max::gensym(key), &ac, &av)
                    == c74::max::MAX_ERR_NONE) {
                out.clear();
                for (long r = 0; r < ac; ++r) {
                    atom a;
                    a = av[r];
                    out.push_back(a);
                }
                return true;
            }
            return false;
        };

        // THE EXCITERS LIST: the dict's identity card. the roster is
        // fixed at instantiation, so a dict applies only to the
        // object it was made for: the list must be present and match
        // exactly (count and types, in order). anything else refuses
        // the WHOLE dict -- nothing at all is configured
        {
            atoms listv;
            const bool have = get_atoms(d, "exciters", listv);
            bool match = have && listv.size() == m_ex_count;
            if (match) {
                for (size_t s2 = 0; s2 < m_ex_count; ++s2) {
                    const atom& a = listv[s2];
                    const symbol want = a.a_type == c74::max::A_SYM
                        ? static_cast<symbol>(a) : symbol("");
                    if (want != symbol(ex_type_name(m_ex_slot[s2].type))) {
                        match = false;
                        break;
                    }
                }
            }
            if (!have || !match) {
                atoms mine;
                exciters_as_atoms(mine);
                std::ostringstream msg;
                msg << "dictionary rejected: ";
                if (!have)
                    msg << "no exciters list";
                else {
                    msg << "exciters (";
                    for (const auto& a : listv)
                        msg << " " << (a.a_type == c74::max::A_SYM
                                            ? std::string(static_cast<symbol>(a))
                                            : "?");
                    msg << " )";
                }
                msg << (have ? " do not match this object's"
                             : " (required); this object's")
                    << " exciters (";
                for (const auto& a : mine)
                    msg << " " << std::string(static_cast<symbol>(a));
                msg << " )";
                cerr << msg.str() << endl;
                return;
            }
        }

        // "ex": AUTHORITATIVE over the PARAMETERS (the roster itself
        // is untouched -- the exciters validation above guarantees
        // the match). every existing slot resets to its type's birth
        // defaults with its gate on, then the entries apply (the dict
        // is the state: a slot the dict does not mention ends at its
        // birth state, not its previous state)
        if (max::dictionary_getdictionary(d, max::gensym("ex"),
                                          reinterpret_cast<max::t_object**>(&sub))
                == c74::max::MAX_ERR_NONE && sub) {
            for (size_t s2 = 0; s2 < m_ex_count; ++s2) {
                m_ex_slot[s2] = birth_defaults(m_ex_slot[s2].type);
                m_ex_gate[s2].store(true, std::memory_order_relaxed);
            }
            long n = 0;
            max::t_symbol** keys = nullptr;
            if (max::dictionary_getkeys_ordered(sub, &n, &keys)
                    == c74::max::MAX_ERR_NONE) {
                // min::symbol has no std::hash, so a plain array
                // with std::find (called at main-thread message rate
                // -- linear is fine). trigger is deliberately absent:
                // events are not state (the dump is state-only too).
                // "type" is deliberately absent too: types are not
                // parameters (they live in the exciters list, the
                // identity card above), so a type entry lands in the
                // unknown-parameter error below -- it does not
                // understand it, the same as any other bad key
                static const symbol ex_params[] {
                    symbol("pos"), symbol("width"), symbol("mass"),
                    symbol("stiff"), symbol("damp"), symbol("stroke"),
                    symbol("dist"), symbol("speed"), symbol("pressure"),
                    symbol("active")
                };
                for (long k = 0; k < n; ++k) {
                    const long idx = std::atol(keys[k]->s_name);
                    max::t_dictionary* slot = nullptr;
                    if (idx < 1 || static_cast<size_t>(idx) > m_ex_count
                        || max::dictionary_getdictionary(sub, keys[k],
                                reinterpret_cast<max::t_object**>(&slot))
                               != c74::max::MAX_ERR_NONE || !slot) {
                        cerr << "dictionary: bad ex index \"" << keys[k]->s_name
                             << "\" (1 to " << m_ex_count << ")" << endl;
                        continue;
                    }
                    long np = 0;
                    max::t_symbol** pk = nullptr;
                    if (max::dictionary_getkeys_ordered(slot, &np, &pk)
                            == c74::max::MAX_ERR_NONE) {
                        for (long q = 0; q < np; ++q) {
                            const symbol pname = pk[q];
                            if (std::find(std::begin(ex_params), std::end(ex_params),
                                          pname) == std::end(ex_params)) {
                                cerr << "dictionary: unknown ex parameter \""
                                     << std::string(pname) << "\"" << endl;
                                continue;
                            }
                            atoms vals;
                            if (!get_atoms(slot, pk[q]->s_name, vals))
                                continue;
                            atoms a { atom(idx), atom(pname) };
                            a.insert(a.end(), vals.begin(), vals.end());
                            try_call("ex", a);
                        }
                        max::dictionary_freekeys(slot, np, pk);
                    }
                }
                max::dictionary_freekeys(sub, n, keys);
            }
        }

        // "pickups" / "inputs": the counts are fixed at
        // instantiation (the dict cannot add inlets/outlets), so
        // out-of-range indices are rejected by the routers
        for (const auto& sect : { std::make_pair("pickups", "pickup"),
                                  std::make_pair("inputs", "input") }) {
            if (max::dictionary_getdictionary(d, max::gensym(sect.first),
                                              reinterpret_cast<max::t_object**>(&sub))
                    != c74::max::MAX_ERR_NONE || !sub)
                continue;
            long n = 0;
            max::t_symbol** keys = nullptr;
            if (max::dictionary_getkeys_ordered(sub, &n, &keys)
                    != c74::max::MAX_ERR_NONE)
                continue;
            for (long k = 0; k < n; ++k) {
                max::t_dictionary* slot = nullptr;
                if (max::dictionary_getdictionary(sub, keys[k],
                        reinterpret_cast<max::t_object**>(&slot))
                        != c74::max::MAX_ERR_NONE || !slot)
                    continue;
                atoms vals;
                if (get_atoms(slot, "pos", vals)) {
                    atoms a { atom(std::atof(keys[k]->s_name)), atom("pos") };
                    a.insert(a.end(), vals.begin(), vals.end());
                    try_call(sect.second, a);
                }
                if (get_atoms(slot, "width", vals)) {
                    atoms a { atom(std::atof(keys[k]->s_name)), atom("width"),
                              vals[0] };
                    try_call(sect.second, a);
                }
                // both take a gain: the inputs' drive trim and the
                // pickups' output trim
                if (get_atoms(slot, "gain", vals)) {
                    atoms a { atom(std::atof(keys[k]->s_name)), atom("gain"),
                              vals[0] };
                    try_call(sect.second, a);
                }
            }
            max::dictionary_freekeys(sub, n, keys);
        }

        // "globals": each key is one of the attribute names (the
        // same names the dump emits) -- the attribute's own setter
        // runs (the range clamps and any conversions live there)
        if (max::dictionary_getdictionary(d, max::gensym("globals"),
                                          reinterpret_cast<max::t_object**>(&sub))
                == c74::max::MAX_ERR_NONE && sub) {
            long n = 0;
            max::t_symbol** keys = nullptr;
            if (max::dictionary_getkeys_ordered(sub, &n, &keys)
                    == c74::max::MAX_ERR_NONE) {
                for (long k = 0; k < n; ++k) {
                    auto found = attributes().find(keys[k]->s_name);
                    if (found == attributes().end()) {
                        cerr << "dictionary: unknown global \""
                             << keys[k]->s_name << "\"" << endl;
                        continue;
                    }
                    atoms vals;
                    if (get_atoms(sub, keys[k]->s_name, vals))
                        found->second->set(vals);
                }
                max::dictionary_freekeys(sub, n, keys);
            }
        }
    }

    // the dictionary arrives as a dict ATOM (a [dict] object's
    // outlet connects straight in); the "dict <name>" form is the
    // same lookup by registered name for message-box convenience
    message<> dictionary_msg { this, "dictionary",
        "Sets the complete state from a dictionary (feed it a dict object's outlet, or route from a registered dictionary with the dict message). The dictionary must carry the exciters list (dumpdict always emits it) and it must match this object's exciters exactly -- a different list, or no list, refuses the whole dictionary and nothing is configured. Sections are optional: ex (authoritative over the parameters -- every slot resets to its type's defaults, then the entries apply: pos, width, mass, stiff, damp, stroke, dist, speed, pressure, active), pickups and inputs (by index: pos x y, width w, gain g), and globals (the attribute names: touchpos, touchdepth, touchwidth, masspos, mass, masswidth, transpose, gain, strikepos, pluckpos). Every entry routes through the same clamps and unit conversions as the ex/pickup/input messages.",
        MIN_FUNCTION {
            if (args.empty())
                return {};
            const auto raw = const_cast<max::t_atom*>(
                static_cast<const max::t_atom*>(&args[0]));
            if (max::atomisdictionary(raw)) {
                // borrowed for the duration of the call -- the
                // sender holds its reference through the message
                auto inst = static_cast<max::t_dictionary*>(max::atom_getobj(raw));
                apply_state_dict(inst);
            } else {
                const auto nm = static_cast<symbol>(args[0]);
                auto inst = max::dictobj_findregistered_retain(nm);
                if (!inst) {
                    cerr << "dictionary: no dictionary named \""
                         << std::string(nm) << "\" is registered" << endl;
                    return {};
                }
                apply_state_dict(inst);
                max::dictobj_release(inst);
            }
            return {};
        }
    };

    message<> dict_msg { this, "dict",
        "Sets the complete state from a NAMED dictionary: the name looks up a registered dictionary (a dict object created with a name argument) and applies it -- the same schema as the dictionary message.",
        MIN_FUNCTION {
            if (args.empty())
                return {};
            const auto nm = static_cast<symbol>(args[0]);
            auto inst = max::dictobj_findregistered_retain(nm);
            if (!inst) {
                cerr << "dict: no dictionary named \""
                     << std::string(nm) << "\" is registered" << endl;
                return {};
            }
            apply_state_dict(inst);
            max::dictobj_release(inst);
            return {};
        }
    };

    // dumpdict: the dump's mirror -- the COMPLETE state as ONE
    // dictionary out the dumpout. the message is "dictionary" plus
    // the dict's REGISTERED NAME (a symbol) -- that is the
    // documented Max convention (the dict vignette: "the word
    // dictionary followed by the name of a dictionary"; the same
    // jit_matrix pattern this package already mirrors). the first
    // version sent the dict as a raw A_OBJ ATOM and [dict] did
    // not parse it ("not a valid dictionary" in Max). the dict is
    // registered under a per-object name, so a named dict object
    // in the patcher can also refer to it directly, and the
    // INBOUND dictionary message still accepts BOTH forms (the
    // atom from min-devkit-style senders, the name from every Max
    // dict object's outlet)
    message<> dumpdict_msg { this, "dumpdict",
        "Reports the complete state out the dumpout as one dictionary, sent as the message dictionary followed by its registered name (catch it with a dict object, store it, morph it, write it to a file). The dictionary carries the exciters list -- the roster's identity card -- plus every exciter's parameters and gate, the pickups, the inputs and the globals. The schema is the same one the dictionary message accepts, so the round trip works: dumpdict into a dict object, then send that dict back (the exciters list is validated on the way in).",
        MIN_FUNCTION {
            std::ostringstream nm;
            nm << "mlmat_modal_state_" << std::hex
               << reinterpret_cast<std::uintptr_t>(static_cast<void*>(this));
            max::t_symbol* name = max::gensym(nm.str().c_str());
            bool existed = false;
            auto inst = max::dictobj_findregistered_retain(name);
            if (inst)
                existed = true;
            else {
                inst = max::dictionary_new();
                inst = max::dictobj_register(inst, &name);
                // the registry holds the reference; we do not free
            }
            max::dictionary_clear(inst);

            auto append = [](max::t_dictionary* dd, const char* key,
                             const atoms& vals) {
                max::dictionary_appendatoms(dd, max::gensym(key),
                    static_cast<long>(vals.size()),
                    const_cast<max::t_atom*>(
                        static_cast<const max::t_atom*>(vals.data())));
            };
            auto append_sub = [](max::t_dictionary* dd, const char* key,
                                 max::t_dictionary* val) {
                max::dictionary_appenddictionary(dd, max::gensym(key),
                                                reinterpret_cast<max::t_object*>(val));
            };

            // the exciters: the ROSTER as the dict's identity card
            // (dumpdict always emits it; the dictionary message
            // requires the exact match or refuses everything)
            atoms roster;
            exciters_as_atoms(roster);
            append(inst, "exciters", roster);

            // ex: the per-slot parameters and gates (the types are
            // above, in the identity card -- they are not per-slot
            // entries, they are not settable)
            max::t_dictionary* exd = max::dictionary_new();
            for (size_t s = 0; s < m_ex_count; ++s) {
                const ex_slot_t& m = m_ex_slot[s];
                const bool windish = m.type == static_cast<int>(excite_type::reed)
                                  || m.type == static_cast<int>(excite_type::lips);
                max::t_dictionary* sd = max::dictionary_new();
                append(sd, "pos", { atom(m.pos_x), atom(m.pos_y) });
                append(sd, "width", { atom(m.width) });
                append(sd, "mass", { atom(m.mass * 1.0e3) });      // kg -> g
                append(sd, "stiff",
                       { atom(windish ? m.stiff : m.stiff * 1.0e-6) });
                append(sd, "damp", { atom(m.damp) });
                append(sd, "stroke", { atom(m.stroke * 1.0e3) });  // m -> mm
                append(sd, "dist", { atom(m.dist * 1.0e3) });       // m -> mm
                append(sd, "speed", { atom(m.speed) });
                append(sd, "pressure", { atom(m.pressure) });
                append(sd, "active",
                       { atom(m_ex_gate[s].load(std::memory_order_relaxed)
                                  ? 1.0 : 0.0) });
                char key[8];
                std::snprintf(key, sizeof(key), "%zu", s + 1);
                append_sub(exd, key, sd);
            }
            append_sub(inst, "ex", exd);

            // pickups
            max::t_dictionary* pkd = max::dictionary_new();
            for (size_t p = 0; p < m_n_pickups; ++p) {
                max::t_dictionary* sd = max::dictionary_new();
                append(sd, "pos", { atom(m_pick_x[p]), atom(m_pick_y[p]) });
                append(sd, "width", { atom(m_pick_w[p]) });
                append(sd, "gain", { atom(m_pick_user[p]) });
                char key[8];
                std::snprintf(key, sizeof(key), "%zu", p + 1);
                append_sub(pkd, key, sd);
            }
            append_sub(inst, "pickups", pkd);

            // inputs
            max::t_dictionary* ind = max::dictionary_new();
            for (size_t j = 0; j < m_n_inputs; ++j) {
                max::t_dictionary* sd = max::dictionary_new();
                append(sd, "pos", { atom(m_input_x[j]), atom(m_input_y[j]) });
                append(sd, "width", { atom(m_input_w[j]) });
                append(sd, "gain", { atom(m_input_g[j]) });
                char key[8];
                std::snprintf(key, sizeof(key), "%zu", j + 1);
                append_sub(ind, key, sd);
            }
            append_sub(inst, "inputs", ind);

            // globals
            max::t_dictionary* gd = max::dictionary_new();
            append(gd, "touchpos", { atom(m_touch_x), atom(m_touch_y) });
            append(gd, "touchdepth", { atom(static_cast<double>(touchdepth)) });
            append(gd, "touchwidth", { atom(static_cast<double>(touchwidth)) });
            append(gd, "masspos", { atom(m_massobj_x), atom(m_massobj_y) });
            append(gd, "mass", { atom(static_cast<double>(mass)) });
            append(gd, "masswidth", { atom(static_cast<double>(masswidth)) });
            append(gd, "transpose", { atom(static_cast<double>(transpose)) });
            append(gd, "gain", { atom(static_cast<double>(gain)) });
            append(gd, "strikepos", { atom(m_strike_x), atom(m_strike_y) });
            append(gd, "pluckpos", { atom(m_pluck_x), atom(m_pluck_y) });
            append_sub(inst, "globals", gd);

            m_dumpout->send({ atom("dictionary"), atom(symbol(name)) });
            if (existed)
                max::dictobj_release(inst);   // drop our retain
            return {};
        }
    };


    // --- the audio processing ---
    void operator()(audio_bundle input, audio_bundle output)
    {
        const long vecsize = input.frame_count();
        const double sr = samplerate();
        const double T = 1.0 / sr;

        if (output.channel_count() < 1)
            return;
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
            for (long p = 0; p < output.channel_count(); ++p) {
                sample* const ch = output.samples(p);
                std::fill(ch, ch + vecsize, static_cast<sample>(0.0));
            }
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
            for (size_t p = 0; p < m_n_pickups; ++p)
                m_last_pick_x[p] = -1.0;
            // the input gains ride the data flip too: a recompute
            // against the EMPTY grid leaves them zero-length, and
            // without this reset the positions never "change" again,
            // so the per-sample read m_input_gain_ptr[j][k] runs off a
            // null/empty pointer the moment real modes arrive (the
            // exact structure the pickup reset above already embodies
            // -- this insert originally omitted it and crashed at
            // audio-on)
            for (size_t j = 0; j < m_n_inputs; ++j) {
                m_input_last_x[j] = -1.0;
                m_input_last_y[j] = -1.0;
                m_input_last_w[j] = -1.0;
                m_input_last_g[j] = -1.0;
            }
            m_ex_refresh_all = true;  // every slot's gains and eff_mass
                                      // ride the data AND the perturbed
                                      // modal masses
        }

        // excitation/pickup gains from the mode shapes: recompute when
        // the position mirrors or widths changed
        if (m_strike_x != m_last_strike || m_strike_y != m_last_strike_y) {
            m_last_strike = m_strike_x;
            m_last_strike_y = m_strike_y;
            shape_gains_point(grid_of(D), m_last_strike, m_last_strike_y, m_strike_gain);
        }
        // pickup gains from the mode shapes: recompute when any
        // pickup's position or width changed (the pickup message
        // writes the mirrors; the attributes are gone)
        for (size_t p = 0; p < m_n_pickups; ++p) {
            if (m_pick_x[p] != m_last_pick_x[p] || m_pick_y[p] != m_last_pick_y[p]
                || m_pick_w[p] != m_last_pick_w[p]) {
                m_last_pick_x[p] = m_pick_x[p];
                m_last_pick_y[p] = m_pick_y[p];
                m_last_pick_w[p] = m_pick_w[p];
                shape_gains_windowed(grid_of(D), m_last_pick_x[p], m_last_pick_y[p],
                                      m_last_pick_w[p], m_pick_gain[p]);
            }
        }
        // the signal-input gains: the same recompute-on-change
        // pattern as the pickups (each input drives at its own
        // position, optionally windowed; width 0 is the point
        // interaction). the per-input TRIM folds in here, so the
        // gain vector is the input's complete drive gain (the
        // drivable check reads it too: gain 0 silences the input).
        // the data-flip reset above forces these to recompute on
        // every matrix arrival, so the gain vectors are always sized
        // to the CURRENT mode count before the audio loop reads them
        for (size_t j = 0; j < m_n_inputs; ++j) {
            if (m_input_x[j] != m_input_last_x[j] || m_input_y[j] != m_input_last_y[j]
                || m_input_w[j] != m_input_last_w[j] || m_input_g[j] != m_input_last_g[j]) {
                m_input_last_x[j] = m_input_x[j];
                m_input_last_y[j] = m_input_y[j];
                m_input_last_w[j] = m_input_w[j];
                m_input_last_g[j] = m_input_g[j];
                shape_gains_windowed(grid_of(D), m_input_last_x[j], m_input_last_y[j],
                                      m_input_last_w[j], m_input_gain[j]);
                if (m_input_last_g[j] != 1.0) {
                    double* const gptr = m_input_gain[j].data();
                    const size_t gm = m_input_gain[j].size();
                    for (size_t k = 0; k < gm; ++k)
                        gptr[k] *= m_input_last_g[j];
                }
            }
        }

        // the contact-object SLOTS: every slot's mirror is refreshed
        // from its ex<N>* attribute family each vector (the scalars
        // are read here at the vector boundary -- the same
        // benign-race pattern as touchdepth -- and the human units
        // convert to SI here: grams, N/mm and mm at the boundary, kg
        // / N/m / m in the engine). the type/position setters write
        // the remaining mirror fields directly. every slot compares
        // its mirror against the last-BUILT copy and rebuilds
        // (coupling gains windowed over the felt face + the
        // structure's effective mass at the contact, 1 / sum(sg^2 /
        // M_k) over the ACTIVE modes -- the loaded modal masses, so
        // a Mass object near the contact stiffens it correctly)
        {

            m_ex_active_list.clear();
            const size_t ex_n = m_ex_count;   // read once (the audio's view)
            for (size_t s = 0; s < ex_n; ++s) {
                const ex_slot_t& m = m_ex_slot[s];
                if (m_ex_refresh_all || ex_slot_changed(m, m_ex_built[s])) {
                    m_ex_built[s] = m;
                    m_ex_params[s].type = static_cast<excite_type>(m.type);
                    m_ex_params[s].width = m.width;
                    m_ex_fgain[s] = 1.0;   // the wind exciters stay physical
                    m_ex_vscale[s] = 1.0;  // (round C owns their pinning)
                    const bool contact
                        = m.type == static_cast<int>(excite_type::bounce)
                          || m.type == static_cast<int>(excite_type::hammer)
                          || m.type == static_cast<int>(excite_type::gravstrike)
                          || m.type == static_cast<int>(excite_type::disturb)
                          || m.type == static_cast<int>(excite_type::disturb2)
                          || m.type == static_cast<int>(excite_type::bow);
                    if (m.type != static_cast<int>(excite_type::off)) {
                        shape_gains_windowed(grid_of(D), m.pos_x, m.pos_y,
                                              m.width, m_ex_gain[s]);
                        double inv = 0.0;
                        for (size_t k = 0; k < D.n_modes; ++k) {
                            if (!m_mode_active[k])
                                continue;
                            const double g = m_ex_gain[s][k];
                            const double mk = k < m_mode_mass.size() ? m_mode_mass[k] : 1.0;
                            if (mk > 0.0)
                                inv += g * g / mk;
                        }
                        const double eff = inv > 0.0 ? 1.0 / inv : 1.0;
                        if (contact) {
                            // THE DRIVE VIEW (round B): the contact
                            // exciters run in structure-relative DRIVE
                            // UNITS -- see shared/mlmat_modal_drive.hpp.
                            // the engine stays physical SI; this view
                            // is a coherent unit mapping (reads in bank
                            // units, the force scaled by fgain at
                            // injection, parameters converted through
                            // per-slot references derived from the
                            // bank), so the loop physics is EXACT and
                            // only the overall size changes: defaults
                            // land at the same level on EVERY
                            // structure. the wind exciters (below) keep
                            // their physical parameters and their
                            // d_scale loop calibration untouched
                            const drive_view_t dv = drive_contact_view(
                                D.n_modes, m_ex_gain[s].data(), m_omega.data(),
                                m_sigma.data(), m_mode_mass.data(),
                                m_mode_active.data());
                            m_ex_fgain[s] = dv.valid ? dv.fgain : 0.0;
                            m_ex_vscale[s] = dv.vscale;
                            // the mirror carries the USER units (the
                            // ex router's stored values: grams, N/mm,
                            // unitless speed/pressure); the converters
                            // map them through the view. stroke and
                            // dist are already the user's mm -> drive
                            // thousandths (the bank unit IS the drive
                            // length unit -- no conversion needed)
                            if (dv.valid) {
                                m_ex_params[s].mass = drive_mass(m.mass * 1.0e3, dv);
                                m_ex_params[s].stiff
                                    = drive_stiff(m.stiff * 1.0e-6, dv);
                                m_ex_params[s].damp = drive_damp(m.damp, dv);
                                m_ex_params[s].stroke = m.stroke;
                                m_ex_params[s].distance = m.dist;
                                m_ex_params[s].speed = drive_speed(m.speed, dv);
                                m_ex_params[s].pressure
                                    = drive_pressure(m.pressure, dv);
                                m_ex_params[s].gravity = drive_gravity(dv);
                                m_ex_params[s].slip_speed = drive_slip(dv);
                                // the RESOLUTION-CAP effective mass: the
                                // per-sample interaction mass the contact
                                // sees, which is the bank's true effective
                                // mass DIVIDED by the force gain (the
                                // injection multiplies the force, so the
                                // structure feels fgain times lighter to
                                // the contact). dv.m_eff (the resonant
                                // mass) stays the parameter-reference --
                                // using it here let the tube's huge fgain
                                // void the caps and the barriers run away
                                // to 7.6e7 (the interaction round, first
                                // harness run)
                                m_ex_params[s].eff_mass = eff / dv.fgain;
                                m_ex_params[s].d_scale = 1.0;   // unused by contacts
                            } else {
                                // a node of every mode: the slot can
                                // never be driven or heard; inert
                                // (fgain 0) rather than a divide-by-
                                // zero reference
                                m_ex_params[s].mass = 1.0;
                                m_ex_params[s].stiff = 1.0;
                                m_ex_params[s].damp = 0.0;
                                m_ex_params[s].stroke = 0.0;
                                m_ex_params[s].distance = 0.0;
                                m_ex_params[s].speed = 0.0;
                                m_ex_params[s].pressure = 0.0;
                                m_ex_params[s].eff_mass = 1.0;
                                m_ex_params[s].d_scale = 0.0;
                            }
                        } else {
                            // the wind exciters (reed, lips, jet):
                            // physical SI parameters, the real
                            // effective mass, and the d_scale loop
                            // calibration -- exactly as before round B
                            m_ex_params[s].mass = m.mass;
                            m_ex_params[s].stiff = m.stiff;
                            m_ex_params[s].damp = m.damp;
                            m_ex_params[s].stroke = m.stroke;
                            m_ex_params[s].distance = m.dist;
                            m_ex_params[s].speed = m.speed;
                            m_ex_params[s].pressure = m.pressure;
                            m_ex_params[s].eff_mass = eff;
                            // the REED's pressure calibration (d_scale):
                            // with the volume-acceleration injection
                            // (the flow enters the modes as its per-sample
                            // increment -- see the reed case), the loop
                            // gain at the reference impedance G is
                            // slope * d_scale * G, so d_scale =
                            // 2 L sqrt(stiff) / G sets the loop margin L
                            // at the reference. THE REFERENCE: the
                            // decompose's calib constant when present
                            // (the calib message: the loss-free f1's
                            // impedance -- the instrument constant; the
                            // sigma-M product is fingering-independent),
                            // otherwise this bank's intrinsic peak
                            // impedance at an antinode (the uncalibrated
                            // fallback; published shapes are max-abs
                            // normalized, so it is position-independent
                            // and the reed's margin at its position is
                            // L * sg^2). the per-flip recalibration trap:
                            // a per-bank reference renormalizes the
                            // inter-mode gain differences away -- no
                            // damping-based register mechanism can push
                            // the fundamental below the next mode when
                            // the calibration chases whichever mode is
                            // hottest (found across the whole
                            // register-key saga). L = 5: the speech
                            // threshold lands at ~0.375 stiff, the
                            // playing frequency sits exactly on the
                            // resonant mode, the read physically sized
                            double gpeak = 0.0;
                            for (size_t k = 0; k < D.n_modes; ++k) {
                                if (!m_mode_active[k])
                                    continue;
                                const double mk = k < m_mode_mass.size()
                                    ? m_mode_mass[k] : 1.0;
                                const double sk = k < D.sigmas.size() ? D.sigmas[k] : 0.0;
                                if (mk > 0.0 && sk > 0.0)
                                    gpeak = std::max(gpeak, 1.0 / (2.0 * sk * mk));
                            }
                            if (m_reed_calib > 0.0)
                                gpeak = m_reed_calib;   // the instrument constant
                            // the mirror's stiff carries the TYPE's SI
                            // semantics (the type-aware boundary
                            // conversion): kPa closing pressure for the
                            // reed -- exactly what the engine takes
                            const double stiff_kpa = std::max(m.stiff, 1e-9);
                            // TYPE-AWARE: the reed's flow slope depends
                            // on its closing pressure (0.5/sqrt(stiff)
                            // at mid-playing -- stiff in kPa); the lips
                            // and jet have fixed engine-convention flow
                            // gains (the lips' canonical aperture, the
                            // jet's calibrated 0.177), so their
                            // reference is the fixed constant 8 -- the
                            // same scale the headless envelopes were
                            // tuned against (the lips' stiff is its
                            // FREQUENCY in Hz and must NOT enter here)
                            if (gpeak > 0.0) {
                                if (m.type == static_cast<int>(excite_type::reed))
                                    m_ex_params[s].d_scale =
                                        2.0 * 5.0 * std::sqrt(stiff_kpa) / gpeak;
                                else
                                    m_ex_params[s].d_scale =
                                        2.0 * 5.0 * std::sqrt(8.0) / gpeak;
                            } else {
                                m_ex_params[s].d_scale = 0.0;
                            }
                            // ROUND C: the amplitude pin -- the wind
                            // exciters' sustained LEVEL, per
                            // structure. the read gain (d_scale) and
                            // the injection gain (fgain) SPLIT so
                            // their product (the loop gain -- L=5,
                            // the register-key mechanism's anchor)
                            // is held EXACTLY: the pin moves only the
                            // amplitude, never the speech threshold
                            // or the inter-mode gains (the old
                            // runaway -- the plate's +103 -- was the
                            // inherited-5g dynamic reed, already dead
                            // at static birth). the oscillation
                            // saturates when the read swings to the
                            // type's saturation scale (the reed's
                            // closing pressure, the lips' mouth
                            // pressure, the jet's drive), so
                            // |d| ~ sat / d_scale, and the pickup
                            // output ~ |d| times the oscillation's
                            // pickup coupling (sg_pick / sg_contact
                            // at the mode it rings). the pin sets
                            // d_scale so that output lands at the
                            // strike reference, and fgain carries the
                            // loop correction
                            if (m_ex_params[s].d_scale > 0.0) {
                                // the mode the reed actually rings:
                                // the strongest loop mode at ITS
                                // position (the reed's loop rides
                                // sg^2 / (2 sigma M) -- the
                                // volume-acceleration convention; an
                                // earlier draft carried the contact
                                // admittance's 1/omega, which
                                // over-weights the lowest mode)
                                size_t kstar = 0;
                                double best = 0.0;
                                for (size_t k = 0; k < D.n_modes; ++k) {
                                    if (!m_mode_active[k])
                                        continue;
                                    const double mk = k < m_mode_mass.size()
                                        ? m_mode_mass[k] : 1.0;
                                    const double sk = k < m_sigma.size()
                                        ? m_sigma[k] : 0.0;
                                    const double gc = m_ex_gain[s][k];
                                    if (mk > 0.0 && sk > 0.0) {
                                        const double loop = gc * gc / (2.0 * sk * mk);
                                        if (loop > best) {
                                            best = loop;
                                            kstar = k;
                                        }
                                    }
                                }
                                // the oscillation's pickup coupling,
                                // at the LOUDEST pickup (the strike
                                // normalization's convention). BOTH
                                // gains take the ABSOLUTE value: the
                                // shapes are SIGNED, and a signed
                                // C_out flips d_scale negative --
                                // the reed's static characteristic
                                // then drives it shut (the string's
                                // f1 at pos 0.3 is -0.83; the
                                // tube/membrane happened positive,
                                // which is why only they spoke --
                                // found by the reed hunt scratch)
                                double c_out = 0.0;
                                const double sg_star = std::abs(m_ex_gain[s][kstar]);
                                for (size_t p = 0; p < m_n_pickups; ++p) {
                                    if (p >= m_pick_gain.size()
                                        || m_pick_gain[p].size() <= kstar)
                                        continue;
                                    const double cp = std::abs(m_pick_gain[p][kstar])
                                        / std::max(sg_star, 1.0e-12);
                                    c_out = std::max(c_out, cp);
                                }
                                // the saturation scale, per type (one
                                // empirical constant each -- see
                                // wind_constants_t)
                                double sat = 0.0;
                                if (m.type == static_cast<int>(excite_type::reed))
                                    sat = wind_constants_t::sat * stiff_kpa;
                                else if (m.type
                                    == static_cast<int>(excite_type::lips))
                                    sat = wind_constants_t::lips_sat
                                        * std::max(m.pressure, 0.1);
                                else
                                    sat = wind_constants_t::jet_sat
                                        * std::max(m.pressure, 0.1);
                                if (sat > 0.0 && c_out > 1.0e-4) {
                                    const double d_loop = m_ex_params[s].d_scale;
                                    // |d| = sat / d_scale lands the
                                    // pickup output at the target
                                    m_ex_params[s].d_scale = sat * c_out
                                        / wind_constants_t::level;
                                    // fgain holds the loop product
                                    m_ex_fgain[s] = d_loop
                                        / m_ex_params[s].d_scale;
                                }
                                // else: a pickup deaf to the rung
                                // mode (or no saturation scale) --
                                // leave the L=5 calibration alone;
                                // the level is unmeasurable anyway
                            }
                        }   // the wind branch
                    }   // the slot is not off
                }   // the slot's mirror changed
                // gates (the per-slot active 0/1 and the global mute)
                // gate the INJECTION, not the state: the gains,
                // eff_mass and slot mirrors keep building so
                // restoring is instant -- a gated exciter just
                // leaves the active list (it neither runs its
                // contact model nor counts as drivable, so a gated
                // reed does not keep its modes ringing)
                if (!m_ex_mute.load(std::memory_order_relaxed)
                    && m_ex_gate[s].load(std::memory_order_relaxed)
                    && m.type != static_cast<int>(excite_type::off))
                    m_ex_active_list.push_back(s);
                // consume a pending trigger (the ex index trigger
                // message): amplitude as impact velocity, in user
                // drive units -- the view's vscale converts (round B);
                // the message handler already refused non-one-shots
                // and triggers while muted
                if (m_ex_fire_flag[s].exchange(0, std::memory_order_acquire) != 0)
                    excite_fire(m_ex_params[s], m_ex_state[s],
                                m_ex_fire_vel[s] * m_ex_vscale[s]);
            }
            m_ex_refresh_all = false;
        }

        // consume a pending pluck/strike at the vector boundary (the
        // event's y position is the current strike position's y)
        const int ev = m_pending_type.exchange(0, std::memory_order_acquire);
        if (ev != 0)
            apply_event(D, S, ev, m_pending_pos,
                        ev == 1 ? m_pluck_y : m_strike_y,   // each event's own y
                        m_pending_amp, m_pending_tilt);

        // per-block active list (the oscbank convention): a mode runs
        // while it is ringing or while it receives excitation (a
        // near-zero shape gain means the strike point or EVERY
        // CONTACT OBJECT sits at a node of that mode: it can never be
        // driven or heard through that position, so it only runs
        // while residual state is above the silence floor)
        constexpr long BLOCK = 32;
        const size_t n = D.n_modes;
        double* const a1 = m_a1.data();
        double* const a2 = m_a2.data();
        double* const b0 = m_b0.data();
        double* const fex = m_ex_force.data();
        const size_t n_active_ex = m_ex_active_list.size();
        const size_t n_inputs = std::min<size_t>(input.channel_count(), m_n_inputs);
        // the per-input gain pointers (the signal path)
        m_input_gain_ptr.assign(n_inputs, nullptr);
        for (size_t j = 0; j < n_inputs; ++j)
            m_input_gain_ptr[j] = m_input_gain[j].data();
        const long nch = std::min<long>(output.channel_count(),
                                        static_cast<long>(m_n_pickups));

        for (long i0 = 0; i0 < vecsize; i0 += BLOCK) {
            const long i1 = std::min(i0 + BLOCK, vecsize);

            m_block_list.clear();
            for (size_t k = 0; k < n; ++k) {
                auto& st = S.state[k];
                const bool ringing = (std::abs(st.y1) + std::abs(st.y2)) > 1e-15;
                bool drivable = false;
                for (size_t j = 0; j < n_inputs && !drivable; ++j)
                    drivable = std::abs(m_input_gain[j].data()[k]) > 1e-10;
                if (!drivable) {
                    for (size_t ai = 0; ai < n_active_ex && !drivable; ++ai)
                        drivable = std::abs(m_ex_gain[m_ex_active_list[ai]][k]) > 1e-10;
                }
                if (m_mode_active[k] && (ringing || drivable))
                    m_block_list.push_back(k);
            }
            const size_t block_count = m_block_list.size();
            for (size_t p = 0; p < m_n_pickups; ++p)
                m_pick_gain_ptr[p] = m_pick_gain[p].data();

            for (long i = i0; i < i1; ++i) {
                // the summed input force per mode happens below
                // (each input drives at ITS position through its own
                // gain vector)
                // each active contact object: the structure's
                // displacement and velocity at ITS contact point (two
                // dot products over the active list, from the
                // pre-update resonator states -- the engine's
                // contract, and the same backward difference its
                // coupled tests use)
                for (size_t ai = 0; ai < n_active_ex; ++ai) {
                    const size_t s = m_ex_active_list[ai];
                    const double* sgx = m_ex_gain[s].data();
                    double d = 0.0, v = 0.0;
                    for (size_t j = 0; j < block_count; ++j) {
                        const size_t k = m_block_list[j];
                        auto& st = S.state[k];
                        d += sgx[k] * st.y1;
                        v += sgx[k] * (st.y1 - st.y2) * sr;
                    }
                    m_ex_fex[ai] =
                        excite_step(m_ex_params[s], m_ex_state[s], d, v, T)
                        * m_ex_fgain[s];   // the drive view's force scale (round B)
                }
                std::fill(m_pick_out.begin(), m_pick_out.end(), 0.0);
                for (size_t j = 0; j < block_count; ++j) {
                    const size_t k = m_block_list[j];
                    auto& st = S.state[k];
                    // each contact object's force enters with the
                    // PHYSICAL per-mode gain: a static Newton force
                    // settles each mode at its exact modal-mass-scaled
                    // compliance (recompute_coefficients), so the
                    // engine's Newtons are real
                    double y = a1[k] * st.y1 + a2[k] * st.y2;
                    for (size_t j = 0; j < n_inputs; ++j)
                        y += b0[k] * m_input_gain_ptr[j][k] * input.samples(j)[i];
                    for (size_t ai = 0; ai < n_active_ex; ++ai)
                        y += fex[k] * m_ex_gain[m_ex_active_list[ai]][k] * m_ex_fex[ai];
                    st.y2 = st.y1;
                    st.y1 = y;
                    for (size_t p = 0; p < m_n_pickups; ++p)
                        m_pick_out[p] += m_pick_gain_ptr[p][k] * y;
                }
                for (long p = 0; p < nch; ++p)
                    output.samples(p)[i] = static_cast<sample>(
                        m_pick_out[p] * gain * m_pick_user[p]);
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

    // audio-side derived state (recomputed only at transitions)
    std::vector<double> m_a1, m_a2, m_b0;   // resonator coefficients
    std::vector<double> m_ex_force;        // per-mode PHYSICAL force input gain
    std::vector<double> m_omega, m_sigma;   // the DETUNED radian frequencies and
                                            // decay rates per mode (the drive
                                            // view's inputs, saved by
                                            // recompute_coefficients)
    std::vector<unsigned char> m_mode_active;  // Nyquist guard: above-Nyquist modes are dropped
    std::vector<double> m_strike_gain;
    const ModalData* m_last_data = nullptr;
    double m_last_sr = 0.0;
    double m_last_strike = -1.0;
    double m_last_strike_y = -1.0;
    double m_last_touch_pos = -2.0;
    double m_last_touch_y = -2.0;
    double m_last_touch_depth = -1.0;
    double m_last_touch_width = -1.0;
    double m_last_massobj_val = -1.0;   // kg (the audio-side copy)
    double m_last_massobj_x = -1.0;
    double m_last_massobj_y = -1.0;
    double m_last_massobj_width = -1.0;
    double m_last_transpose = -1.0;
    bool m_ex_refresh_all = true;   // audio-thread flag: refresh every slot's gains
    std::vector<size_t> m_block_list;
    std::vector<double> m_mode_mass;   // the LOADED modal masses (the
                                       // Mass object included), from
                                       // recompute_coefficients: the
                                       // physical force path and the
                                       // excite eff_mass use these
    // the pickup state and the contact-object SLOTS live ABOVE,
    // declared before the attributes (min fires attribute defaults
    // through their setters at member-construction time -- see the
    // comment there)

    // position mirrors: the list-valued position attributes' setters
    // (main thread) copy into these plain doubles, which the audio
    // thread reads at vector boundaries (the same benign-race
    // pattern the scalar attributes always used; reading the vector
    // attributes directly would race reallocation)
    double m_strike_x = 0.25;
    double m_strike_y = 0.5;
    double m_touch_x = 0.5;
    double m_touch_y = 0.5;
    double m_massobj_x = 0.5;
    double m_massobj_y = 0.5;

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
        m_omega.assign(n, 0.0);
        m_sigma.assign(n, 0.0);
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
            m_omega[k] = omega;
            m_sigma[k] = sigma;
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
            // per-mode initial amplitude. NOTE the input path is
            // click-normalized by deliberate choice: continuous
            // audio reads ~Q hotter at the resonances (the user
            // trims on the patch side -- a resonance-equalized b0
            // was tried twice and REVERTED both times: pinning the
            // sine-at-resonance case starves program material by
            // ~25 dB, and the per-mode equalization flattens the
            // structure's natural resonant hierarchy -- the whole
            // point of playing audio through the model)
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
        // the COUPLING-SUM NORMALIZATION: the strike/pluck injects
        // state into EVERY mode, and the peak output at the pickup
        // is the coherent sum sg_pick * sg_event * amp over all
        // modes -- which varies enormously by structure (a 24-mode
        // string struck at its center excites ~12 modes at
        // amplitude amp, and the sum at the pickup is 12*amp = +22
        // dB above amp; a bar at the same position excites fewer
        // modes and the sum is much smaller). normalizing by the
        // coupling sum makes amp 1 produce peak output ~1.0 at
        // the loudest pickup on ANY structure. the pluck's tilt
        // factor suppresses the upper modes so its sum is ~1
        // (barely changed); the strike's sum can be 12+ (the fix)
        {
            // the per-pickup coupling sum: sg_pick * sg_event,
            // weighted by the tilt factor for the pluck (the
            // pluck's higher modes are suppressed, so their
            // contribution to the sum is smaller)
            double cmax = 0.0;
            for (size_t p = 0; p < m_n_pickups; ++p) {
                if (p >= m_pick_gain.size() || m_pick_gain[p].size() < D.n_modes)
                    continue;
                double c = 0.0;
                const double f0 = (D.freqs.size() > 0) ? D.freqs[0] : 0.0;
                for (size_t k = 0; k < D.n_modes; ++k) {
                    if (!m_mode_active[k])
                        continue;
                    const double w = (type == 1 && D.freqs[k] > 0.0 && f0 > 0.0)
                        ? std::pow(f0 / D.freqs[k], tilt)
                        : 1.0;
                    c += std::abs(m_pick_gain[p][k] * g[k] * w);
                }
                cmax = std::max(cmax, std::abs(c));
            }
            // the normalization: amp 1 -> peak output ~1.0 at
            // the loudest pickup. guard: a position at a node of
            // every mode (c ~ 0) produces no output regardless
            // of amp -- don't divide by zero (leave amp alone;
            // the modes at a node get zero state anyway)
            if (cmax > 1.0e-10)
                amp = amp / cmax;
        }
        const double T = 1.0 / samplerate();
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
                // strike: velocity injection with SINUSOIDAL
                // initial conditions -- the mode starts at zero
                // displacement with a backward difference that
                // encodes the velocity at the resonator's own
                // frequency: y1=0, y2=-amp*g*sin(omega*T). the
                // two-pole response to these initial conditions
                // peaks at exactly amp*g with NO TRANSIENT
                // AMPLIFICATION (the old step encoding y1=A,
                // y2=0 peaked at A/sin(omegaT) -- ~41x the
                // initial state for a 169 Hz mode at 44.1 kHz,
                // the +14 dB the coupling-sum normalization
                // couldn't account for)
                const double omega_k = 2.0 * M_PI * D.freqs[k];
                st.y1 = 0.0;
                st.y2 = -amp * g[k] * std::sin(omega_k * T);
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
        if (info.planecount >= 2 && info.planecount <= 4 && info.dimcount == 2)
            return load_modal_matrix(name, info, data);
        if (info.planecount == 1 && info.dimcount == 2)
            return load_shapes_matrix(name, info, data);
        return "matrix " + std::string(name->s_name)
             + " must be 2- to 4-plane 2d (the modal parameters), 1-plane 2d (a 1D shape scan)"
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
        // AN EMPTY MATRIX NEVER REPLACES A WORKING MODEL: a 0-mode
        // params matrix published dead silence over the ringing
        // bank (a modal_fit evaluation whose pinned structure sat
        // far off the recording claimed nothing, emitted nothing,
        // and "no matter what I do" silence was the result -- the
        // user's report). reject it outright; the previous
        // snapshot stands
        if (n == 0)
            return "modal matrix " + std::string(name->s_name)
                 + " has 0 modes -- ignored, the previous model stands.";
        const bool is64 = (info.type == max::_jit_sym_float64);
        // plane 2 carries the modal masses (kg, published-shape
        // convention -- mlmat.modal_decompose's current output); a
        // 2-plane matrix is legacy and runs with nominal masses.
        // plane 3 (a 4-plane matrix, mlmat.modal_decompose's tone-
        // hole output) carries each mode's TONE-HOLE DISSIPATION
        // CONTRIBUTION -- plane 1 holds the total decay, so
        // plane 1 minus plane 3 is the structure's own (Rayleigh)
        // damping. the REED's calibration derives from it:
        // the loss-free fundamental's impedance
        // 1/(2 (sigma_0 - loss_0) M_0), the instrument constant
        // (roughly fingering-independent) that anchors the reed's
        // physical loop gain -- see the d_scale computation
        const bool has_mass = info.planecount >= 3;
        const bool has_loss = info.planecount >= 4;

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
                return "modal matrix contains a non-positive frequency. Is this a peaks or spectral matrix? The parameters come from mlmat.modal_fit or mlmat.modal_decompose (spectral_peaks' 3-plane output is amplitudes, frequencies, phases -- its amplitudes read as frequencies here).";
            if (!(nd->masses[i] > 0.0))
                nd->masses[i] = 1.0;   // a massless mode cannot be force-driven
        }
        // the reed's calibration from the loss separation (the 4-
        // plane tube output): the loss-free fundamental's impedance,
        // derived -- no dumpout wiring, no calib message. a 3-plane
        // matrix leaves any previously derived constant in place;
        // the first 4-plane matrix sets it
        if (has_loss && n > 0) {
            const max::uchar* cell = data;   // mode 0
            const double loss0 = is64
                ? reinterpret_cast<const double*>(cell)[3]
                : static_cast<double>(reinterpret_cast<const float*>(cell)[3]);
            const double s0 = nd->freqs.empty() ? 0.0
                : nd->sigmas[0] - loss0;
            // the empty() guard: freqs[0] used to be read
            // UNCONDITIONALLY here -- on a 0-mode matrix it was
            // an out-of-bounds read (latent, found by the
            // modal_fit evaluation round)
            if (!nd->freqs.empty() && nd->freqs[0] > 0.0 && s0 > 0.0
                && !nd->masses.empty() && nd->masses[0] > 0.0)
                m_reed_calib = 1.0 / (2.0 * s0 * nd->masses[0]);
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
        if (n_modes == 0)
            return "shapes matrix " + std::string(name->s_name)
                 + " has 0 modes -- ignored, the previous model stands.";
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



// the exciters attribute's C callbacks: self is the max wrapper
// (the minwrap), the (ac, av) protocol is atom arrays both ways --
// the same pattern as min's own min_attr_getter/min_attr_setter

MIN_EXTERNAL(mlmat_modal);

max::t_max_err mlmat_modal_ex_get(max::t_object* self, max::t_object* attr,
                                  long* ac, max::t_atom** av)
{
    (void)attr;
    auto& obj = reinterpret_cast<minwrap<mlmat_modal>*>(self)->m_min_object;
    atoms out;
    obj.exciters_as_atoms(out);
    const long n = static_cast<long>(out.size());
    if ((*ac) != n || !(*av)) {
        if (*ac && *av) {
            max::sysmem_freeptr(*av);
            *av = nullptr;
        }
        *ac = n;
        *av = reinterpret_cast<max::t_atom*>(
            max::sysmem_newptr(sizeof(max::t_atom) * (n > 0 ? n : 1)));
    }
    for (long i = 0; i < n; ++i)
        (*av)[i] = out[static_cast<size_t>(i)];
    return 0;
}

max::t_max_err mlmat_modal_ex_set(max::t_object* self, max::t_object* attr,
                                  long ac, max::t_atom* av)
{
    (void)attr;
    auto& obj = reinterpret_cast<minwrap<mlmat_modal>*>(self)->m_min_object;
    obj.set_exciters_from_atoms(ac, av);
    return 0;
}


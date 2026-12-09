/// @file
/// The modal interaction engine: the shared machinery behind the
/// @excite round -- windowed shape gains (the spatial width of an
/// interaction: a hammer's felt face, a pickup's window, a touch's
/// finger width) and the per-sample nonlinear contact models
/// (bouncing, hammer, gravity strike, one- and two-sided barriers,
/// bow). Pure C++, no armadillo, no min-api -- so the test harness
/// grades the contact physics headlessly against closed forms
/// (bounce flight time, elastic momentum transfer, energy bounds).
///
/// Conventions (phase 2 wires these into mlmat.modal~):
///   - positions are normalized [0, 1] along the structure (x) and
///     across it (y for 2D grids) -- exactly modal~'s position
///     attributes. widths are normalized the same way: a width of
///     0.1 spans a tenth of the length (the two grid axes of a 2D
///     structure may differ physically; the window is square in
///     normalized units)
///   - the shape grid is modal~'s ModalData layout: 1D scans are
///     (positions x modes) row-major; 2D grids are
///     ((x * n_y + y) * n_modes + m). shape_gains_point_* replicate
///     modal~'s linear / bilinear interpolation EXACTLY, so phase 2
///     can swap modal~'s private copies for these with zero
///     behavior change
///   - the displacement axis is positive away from the rest plane.
///     a mass object (bounce / hammer / gravstrike) sits on the
///     positive side, its bottom face at z; gravity accelerates it
///     toward the structure (negative z). a barrier sits at
///     +/- distance off the rest plane. a bow moves at speed along
///     the displacement axis
///   - excite_step returns the force ON the structure in newtons,
///     along the displacement axis. the caller injects it into the
///     bank through the SAME windowed shape gains -- per-mode modal
///     force = sg[k] * F, exactly the existing b0[k] * sg[k] * F
///     signal path
///
/// Stability: the contact is explicit per sample, integrated against
/// the bank's two-pole -- whose input term is the first-order-hold
/// convention (its response to a just-changed force is ~2x the
/// zero-order-hold flow, a fact the coupled tests respect). two
/// mechanisms keep the loop tame. (1) the spring force is evaluated
/// at the predicted midpoint penetration (the trapezoid rule),
/// which cancels the explicit coupling's leading energy error -- an
/// undamped contact is near-conservative, not a pump. (2) the
/// stiffness and damping the integrator sees are capped at the
/// per-sample resolution limit built from the contact's lighter side
/// (k_eff T^2 / m <= 0.2, c_eff T / m <= 0.5), so an over-stiff
/// request degrades to the resolution-limit spring -- still
/// unilateral, still near-conservative -- instead of ringing at the
/// sample rate. barriers use the caller-supplied effective mass (or
/// the force_limit cap) since they have no mass of their own. the
/// bow needs no cap: friction is bounded by pressure * mu_static by
/// construction. unilateral clamps (the contact never pulls) keep
/// every contact model from injecting energy except through its
/// stored compression, which is what the headless energy tests pin.
///
/// @license    Use of this source code is governed by the MIT License found in the License.md file.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mlmat {
namespace modal {

// =========================================================================
// section 1: the shape grid and windowed gains (phase 0)
// =========================================================================

/// a non-owning view of the shape grid (modal~ passes its ModalData
/// layout directly; shape_grid_t converts implicitly). same layout:
/// 1D scans row-major (positions x modes); 2D grids
/// ((x * n_y + y) * n_modes + m)
struct shape_grid_view_t {
    size_t n_modes = 0;
    size_t n_positions = 0; ///< 1D: the position scan; 2D: the x node count
    size_t n_y = 0;         ///< 0 for 1D scans; the y node count for 2D grids
    const double* shapes = nullptr;
};

/// the resampled mode shapes in modal~'s layout. 1D structures
/// (string, rod, tube, bar, beam) publish a position scan:
/// n_y == 0, row p holds mode values shapes[p * n_modes + m].
/// 2D structures (membrane, plate, circular) publish the node grid:
/// n_y > 0, cell (x, y) holds shapes[(x * n_y + y) * n_modes + m].
struct shape_grid_t {
    size_t n_modes = 0;
    size_t n_positions = 0; ///< 1D: the position scan; 2D: the x node count
    size_t n_y = 0;         ///< 0 for 1D scans; the y node count for 2D grids
    std::vector<double> shapes;

    operator shape_grid_view_t() const
    {
        return shape_grid_view_t{ n_modes, n_positions, n_y, shapes.data() };
    }
};

/// per-mode gains from linear interpolation of a 1D position scan.
/// (modal~'s original shape_gains, verbatim -- pos clamped to
/// [0,1], the scan's last interval reachable with f == 1)
inline void shape_gains_point_1d(const shape_grid_view_t& g, double pos, std::vector<double>& gains)
{
    gains.assign(g.n_modes, 0.0);
    if (g.n_positions < 2 || g.n_modes == 0)
        return;
    const double t = std::max(0.0, std::min(1.0, pos)) * double(g.n_positions - 1);
    const size_t r0 = std::min(static_cast<size_t>(t), g.n_positions - 2);
    const size_t r1 = r0 + 1;
    const double f = t - double(r0);
    const double* row0 = g.shapes +r0 * g.n_modes;
    const double* row1 = g.shapes +r1 * g.n_modes;
    for (size_t m = 0; m < g.n_modes; ++m)
        gains[m] = row0[m] * (1.0 - f) + row1[m] * f;
}

/// per-mode gains from bilinear interpolation of a 2D node grid.
/// (modal~'s original shape_gains_2d, verbatim)
inline void shape_gains_point_2d(const shape_grid_view_t& g, double xpos, double ypos,
                                 std::vector<double>& gains)
{
    gains.assign(g.n_modes, 0.0);
    if (g.n_positions < 2 || g.n_y < 2 || g.n_modes == 0)
        return;
    const double tx = std::max(0.0, std::min(1.0, xpos)) * double(g.n_positions - 1);
    const double ty = std::max(0.0, std::min(1.0, ypos)) * double(g.n_y - 1);
    const size_t x0 = std::min(static_cast<size_t>(tx), g.n_positions - 2);
    const size_t x1 = x0 + 1;
    const size_t y0 = std::min(static_cast<size_t>(ty), g.n_y - 2);
    const size_t y1 = y0 + 1;
    const double fx = tx - double(x0);
    const double fy = ty - double(y0);
    const double* c00 = g.shapes +(x0 * g.n_y + y0) * g.n_modes;
    const double* c10 = g.shapes +(x1 * g.n_y + y0) * g.n_modes;
    const double* c01 = g.shapes +(x0 * g.n_y + y1) * g.n_modes;
    const double* c11 = g.shapes +(x1 * g.n_y + y1) * g.n_modes;
    for (size_t m = 0; m < g.n_modes; ++m) {
        const double a = c00[m] * (1.0 - fx) + c10[m] * fx;
        const double b = c01[m] * (1.0 - fx) + c11[m] * fx;
        gains[m] = a * (1.0 - fy) + b * fy;
    }
}

/// dispatch: 1D structures have position scans (n_y == 0); 2D
/// structures have node grids
inline void shape_gains_point(const shape_grid_view_t& g, double xpos, double ypos,
                             std::vector<double>& gains)
{
    if (g.n_y > 0)
        shape_gains_point_2d(g, xpos, ypos, gains);
    else
        shape_gains_point_1d(g, xpos, gains);
}

/// number of window taps per axis. the window is recomputed only on
/// attribute / snapshot changes, so tap count is a quality knob, not
/// a per-sample cost.
constexpr size_t k_window_taps = 9;

/// the taps of the spatial window along one axis: offsets spanning
/// the full width, Hann-bell weights (cos^2, zero at the edges) --
/// a smooth bell whose weighted average of a shape suppresses modes
/// that oscillate within the window, exactly what a finite-size
/// contact (a felt hammer face, a fingertip, a wide bow) does
/// physically. width 0 degenerates to the single center tap (the
/// point interaction). exposed so the tests can pin the
/// quadrature: windowed gains == the tap-weighted sum of point
/// gains, with out-of-structure taps dropped and the survivors
/// renormalized (the window averages over the ON-structure part
/// only).
inline void window_taps(double width, std::vector<double>& offsets, std::vector<double>& weights)
{
    offsets.clear();
    weights.clear();
    if (!(width > 0.0)) {
        offsets.push_back(0.0);
        weights.push_back(1.0);
        return;
    }
    const double half = 0.5 * width;
    double wsum = 0.0;
    for (size_t j = 0; j < k_window_taps; ++j) {
        const double u = double(j) / double(k_window_taps - 1);   // 0 .. 1
        const double o = (2.0 * u - 1.0) * half;                  // -half .. +half
        const double c = std::cos(M_PI * o / (2.0 * half));
        offsets.push_back(o);
        weights.push_back(c * c);
        wsum += c * c;
    }
    // normalized: the exposed convention is a weighted average whose
    // weights sum to 1 (the engine renormalizes over the in-range
    // taps anyway, but the raw convention is cleaner pinned)
    if (wsum > 0.0)
        for (size_t j = 0; j < weights.size(); ++j)
            weights[j] /= wsum;
}

/// per-mode gains at a position averaged over a spatial window of
/// the given normalized width (full extent width/2 each side of the
/// position). taps that fall outside [0, 1] are dropped and the
/// survivors renormalized, so a contact near the edge averages over
/// the part of the structure that is actually there. 2D grids use
/// the separable product of the 1D window on both axes. width 0 (or
/// negative) is exactly the point interaction.
inline void shape_gains_windowed(const shape_grid_view_t& g, double xpos, double ypos, double width,
                                 std::vector<double>& gains)
{
    if (!(width > 0.0) || g.n_modes == 0) {
        shape_gains_point(g, xpos, ypos, gains);
        return;
    }
    gains.assign(g.n_modes, 0.0);
    if (g.n_positions < 2 || (g.n_y > 0 && g.n_y < 2))
        return;

    std::vector<double> ox, wx, oy, wy, scratch;
    window_taps(width, ox, wx);
    if (g.n_y > 0)
        window_taps(width, oy, wy);

    double wsum = 0.0;
    for (size_t i = 0; i < ox.size(); ++i) {
        const double px = xpos + ox[i];
        if (px < 0.0 || px > 1.0)
            continue;
        if (g.n_y == 0) {
            shape_gains_point_1d(g, px, scratch);
            for (size_t m = 0; m < g.n_modes; ++m)
                gains[m] += wx[i] * scratch[m];
            wsum += wx[i];
        } else {
            for (size_t j = 0; j < oy.size(); ++j) {
                const double py = ypos + oy[j];
                if (py < 0.0 || py > 1.0)
                    continue;
                shape_gains_point_2d(g, px, py, scratch);
                const double w = wx[i] * wy[j];
                for (size_t m = 0; m < g.n_modes; ++m)
                    gains[m] += w * scratch[m];
                wsum += w;
            }
        }
    }
    // the center tap is always in range (positions arrive clamped
    // to [0,1]), so wsum > 0; the guard keeps a malformed grid from
    // producing NaNs
    if (wsum > 0.0)
        for (size_t m = 0; m < g.n_modes; ++m)
            gains[m] /= wsum;
}

// =========================================================================
// section 2: the contact engine (phase 1)
// =========================================================================

/// the contact model. one per object slot; the types share almost
/// all their machinery -- a bounce is a hammer with gravity and no
/// trigger, a gravstrike is a hammer with gravity, a disturb is the
/// same unilateral spring with the mass pinned in place, a bow is
/// the same injection path with a friction law instead of a spring.
enum class excite_type : int {
    off = 0,     ///< inert (the object slot's "off")
    bounce,      ///< free mass resting on the structure, gravity on
    hammer,      ///< free mass fired once at the structure, no gravity
    gravstrike,  ///< fired once, gravity on (returns after the strike)
    disturb,     ///< a fixed one-sided barrier at +distance
    disturb2,    ///< fixed barriers at +/- distance (the rattle)
    bow,         ///< friction-coupled moving surface
    reed,        ///< pressure-controlled valve (clarinet / sax / oboe): reads the
                 ///< acoustic pressure at the mouthpiece, lets through a
                 ///< Bernoulli flow modulated by the reed's opening
    lips,        ///< the brass lip valve: a unilateral mass-spring valve that
                 ///< mouth pressure OPENS (the lips part into the mouthpiece);
                 ///< its own resonance is the pitch control -- the lip
                 ///< frequency locks onto the pipe's harmonic series
    jet          ///< the flute jet: an air jet crossing the embouchure, arriving
                 ///< DELAYED (the transit time is the phase that selects the
                 ///< register), driving a saturating flow -- jet speed pulls
                 ///< the pitch between mode locks and overblows at the octave
};

/// an object's parameters (physical units -- the attributes phase 2
/// exposes map 1:1 onto these)
struct excite_params_t {
    excite_type type = excite_type::off;
    double width = 0.0;       ///< m, normalized: the spatial window (0 = a point)
    double mass = 0.001;      ///< kg (bounce / hammer / gravstrike)
    double stiff = 1.0e5;     ///< N/m contact stiffness (felt hardness, barrier rigidity)
    double damp = 0.0;        ///< N s/m contact damping (felt losses)
    double gravity = 9.81;    ///< m/s^2 (bounce / gravstrike; 0 for hammer)
    double stroke = 0.003;    ///< m: a fired object starts this far off the rest plane
    double distance = 0.002;  ///< m: barrier distance from the rest plane (disturb)
    double speed = 0.5;       ///< m/s bow speed
    double pressure = 1.0;    ///< N bow normal force
    double mu_static = 0.8;   ///< static friction coefficient (bow)
    double mu_dynamic = 0.3;  ///< dynamic friction coefficient (bow)
    double slip_speed = 0.02; ///< m/s: the friction curve's width (the stick sharpness)
    double eff_mass = 0.0;    ///< kg: the STRUCTURE's effective mass at the contact
                              ///< point, when the caller knows it (phase 2 computes it
                              ///< from the bank: 1 / sum(sg_k^2 / M_k)). 0 = unknown
    double force_limit = 1.0e12; ///< N: overall force cap (barriers' last-resort bound)
    double d_scale = 1.0;      ///< the REED's pressure calibration: the factor that
                              ///< converts the modal read (d) into the same units as
                              ///< the mouth pressure (kPa). modal~ computes it from
                              ///< the bank: with the volume-acceleration injection the
                              ///< bank's peak impedance at the excite position is
                              ///< G = max_k sg_k^2 / (2 sigma_k M_k), and d_scale =
                              ///< 2 L sqrt(stiff) / G sets the loop margin L (the
                              ///< small-signal loop gain at mid-playing, dp = stiff/2).
                              ///< 0 = uncalibrated (no oscillation)
    // REED (the Worman/Schumacher valve): stiff = the reed's closing
    // pressure in kPa (soft cane ~4, hard ~15; the pressure difference
    // that fully seats the reed), pressure = the mouth (blowing)
    // pressure in kPa (real clarinets play at 2-6, loud to 10),
    // mass = the reed's effective mass in kg (like every other type;
    // the attribute is grams at modal~'s boundary, and its 0.001 g
    // floor means @exNmass 0 arrives here as 1e-6 kg): <= 1e-6 = the
    // STATIC reed (the cane as a spring, the simple clarinet), 1e-5
    // - 5e-4 (0.01-0.5 g) = the DYNAMIC reed (a second-order valve
    // with its own resonance -- the squealy sax), damp = the reed's
    // damping in N s/m (dynamic only). the reed is meant for the
    // TUBE: the contact read (d) IS the acoustic pressure at the
    // mouthpiece in the tube's formulation, scaled by d_scale into
    // kPa
    //
    // LIPS (the brass valve): stiff = the lip RESONANCE FREQUENCY in
    // Hz (the player's tension -- the pitch control: the lip valve
    // locks onto the pipe resonance nearest it, so one slider walks
    // the harmonic series of an open pipe, the bugle). pressure =
    // the mouth pressure in kPa (brass plays at 1-3), which OPENS
    // the lips into the mouthpiece; the lip pair is a unilateral
    // mass-spring (the lips cannot pass through each other: the
    // opening clamps at 0), the spring constant k = mass *
    // (2 pi stiff)^2. mass = the lip mass in kg (grams at the
    // attribute; 1e-5 - 1e-3 is the range), damp = the lip
    // damping (the lip Q sets the lock's sharpness; ~critical at
    // 12 * mass). the same volume-acceleration coupling and the
    // same d_scale calibration as the reed
    //
    // JET (the flute drive): an air jet crosses the embouchure and
    // arrives at the edge DELAYED by the transit time dist / speed
    // -- the delay's phase is the register selector (the jet
    // reinforces the mode whose half period matches the transit).
    // the delayed acoustic pressure read drives a saturating (tanh)
    // flow: speed = the jet speed in m/s (10-60: slower breathier,
    // faster brighter and higher -- the pitch pulls with jet speed
    // and overblows at the octave), dist = the embouchure-to-edge
    // distance in m (mm at the attribute; the flue's lip plate),
    // pressure = the jet drive (kPa-scale, the blowing strength:
    // 0 is exactly silent). the jet is the breathiest excite: the
    // turbulence seed rides the read at a larger fraction
};

/// an object's state (audio-owned -- it must survive matrix flips,
/// like the resonator states)
struct excite_state_t {
    double z = 0.0;   ///< m: the mass's bottom face position (positive off the rest plane)
    double v = 0.0;   ///< m/s: the mass's velocity (positive away from the structure)
    double w = 0.0;   ///< the reed's previous (filtered) flow: the volume-acceleration
                      ///< injection differentiates the flow, and the previous sample
                      ///< rides here (static reed: previous lowpassed flow in v's slot
                      ///< -- see the reed case for the slot map)
    uint32_t noise = 0; ///< the reed/lips/jet turbulence LCG state (the breath-noise seed)
    bool fired = false; ///< hammer / gravstrike: inert until the first fire()

    // the JET's delay line: the jet crosses the embouchure and its
    // deflection acts at the edge a transit time later -- the ring
    // buffer holds the acoustic read's history. fixed at 512
    // samples (~12 ms at 44.1 kHz, ~3x a real embouchure transit)
    // so the state stays a plain copyable struct that modal~ can
    // hold per slot and carry across matrix flips
    static constexpr size_t k_delay = 512;
    double delay[k_delay] = { 0.0 };
    size_t delay_pos = 0;   ///< the ring write position
    size_t delay_len = 0;   ///< samples currently in flight (grows until k_delay)
};

/// fire a one-shot object (hammer / gravstrike): the amplitude
/// arrives as an initial velocity, and the object starts one stroke
/// off the rest plane (the travel to the structure is real -- the
/// strike lands a few ms later, like a real hammer). other types
/// run continuously and ignore this.
inline void excite_fire(const excite_params_t& p, excite_state_t& s, double velocity)
{
    if (p.type != excite_type::hammer && p.type != excite_type::gravstrike)
        return;
    s.fired = true;
    s.v = -std::abs(velocity);
    s.z = std::max(p.stroke, 0.0);
}

/// the Mass object: the first-order frequency perturbation of a
/// point (or windowed) mass loading the structure -- touch's
/// frequency-domain twin, the same shape^2 projection detuning
/// instead of damping. a mass m at the contact point shifts mode k
/// by omega_k^2 -> omega_k^2 * (1 - (m / M_k) * shape_k(pos)^2),
/// exact to O((m/M)^2) -- tests/modal pins it against a true
/// re-solve of the loaded structure. returns the multiplicative
/// OMEGA factor. a heavy mass squeezes the mode toward dc (clamped
/// at a factor of 0.1) but never inverts it; m <= 0 is exactly free.
inline double mass_detune_factor(double m, double modal_mass, double shape_value)
{
    if (m <= 0.0 || modal_mass <= 0.0)
        return 1.0;
    const double x = (m / modal_mass) * shape_value * shape_value;
    if (x >= 0.99)
        return 0.1;
    return std::sqrt(1.0 - x);
}

/// the structure's displacement at the contact point, from the
/// bank's resonator states and the (windowed) shape gains: one dot
/// product. y1 holds the bank's per-mode outputs.
inline double contact_displacement(const double* y1, const double* sg, size_t n)
{
    double d = 0.0;
    for (size_t k = 0; k < n; ++k)
        d += sg[k] * y1[k];
    return d;
}

/// the structure's velocity at the contact point (backward
/// difference of the bank's outputs), one dot product
inline double contact_velocity(const double* y1, const double* y2, const double* sg, size_t n,
                               double T)
{
    double v = 0.0;
    const double inv = 1.0 / T;
    for (size_t k = 0; k < n; ++k)
        v += sg[k] * (y1[k] - y2[k]) * inv;
    return v;
}

/// one sample of the contact model. d and vd are the structure's
/// displacement and velocity at the contact point (from
/// contact_displacement / contact_velocity); returns the force on
/// the structure in newtons, to be injected through the same shape
/// gains before the bank's next update.
inline double excite_step(const excite_params_t& p, excite_state_t& s, double d, double vd,
                          double T)
{
    switch (p.type) {
    case excite_type::off:
        return 0.0;

    case excite_type::bounce:
    case excite_type::hammer:
    case excite_type::gravstrike: {
        if (p.mass <= 0.0)
            return 0.0;
        if ((p.type == excite_type::hammer || p.type == excite_type::gravstrike) && !s.fired)
            return 0.0;   // one-shots are parked until fire()
        const double g = (p.type == excite_type::hammer) ? 0.0 : p.gravity;

        // the resolution caps. the contact is explicit per sample and
        // the bank's two-pole responds to a just-changed force ~2x
        // the zero-order-hold flow (its input term is the first-order
        // hold convention), so the loop is faithful and stable only
        // while the contact resolves in a handful of samples. the
        // stiffness and damping the INTEGRATOR sees are capped at the
        // per-sample resolution limit built from the lighter side of
        // the contact (the object's mass, or the caller-supplied
        // effective mass when the structure is the lighter side):
        //   k_eff T^2 / m_stab <= 0.2,   c_eff T / m_stab <= 0.5
        // an over-stiff request degrades to the resolution-limit
        // spring: still unilateral, still near-conservative, just
        // not harder than the sample rate can express (a 20 us
        // contact and a 2 us contact sound the same). the earlier
        // alternative -- an impulse clamp f <= m (|rel| + g T) / T --
        // was a dissipation disaster: at max compression rel ~ 0,
        // the cap collapsed to the object's weight and the spring
        // could never push back, so every bounce lost ~25% of its
        // energy (found by the headless energy tests)
        const double m_stab = (p.eff_mass > 0.0) ? std::min(p.mass, p.eff_mass) : p.mass;
        const double k_eff = std::min(p.stiff, 0.2 * m_stab / (T * T));
        const double c_eff = std::min(p.damp, 0.5 * m_stab / T);

        // penetration: the string surface poking through the mass's
        // bottom face. the contact is UNILATERAL: it only pushes
        // (the mass off, the structure back), never pulls.
        const double pen = d - s.z;
        double f = 0.0;   // contact magnitude (>= 0)
        if (k_eff > 0.0) {
            const double rel = vd - s.v;   // penetration rate
            // the spring force is evaluated at the predicted MIDPOINT
            // penetration. with the force held from the sample-start
            // penetration, the explicit coupling between the bank and
            // the spring carries a first-order energy error (the
            // classic explicit-Euler oscillator growth); evaluating
            // the spring at pen + rel*T/2 cancels the leading term
            // (the trapezoid rule), and the energy tests pin the
            // result at near-conservative
            const double pen_mid = pen + 0.5 * rel * T;
            if (pen_mid > 0.0) {
                f = k_eff * pen_mid + c_eff * rel;
                if (f < 0.0)
                    f = 0.0;   // separating faster than the spring relaxes: let go
                if (f > p.force_limit)
                    f = p.force_limit;
            }
        }
        // semi-implicit (symplectic) mass update: velocity first,
        // then position with the new velocity -- the explicit-force /
        // implicit-velocity pairing that keeps oscillatory systems
        // bounded. the object's true mass carries its inertia; the
        // caps above only limit what the contact feeds back
        s.v += (f / p.mass - g) * T;
        s.z += s.v * T;
        return -f;   // on the structure: the contact pushes it back
    }

    case excite_type::disturb:
    case excite_type::disturb2: {
        if (p.stiff <= 0.0)
            return 0.0;
        // the barriers' resolution caps: a barrier has no mass of its
        // own, so the loop's stability rides on the STRUCTURE's
        // effective mass at the contact point -- the caller supplies
        // it (phase 2 computes it from the bank); without it the
        // force_limit is the only bound
        double k_eff = p.stiff, c_eff = p.damp;
        if (p.eff_mass > 0.0) {
            k_eff = std::min(p.stiff, 0.2 * p.eff_mass / (T * T));
            c_eff = std::min(p.damp, 0.5 * p.eff_mass / T);
        }
        // the barriers evaluate their springs at the midpoint
        // penetration too (same reasoning as the mass contact: the
        // explicit coupling's leading energy error cancels)
        double f = 0.0;
        // the upper barrier at +distance: resists the structure
        // pressing into it (d > distance), penetration rate vd
        const double pen_up = d - p.distance;
        const double pen_up_mid = pen_up + 0.5 * vd * T;
        if (pen_up_mid > 0.0) {
            f = k_eff * pen_up_mid + c_eff * vd;
            if (f < 0.0)
                f = 0.0;
            if (f > p.force_limit)
                f = p.force_limit;
            f = -f;   // pushes the structure back toward its rest plane
        }
        if (p.type == excite_type::disturb2) {
            // the lower barrier at -distance, mirrored (penetration
            // rate -vd)
            const double pen_dn = -p.distance - d;
            const double pen_dn_mid = pen_dn - 0.5 * vd * T;
            if (pen_dn_mid > 0.0) {
                double fdn = k_eff * pen_dn_mid - c_eff * vd;
                if (fdn < 0.0)
                    fdn = 0.0;
                if (fdn > p.force_limit)
                    fdn = p.force_limit;
                f += fdn;   // pushes the structure up, back toward rest
            }
        }
        return f;
    }

    case excite_type::bow: {
        // a stationary bow is LIFTED: speed exactly 0 returns no
        // force. without this the pressed stationary bow is not
        // silent -- the friction's steep zone near zero slip is a
        // ~N*mu/eps conductance damper, and the explicit coupling
        // with the FOH bank CHATTERS when the system parks in that
        // zone (a sample-rate limit cycle that rectifies into the
        // modes at ~10% of the song's level -- found simulating
        // modal~'s exact loop: the song at speed 0.05 sustained an
        // rms floor of 1.8e-6 after switching to exactly 0, flat for
        // seconds; the coupled tests never caught it because their
        // modal masses were heavy, and the Helmholtz stick PASSES
        // through the steep zone too fast to chatter -- only parking
        // in it does). real players stop bowing by lifting;
        // pressure 0 also lifts (pinned). NOTE a one-pole on the
        // force was tried as a general chatter kill and REVERTED: it
        // moved the small-speed chatter down into its own passband
        // and perturbed the pinned Helmholtz cycle -- the musical
        // song masks the residual small-speed whisper anyway
        if (p.speed == 0.0)
            return 0.0;
        // the friction law: force opposes the slip velocity
        // (structure velocity at the contact minus bow speed), with
        // the standard smooth coefficient curve mu(v) = mu_d +
        // (mu_s - mu_d) exp(-|v| / slip_speed). near zero slip the
        // force is a steep viscous drag toward matching the bow --
        // the "stick" approximation -- and it saturates at
        // pressure * mu: bounded by construction, no clamp needed.
        // the moving surface can motor the structure (power =
        // f * vd > 0 while it drags the string along) -- that is
        // the point; only the slip-phase dissipation keeps the
        // oscillation bounded.
        const double vrel = vd - p.speed;
        const double mu = p.mu_dynamic
            + (p.mu_static - p.mu_dynamic) * std::exp(-std::abs(vrel) / p.slip_speed);
        const double eps = 0.1 * p.slip_speed;   // the stick region's sharpness
        return -p.pressure * mu * std::tanh(vrel / eps);
    }

    case excite_type::reed: {
        // the reed is the BOW'S MIRROR IMAGE: the bow reads velocity
        // and injects force, the reed reads PRESSURE (d, which for
        // the tube IS the acoustic pressure at the mouthpiece) and
        // injects volume flow.
        //
        // THE VOLUME-ACCELERATION COUPLING: a flow source enters the
        // acoustic wave equation as U'(t) -- the DERIVATIVE of the
        // volume flow (continuity x Euler: p_tt = c^2 p_xx +
        // (rho c^2 / A) U'(t) delta(x - x0)) -- so the flow is
        // injected as the per-sample INCREMENT (U - U_prev) / T.
        // this is what makes the loop PHYSICAL: at resonance the
        // modal pressure then responds to the flow IN PHASE (the
        // pipe's input impedance is real there -- the classic
        // oscillation condition on Re Z), so the reed's
        // negative-slope region is a true negative resistance that
        // adds energy AT the resonance. injecting the raw flow (the
        // force convention of every other excite type) leaves the
        // resonant pressure response in QUADRATURE with the flow:
        // the loop can only DETUNE the mode (positive feedback
        // against the modal stiffness, shifting its frequency by
        // the loop gain), never oscillate -- found headlessly: no
        // d_scale sustained f1 at any loop margin, and the limit
        // cycles that did appear sat exactly at the predicted
        // detuned frequencies (sqrt(w0^2 - K)). the increment has
        // a second virtue for free: a CONSTANT flow injects
        // exactly zero -- the sealed pipe's pressurization is the
        // DC "mode" outside the truncated bank (an initial
        // condition, not a resonance) -- so no DC blocks are needed
        // on either the read or the injection (both were needed
        // with the raw-flow injection; both removed)
        //
        // dp = mouth - d_scale * d (kPa; d_scale calibrates the
        // modal read into kPa -- modal~ computes it from the bank),
        // h = 1 - dp/stiff (the static cane spring; clamped seated
        // at 0, blown-open at 2), and the quasi-static Bernoulli
        // characteristic U = h * sign(dp) * sqrt(2|dp|) -- U peaks
        // at dp = stiff/3 and falls after: the negative-slope
        // region is the negative resistance driving
        // self-oscillation against the pipe's input impedance
        // (Worman's clarinet). the origin is smoothed (eps =
        // stiff/100: the raw sqrt's infinite slope at dp -> 0
        // chatters at the sample rate). the static reed's flow is
        // lowpassed at ~1.8 kHz before the increment (the
        // mouthpiece cutoff -- a band-limited derivative; an
        // unfiltered one would put the whole Nyquist band back
        // into the loop); below the cutoff the one-pole's
        // increment IS the derivative (i omega). the dynamic
        // reed's own second-order dynamics are its lowpass, so it
        // differentiates the raw flow. mouth 0 is exactly silent
        // (pinned -- an un-blown reed is off)
        //
        // the state slot map: static reed -- z = the lowpass
        // state, v = the previous lowpassed flow (the increment's
        // other end); dynamic reed -- z = the opening (rest 1),
        // v = its rate, w = the previous raw flow
        // the static/dynamic split: mass <= 1e-6 kg is the STATIC
        // reed -- the simple clarinet. the attribute is grams with a
        // 0.001 floor (the contact objects' range), so "@ex1mass 0"
        // arrives here as exactly 1e-6 kg and must read as static
        const bool reed_dynamic = p.mass > 1.0e-6;
        if (p.pressure == 0.0) {
            // un-pressurized: the reed is off. reset the states so
            // a later pressurization starts from rest (the dynamic
            // reed's opening rests at 1)
            s.z = reed_dynamic ? 1.0 : 0.0;
            s.v = 0.0;
            s.w = 0.0;
            return 0.0;
        }
        // THE TURBULENCE SEED: from exact rest at constant pressure
        // the system is a FIXED POINT -- the flow settles constant,
        // the volume-acceleration increment is exactly zero, the
        // modes stay at zero, nothing ever grows (found in Max: the
        // reed only sounded while the pressure slider was MOVING).
        // a real reed speaks at constant pressure because the flow
        // at the slit is always turbulent; the dither injects that
        // noise into dp as white noise at ~0.5% of the closing
        // pressure (a 32-bit LCG, one multiply-add per sample). it
        // seeds the oscillation above the speech threshold and
        // stays far under audibility below it (the modes damp it;
        // the faint residual hiss is physical breath noise)
        s.noise = s.noise * 1664525u + 1013904223u;
        const double dither =
            (double(int32_t(s.noise >> 9) & 0xFFFF) / 32768.0 - 1.0)
            * p.stiff * 0.005;
        const double dp = p.pressure - d * p.d_scale + dither;   // kPa
        double h;
        if (!reed_dynamic) {
            // the static reed: the cane as a spring
            h = 1.0 - dp / std::max(p.stiff, 1e-9);
        } else {
            // the dynamic reed: a second-order valve with its own
            // resonance (the squeal register). mass is kg like every
            // other type (the attribute is grams at the boundary):
            // 1e-5 - 5e-4 kg (0.01-0.5 g) is real cane. the spring
            // scale: K = stiff * 1e6 N/m, so stiff = 8 (kPa) acts
            // as an 8e6 N/m reed and that mass range lands the
            // resonance at 0.4-3 kHz; the valve gain is K/stiff,
            // so the static balance reproduces the cane spring
            // exactly: h = 1 - dp/stiff. damp is N s/m in the same
            // scale (1-50 is the useful range, ~critical at 12 for
            // a hard reed). the RESOLUTION CAP (the contact
            // convention: k_eff T^2/m <= 0.2, c_eff T/m <= 0.5): a
            // heavy reed's resonance would pass Nyquist and blow up
            // the semi-implicit integrator (the contact-object mass
            // defaults are grams-scale, and a slot switched from a
            // hammer to a reed inherits them). capping the SPRING
            // -- not the mass -- preserves the static characteristic
            // at every cap level: an over-heavy reed just responds
            // as a slower valve instead of exploding
            const double kg = p.mass;
            const double K = std::min(p.stiff * 1.0e6, 0.2 * kg / (T * T));
            const double c_eff = std::min(p.damp, 0.5 * kg / T);
            const double spring = -K * (s.z - 1.0);
            const double valve = -(K / std::max(p.stiff, 1e-9)) * dp;
            s.v += (spring + valve - c_eff * s.v) / kg * T;
            s.z += s.v * T;
            h = s.z;
        }
        if (h < 0.0)
            h = 0.0;    // seated against the mouthpiece (past the
                        // closing pressure the seat gates the flow
                        // entirely -- but AT it the static h is 0
                        // and the turbulence dither flickers the
                        // reed off its seat: the seeded loop, at its
                        // steepest negative slope there, sustains a
                        // loud flutter -- the beat regime, pinned)
        if (h > 2.0)
            h = 2.0;    // blown open at most 2x rest
        const double eps = std::max(p.stiff * 0.01, 1e-9);
        const double dp_mag = std::sqrt(dp * dp + eps * eps);
        const double flow = h * (dp / dp_mag) * std::sqrt(2.0 * dp_mag);
        double f;
        if (!reed_dynamic) {
            // static: lowpass (z), then the volume-acceleration =
            // the increment of the FILTERED flow (v = its previous
            // value)
            s.z += 0.25 * (flow - s.z);    // fc ~ 1.8 kHz at 44.1k
            f = (s.z - s.v) / T;
            s.v = s.z;
        } else {
            // dynamic: the reed's own dynamics band-limit; inject
            // the increment of the raw flow (w = its previous
            // value)
            f = (flow - s.w) / T;
            s.w = flow;
        }
        if (f > p.force_limit)
            return p.force_limit;
        if (f < -p.force_limit)
            return -p.force_limit;
        return f;
    }

    case excite_type::lips: {
        // the brass lip valve -- the reed's QUASI-STATIC mirror
        // turned DYNAMIC: the mouth pressure OPENS the lips into
        // the mouthpiece (the reed closes), the spring closes
        // them, and the lips cannot pass through each other (a
        // UNILATERAL mass-spring: the opening clamps at 0). the
        // lips' own resonance is the pitch control: the player's
        // tension sets the lip frequency (@stiff in Hz, the spring
        // k = m (2 pi stiff)^2), and the lip valve LOCKS ONTO the
        // pipe resonance nearest it -- one slider walks the
        // harmonic series of an open pipe, the bugle.
        //
        // the loop: the net pressure across the lips (mouth minus
        // the acoustic read, kPa, calibrated by the same d_scale)
        // drives the lip mass; the lip opening gates a Bernoulli
        // flow; the flow enters the modes through the same
        // VOLUME-ACCELERATION coupling. at the lip resonance the
        // phase of the (driven, mass-spring) lip response plus the
        // delay-free pressure feedback sustains the oscillation;
        // away from resonance the lips buzz weakly and the pipe
        // stays quiet (real brass: the note is lipped into place)
        //
        // the slot map: z = the lip OPENING (rest 0 = closed), v =
        // its rate, w = the previous flow (the increment's other
        // end). the turbulence seed rides the pressure read like
        // the reed's
        if (p.pressure == 0.0 || p.stiff <= 0.0 || p.mass <= 0.0) {
            s.z = 0.0;
            s.v = 0.0;
            s.w = 0.0;
            return 0.0;
        }
        s.noise = s.noise * 1664525u + 1013904223u;
        const double dither =
            (double(int32_t(s.noise >> 9) & 0xFFFF) / 32768.0 - 1.0) * 0.02;
        const double dp = p.pressure - d * p.d_scale + dither;   // kPa
        // the lip dynamics: k = m omega^2 with the resolution cap
        // (an over-stiff tension request degrades to the
        // resolution-limit valve instead of exploding past Nyquist
        // -- the same convention as the reed's spring). the drive:
        // the canonical lip face -- the steady opening at 1 kPa is
        // half the aperture (a stiffer tension opens less per Pa,
        // physically right, and the flow scale matches the reed's
        // so the shared d_scale calibration carries over). the
        // DAMPING is a RATIO: c = 2 zeta m omega_lip -- a fixed
        // c/sqrt(km) would make the lip Q collapse as 1/f_lip
        // (overdamped at the series' bottom, dead at its top --
        // found headlessly; the ratio keeps the lock's sharpness
        // uniform across the harmonic walk)
        const double kg = p.mass;
        const double omega_lip = 2.0 * M_PI * p.stiff;
        const double K = std::min(kg * omega_lip * omega_lip,
                                  0.2 * kg / (T * T));
        const double c_eff = std::min(2.0 * std::max(p.damp, 1e-3) * kg
                                        * omega_lip,
                                      0.5 * kg / T);
        s.v += (0.5 * K * dp - K * s.z - c_eff * s.v) / kg * T;
        s.z += s.v * T;
        if (s.z < 0.0) {
            s.z = 0.0;         // the lips cannot pass through each other
            if (s.v < 0.0)
                s.v = 0.0;     // and do not bounce off the closed seat
        }
        // the aperture flow: the lips' own opening gates the same
        // smoothed Bernoulli characteristic as the reed's -- the
        // brass aperture is WIDER than a reed slit (the whole lip
        // breadth), so the flow per opening is larger; the factor
        // is the robustness knob (found headlessly: at 1 the locks
        // are marginal, at 3 the harmonic walk speaks reliably)
        const double eps = std::max(p.stiff * 0.01, 1.0);
        const double dp_mag = std::sqrt(dp * dp + eps * eps);
        const double flow = 3.0 * s.z * (dp / dp_mag) * std::sqrt(2.0 * dp_mag);
        // the volume-acceleration injection: the increment of the
        // raw flow (the lip mass band-limits)
        const double f = (flow - s.w) / T;
        s.w = flow;
        if (f > p.force_limit)
            return p.force_limit;
        if (f < -p.force_limit)
            return -p.force_limit;
        return f;
    }

    case excite_type::jet: {
        // the flute drive -- the DELAY is the mechanism. a jet of
        // air crosses the embouchure and acts at the edge a
        // transit time later: tau = dist / speed (the jet's own
        // speed, not the acoustic wave). the delayed acoustic
        // pressure read drives a SATURATING flow (the jet's
        // deflection is bounded -- tanh, the standard jet-drive
        // characteristic), injected through the volume-acceleration
        // coupling. the oscillation condition is the PHASE through
        // the delay: the jet reinforces the mode whose half period
        // matches the transit, so jet speed selects the register,
        // pulls the pitch between locks (the flute's gliss) and
        // overblows at the octave -- the breathiest excite: the
        // turbulence seed rides the read at a larger fraction than
        // the reed's (the jet is audible breath)
        if (p.pressure == 0.0 || p.speed <= 0.0 || p.distance <= 0.0) {
            s.z = 0.0;
            s.w = 0.0;
            s.delay_pos = 0;
            s.delay_len = 0;
            return 0.0;
        }
        s.noise = s.noise * 1664525u + 1013904223u;
        const double dither =
            (double(int32_t(s.noise >> 9) & 0xFFFF) / 32768.0 - 1.0)
            * p.pressure * 0.02;
        const double read = d * p.d_scale + dither;   // kPa
        // the ring: the delayed read (the transit in samples,
        // clamped to the buffer; a slower jet or a wider
        // embouchure walks toward the full buffer)
        const double transit = p.distance / p.speed;          // s
        long lag = static_cast<long>(std::lround(transit / T));
        if (lag < 1)
            lag = 1;
        if (lag > long(excite_state_t::k_delay))
            lag = long(excite_state_t::k_delay);
        // fill the ring on the first samples; the delayed value
        // reads 0 until the jet's history exists (a jet arriving
        // before it exists is silence -- the attack's wind
        // build-up)
        double delayed = 0.0;
        if (s.delay_len >= static_cast<size_t>(lag)) {
            const size_t back = (s.delay_pos + excite_state_t::k_delay
                                - static_cast<size_t>(lag))
                              % excite_state_t::k_delay;
            delayed = s.delay[back];
        }
        s.delay[s.delay_pos] = read;
        s.delay_pos = (s.delay_pos + 1) % excite_state_t::k_delay;
        if (s.delay_len < excite_state_t::k_delay)
            ++s.delay_len;
        // the JET'S OWN RESPONSE WINDOW: the jet's lateral
        // deflection integrates along the transit -- its
        // hydrodynamic gain falls past the half-period condition
        // (the higher odd-cycle solutions are suppressed by the
        // jet's own wave growth). two cascaded one-poles on the
        // delayed read at fc ~ 0.6 / tau reproduce the selection:
        // the half-period band passes, the next odd multiple sits
        // well past the cutoff. WITHOUT this the derivative
        // injection gives every mode the same loop gain and some
        // high mode is always near-phase -- the jet plays the top
        // register at every speed (found headlessly)
        const double fc = 0.6 / std::max(transit, 1e-9);
        const double alpha = std::min(1.0,
            2.0 * M_PI * fc * T / (1.0 + 2.0 * M_PI * fc * T));
        s.z += alpha * (delayed - s.z);   // pole 1 (z)
        s.v += alpha * (s.z - s.v);       // pole 2 (v)
        const double windowed = s.v;
        // the saturating jet drive, CALIBRATED like the reed: the
        // small-signal gain 0.177 = 1/(2 sqrt(2)) makes the loop
        // margin L = 5 at the reference mode (the same convention
        // as the reed's 0.5/sqrt(stiff): flow_gain * d_scale *
        // G_ref = 5, and d_scale * G_ref = 2 L sqrt(stiff) is
        // bank-independent). the drive sets the SATURATION point
        // (the breathiness and the level), not the gain. the
        // sign: a positive pressure at the edge pushes the jet
        // OUT of the pipe -- the flip that makes the delayed loop
        // self-reinforcing at the half-period transit
        const double sat_scale = std::max(p.pressure, 0.1);
        const double flow = -0.177 * sat_scale
            * std::tanh(windowed / sat_scale);
        // the volume-acceleration injection (the raw increment --
        // the jet drive is band-limited by the saturation)
        const double f = (flow - s.w) / T;
        s.w = flow;
        if (f > p.force_limit)
            return p.force_limit;
        if (f < -p.force_limit)
            return -p.force_limit;
        return f;
    }
    }
    return 0.0;
}

} // namespace modal
} // namespace mlmat

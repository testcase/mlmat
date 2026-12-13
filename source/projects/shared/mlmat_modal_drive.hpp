// mlmat_modal_drive.hpp -- the DRIVE-UNIT view of a modal bank for
// the contact exciters (the calibration round B).
//
// THE PROBLEM IT SOLVES: the strike/pluck events and the signal
// inputs are NORMALIZED (amp 1 produces peak output ~1.0 at the
// loudest pickup on ANY structure), but the contact exciters worked
// in physical SI -- real Newtons through the real modal masses -- so
// a default bow read -75 dB on a string and -120 dB on a plate, and
// a 5 g hammer at 1 m/s produced wildly different levels per
// structure (the modal masses differ by orders of magnitude). the
// user's calibration goal: every exciter's defaults land ~-3 dB at
// gain 1 on EVERY structure.
//
// THE MECHANISM (and why it is safe): scaling a mechanical system's
// UNITS does not change its physics. this header derives, per
// contact slot, a coherent unit system in which the exciter engine
// (mlmat_modal_excite.hpp, UNTOUCHED) sees the bank through a
// scaled view:
//   - reads (d, vd) stay in BANK units (the drive displacement unit
//     IS the bank state unit -- the strike normalization's scale);
//   - the engine's returned force is multiplied by a per-slot force
//     gain fgain at injection, chosen so the engine-view's PEAK
//     RESONANT ADMITTANCE at the contact is the universal constant
//     k_drive_admittance -- every contact, on every structure, "feels"
//     the same loss-limited response at its reference mode;
//   - the engine's parameters convert from the user's drive values
//     through the same view (mass against the engine-view effective
//     mass, stiffness against the reference mode's dynamic
//     stiffness, velocity against the reference omega).
// under a coherent unit map the stick-slip cycle, the momentum
// exchange ratios, the contact-time ratios and the barrier geometry
// all survive EXACTLY -- only the overall size changes, which is the
// point. the engine sees a structure with the real modes' shapes
// and frequencies (the timbre) but a universal admittance scale (the
// level).
//
// the wind exciters (reed, lips, jet) do NOT use this view: their
// kPa/Hz parameters and their d_scale loop calibration stay
// physical (round C owns their level pinning). excite_step's engine
// is untouched -- the headless coupled tests keep their physics.
//
// the constants below are the round's calibration constants, pinned
// by tests/modal/modal_drive_test against the strike reference
// (amp 1 -> peak ~1): the test rebuilds the exctest table headlessly
// (hammer trigger 1, bow defaults, on string/bar/plate/tube/membrane)
// and CI holds them. pure C++, no armadillo, no min-api -- the same
// test-harness rule as the excite engine.
#pragma once

#include <cstddef>

namespace mlmat::modal {

// the universal drive constants (see the header comment; each is
// named by the parameter it scales)
struct drive_constants_t {
    // the engine-view peak admittance every contact sees (drive
    // displacement units per engine force unit, at the reference
    // mode). the overall force scale -- it cancels in every level
    // below (each parameter's reference carries its inverse), so it
    // is 1.0 by construction
    static constexpr double admittance = 1.0;

    // velocity: user speed/trigger velocity -> engine velocity as
    // c_v * omega_ref. pinned by the BOW (the amplitude-setter): a
    // Helmholtz cycle's peak displacement is ~ v * period, so
    // speed 0.05 sustains ~ 2 pi * c_v * 0.05 drive units. with the
    // 1/sqrt(sigma) grip reference below, c_v is free (the old
    // instability -- raising it past ~2 broke the bow's sustain on
    // some structures -- was an artifact of the structure-
    // independent force reference)
    static constexpr double vel = 6.0;

    // mass: user grams-relative -> engine kg as c_m * m_res per
    // unit (mass 5 ~ a mallet). pinned by the HAMMER (the
    // momentum-setter): with c_v = 6 the harness reads hammer
    // trigger 1 at 0.35-0.66 against the strike's 0.39-0.87 across
    // all five exctest structures -- within 6 dB of the strike
    // reference everywhere, flat by construction (m_res carries the
    // sigma omega into the momentum where they cancel against the
    // impulse response). NOTE the mass rides the velocity product:
    // retuning `vel` scales this inversely to hold the level
    static constexpr double mass = 7.3;

    // stiffness: user N/mm-relative -> engine N/m as
    // c_k * m_eff_view * omega_ref^2 per unit (the felt hardness
    // against the reference mode's dynamic stiffness: contact time
    // relative to its period, thud -> click)
    static constexpr double stiff = 1.0e-3;

    // damping: user units -> engine N s/m as
    // c_d * m_eff_view * omega_ref per unit (damp 1 ~ zeta 0.1)
    static constexpr double damp = 0.2;

    // force: user pressure -> engine force, relative to the bow's
    // sustain threshold -- the reference is c_f * vscale /
    // sqrt(2 sigma_ref) (see drive_pressure). the 1/sqrt(sigma) is
    // EMPIRICAL: the real exctest banks' grip windows are disjoint
    // under a structure-independent force (the near-lossless string,
    // zeta 0.05%, is the HARDEST to bow -- found in Max and
    // reproduced headlessly); the sqrt form re-opens a common window.
    // pinned by the BOW (pressure 0.3 sustains with margin on every
    // structure; more chokes the slip)
    static constexpr double force = 0.0735;

    // gravity (bounce / gravstrike): the engine's g as c_g * omega_ref^2
    // (drive units / s^2). c_g ~ 0.008 IS THE PHYSICAL VALUE -- real
    // 9.81 m/s^2 expressed in drive units (the drive length unit is
    // the full-swing amplitude ~ 1e-3 m, so g_units ~ 9.81/1e-3 ~
    // 1e4 = c_g*omega^2). the idle resting rattle is quiet BECAUSE
    // physics says so (a ball on a string is nearly silent); the
    // bounce's loudness is the RING throwing the ball (strike into
    // it), never gravity. an earlier sweep to 1.5 (~170x physical)
    // made the idle audible but bloated the resting weight's STATIC
    // SAG into a visible DC offset (the bank is static-exact: the
    // modes hold the load's displacement -- physical, but only at
    // the physical scale) and turned the bounce into a machine-gun
    // stutter pressed into its seat (found in Max: "constant DC
    // offset... not the kind of bounce I was hearing before")
    static constexpr double gravity = 0.008;

    // the bow's stick-sharpness (the friction curve's slip speed) as
    // c_slip * vscale: the stick zone stays the same fraction of the
    // playing speed on every structure (today's engine constant
    // 0.02 m/s vs bow speeds 0.02-0.1 -- the same ratio)
    static constexpr double slip = 0.01;
};

// the round-C wind pins (the reed/lips/jet amplitude pin -- see
// modal~'s wind branch). the pin splits the read gain (d_scale)
// from the injection gain (fgain) holding their product -- the loop
// gain, L=5, the register-key mechanism's anchor -- EXACTLY, so
// only the sustained LEVEL moves, never the speech threshold or the
// inter-mode gains.
struct wind_constants_t {
    // the strike-equivalent sustained peak at the loudest pickup
    // (the strike reference reads ~0.7 across structures)
    static constexpr double level = 0.7;
    // the oscillation's read (dp) swing is the TYPE's own physical
    // scale (the reed's closing pressure, the lips' aperture, the
    // jet's soft tanh knee -- it swings several times the drive
    // scale before saturating) and does NOT depend on this constant;
    // d_scale = sat * scale * C_out / level therefore trades the
    // sustained OUTPUT as 1/sat (found empirically: halving sat
    // DOUBLED the jet). one constant per type, pinned by the harness
    // against the real banks: the reed's tube case, the lips' and
    // jet's open tube
    static constexpr double sat = 0.5;        // the reed
    static constexpr double lips_sat = 0.23;  // the lips (0.32x strike at 0.5)
    static constexpr double jet_sat = 6.0;    // the jet (12x strike at 0.5)
};

// the per-slot drive view, computed from the bank at the contact
struct drive_view_t {
    double fgain = 0.0;    ///< engine force -> bank injection gain
    double vscale = 1.0;   ///< user velocity -> engine velocity
    double m_eff = 1.0;    ///< the engine-view effective mass at the
                           ///< contact, kg (the modal masses seen
                           ///< through the force gain: M_k / fgain)
    double omega = 1.0;    ///< the reference mode's radian frequency
                           ///< (the peak-admittance active mode)
    double sigma = 1.0;    ///< the reference mode's decay rate, 1/s
                           ///< (the grip reference -- see
                           ///< drive_pressure)
    bool valid = false;    ///< false: the contact sits at a node of
                           ///< every mode (fgain 0 -- it can never be
                           ///< driven or heard anyway)
};

/// derive the drive view for one contact slot. inputs are the bank's
/// per-mode quantities at the CURRENT data flip (audio-side, all
/// plain arrays): sg = the windowed shape gains at the contact,
/// omega = the DETUNED radian frequencies, sigma = the decay rates
/// (1/s, touch included), mass = the LOADED modal masses (kg), all
/// length n with active[] the Nyquist guard. the engine view's peak
/// resonant admittance is the universal k_drive_admittance: the
/// loss-limited resonant displacement response per force at mode k
/// is sg_k^2 / (2 sigma_k M_k omega_k) (the classic 1/(2 sigma M
/// omega) modal peak -- the same object the reed's gpeak convention
/// uses), and the reference mode is its argmax.
inline drive_view_t drive_contact_view(size_t n, const double* sg,
                                       const double* omega, const double* sigma,
                                       const double* mass,
                                       const unsigned char* active)
{
    drive_view_t dv;
    double ybank = 0.0;      // the contact's peak resonant admittance
    double omega_ref = 0.0;  // the reference (peak) mode's omega
    double sigma_ref = 0.0;  // and its decay rate
    for (size_t k = 0; k < n; ++k) {
        if (!active || !active[k])
            continue;
        const double s2 = sg[k] * sg[k];
        const double om = omega[k], si = sigma[k], mk = mass[k];
        if (s2 <= 0.0 || om <= 0.0 || si <= 0.0 || mk <= 0.0)
            continue;
        const double a = s2 / (2.0 * si * mk * om);
        if (a > ybank) {
            ybank = a;
            omega_ref = om;
            sigma_ref = si;
        }
    }
    if (!(ybank > 0.0) || !(omega_ref > 0.0) || !(sigma_ref > 0.0))
        return dv;   // a node of everything: invalid, fgain 0
    dv.valid = true;
    dv.omega = omega_ref;
    dv.sigma = sigma_ref;
    dv.fgain = drive_constants_t::admittance / ybank;
    dv.vscale = drive_constants_t::vel * omega_ref;
    // the engine-view RESONANT mass at the contact: the oscillator
    // mass behind the view's peak admittance, M_res = 1 / (2 sigma
    // omega Y). this is the reference every parameter hangs from --
    // NOT the compliance-chained effective mass (mass/fgain), which
    // collapses through the force gain and kills the resolution
    // caps: the resonant mass carries the sigma* omega* into every
    // conversion, where they CANCEL in the momentum (m v ~ M_res v
    // ~ (1/(2 sigma omega Y)) c_v omega -- and the impulse response
    // carries the inverse 2 sigma omega -- flat across structures by
    // construction). it is also the physically right "how heavy
    // does the structure feel at the contact" for the mass-ratio
    // contact physics (thud vs click, the transfer fraction)
    dv.m_eff = 1.0 / (2.0 * sigma_ref * omega_ref * drive_constants_t::admittance);
    return dv;
}

// the parameter converters: the user's DRIVE values (the mirror's
// SI-adjacent forms: grams, N/mm, mm, and the unitless speed /
// pressure) -> the engine's SI, through the view. one meaning per
// type, one site -- the same clamped values the ex router stores

/// mass: grams (drive) -> kg (engine), relative to the view's
/// effective mass
inline double drive_mass(double user_g, const drive_view_t& dv)
{
    return user_g * 1.0e-3 * drive_constants_t::mass * dv.m_eff;
}

/// stiffness: N/mm (drive) -> N/m (engine), relative to the
/// reference mode's dynamic stiffness
inline double drive_stiff(double user_n_per_mm, const drive_view_t& dv)
{
    const double k_ref = drive_constants_t::stiff * dv.m_eff * dv.omega * dv.omega;
    return user_n_per_mm * 1.0e6 * k_ref;
}

/// damping: drive units -> N s/m (engine), damp 1 ~ zeta 0.1 at the
/// reference mode
inline double drive_damp(double user, const drive_view_t& dv)
{
    return user * drive_constants_t::damp * dv.m_eff * dv.omega;
}

/// velocity: drive (the bow's speed, trigger velocities) -> engine,
/// as c_v * omega_ref per unit
inline double drive_speed(double user, const drive_view_t& dv)
{
    return user * dv.vscale;
}

/// force: user pressure -> engine force, relative to the bow's
/// sustain threshold -- the reference is c_f * vspeed /
/// sqrt(2 sigma_ref) (see drive_pressure). the 1/sqrt(sigma) is
/// EMPIRICAL: the real exctest banks' grip windows are disjoint
/// under a structure-independent force (the near-lossless string,
/// zeta 0.05%, is the HARDEST to bow -- found in Max and
/// reproduced headlessly); the sqrt form re-opens a common window.
/// pinned by the BOW (pressure 0.3 sustains with margin on every
/// structure; more chokes the slip)
inline double drive_pressure(double user, const drive_view_t& dv)
{
    const double f_ref = drive_constants_t::force * dv.vscale
        / std::sqrt(2.0 * dv.sigma * drive_constants_t::admittance);
    return user * f_ref;
}

/// gravity (bounce / gravstrike): drive units / s^2
inline double drive_gravity(const drive_view_t& dv)
{
    return drive_constants_t::gravity * dv.omega * dv.omega;
}

/// the bow's stick sharpness (the friction curve's slip speed),
/// engine units -- rides the played velocity scale (the stick zone
/// tracks the playing speed)
inline double drive_slip(const drive_view_t& dv)
{
    return drive_constants_t::slip * dv.vscale;
}

}   // namespace mlmat::modal

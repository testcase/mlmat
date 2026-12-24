/// @file
/// mlmat.modal_fit's estimation core: fit a bank of decaying
/// sinusoids (a modal model) to the tracked partials
/// mlmat.spectral_peaks produces. PURE C++ -- no min/jit API, so
/// the regression tests grade the math headlessly (the
/// tests/modal pattern).
///
/// Input contract: the tracked partials matrix spectral_peaks
/// emits with track on -- frame-major (amp, freq) arrays, one
/// COLUMN per partial's trajectory across frames (frame f at
/// t_f = f * hop / samplerate, the STFT hop). amplitude 0 in a
/// frame means the partial is absent there (the tracker zeroes
/// vanished partials).
///
/// Per partial the fit is the classic decaying-sinusoid
/// identification: sigma is the NEGATIVE SLOPE of ln(amplitude)
/// against time over the ring-down region -- the same envelope
/// convention mlmat.modal~ consumes (plane 1 of the parameter
/// matrix: the envelope decays as exp(-sigma t), sigma = zeta *
/// omega). The fit region starts at the partial's peak frame
/// (skipping the excitation bleed of the attack) and ends at
/// the fit floor (@fit_floor_db below the peak, stopping at the
/// noise floor). A stable partial has a tight frequency
/// distribution over the region; wander (beating pairs, smeared
/// noise peaks) fails the @max_freq_drift gate. Optional merging
/// (@merge_hz) collapses track re-births: the louder survivor
/// wins. The loudest survivors up to @max_modes become the
/// model's modes, in ascending-frequency order.
///
/// @license    Use of this source code is governed by the MIT License found in the License.md file.

#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

// the physics builders (build_*/solve_modal/the shape resamples).
// the structure EMISSION lives in this header now
// (solve_structure_ladder below) so the regression tests grade
// the EMITTED MODEL headlessly -- the dispersion bug lived
// precisely in the object-only layer, invisible to the suite.
// the ladder is the model; the builders supply the shapes and
// masses only.
#include "mlmat_modal_physics.hpp"

namespace mlmat {
namespace modal {

/// the fit knobs (the object's attributes; defaults chosen for a
/// 4096-point, 4x-overlapped hanning analysis of an isolated
/// struck or plucked note)
struct fit_config_t {
    double hop_samples = 512.0;     ///< the STFT hop (fftsize / overlap)
    double samplerate = 44100.0;
    long min_lifetime = 5;            ///< frames a partial must exist
    double fit_floor_db = 40.0;      ///< fit region floor below the peak amplitude
                                    ///<  (40, not deeper: post-mortem slot junk sits
                                    ///<  far above a deep floor, enters the region,
                                    ///<  and pushes true partials over the drift
                                    ///<  gate -- the octave-misfit round)
    double max_freq_drift = 0.05;    ///< freq stdev/median gate over the fit region
    double merge_hz = 0.0;           ///< 0 = off; the louder of two this close merges
    long max_modes = 32;              ///< the model's mode count cap (loudest first)
    double match_tolerance = 0.10;    ///< the structure-claim gate: a partial whose
                                      ///< nearest-mode residual exceeds this is not
                                      ///< claimed by the family (loose by default:
                                      ///< real recordings deviate 1-5 percent from
                                      ///< the ideal ladders at the upper partials,
                                      ///< and an unclaimed partial is DROPPED when
                                      ///< hybrid is off)
};

/// the per-partial result: BOTH the model rows (the emitted
/// modes) and the report (every input track, fitted or not --
/// the report matrix is one row per track)
struct fit_track_t {
    double freq = 0.0;        ///< median fit-region frequency (Hz)
    double sigma = 0.0;      ///< envelope decay rate (1/s); 0 if not fitted
    double peak_amp = 0.0;    ///< the loudest amplitude the track reached
    long mode_index = -1;     ///< the params-matrix row, -1 if not emitted
    long lifetime = 0;       ///< frames with a nonzero amplitude
    long fit_points = 0;      ///< points the ln-amplitude regression used
    double freq_drift = 0.0;  ///< stdev/median over the fit region (small = stable)
    bool fitted = false;      ///< passed every gate (a valid decaying sinusoid)
    bool trimmed = false;    ///< cleared EVERY gate but lost the loudest-N
                              ///< mode-cap cut. NOT a gate rejection -- the
                              ///< report counts these separately from drift/
                              ///< lifetime/floor failures (a conflation that
                              ///< cost a debugging round: max_modes action
                              ///< looked like gate carnage)
};

/// Fit the tracked partials. amps/freqs are frame-major
/// (index = f * tracks + c). Returns one row per input track,
/// with emitted modes assigned ascending-frequency mode_index.
inline std::vector<fit_track_t> fit_partial_tracks(
    const std::vector<double>& amps, const std::vector<double>& freqs,
    long frames, long tracks, const fit_config_t& cfg)
{
    std::vector<fit_track_t> rows(static_cast<size_t>(std::max(0L, tracks)));
    if (frames < 1 || tracks < 1 || amps.size() < static_cast<size_t>(frames * tracks))
        return rows;

    const double hop_t = (cfg.samplerate > 0.0 && cfg.hop_samples > 0.0)
        ? cfg.hop_samples / cfg.samplerate : 0.0;

    for (long c = 0; c < tracks; ++c) {
        fit_track_t& row = rows[static_cast<size_t>(c)];

        // the track's live frames (amp > 0): frame index, time,
        // ln amplitude, frequency. a vanished partial reads 0 --
        // the tracker's coasting zeroes -- and is simply absent
        // data here
        std::vector<long> fr_idx;
        std::vector<double> t, lnA, f;
        for (long fr = 0; fr < frames; ++fr) {
            const double a = amps[static_cast<size_t>(fr) * tracks + c];
            if (!(a > 0.0) || !std::isfinite(a))
                continue;
            fr_idx.push_back(fr);
            t.push_back(static_cast<double>(fr) * hop_t);
            lnA.push_back(std::log(a));
            f.push_back(freqs[static_cast<size_t>(fr) * tracks + c]);
        }
        row.lifetime = static_cast<long>(t.size());
        if (row.lifetime < cfg.min_lifetime || lnA.empty())
            continue;

        // the fit region: from the peak frame (the attack's
        // excitation bleed would corrupt the slope) down to the
        // floor (the noise plateau would flatten it). a partial
        // that peaks at the very end falls back to its whole
        // life above the floor
        long peak_frame = -1;
        double peak_a = -1.0;
        for (long fr = 0; fr < frames; ++fr) {
            const double a = amps[static_cast<size_t>(fr) * tracks + c];
            if (a > peak_a) {
                peak_a = a;
                peak_frame = fr;
            }
        }
        row.peak_amp = peak_a;
        const double floor_amp = peak_a * std::pow(10.0, -cfg.fit_floor_db / 20.0);

        std::vector<size_t> region;
        for (size_t i = 0; i < t.size(); ++i) {
            if (fr_idx[i] >= peak_frame && std::exp(lnA[i]) > floor_amp)
                region.push_back(i);
        }
        if (region.size() < 3) {
            // too short after the peak: use the whole life above
            // the floor (a transient already decaying at frame 0)
            region.clear();
            for (size_t i = 0; i < t.size(); ++i)
                if (std::exp(lnA[i]) > floor_amp)
                    region.push_back(i);
        }
        row.fit_points = static_cast<long>(region.size());
        if (region.size() < 3)
            continue;   // nothing to regress (reported unfitted)

        // the frequency estimate: median over the region, with
        // the drift (stdev/median) as the stability gate --
        // beating pairs and window-sidelobe artifacts wander
        std::vector<double> fr_sorted;
        fr_sorted.reserve(region.size());
        for (size_t i : region)
            fr_sorted.push_back(f[i]);
        std::sort(fr_sorted.begin(), fr_sorted.end());
        const double f_med = fr_sorted[fr_sorted.size() / 2];
        double f_var = 0.0;
        for (size_t i : region) {
            const double d = f[i] - f_med;
            f_var += d * d;
        }
        const double f_sd = std::sqrt(f_var / static_cast<double>(region.size()));
        row.freq = f_med;
        row.freq_drift = (f_med > 0.0) ? f_sd / f_med : 0.0;
        if (!(row.freq_drift <= cfg.max_freq_drift) || !(f_med > 0.0))
            continue;

        // sigma: the negative slope of ln(amplitude) against
        // time, ordinary least squares over the region
        double st = 0.0, sy = 0.0, stt = 0.0, sty = 0.0;
        const double n = static_cast<double>(region.size());
        for (size_t i : region) {
            st += t[i];
            sy += lnA[i];
            stt += t[i] * t[i];
            sty += t[i] * lnA[i];
        }
        const double denom = n * stt - st * st;
        if (!(denom > 0.0))
            continue;
        const double slope = (n * sty - st * sy) / denom;
        const double sigma = -slope;
        if (std::isfinite(sigma) && sigma > 0.0) {
            row.sigma = sigma;
            row.fitted = true;
        }
    }

    // merge re-births (optional): among the fitted tracks, a
    // second one within merge_hz of a louder accepted one is
    // dropped from the emission candidates (its report row keeps
    // the measurements; the mode index stays -1)
    std::vector<size_t> candidates;
    for (size_t c = 0; c < rows.size(); ++c)
        if (rows[c].fitted)
            candidates.push_back(c);
    std::stable_sort(candidates.begin(), candidates.end(),
        [&](size_t a, size_t b) { return rows[a].peak_amp > rows[b].peak_amp; });
    std::vector<size_t> kept;
    for (size_t c : candidates) {
        if (cfg.merge_hz > 0.0) {
            bool dup = false;
            for (size_t k : kept)
                if (std::fabs(rows[k].freq - rows[c].freq) <= cfg.merge_hz) {
                    dup = true;
                    break;
                }
            if (dup) {
                rows[c].fitted = false;
                continue;
            }
        }
        kept.push_back(c);
    }

    // trim to the mode cap (loudest first), then order the model
    // by ascending frequency (the decompose's convention). the
    // trim-losers cleared every gate -- flag them so the report
    // never calls a good-but-quiet partial "rejected"
    if (static_cast<long>(kept.size()) > cfg.max_modes) {
        for (size_t i = static_cast<size_t>(cfg.max_modes); i < kept.size(); ++i) {
            rows[kept[i]].fitted = false;
            rows[kept[i]].trimmed = true;
        }
        kept.resize(static_cast<size_t>(std::max(0L, cfg.max_modes)));
    }
    std::stable_sort(kept.begin(), kept.end(),
        [&](size_t a, size_t b) { return rows[a].freq < rows[b].freq; });
    for (size_t i = 0; i < kept.size(); ++i) {
        rows[kept[i]].mode_index = static_cast<long>(i);
    }
    return rows;
}


// =========================================================================
// --- structure matching (v2): the line families ---------------------------
//
// The insight that makes the fit tractable: each line family's
// frequency ladder is a ONE-SCALAR signature -- all the physical
// parameters collapse into a single composite (the fundamental
// scale f1), because the RATIO structure of the family is fixed:
//   bar:    f_n prop beta_n^2, beta the free-free roots of
//           cosh(beta) cos(beta) = +1 (1 : 2.756 : 5.404 : 8.933
//           from the first flexural mode -- the two rigid modes
//           are zero-frequency and skipped by the solver)
//   beam:   the cantilever roots of cosh(beta) cos(beta) = -1
//           (1 : 6.266 : 17.55)
//   string: harmonic (1 : 2 : 3), the pure-tension ideal; a
//           stretched ladder (the stiff-string shimmer) shows as
//           residual, which is the diagnostic for trying another
//           family
//   rod:    harmonic -- frequency-degenerate with the string
//           (indistinguishable from frequencies alone; pick by
//           intent)
//   tube:   harmonic open, ODD harmonic stopped (1 : 3 : 5)
//
// The roots are COMPUTED, not tabulated: Newton on the
// characteristic equation from the (n + 1/2) pi asymptote
// (tables from memory are wrong in the tail -- observed here).
//
// The frequency fit is a one-parameter search over f1, and the
// assignment problem dissolves: the score is the
// amplitude-weighted mean over partials of the SQUARED LOG
// distance to the NEAREST ladder mode (a Chamfer energy -- each
// partial finds its own mode), gridded over the plausible range
// and golden-refined. No combinatorial matching: the claims
// fall out of the tolerance applied to each partial's nearest
// mode.
//
// The decay fit rides the package's own damping model
// (solve_modal): zeta(f) = z0 + a (1000/f) + b (f/1000) in
// ratios, so sigma(f) = zeta * 2 pi f = A f + B + C f^2 --
// LINEAR in the three coefficients, an ordinary amplitude-
// weighted least squares on the claimed partials' measured
// (f, sigma). The fitted values convert back to the decompose's
// PERCENT attributes (@damping, @dampalpha, @dampbeta).
//
// The free parameter: each family's canonical parameterization
// (the physics structs' defaults) with ONE parameter back-solved
// from f1 -- youngs for bar/beam/rod, tension for the string,
// length for the tube. A PIN (from the inbound dictionary)
// removes a degree of freedom: pinning the free parameter moves
// the back-solve to its canonical partner (pin youngs on a bar
// and the LENGTH is back-solved); pinning both makes the ladder
// fully determined -- a pure EVALUATION of your structure
// against the recording (the validation mode).

enum class match_family {
    bar, beam, string, rod, tube_open, tube_stopped,
    membrane, plate, circular
};

/// the family's name ("bar", ..., "tube"; the stopped tube is
/// internal -- the tube tries both variants and reports both)
inline const char* family_name(match_family f)
{
    switch (f) {
        case match_family::bar: return "bar";
        case match_family::beam: return "beam";
        case match_family::string: return "string";
        case match_family::rod: return "rod";
        case match_family::tube_open: return "tube";
        case match_family::tube_stopped: return "tube (stopped)";
        case match_family::membrane: return "membrane";
        case match_family::plate: return "plate";
        case match_family::circular: return "circular";
    }
    return "?";
}

/// the structure family from its attribute/dictionary name;
/// returns false for an unknown name (the caller cerrs)
inline bool family_from_name(const std::string& s, match_family& out)
{
    if (s == "bar") { out = match_family::bar; return true; }
    if (s == "beam") { out = match_family::beam; return true; }
    if (s == "string") { out = match_family::string; return true; }
    if (s == "rod") { out = match_family::rod; return true; }
    if (s == "tube") { out = match_family::tube_open; return true; }
    if (s == "membrane") { out = match_family::membrane; return true; }
    if (s == "plate") { out = match_family::plate; return true; }
    if (s == "circular") { out = match_family::circular; return true; }
    return false;
}

/// the Euler-Bernoulli characteristic root: the n-th (1-based)
/// root of cosh(beta) cos(beta) = +1 (free-free) or -1
/// (cantilever). Newton from the asymptotic start -- the tabulated
/// first roots seed the family whose asymptote converges slowly
/// (the cantilever's first root sits well away from 0.5 pi)
inline double euler_beta(bool free_free, size_t n)
{
    const double pi = 3.14159265358979323846;
    double b;
    if (free_free) {
        if (n == 1)
            b = 4.7300;   // the seed: the asymptote converges to
                          // the true root in a few steps anyway
        else
            b = (static_cast<double>(n) + 0.5) * pi;
    } else {
        if (n == 1)
            b = 1.8751;
        else if (n == 2)
            b = 4.6941;
        else
            b = (static_cast<double>(n) - 0.5) * pi;
    }
    const double sgn = free_free ? 1.0 : -1.0;
    for (int it = 0; it < 40; ++it) {
        const double ch = std::cosh(b), sh = std::sinh(b);
        const double co = std::cos(b), si = std::sin(b);
        const double f = ch * co - sgn;
        const double df = sh * co - ch * si;
        if (!(std::fabs(df) > 1.0e-14))
            break;
        const double step = f / df;
        b -= step;
        if (std::fabs(step) < 1.0e-13)
            break;
    }
    return b;
}

/// the circular drum head's Bessel zeros beta_mn: the n-th zero of
/// J_m, m = 0..7, n = 1..5 (40 lattice points -- enough for any
/// drum-head fit; max_modes beyond the table leaves the extra
/// partials unclaimed). the tabulated values carry 6 decimals --
/// relative precision far under the match tolerance
inline double bessel_zero(long m, long n)
{
    static const double z[8][5] = {
        { 2.404826, 5.520078, 8.653728, 11.791534, 14.930917 },
        { 3.831706, 7.015587, 10.173468, 13.323689, 16.470630 },
        { 5.135622, 8.417244, 11.619841, 14.795952, 17.959819 },
        { 6.380162, 9.761023, 13.015201, 16.223466, 19.409416 },
        { 7.588342, 11.064709, 14.372537, 17.615970, 20.826933 },
        { 8.771484, 12.338604, 15.700174, 18.980133, 22.217900 },
        { 9.936110, 13.589290, 17.009021, 20.320789, 23.586018 },
        { 11.086399, 14.821269, 18.287582, 21.641541, 24.934915 },
    };
    if (m < 0 || m > 7 || n < 1 || n > 5)
        return 0.0;
    return z[m][n - 1];
}

/// the (0,1) mode's AIR-LOADING drop factor: the strength
/// constant matches family_ladder_2d's circular branch (C = 2.34,
/// c_01 = mu_1^2 = 0.186906 from the tabulated J1), so the
/// ladder, evaluate_f1 and the back-solve agree on the same
/// physics
inline double circular_air_drop(double air)
{
    air = std::max(0.0, std::min(1.0, air));
    return std::sqrt(std::max(1.0e-6, 1.0 - air * 2.34 * 0.186906));
}

/// the 2d families' mode lattices as ratios to the lowest mode.
/// aspect = height/width <= 1 (the fitted parameter alongside the
/// scale). membrane: f_mn/f_11 = sqrt(m^2 + (aspect n)^2) /
/// sqrt(1 + aspect^2); plate: (m^2 + aspect^2 n^2) / (1 + aspect^2)
/// (LINEAR in m^2 -- the bending stiffness); circular: the Bessel
/// ratios beta_mn / beta_01 (aspect unused). the (m, n) lattice is
/// generated, sorted ascending, NEAR-DEGENERATE entries deduped
/// (a square's (m,n)/(n,m) pairs), capped at n entries
inline std::vector<double> family_ladder_2d(match_family fam, double aspect,
                                            size_t n, double air = 0.0)
{
    std::vector<double> q;
    aspect = std::max(0.05, std::min(1.0, aspect));
    if (fam == match_family::circular) {
        // THE AIR-LOADED BESSEL LADDER (the drum round): a real
        // head is not a membrane in vacuum -- the enclosed cavity
        // bends the ideal ratios, and the vacuum ladder capped
        // every deviant partial, which is why real drums lost
        // circular to the plate lattice's free aspect. the two
        // coupling mechanisms, both closed-form from the
        // tabulated zeros:
        //   the (0,n) modes change the cavity's net volume; the
        //   compression spring couples the two heads' matching
        //   modes, and the selectivity is the mean-value
        //   integral SQUARED: mu_n = 2 J1(beta_0n)/beta_0n
        //   (concentrated on (0,1) -- the higher (0,n)'s rings
        //   cancel, mu_2 is 28 percent of mu_1);
        //   the (m>=1,n) modes barely change the volume but
        //   slosh the cavity air sideways; the added-mass
        //   selectivity is the shape-energy ratio 2/beta^2
        //   (strongest on (1,1)).
        // one swept strength lambda in [0,1] rides both at these
        // relative weights; the strength constant calibrates so
        // lambda = 1 is a ~25 percent (0,1) drop -- the strongly-
        // loaded end of real drums. lambda = 0 is the vacuum
        // ladder the family shipped with
        air = std::max(0.0, std::min(1.0, air));
        const double C = 2.34;
        const double b01 = bessel_zero(0, 1);
        auto corr = [air, C](long m, long j, double b) {
            double c = 0.0;
            if (m == 0) {
                // J1 at the (0,n) zeros: the standard tabulated
                // values (6 decimals, matching bessel_zero)
                static const double j1z[5] = { 0.519147, -0.340265,
                    0.271462, -0.232460, 0.207273 };
                const double mu = (j >= 1 && j <= 5)
                    ? 2.0 * j1z[j - 1] / b : 0.0;
                c = mu * mu;
            } else {
                c = 2.0 / (b * b);
            }
            return std::sqrt(std::max(1.0e-6, 1.0 - air * C * c));
        };
        const double f01 = b01 * corr(0, 1, b01);
        for (long m = 0; m <= 7; ++m)
            for (long j = 1; j <= 5; ++j) {
                const double b = bessel_zero(m, j);
                if (b > 0.0)
                    q.push_back(b * corr(m, j, b) / f01);
            }
    } else if (fam == match_family::membrane) {
        const double f11 = std::sqrt(1.0 + aspect * aspect);
        const long M = 12;
        for (long m = 1; m <= M; ++m)
            for (long j = 1; j <= M; ++j)
                q.push_back(std::sqrt(static_cast<double>(m * m)
                    + aspect * aspect * static_cast<double>(j * j)) / f11);
    } else {   // plate
        const double f11 = 1.0 + aspect * aspect;
        const long M = 12;
        for (long m = 1; m <= M; ++m)
            for (long j = 1; j <= M; ++j)
                q.push_back((static_cast<double>(m * m)
                    + aspect * aspect * static_cast<double>(j * j)) / f11);
    }
    std::sort(q.begin(), q.end());
    // dedupe near-degenerates (relative 1e-9): a square membrane's
    // (m,n)/(n,m) pairs are ONE frequency
    std::vector<double> out;
    out.reserve(q.size());
    for (double v : q) {
        if (out.empty() || v > out.back() * (1.0 + 1.0e-9))
            out.push_back(v);
        if (out.size() >= n)
            break;
    }
    if (out.size() > n)
        out.resize(n);
    return out;
}

/// the frequency ladder as ratios f_n / f_1, n modes. the 2d
/// families take the aspect (default 1 -- the square; the object
/// passes the fitted/pinned aspect)
inline std::vector<double> family_ladder(match_family fam, size_t n,
                                         double aspect = 1.0,
                                          double air = 0.0)
{
    std::vector<double> q;
    q.reserve(n);
    switch (fam) {
        case match_family::string: {
            // THE INHARMONIC LADDER (the stiff-string round): a
            // real wire is not a string without stiffness -- the
            // bending stretches the ideal harmonic ratios (the
            // piano's stretched partials), and the pinned-pinned
            // stiff string is EXACT: f_n = (n/2L) sqrt(T/mu)
            // sqrt(1 + B n^2) with B = pi^2 E I / (T L^2) the
            // inharmonicity coefficient (the air parameter slot
            // carries B here; 0 = the ideal harmonic ladder the
            // family shipped with)
            const double B = std::max(0.0, air);
            const double b1 = std::sqrt(1.0 + B);
            for (size_t i = 1; i <= n; ++i) {
                const double fi = static_cast<double>(i);
                q.push_back(fi * std::sqrt(1.0 + B * fi * fi) / b1);
            }
            break;
        }
        case match_family::rod:
        case match_family::tube_open:
            for (size_t i = 1; i <= n; ++i)
                q.push_back(static_cast<double>(i));
            break;
        case match_family::tube_stopped:
            for (size_t i = 0; i < n; ++i)
                q.push_back(2.0 * static_cast<double>(i) + 1.0);
            break;
        case match_family::bar:
        case match_family::beam: {
            const bool ff = fam == match_family::bar;
            const double b1 = euler_beta(ff, 1);
            for (size_t i = 1; i <= n; ++i) {
                const double bi = euler_beta(ff, i);
                q.push_back((bi / b1) * (bi / b1));
            }
            break;
        }
        case match_family::membrane:
        case match_family::plate:
            return family_ladder_2d(fam, aspect, n);
        case match_family::circular:
            return family_ladder_2d(fam, aspect, n, air);
    }
    return q;
}


/// a family's physical parameterization: the canonical defaults
/// (the physics structs') with optional PINs (from the inbound
/// dictionary -- a present key is pinned, an absent one stays
/// canonical or is back-solved)
struct structure_params_t {
    // bar / beam / rod / string (the shared length keys)
    double length = 0.6;
    bool length_pinned = false;
    double youngs = 2.0e11;
    bool youngs_pinned = false;
    double density = 7850.0;
    double area = 1.8e-4;
    double inertia = 5.4e-10;
    long elements = 32;
    // string
    double tension = 80.0;
    bool tension_pinned = false;
    // string (the stiffness pair: a pinned area solves the
    // material, a pinned youngs anchors it -- the DEFAULT anchors
    // youngs at the canonical steel and solves the wire's gauge)
    bool string_area_pinned = false;
    // tube (the string and the tube carry their own canonical
    // lengths -- the wire and the pipe -- so a pinned "length"
    // routes to the active family)
    double string_area = 5.0e-8;
    double tube_length = 0.5;
    double radius = 0.01;
    double temperature = 20.0;
    bool temperature_pinned = false;
    // the 2d families: membrane / plate (a rectangle -- width is
    // the LONGER side by convention, the fitted aspect height/
    // width <= 1) and circular (radius reuses the tube's key --
    // per-family canonical, like "length")
    double width = 0.5;
    bool width_pinned = false;
    bool radius_pinned = false;   ///< circular (the tube shares the
                                  ///< field but never pins it)
    double air = 0.0;            ///< circular: the AIR LOADING
                                  ///< strength (0 = the vacuum Bessel
                                  ///< ladder; 1 = strongly loaded --
                                  ///< the fit's second parameter)
    bool air_pinned = false;
    double height = 0.3;
    bool height_pinned = false;
    double thickness = 0.003;    ///< plate (the decompose's canonical)
    double poisson = 0.3;
    // pinned damping (from the inbound dictionary): negative =
    /// FIT by the least squares; >= 0 = use this value and skip
    /// the fit (the round-trip contract: a dump fed back pins
    /// the fit's own damping output and reproduces it)
    double damping_pct = -1.0;
    double dampalpha_pct = -1.0;
    double dampbeta_pct = -1.0;
};

/// one family's pin section -- the constraints dictionary's
/// per-family sub-dictionary (the engine's own vocabulary is
/// pins -- the *_pinned flags; the Max surface is the
/// constraints message). a PRESENT key pins its value (the fit
/// holds it instead of the canonical default); the solve-pair
/// fields additionally set the back-solve routing flags (the
/// struct's own *_pinned machinery, engine-ready). the parse
/// is family-aware: the accepted key set is the PHYSICAL
/// schema getfit emits for that family (plus the damping
/// triple), ONE vocabulary routed at this boundary -- the
/// section's length is the active family's long dimension (the
/// tube's pipe, routed to tube_length + the length_pinned
/// flag, the engine's own convention), and its area is the
/// active family's cross-section (the string's wire, routed
/// to string_area) -- and circular's radius takes the routing
/// flag while the tube's bore is a plain anchor (never
/// back-solved)
struct pin_section_t {
    structure_params_t params;   ///< the present keys' values
    bool has_length = false;
    bool has_youngs = false;
    bool has_tension = false;
    bool has_temperature = false;
    bool has_density = false;
    bool has_area = false;
    bool has_inertia = false;
    bool has_string_area = false;
    bool has_tube_length = false;
    bool has_radius = false;
    bool has_width = false;
    bool has_height = false;
    bool has_thickness = false;
    bool has_poisson = false;
    bool has_air = false;
    bool has_elements = false;
    bool has_damping = false;
    bool has_dampalpha = false;
    bool has_dampbeta = false;

    bool any() const
    {
        return has_length || has_youngs || has_tension
            || has_temperature || has_density || has_area
            || has_inertia || has_string_area || has_tube_length
            || has_radius || has_width || has_height
            || has_thickness || has_poisson || has_air
            || has_elements || has_damping || has_dampalpha
            || has_dampbeta;
    }
};

/// parse one family's section from ordered (key, value) entries
/// (the object side extracts them from the Max sub-dictionary).
/// present keys land in out; keys that are not part of the
/// family's physical schema land in unknown and the parse
/// returns false -- a hand-authored pin dict must not silently
/// no-op, so the caller refuses the whole dictionary on any
/// unknown key
inline bool parse_pin_section(match_family fam,
                               const std::vector<std::pair<std::string,
                                                          double>>& entries,
                               pin_section_t& out,
                               std::vector<std::string>& unknown)
{
    out = pin_section_t{};
    bool ok = true;
    for (const auto& e : entries) {
        const std::string& k = e.first;
        const double v = e.second;
        // the damping triple: every family (getfit emits it; the
        // engine's contract -- >= 0 pins, absent = the fit)
        if (k == "damping") {
            out.params.damping_pct = v;
            out.has_damping = true;
            continue;
        }
        if (k == "dampalpha") {
            out.params.dampalpha_pct = v;
            out.has_dampalpha = true;
            continue;
        }
        if (k == "dampbeta") {
            out.params.dampbeta_pct = v;
            out.has_dampbeta = true;
            continue;
        }
        bool known = false;
        switch (fam) {
            case match_family::bar:
            case match_family::beam:
                known = true;
                if (k == "length") { out.params.length = v; out.has_length = true; }
                else if (k == "youngs") { out.params.youngs = v; out.has_youngs = true; }
                else if (k == "density") { out.params.density = v; out.has_density = true; }
                else if (k == "area") { out.params.area = v; out.has_area = true; }
                else if (k == "inertia") { out.params.inertia = v; out.has_inertia = true; }
                else if (k == "elements") { out.params.elements = static_cast<long>(v); out.has_elements = true; }
                else known = false;
                break;
            case match_family::string:
                known = true;
                if (k == "length") { out.params.length = v; out.has_length = true; }
                else if (k == "tension") { out.params.tension = v; out.has_tension = true; }
                else if (k == "density") { out.params.density = v; out.has_density = true; }
                else if (k == "area") {   // the wire's cross-section, routed
                    out.params.string_area = v;
                    out.has_string_area = true;
                }
                else if (k == "youngs") {   // the stiffness (0 = ideal): a
                    // pinned youngs pins the inharmonicity through
                    // the physics instead of sweeping it
                    out.params.youngs = v;
                    out.has_youngs = true;
                }
                else if (k == "elements") { out.params.elements = static_cast<long>(v); out.has_elements = true; }
                else known = false;
                break;
            case match_family::rod:
                known = true;
                if (k == "length") { out.params.length = v; out.has_length = true; }
                else if (k == "youngs") { out.params.youngs = v; out.has_youngs = true; }
                else if (k == "density") { out.params.density = v; out.has_density = true; }
                else if (k == "area") { out.params.area = v; out.has_area = true; }
                else if (k == "elements") { out.params.elements = static_cast<long>(v); out.has_elements = true; }
                else known = false;
                break;
            case match_family::tube_open:
            case match_family::tube_stopped:
                known = true;
                if (k == "length") {   // the pipe, routed to the tube's
                    // own field + the engine's routing flag
                    out.params.tube_length = v;
                    out.has_tube_length = true;
                }
                else if (k == "radius") { out.params.radius = v; out.has_radius = true; }
                else if (k == "temperature") { out.params.temperature = v; out.has_temperature = true; }
                else known = false;
                break;
            case match_family::membrane:
                known = true;
                if (k == "width") { out.params.width = v; out.has_width = true; }
                else if (k == "height") { out.params.height = v; out.has_height = true; }
                else if (k == "tension") { out.params.tension = v; out.has_tension = true; }
                else if (k == "density") { out.params.density = v; out.has_density = true; }
                else known = false;
                break;
            case match_family::plate:
                known = true;
                if (k == "width") { out.params.width = v; out.has_width = true; }
                else if (k == "height") { out.params.height = v; out.has_height = true; }
                else if (k == "thickness") { out.params.thickness = v; out.has_thickness = true; }
                else if (k == "youngs") { out.params.youngs = v; out.has_youngs = true; }
                else if (k == "density") { out.params.density = v; out.has_density = true; }
                else if (k == "poisson") { out.params.poisson = v; out.has_poisson = true; }
                else known = false;
                break;
            case match_family::circular:
                known = true;
                if (k == "radius") { out.params.radius = v; out.has_radius = true; }
                else if (k == "tension") { out.params.tension = v; out.has_tension = true; }
                else if (k == "density") { out.params.density = v; out.has_density = true; }
                else if (k == "air") { out.params.air = v; out.has_air = true; }
                else known = false;
                break;
        }
        if (!known) {
            unknown.push_back(k);
            ok = false;
        }
    }
    return ok;
}

/// overlay one family's parsed section onto the fit's canonical
/// params (mutates p): present keys' values + the back-solve
/// routing flags. family-blind -- the tube's radius sets
/// radius_pinned too, which the engine ignores for the tube (the
/// bore is never back-solved), harmless by construction
inline void apply_pin_section(const pin_section_t& pins, structure_params_t& p)
{
    if (pins.has_length) { p.length = pins.params.length; p.length_pinned = true; }
    if (pins.has_youngs) { p.youngs = pins.params.youngs; p.youngs_pinned = true; }
    if (pins.has_tension) { p.tension = pins.params.tension; p.tension_pinned = true; }
    if (pins.has_temperature) {
        p.temperature = pins.params.temperature;
        p.temperature_pinned = true;
    }
    if (pins.has_tube_length) {
        p.tube_length = pins.params.tube_length;
        p.length_pinned = true;   // the engine's tube routing flag
    }
    if (pins.has_radius) { p.radius = pins.params.radius; p.radius_pinned = true; }
    if (pins.has_width) { p.width = pins.params.width; p.width_pinned = true; }
    if (pins.has_height) { p.height = pins.params.height; p.height_pinned = true; }
    if (pins.has_air) { p.air = pins.params.air; p.air_pinned = true; }
    if (pins.has_density) p.density = pins.params.density;
    if (pins.has_area) p.area = pins.params.area;
    if (pins.has_inertia) p.inertia = pins.params.inertia;
    if (pins.has_string_area) {
        p.string_area = pins.params.string_area;
        p.string_area_pinned = true;   // the stiffness pair's flip:
                                       // the measured gauge solves the
                                       // material
    }
    if (pins.has_thickness) p.thickness = pins.params.thickness;
    if (pins.has_poisson) p.poisson = pins.params.poisson;
    if (pins.has_elements) p.elements = pins.params.elements;
    if (pins.has_damping) p.damping_pct = pins.params.damping_pct;
    if (pins.has_dampalpha) p.dampalpha_pct = pins.params.dampalpha_pct;
    if (pins.has_dampbeta) p.dampbeta_pct = pins.params.dampbeta_pct;
}

/// the section's present keys as (name, value) pairs in a fixed
/// order -- the getconstraints emission and the console note (only
/// the PINNED keys travel, the recall grammar). ONE vocabulary:
/// the presence flags disambiguate (a tube section only ever has
/// has_tube_length, a string only has_string_area), so both
/// spellings report the plain name
inline std::vector<std::pair<const char*, double>>
pin_entries(const pin_section_t& s)
{
    std::vector<std::pair<const char*, double>> out;
    if (s.has_length) out.emplace_back("length", s.params.length);
    else if (s.has_tube_length) out.emplace_back("length", s.params.tube_length);
    if (s.has_youngs) out.emplace_back("youngs", s.params.youngs);
    if (s.has_tension) out.emplace_back("tension", s.params.tension);
    if (s.has_temperature) out.emplace_back("temperature", s.params.temperature);
    if (s.has_density) out.emplace_back("density", s.params.density);
    if (s.has_string_area) out.emplace_back("area", s.params.string_area);
    else if (s.has_area) out.emplace_back("area", s.params.area);
    if (s.has_inertia) out.emplace_back("inertia", s.params.inertia);
    if (s.has_radius) out.emplace_back("radius", s.params.radius);
    if (s.has_width) out.emplace_back("width", s.params.width);
    if (s.has_height) out.emplace_back("height", s.params.height);
    if (s.has_thickness) out.emplace_back("thickness", s.params.thickness);
    if (s.has_poisson) out.emplace_back("poisson", s.params.poisson);
    if (s.has_air) out.emplace_back("air", s.params.air);
    if (s.has_elements) out.emplace_back("elements", static_cast<double>(s.params.elements));
    if (s.has_damping) out.emplace_back("damping", s.params.damping_pct);
    if (s.has_dampalpha) out.emplace_back("dampalpha", s.params.dampalpha_pct);
    if (s.has_dampbeta) out.emplace_back("dampbeta", s.params.dampbeta_pct);
    return out;
}

/// the fitted aspect from the physical params: the membrane's and
/// the plate's height/width (the plate's LADDER squares it
/// internally -- f_mn/fa = m^2 + rho^2 n^2), the circular's 1 (a
/// single scalar ladder). the width is the longer side by
/// convention, so the aspect is <= 1
inline double family_aspect(match_family fam, const structure_params_t& p)
{
    double a = p.width, b = p.height;
    if (b > a)
        std::swap(a, b);   // the width is the longer side
    double r = (a > 0.0) ? b / a : 1.0;
    if (fam == match_family::circular)
        r = 1.0;
    return std::max(0.05, std::min(1.0, r));
}

/// the pair whose pins decide the fit: (free, partner). fully
/// pinned = an evaluation (no search). the canonical default of
/// the NOT-free, NOT-pinned member stays put and the free one is
/// back-solved from f1
inline bool family_fully_pinned(match_family fam, const structure_params_t& p)
{
    switch (fam) {
        case match_family::bar:
        case match_family::beam:
            return p.youngs_pinned && p.length_pinned;
        case match_family::string:
            // the stiffness is in the frequencies and the
            // stiffness pair is (area, youngs): a string needs
            // the scale pair (length, tension) AND the stiffness
            // pair closed before there is nothing left to fit
            return p.tension_pinned && p.length_pinned
                && p.youngs_pinned && p.string_area_pinned;
        case match_family::rod:
            return p.youngs_pinned && p.length_pinned;
        case match_family::tube_open:
        case match_family::tube_stopped:
            return p.length_pinned && p.temperature_pinned;
        case match_family::membrane:
        case match_family::plate:
            // the three the back-solve consumes: width + height
            // fix the aspect, tension (membrane) / youngs (plate)
            // fixes the scale
            return (p.width_pinned && p.height_pinned && p.tension_pinned)
                || (fam == match_family::plate && p.width_pinned
                    && p.height_pinned && p.youngs_pinned);
        case match_family::circular:
            return p.radius_pinned && p.tension_pinned;
    }
    return false;
}

/// the wire's bending moment from its (round) cross-section:
/// I = pi r^4 / 4 with A = pi r^2, so I = A^2 / (4 pi)
inline double string_inertia(double area)
{
    return area * area / (4.0 * 3.14159265358979323846);
}

/// the string's INHARMONICITY coefficient B = pi^2 E I / (T L^2)
/// (the pinned-pinned stiff string is exact: f_n = (n/2L)
/// sqrt(T/mu) sqrt(1 + B n^2)). 0 = the ideal string
inline double string_stiff_b(double youngs, double area,
                             double tension, double length)
{
    if (youngs <= 0.0 || tension <= 0.0 || length <= 0.0)
        return 0.0;
    return 3.14159265358979323846 * 3.14159265358979323846
        * youngs * string_inertia(area) / (tension * length * length);
}

/// THE DISPLAY UNITS (the package round, the engineering-
/// datasheet convention): youngs in GPa, area in mm^2, inertia
/// in mm^4 on every Max-facing surface, matching the decompose's
/// own attributes -- E = 200 GPa with rho = 7850 kg/m^3 is how
/// material datasheets state steel. the engine and this header
/// stay SI; these are the ONE-SITE conversions the object
/// boundary owns (the ex-router pattern: one conversion site
/// per boundary, round-trip tested -- a boundary anywhere else
/// is the reed's kPa class of bug)
inline double youngs_to_display(double pa) { return pa * 1.0e-9; }
inline double youngs_from_display(double gpa) { return gpa * 1.0e9; }
inline double area_to_display(double m2) { return m2 * 1.0e6; }
inline double area_from_display(double mm2) { return mm2 * 1.0e-6; }
inline double inertia_to_display(double m4) { return m4 * 1.0e12; }
inline double inertia_from_display(double mm4) { return mm4 * 1.0e-12; }

/// f1 from the parameters (the evaluation mode): the fully
/// determined ladder's fundamental
inline double evaluate_f1(match_family fam, const structure_params_t& p)
{
    const double pi = 3.14159265358979323846;
    switch (fam) {
        case match_family::bar:
        case match_family::beam: {
            const double b1 = euler_beta(fam == match_family::bar, 1);
            const double S = std::sqrt(p.youngs * p.inertia / (p.density * p.area));
            return b1 * b1 * S / (2.0 * pi * p.length * p.length);
        }
        case match_family::string: {
            const double mu = p.density * p.string_area;
            // the stiffness lives in the frequencies now: f1
            // carries the sqrt(1+B) stretch (youngs 0 = ideal)
            const double B = string_stiff_b(p.youngs, p.string_area,
                                            p.tension, p.length);
            return std::sqrt(p.tension / mu) / (2.0 * p.length)
                * std::sqrt(1.0 + B);
        }
        case match_family::rod: {
            const double c = std::sqrt(p.youngs / p.density);
            return c / (2.0 * p.length);
        }
        case match_family::tube_open: {
            const double c = 331.3 + 0.606 * p.temperature;
            return c / (2.0 * p.tube_length);
        }
        case match_family::tube_stopped: {
            const double c = 331.3 + 0.606 * p.temperature;
            return c / (4.0 * p.tube_length);
        }
        case match_family::membrane: {
            // f_11 = sqrt(fa^2 + fb^2), fa = sqrt(T/sigma)/(2a)
            const double cs = std::sqrt(p.tension / std::max(p.density, 1e-12));
            const double fa = cs / (2.0 * std::max(p.width, 1e-12));
            const double fb = cs / (2.0 * std::max(p.height, 1e-12));
            return std::sqrt(fa * fa + fb * fb);
        }
        case match_family::plate: {
            // f_mn = m^2 fa + n^2 fb, fa = c/a^2, c = (pi/2) sqrt(D/rho h)
            const double nu = std::max(0.0, std::min(0.49, p.poisson));
            const double D = p.youngs * std::pow(p.thickness, 3.0)
                / (12.0 * (1.0 - nu * nu));
            const double c = (3.14159265358979323846 / 2.0)
                * std::sqrt(D / std::max(p.density * p.thickness, 1e-12));
            const double fa = c / (p.width * p.width);
            const double fb = c / (p.height * p.height);
            return fa + fb;
        }
        case match_family::circular: {
            // f_01 = beta_01 sqrt(T/sigma) / (2 pi R), times the
            // air-loading drop (the fit's f1 is the DROPPED
            // fundamental the recording shows)
            const double cs = std::sqrt(p.tension / std::max(p.density, 1e-12));
            return bessel_zero(0, 1) * cs
                / (2.0 * 3.14159265358979323846 * std::max(p.radius, 1e-12))
                * circular_air_drop(p.air);
        }
    }
    return 0.0;
}

/// back-solve the free parameter from f1 (the search already
/// ran). mutates params in place. aspect is the 2d families'
/// fitted second parameter; stiff_b the string's fitted
/// inharmonicity (the sweep's value -- the string's ladder
/// and its parameterization must agree)
inline void backsolve_from_f1(match_family fam, structure_params_t& p, double f1,
                              double aspect = 1.0, double stiff_b = 0.0)
{
    const double pi = 3.14159265358979323846;
    switch (fam) {
        case match_family::bar:
        case match_family::beam: {
            const double b1 = euler_beta(fam == match_family::bar, 1);
            if (p.youngs_pinned && !p.length_pinned) {
                // length free: L^2 = beta1^2 S / (2 pi f1)
                const double S = std::sqrt(p.youngs * p.inertia / (p.density * p.area));
                p.length = std::sqrt(b1 * b1 * S / (2.0 * pi * f1));
            } else {
                // youngs free (the default): E = (2 pi f1 L^2 / beta1^2)^2 rho A / I
                const double s2 = 2.0 * pi * f1 * p.length * p.length / (b1 * b1);
                p.youngs = s2 * s2 * p.density * p.area / p.inertia;
            }
            break;
        }
        case match_family::string: {
            // THE ANCHORED STIFF STRING (the piano round, second
            // cut): the material is the standard quantity and the
            // gauge the instrument's -- the observables fix the
            // invariants T/A and E*A, and the DEFAULT anchors
            // youngs at the canonical steel (or your pinned
            // material) and solves the WIRE GAUGE from the
            // measured inharmonicity. a pinned area flips the
            // pair (the measured gauge solves the material); the
            // floor-B fit carries the IDEAL annotation -- an
            // unmeasurable stretch determines no gauge
            const double mu = p.density * p.string_area;
            if (stiff_b < 1.0e-7 && !p.youngs_pinned
                && !p.string_area_pinned) {
                p.youngs = 0.0;
                p.inertia = 0.0;
                if (p.tension_pinned && !p.length_pinned) {
                    p.length = std::sqrt(p.tension / mu)
                        * std::sqrt(1.0 + stiff_b) / (2.0 * f1);
                } else if (!p.tension_pinned) {
                    p.tension = mu * std::pow(2.0 * p.length * f1, 2.0)
                        / (1.0 + stiff_b);
                }
                break;
            }
            if (p.tension_pinned && p.length_pinned) {
                // the scale over-determined: the gauge from the
                // scale, the material from the stretch
                p.string_area = p.tension * (1.0 + stiff_b)
                    / (4.0 * p.density * p.length * p.length
                       * f1 * f1);
                p.inertia = string_inertia(p.string_area);
                if (!p.youngs_pinned)
                    p.youngs = 4.0 * stiff_b * p.tension
                        * p.length * p.length
                        / (pi * p.string_area * p.string_area);
                break;
            }
            if (p.string_area_pinned) {
                // the measured gauge: the scale at YOUR wire, the
                // material solved from the stretch -- or the IDEAL
                // annotation when the stretch is unmeasurable (a
                // floor-B fit determines no material)
                if (!p.tension_pinned)
                    p.tension = mu * std::pow(2.0 * p.length * f1, 2.0)
                        / (1.0 + stiff_b);
                else
                    p.length = std::sqrt(p.tension / mu)
                        * std::sqrt(1.0 + stiff_b) / (2.0 * f1);
                p.inertia = string_inertia(p.string_area);
                if (stiff_b < 1.0e-7) {
                    p.youngs = 0.0;
                    p.inertia = 0.0;
                } else if (!p.youngs_pinned) {
                    p.youngs = stiff_b * p.tension * p.length
                        * p.length / (pi * pi * p.inertia);
                }
                break;
            }
            // the DEFAULT (and the pinned material): youngs is
            // the ANCHOR, the gauge solved from the invariants
            //   A = 16 rho B L^4 f1^2 / (pi E (1+B))   [E*A]
            //   T = rho A (2 L f1)^2 / (1+B)          [T/A]
            // (the tension-pinned corner: the sixth-root length
            // from the pair)
            {
                const double E = p.youngs;
                if (p.tension_pinned && !p.length_pinned) {
                    //   A = T(1+B)/(4 rho L^2 f1^2) and
                    //   A^2 = 4 B T L^2 /(pi E) ->
                    //   L^6 = pi E T (1+B)^2 / (64 B rho^2 f1^4)
                    const double x = pi * E * p.tension
                        * std::pow(1.0 + stiff_b, 2.0)
                        / (64.0 * stiff_b * p.density * p.density
                           * std::pow(f1, 4.0));
                    p.length = std::pow(x, 1.0 / 6.0);
                    p.string_area = p.tension * (1.0 + stiff_b)
                        / (4.0 * p.density * p.length * p.length
                           * f1 * f1);
                } else {
                    p.string_area = 16.0 * p.density * stiff_b
                        * std::pow(p.length, 4.0) * f1 * f1
                        / (pi * E * (1.0 + stiff_b));
                }
            }
            // the tension at the implied/pinned gauge and length
            {
                const double mu2 = p.density * p.string_area;
                if (!p.tension_pinned)
                    p.tension = mu2 * std::pow(2.0 * p.length * f1, 2.0)
                        / (1.0 + stiff_b);
            }
            p.inertia = string_inertia(p.string_area);
            break;
        }
        case match_family::rod: {
            if (p.youngs_pinned && !p.length_pinned)
                p.length = std::sqrt(p.youngs / p.density) / (2.0 * f1);
            else
                p.youngs = p.density * std::pow(2.0 * p.length * f1, 2.0);
            break;
        }
        case match_family::tube_open:
        case match_family::tube_stopped: {
            // THE ANCHORED TUBE (the piano round's sibling): the
            // air temperature is the standard quantity (~always
            // 20 C) and the pipe length the instrument's -- the
            // DEFAULT anchors the air at the canonical (or your
            // pinned) temperature and solves the PIPE LENGTH. a
            // pinned length flips the pair (the measured pipe
            // solves the air). the old default was backwards and
            // back-solved the temperature against the canonical
            // 0.5 m pipe -- the -222 C class of confident
            // absurdities
            const bool stopped = fam == match_family::tube_stopped;
            if (p.length_pinned && !p.temperature_pinned) {
                const double c = p.tube_length * f1 * (stopped ? 4.0 : 2.0);
                p.temperature = (c - 331.3) / 0.606;
            } else {
                const double c = 331.3 + 0.606 * p.temperature;
                p.tube_length = c / (stopped ? 4.0 : 2.0) / f1;
            }
            break;
        }
        case match_family::membrane: {
            // the aspect rho = A/B = height/width (A the WIDTH
            // side's scale, B the HEIGHT side's -- B the bigger on
            // a wide membrane). f_11 = sqrt(A^2 + B^2) =
            // B sqrt(1+rho^2), so B = f1 / sqrt(1+rho^2) and
            // c = 2 height B -> the tension (the FIRST CUT took
            // the scale from the WIDTH side and the round trip
            // through evaluate_f1 came back 285 for a 190 fit --
            // the scratch debug caught it)
            const double rho = std::max(0.05, std::min(1.0, aspect));
            const double B = f1 / std::sqrt(1.0 + rho * rho);
            if (p.height_pinned && !p.width_pinned)
                p.width = p.height / rho;   // width the longer side
            else if (!p.height_pinned)
                p.height = p.width * rho;
            const double sigma = std::max(p.density, 1e-12);
            p.tension = sigma * std::pow(2.0 * p.height * B, 2.0);
            break;
        }
        case match_family::plate: {
            // fa = f1 / (1+rho^2)... no: the plate's ladder
            // parameter IS h/w (the lattice squares it internally:
            // f_mn/fa = m^2 + rho^2 n^2). f_11 = fa(1+rho^2),
            // c = fa width^2 -> youngs from D = E h^3 / 12(1-nu^2)
            const double rho = std::max(0.05, std::min(1.0, aspect));
            const double B = f1 / (1.0 + rho * rho);   // the height side
            if (p.height_pinned && !p.width_pinned)
                p.width = p.height / rho;
            else if (!p.height_pinned)
                p.height = p.width * rho;
            const double nu = std::max(0.0, std::min(0.49, p.poisson));
            const double c = B * p.height * p.height;
            const double Drh = std::pow(2.0 * c
                / 3.14159265358979323846, 2.0);   // D/(rho h)
            p.youngs = Drh * p.density * p.thickness * 12.0 * (1.0 - nu * nu)
                / std::pow(p.thickness, 3.0);
            break;
        }
        case match_family::circular: {
            // the measured f1 is the DROPPED fundamental: undo the
            // air loading before the vacuum relation
            const double sigma = std::max(p.density, 1e-12);
            const double cs = 2.0 * 3.14159265358979323846 * p.radius * f1
                / (bessel_zero(0, 1) * circular_air_drop(p.air));
            p.tension = sigma * cs * cs;
            break;
        }
    }
}

/// the damping model's sigma at one frequency (solve_modal's
/// convention: zeta(f) = zeta + alpha (1000/f) + beta (f/1000),
/// clamped below critical, sigma = zeta * omega). the ladder
/// emission recomputes the sigmas at the ANALYTIC frequencies
/// so the model's damping rides the frequencies the fit
/// actually solved -- never the grid's compressed ones.
inline double damping_sigma(double f, double damping_zeta,
                            double damping_alpha, double damping_beta)
{
    const double omega = 2.0 * 3.14159265358979323846 * f;
    double zeta = damping_zeta;
    if (damping_alpha != 0.)
        zeta += damping_alpha * (1000. / f);
    if (damping_beta != 0.)
        zeta += damping_beta * (f / 1000.);
    if (zeta > 0.999)
        zeta = 0.999;   // over/critically damped: clamp (solve_modal's guard)
    return zeta * omega;
}

/// THE STRUCTURE EMISSION (the shared solve): family + back-solved
/// parameters + damping + mode count -> the solved (f, sigma,
/// mass) arrays and the mode shapes. used by the object's match
/// path AND its immediate dict emission (the model comes from the
/// dict alone, pure physics, no recording involved). the shapes
/// out-param carries EITHER a 1D position scan (128 rows,
/// grid_x == 0 -- the line families) OR the full 2D shape grid
/// (grid_x x grid_y rows, the decompose's output contract: raw
/// node grid for membrane and plate, the rectangular resample
/// for circular -- flat index x*grid_y + y) so the 2D models
/// land in mlmat.modal~ SPATIALLY: pickups, exciters and the
/// touch address (x, y) points on the real surface.
///
/// THE LADDER IS THE MODEL (the dispersion fix, the cello-at-F2
/// round): the fit's search, its claims and getfit's
/// predicted_f all grade against the ANALYTIC family ladder, but
/// the first emission reported the discrete builders'
/// eigenfrequencies -- and the finite-difference dispersion
/// compresses them by sin(n pi / 2S) / (n pi / 2S), S the
/// builder's segment count (the default string grid: S = 33 --
/// 1 percent low at mode 5, 10 percent at mode 16, 31 percent at
/// mode 30; the user's cello fit printed the sin(n pi/66) ladder
/// to a tenth of a percent while the peaks showed true harmonic
/// partials at 87.3 x n). every structure-matched model the fit
/// emitted carried the compression, and every downstream
/// "partial series" inherited the warp -- negative inharmonicity
/// that no physical string can have. the emission now speaks the
/// model the fit solved: evaluate_f1 x family_ladder at the same
/// back-solved params, with the sigmas recomputed at the true
/// frequencies. the builders supply the SHAPES and the MASSES
/// only -- their discretization error is second-order and they
/// have no analytic form for every family.
///
/// err carries diagnostics: solve failures return false with
/// err set; a SUCCESS with err non-empty is a warning (the
/// capped 2d lattices cannot supply every mode at very high
/// counts -- the analytic prefix is emitted and the solver's
/// discrete tail kept; the object prints it).
inline bool solve_structure_ladder(match_family fam,
                                    const structure_params_t& p,
                                    double damping_zeta, double damping_alpha,
                                    double damping_beta, size_t count,
                                    size_t grid_a, size_t grid_b,
                                    std::vector<double>& sf, std::vector<double>& ss,
                                    std::vector<double>& sm, arma::mat& shapes_scan,
                                    size_t& grid_x, size_t& grid_y,
                                    std::string& err)
{
    grid_x = 0;
    grid_y = 0;
    arma::mat K, M;
    modal_solution_t solution;
    std::string solve_err;
    switch (fam) {
        case match_family::bar:
        case match_family::beam: {
            beam_params_t bp;
            bp.elements = static_cast<size_t>(p.elements);
            bp.length = p.length;
            bp.youngs = p.youngs;
            bp.density = p.density;
            bp.area = p.area;
            bp.inertia = p.inertia;
            bp.free_free = fam == match_family::bar;
            build_beam(bp, K, M);
            solve_err = solve_modal(K, M, count,
                damping_zeta, damping_alpha, damping_beta, solution, 2);
            if (solve_err.empty())
                shapes_scan = resample_beam_shapes(solution.shapes, 128);
            break;
        }
        case match_family::string: {
            string_params_t sp;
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
            build_string(sp, K, M);
            solve_err = solve_modal(K, M, count,
                damping_zeta, damping_alpha, damping_beta, solution);
            if (solve_err.empty())
                shapes_scan = resample_node_shapes(solution.shapes, 128);
            break;
        }
        case match_family::rod: {
            rod_params_t rp;
            rp.springs = static_cast<size_t>(p.elements);
            rp.length = p.length;
            rp.youngs = p.youngs;
            rp.density = p.density;
            rp.area = p.area;
            build_rod(rp, K, M);
            solve_err = solve_modal(K, M, count,
                damping_zeta, damping_alpha, damping_beta, solution);
            if (solve_err.empty())
                shapes_scan = resample_node_shapes(solution.shapes, 128);
            break;
        }
        case match_family::tube_open:
        case match_family::tube_stopped: {
            tube_params_t tp;
            tp.nodes = static_cast<size_t>(p.elements);
            tp.length = p.tube_length;
            tp.radius = p.radius;
            tp.temperature = p.temperature;
            tp.sealed = fam == match_family::tube_stopped;
            build_tube(tp, K, M);
            solve_err = solve_modal(K, M, count,
                damping_zeta, damping_alpha, damping_beta, solution);
            if (solve_err.empty())
                shapes_scan = resample_node_shapes(solution.shapes, 128);
            break;
        }
        case match_family::membrane: {
            membrane_params_t mp;
            mp.nx = grid_a;
            mp.ny = grid_b;
            mp.width = std::max(p.width, p.height);
            mp.height = std::min(p.width, p.height);
            mp.tension = p.tension;
            mp.density = p.density;
            build_membrane(mp, K, M);
            solve_err = solve_modal(K, M, count,
                damping_zeta, damping_alpha, damping_beta, solution);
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
        case match_family::plate: {
            plate_params_t pp;
            pp.nx = grid_a;
            pp.ny = grid_b;
            pp.width = std::max(p.width, p.height);
            pp.height = std::min(p.width, p.height);
            pp.thickness = p.thickness;
            pp.youngs = p.youngs;
            pp.density = p.density;
            pp.poisson = p.poisson;
            build_plate(pp, K, M);
            solve_err = solve_modal(K, M, count,
                damping_zeta, damping_alpha, damping_beta, solution);
            if (solve_err.empty()) {
                shapes_scan = solution.shapes;   // the raw node grid
                grid_x = pp.nx;
                grid_y = pp.ny;
            }
            break;
        }
        case match_family::circular: {
            circular_params_t cp;
            cp.rings = grid_a;
            cp.sectors = grid_b;
            cp.radius = p.radius;
            cp.tension = p.tension;
            cp.density = p.density;
            build_circular(cp, K, M);
            solve_err = solve_modal(K, M, count,
                damping_zeta, damping_alpha, damping_beta, solution);
            if (solve_err.empty())
                // the rectangular resample over the bounding
                // square (the decompose's convention -- grid
                // x = grid y; flat index x*128 + y)
                shapes_scan = resample_circular_shapes(
                    solution.shapes, cp.rings, cp.sectors, 128, 128);
            if (solve_err.empty()) {
                grid_x = 128;
                grid_y = 128;
            }
            break;
        }
    }
    err.clear();
    if (!solve_err.empty()) {
        err = solve_err;
        return false;
    }
    sf = solution.freqs;
    ss = solution.sigmas;
    sm = solution.masses;
    if (sf.empty())
        return false;

    // THE LADDER OVERRIDE: the analytic frequencies at the same
    // back-solved params. the string's swept inharmonicity is
    // recovered from the params themselves (the same
    // string_stiff_b evaluate_f1 uses, so the ladder, the f1 and
    // the back-solve can never disagree); the 2d families' aspect
    // is the build's own orientation (width the longer side).
    const double f1 = evaluate_f1(fam, p);
    double ladder_aspect = 1.0;
    if (fam == match_family::membrane || fam == match_family::plate) {
        const double lw = std::max(p.width, p.height);
        const double lh = std::min(p.width, p.height);
        ladder_aspect = (lw > 0.0) ? lh / lw : 1.0;
    }
    double ladder_air = p.air;
    if (fam == match_family::string)
        ladder_air = string_stiff_b(p.youngs, p.string_area,
                                    p.tension, p.length);
    if (f1 <= 0.0) {
        err = std::string("evaluate_f1 returned ") + std::to_string(f1)
            + " for " + family_name(fam)
            + " -- the solver's discrete frequencies stand.";
        return sf.size() > 0;
    }
    const std::vector<double> ladder = family_ladder(
        fam, sf.size(), ladder_aspect, ladder_air);
    const size_t n_override = std::min(ladder.size(), sf.size());
    for (size_t i = 0; i < n_override; ++i) {
        const double f = f1 * ladder[i];
        sf[i] = f;
        ss[i] = damping_sigma(f, damping_zeta, damping_alpha, damping_beta);
    }
    if (ladder.size() < sf.size())
        err = std::string("the ") + family_name(fam) + " ladder supplies only "
            + std::to_string(ladder.size()) + " analytic modes of "
            + std::to_string(sf.size()) + " solved -- the analytic prefix is "
              "emitted and the solver's discrete tail stands.";
    return sf.size() > 0;
}

/// the match result: everything the object needs to solve, emit
/// and report one family's fit
struct match_result_t {
    match_family family = match_family::bar;   ///< which family this fit is
    double f1 = 0.0;                 ///< the fitted fundamental (Hz)
    double score = 0.0;              ///< the weighted mean squared log-distance
    structure_params_t params;       ///< after the back-solve
    double damping_pct = 0.0;        ///< the fitted decompose-style percents
    double dampalpha_pct = 0.0;
    double dampbeta_pct = 0.0;
    bool evaluated = false;          ///< fully pinned: no search ran
    // per input ROW (same length as the v1 rows):
    std::vector<int> claimed;        ///< the ladder mode index, -1 if unclaimed
    std::vector<double> predicted_f;  ///< the nearest ladder frequency
    std::vector<double> predicted_sigma; ///< the model sigma at the nearest mode
    std::vector<double> residual;     ///< f_meas / predicted - 1
};

/// the amplitude-weighted Chamfer score of one candidate f1:
/// each partial's nearest-mode squared log distance, CAPPED at
/// dist_cap (beyond the match tolerance all misses are equal --
/// see the cap note in the body), plus the MDL missing-mode
/// penalty at 5e-3 per mode POSTULATED BELOW THE LOWEST
/// IMPLIED INDEX (pure invention under the evidence). the
/// penalty dissolves the harmonic families' degeneracy -- any
/// f1 / k explains an integer ladder, and a sub-fundamental is
/// a DENSER lattice, so an off-ladder partial fits even BETTER
/// down there (a rogue dragged a 6-partial rod fit from 400 Hz
/// to 133.3), and the marimba's 3 partials found a spurious
/// bar basin claiming ladder modes 4, 10 and 19 -- four
/// invented modes below the first evidence, and the old
/// highest+1 emission rule then emitted a 50 Hz soft bar:
/// pitched low and flappy. BELOW-only matters: penalizing the
/// whole postulated-minus-observed count also punished
/// genuinely sparse spectra (a marimba's 3 partials at string
/// modes 1, 4, 12: the 9 quiet modes between are the truth
/// about the sound), which let a capped-failure bar outrank the
/// string family that claimed every partial
inline double ladder_score(double f1, const std::vector<double>& ladder,
                           const std::vector<fit_track_t>& rows,
                           const std::vector<size_t>& fitted_idx,
                           double dist_cap)
{
    double sw = 0.0, acc = 0.0;
    long min_n = -1;
    for (size_t i : fitted_idx) {
        const double lf = std::log(rows[i].freq / f1);
        double best = 1.0e30;
        size_t best_n = 0;
        for (size_t n = 0; n < ladder.size(); ++n) {
            const double d = lf - std::log(ladder[n]);
            if (d * d < best) {
                best = d * d;
                best_n = n;
            }
        }
        // beyond the tolerance a partial is UNEXPLAINED, and
        // all unexplained partials weigh the same: a 26 percent
        // miss must not look worse than a 12 percent miss in the
        // ranking (observed on the marimba: its 880 Hz partial
        // sat 26 percent off the bar ladder, yet the raw mean
        // let the bar family compete on the strength of its
        // lucky partial subset)
        const double w = rows[i].peak_amp;
        acc += w * std::min(best, dist_cap);
        sw += w;
        if (min_n < 0 || static_cast<long>(best_n) < min_n)
            min_n = static_cast<long>(best_n);
    }
    if (sw <= 0.0 || min_n < 0)
        return 1.0e30;
    // the MDL penalty: only the modes postulated BELOW the
    // lowest implied index -- pure invention under the
    // evidence. the first version penalized the whole
    // postulated-minus-observed count, which punished
    // genuinely sparse spectra (a marimba's 3 partials at
    // string modes 1, 4, 12: the 9 quiet in-between modes are
    // the TRUTH about the sound, not invention) and let a
    // capped-failure family outrank the family that claimed
    // every partial. BELOW-only still kills the
    // sub-fundamental basins (they claim modes 4, 10, 19 --
    // four invented modes under the first evidence) while a
    // fit anchored at the first mode pays zero
    return acc / sw + 5.0e-3 * static_cast<double>(min_n);
}

/// fit one family against the v1-fitted rows. pure: the
/// frequencies ride the closed-form ladders; the object's
/// solve_modal call reconciles against the discrete chain at the
/// end (the solved spectrum supersedes the ladder in the report)
inline match_result_t fit_structure(match_family fam,
                                    const std::vector<fit_track_t>& rows,
                                    const structure_params_t& params,
                                    const fit_config_t& cfg)
{
    match_result_t res;
    res.family = fam;
    res.params = params;
    const size_t n = rows.size();
    res.claimed.assign(n, -1);
    res.predicted_f.assign(n, 0.0);
    res.predicted_sigma.assign(n, 0.0);
    res.residual.assign(n, 0.0);

    std::vector<size_t> fitted_idx;
    double fmin = 1.0e30;
    for (size_t i = 0; i < n; ++i) {
        if (rows[i].fitted) {
            fitted_idx.push_back(i);
            fmin = std::min(fmin, rows[i].freq);
        }
    }
    if (fitted_idx.empty())
        return res;

    // the distance cap: beyond the match tolerance, a partial
    // is simply unexplained (equal weight for every miss)
    const double dist_cap = std::pow(
        std::log(1.0 + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
    const size_t lad_n = static_cast<size_t>(std::max(2L, cfg.max_modes));

    // the SCALE search over one ladder: a log grid over the
    // plausible f1 range (the lowest measured partial could be
    // any ladder mode up to the cap) with a golden-section
    // refinement on the best cell. shared by every family --
    // the 2d families call it once per ASPECT candidate
    const double lo_f = fmin;
    auto search_scale = [&](const std::vector<double>& lad)
            -> std::pair<double, double> {
        const double lo = lo_f / lad.back();
        const double hi = lo_f;
        const long grid = 240;
        double best_s = 1.0e30, best_f1 = lo;
        for (long i = 0; i <= grid; ++i) {
            const double f1 = std::exp(std::log(lo)
                + (std::log(hi) - std::log(lo)) * static_cast<double>(i) / grid);
            const double s = ladder_score(f1, lad, rows, fitted_idx, dist_cap);
            if (s < best_s) {
                best_s = s;
                best_f1 = f1;
            }
        }
        // golden refine between the neighbors of the best grid
        // point (the score is piecewise smooth with kinks at the
        // midpoints -- the refine just polishes)
        const double dl = std::log(hi) - std::log(lo);
        double a = std::log(best_f1) - dl / grid;
        double b = std::log(best_f1) + dl / grid;
        const double invphi = (std::sqrt(5.0) - 1.0) / 2.0;
        double c = b - invphi * (b - a);
        double d = a + invphi * (b - a);
        double sc = ladder_score(std::exp(c), lad, rows, fitted_idx, dist_cap);
        double sd = ladder_score(std::exp(d), lad, rows, fitted_idx, dist_cap);
        for (int it = 0; it < 40; ++it) {
            if (sc < sd) {
                b = d;
                d = c;
                sd = sc;
                c = b - invphi * (b - a);
                sc = ladder_score(std::exp(c), lad, rows, fitted_idx, dist_cap);
            } else {
                a = c;
                c = d;
                sc = sd;
                d = a + invphi * (b - a);
                sd = ladder_score(std::exp(d), lad, rows, fitted_idx, dist_cap);
            }
        }
        return { std::exp((a + b) / 2), best_s };
    };

    // the winning ladder + the fitted aspect (the 2d families'
    // second parameter; 1 for the line families)
    std::vector<double> ladder;
    double aspect = 1.0;
    // the string's fitted INHARMONICITY (the stiff-string round;
    // flows to the back-solve so the ladder and the emitted
    // parameterization agree)
    double stiff_b = 0.0;

    if (family_fully_pinned(fam, res.params)) {
        res.evaluated = true;
        aspect = family_aspect(fam, res.params);
        ladder = family_ladder(fam, lad_n, aspect, res.params.air);
        res.f1 = evaluate_f1(fam, res.params);
    } else if (fam == match_family::membrane || fam == match_family::plate) {
        if (res.params.width_pinned && res.params.height_pinned) {
            // the pins fix the aspect: the 1d scale search at
            // their lattice
            aspect = family_aspect(fam, res.params);
            ladder = family_ladder(fam, lad_n, aspect);
            res.f1 = search_scale(ladder).first;
        } else {
            // THE 2-PARAMETER SEARCH: the outer aspect sweep (a
            // coarse log grid over height/width in [1/4, 1] --
            // real membranes and plates run square to about 4:1),
            // each candidate the full inner scale search; then a
            // golden refine on log(aspect) with the inner search
            // re-run per candidate. the mirror ambiguity (an
            // aspect and its twin give the same spectrum) is
            // closed by construction: aspect <= 1 always, the
            // width is the longer side
            const long outer = 10;
            double best_s = 1.0e30, best_rho = 1.0;
            for (long i = 0; i <= outer; ++i) {
                const double rho = std::exp(std::log(0.25)
                    * (1.0 - static_cast<double>(i) / outer));
                const auto lad = family_ladder(fam, lad_n, rho);
                const auto sr = search_scale(lad);
                if (sr.second < best_s) {
                    best_s = sr.second;
                    best_rho = rho;
                }
            }
            // golden refine log(rho) around the best cell
            const double dl = -std::log(0.25);
            double a = std::log(best_rho) - dl / outer;
            double b = std::log(best_rho) + dl / outer;
            const double invphi = (std::sqrt(5.0) - 1.0) / 2.0;
            double c = b - invphi * (b - a);
            double d = a + invphi * (b - a);
            auto eval_rho = [&](double lr) {
                const auto lad = family_ladder(fam, lad_n, std::exp(lr));
                return search_scale(lad).second;
            };
            double sc = eval_rho(c);
            double sd = eval_rho(d);
            for (int it = 0; it < 14; ++it) {
                if (sc < sd) {
                    b = d;
                    d = c;
                    sd = sc;
                    c = b - invphi * (b - a);
                    sc = eval_rho(c);
                } else {
                    a = c;
                    c = d;
                    sc = sd;
                    d = a + invphi * (b - a);
                    sd = eval_rho(d);
                }
            }
            aspect = std::exp((a + b) / 2);
            ladder = family_ladder(fam, lad_n, aspect);
            res.f1 = search_scale(ladder).first;
        }
    } else if (fam == match_family::circular) {
        // THE AIR-LOADED SEARCH (the drum round): the outer sweep
        // over the air strength in [0, 1] (0 = the vacuum Bessel
        // ladder), each candidate the full inner scale search,
        // then a golden refine -- the same two-parameter pattern
        // as the membrane/plate aspect sweep. an inbound
        // dictionary's air key pins the strength
        if (res.params.air_pinned) {
            res.params.air = std::max(0.0, std::min(1.0, res.params.air));
            ladder = family_ladder(fam, lad_n, 1.0, res.params.air);
            res.f1 = search_scale(ladder).first;
        } else {
            const long outer = 10;
            double best_s = 1.0e30, best_air = 0.0;
            for (long i = 0; i <= outer; ++i) {
                const double la = static_cast<double>(i) / outer;
                const auto lad = family_ladder(fam, lad_n, 1.0, la);
                const auto sr = search_scale(lad);
                if (sr.second < best_s) {
                    best_s = sr.second;
                    best_air = la;
                }
            }
            // golden refine around the best cell
            double a = std::max(0.0, best_air - 1.0 / outer);
            double b = std::min(1.0, best_air + 1.0 / outer);
            const double invphi = (std::sqrt(5.0) - 1.0) / 2.0;
            double c = b - invphi * (b - a);
            double d = a + invphi * (b - a);
            auto eval_air = [&](double la) {
                return search_scale(
                    family_ladder(fam, lad_n, 1.0, la)).second;
            };
            double sc = eval_air(c);
            double sd = eval_air(d);
            for (int it = 0; it < 14; ++it) {
                if (sc < sd) {
                    b = d;
                    d = c;
                    sd = sc;
                    c = b - invphi * (b - a);
                    sc = eval_air(c);
                } else {
                    a = c;
                    c = d;
                    sc = sd;
                    d = a + invphi * (b - a);
                    sd = eval_air(d);
                }
            }
            res.params.air = (a + b) / 2;
            ladder = family_ladder(fam, lad_n, 1.0, res.params.air);
            res.f1 = search_scale(ladder).first;
        }
    } else if (fam == match_family::string) {
        // THE STIFF-STRING FIT (the piano round): the inharmonicity
        // B is the second lattice parameter, swept like the
        // circular's air -- a real wire is not a string without
        // stiffness, and the bending stretches the harmonic ratios
        // (the piano's stretched partials), so a real wire's
        // deviant partials land on-ladder and get claimed instead
        // of capped. the FIXED POINT runs only when the stiffness
        // pair is closed by pins (a pinned youngs AND a pinned
        // area determine B through the physics -- B and the
        // back-solved scalar imply one another, and B << 1 makes
        // the fixed point contract in a couple of passes); with
        // the gauge free (the anchored default or a pinned
        // material) the sweep measures B directly and nothing is
        // self-consistent to resolve
        if (res.params.youngs_pinned && res.params.string_area_pinned) {
            const double mu = res.params.density * res.params.string_area;
            const double D = 3.14159265358979323846
                * 3.14159265358979323846 * res.params.youngs
                * string_inertia(res.params.string_area);   // pi^2 E I
            double L = res.params.length;   // canonical or pinned
            double T = res.params.tension;  // canonical or pinned
            for (int it = 0; it < 4; ++it) {
                ladder = family_ladder(fam, lad_n, 1.0, stiff_b);
                res.f1 = search_scale(ladder).first;
                if (res.params.tension_pinned
                    && !res.params.length_pinned) {
                    // length is the solved scalar: 4 mu f1^2 L^4
                    // - T L^2 - D = 0
                    const double disc = std::sqrt(T * T
                        + 16.0 * mu * res.f1 * res.f1 * D);
                    L = std::sqrt((T + disc)
                        / (8.0 * mu * res.f1 * res.f1));
                } else {
                    // tension is the solved scalar: T = 4 mu
                    // L^2 f1^2 - D / L^2
                    T = 4.0 * mu * L * L * res.f1 * res.f1
                        - D / (L * L);
                }
                stiff_b = std::max(0.0,
                    D / (std::max(T, 1.0e-12) * L * L));
            }
            ladder = family_ladder(fam, lad_n, 1.0, stiff_b);
            res.f1 = search_scale(ladder).first;
        } else {
            // the sweep: B over [1e-9, 1e-2] -- the ideal endpoint
            // to heavy piano wire (a treble string's B approaches
            // 1e-2) -- the same log grid + golden refine as the
            // membrane's aspect and the circular's air
            const long outer = 14;
            double best_s = 1.0e30, best_lb = -9.0;
            for (long i = 0; i <= outer; ++i) {
                const double lb = -9.0 + 7.0 * static_cast<double>(i)
                    / static_cast<double>(outer);
                const auto lad = family_ladder(fam, lad_n, 1.0,
                                               std::pow(10.0, lb));
                const auto sr = search_scale(lad);
                if (sr.second < best_s) {
                    best_s = sr.second;
                    best_lb = lb;
                }
            }
            // golden refine log(B) around the best cell -- 22
            // passes: the sweep spans SEVEN decades (the air's
            // one), so the refine pays for the span
            const double dl = 7.0 / static_cast<double>(outer);
            double a = std::max(-9.0, best_lb - dl);
            double b = std::min(-2.0, best_lb + dl);
            const double invphi = (std::sqrt(5.0) - 1.0) / 2.0;
            double c = b - invphi * (b - a);
            double d = a + invphi * (b - a);
            auto eval_b = [&](double lb) {
                return search_scale(
                    family_ladder(fam, lad_n, 1.0,
                                  std::pow(10.0, lb))).second;
            };
            double sc = eval_b(c);
            double sd = eval_b(d);
            for (int it = 0; it < 22; ++it) {
                if (sc < sd) {
                    b = d;
                    d = c;
                    sd = sc;
                    c = b - invphi * (b - a);
                    sc = eval_b(c);
                } else {
                    a = c;
                    c = d;
                    sc = sd;
                    d = a + invphi * (b - a);
                    sd = eval_b(d);
                }
            }
            stiff_b = std::pow(10.0, (a + b) / 2);
            ladder = family_ladder(fam, lad_n, 1.0, stiff_b);
            res.f1 = search_scale(ladder).first;
        }
    } else {
        // the line families (one scalar -- the standard 1d
        // search)
        ladder = family_ladder(fam, lad_n);
        res.f1 = search_scale(ladder).first;
    }
    if (!res.evaluated)
        backsolve_from_f1(fam, res.params, res.f1, aspect, stiff_b);
    res.score = ladder_score(res.f1, ladder, rows, fitted_idx, dist_cap);

    // the claims: each fitted row's nearest ladder mode, claimed
    // within the tolerance (a fractional residual on the ratio)
    for (size_t i = 0; i < n; ++i) {
        if (!rows[i].fitted)
            continue;
        double best_d = 1.0e30;
        int best_m = -1;
        for (size_t m = 0; m < ladder.size(); ++m) {
            const double pf = res.f1 * ladder[m];
            const double d = std::fabs(std::log(rows[i].freq / pf));
            if (d < best_d) {
                best_d = d;
                best_m = static_cast<int>(m);
            }
        }
        if (best_m < 0)
            continue;
        res.predicted_f[i] = res.f1 * ladder[static_cast<size_t>(best_m)];
        res.residual[i] = rows[i].freq / res.predicted_f[i] - 1.0;
        res.claimed[i] = (std::fabs(res.residual[i]) <= cfg.match_tolerance)
            ? best_m : -1;
    }

    // the damping fit on the claimed rows: sigma(f) = A f + B +
    // C f^2 (the package's damping model in ratio form --
    // zeta(f) = z0 + a (1000/f) + b (f/1000)). THE PIN
    // SEMANTICS: present = held, absent = fitted, PER MEMBER --
    // the constraints philosophy every other key follows (the
    // earlier group rule, any member pins the whole model with
    // absent members 0, was the model-dict contract leaking into
    // the constraints path; the field verdict: a pinned dampbeta
    // wants z0 and alpha FITTED, not zeroed). a pinned
    // coefficient is subtracted from each row's sigma and the
    // free terms are solved by weighted least squares on the
    // residual -- the pinned slot's row and column are
    // identity-replaced in the normal equations, so it solves
    // to 0 and the free block is untouched. fewer claims than
    // free terms plus one fall back to the constant ratio: the
    // free z0 from the weighted mean over the claimed minus the
    // pinned terms, free alpha and beta 0
    {
        const double pid = 3.14159265358979323846;
        const bool z0_pin = params.damping_pct >= 0.0;
        const bool a_pin = params.dampalpha_pct >= 0.0;
        const bool b_pin = params.dampbeta_pct >= 0.0;
        const double z0_pv = z0_pin ? params.damping_pct / 100.0 : 0.0;
        const double a_pv = a_pin ? params.dampalpha_pct / 100.0 : 0.0;
        const double b_pv = b_pin ? params.dampbeta_pct / 100.0 : 0.0;
        // the sigma-space pinned contribution:
        // sigma = 2 pi z0 f + 2000 pi a + 2 pi b f^2 / 1000
        const double pin_A = 2.0 * pid * z0_pv;
        const double pin_B = 2000.0 * pid * a_pv;
        const double pin_C = 2.0 * pid * b_pv / 1000.0;
        long nclaimed = 0;
        double sw = 0.0, sz = 0.0;
        double S[6] = {0, 0, 0, 0, 0, 0};   // 11 12 13 22 23 33
        double T[3] = {0, 0, 0};
        for (size_t i = 0; i < n; ++i) {
            if (res.claimed[i] < 0)
                continue;
            ++nclaimed;
            const double w = rows[i].peak_amp;
            const double f = rows[i].freq;
            const double sg = rows[i].sigma;
            // the fallback's z0 accumulator: the row's zeta
            // MINUS the pinned terms
            sz += w * (sg / (2.0 * pid * f)
                - a_pv * (1000.0 / f) - b_pv * (f / 1000.0));
            sw += w;
            // the normal equations on the RESIDUAL sigma
            const double y = sg - (pin_A * f + pin_B + pin_C * f * f);
            const double phi[3] = { f, 1.0, f * f };
            // flat index of the symmetric upper triangle:
            // (0,0)=0 (0,1)=1 (0,2)=2 (1,1)=3 (1,2)=4 (2,2)=5
            for (int r = 0; r < 3; ++r) {
                for (int c2 = r; c2 < 3; ++c2) {
                    const int k = (r == 0) ? c2 : (r == 1 ? c2 + 2 : 5);
                    S[k] += w * phi[r] * phi[c2];
                }
                T[r] += w * phi[r] * y;
            }
        }
        // the FALLBACK (the default result): the pins as given,
        // the free z0 from the weighted mean, free alpha/beta 0
        res.damping_pct = z0_pin
            ? std::max(0.0, params.damping_pct)
            : std::max(0.0, (sw > 0.0 ? sz / sw : 0.0)) * 100.0;
        res.dampalpha_pct = a_pin
            ? std::max(0.0, params.dampalpha_pct) : 0.0;
        res.dampbeta_pct = b_pin
            ? std::max(0.0, params.dampbeta_pct) : 0.0;
        const int free_count = (z0_pin ? 0 : 1) + (a_pin ? 0 : 1)
            + (b_pin ? 0 : 1);
        if (free_count > 0 && nclaimed >= free_count + 1) {
            double m[3][3] = {
                { S[0], S[1], S[2] },
                { S[1], S[3], S[4] },
                { S[2], S[4], S[5] } };
            // identity-replace the pinned slots (their
            // contribution is already in the residual): the slot
            // solves to 0, the free block is untouched
            const bool pin[3] = { z0_pin, a_pin, b_pin };
            for (int e = 0; e < 3; ++e) {
                if (!pin[e])
                    continue;
                for (int j = 0; j < 3; ++j) {
                    m[e][j] = 0.0;
                    m[j][e] = 0.0;
                }
                m[e][e] = 1.0;
                T[e] = 0.0;
            }
            // symmetric 3x3: cofactor inverse (the standard
            // closed form, written out explicitly -- hand-rolled
            // inverse indexing here would cost a debugging
            // session)
            const double a = m[0][0], b = m[0][1], c = m[0][2];
            const double d = m[1][1], e2 = m[1][2], f2 = m[2][2];
            const double det = a * (d * f2 - e2 * e2)
                - b * (b * f2 - c * e2) + c * (b * e2 - c * d);
            if (std::fabs(det) > 1.0e-12) {
                const double i00 = (d * f2 - e2 * e2) / det;
                const double i01 = (c * e2 - b * f2) / det;
                const double i02 = (b * e2 - c * d) / det;
                const double i11 = (a * f2 - c * c) / det;
                const double i12 = (b * c - a * e2) / det;
                const double i22 = (a * d - b * b) / det;
                const double A = i00 * T[0] + i01 * T[1] + i02 * T[2];
                const double Bc = i01 * T[0] + i11 * T[1] + i12 * T[2];
                const double C = i02 * T[0] + i12 * T[1] + i22 * T[2];
                // back to the model: A = 2 pi z0, B = 2000 pi a
                // (2 pi * 1000 * a), C = 2 pi b / 1000 -- the
                // free part clamped non-negative and added to
                // the pin (a pin that over-explains the decay
                // clamps its partners to 0, never negative)
                const double z0 = z0_pv
                    + std::max(0.0, A / (2.0 * pid));
                const double aa = a_pv
                    + std::max(0.0, Bc / (2000.0 * pid));
                const double bb = b_pv
                    + std::max(0.0, C * 500.0 / pid);
                // sanity: the fitted curve must stay under
                // critical over the ladder (else the LS went
                // wrong on sparse data -- keep the fallback)
                double zmax = 0.0;
                for (double q : ladder)
                    zmax = std::max(zmax, z0 + aa * (1000.0 / (res.f1 * q))
                        + bb * (res.f1 * q / 1000.0));
                if (zmax < 0.999) {
                    res.damping_pct = z0 * 100.0;
                    res.dampalpha_pct = aa * 100.0;
                    res.dampbeta_pct = bb * 100.0;
                }
            }
        }
    }

    // the model sigma at each row's nearest mode (informative
    // for unclaimed rows too: how close the family came)
    {
        const double z0 = res.damping_pct / 100.0;
        const double aa = res.dampalpha_pct / 100.0;
        const double bb = res.dampbeta_pct / 100.0;
        for (size_t i = 0; i < n; ++i) {
            if (res.predicted_f[i] <= 0.0)
                continue;
            const double f = res.predicted_f[i];
            const double zeta = z0 + aa * (1000.0 / f) + bb * (f / 1000.0);
            res.predicted_sigma[i] = zeta * 2.0 * 3.14159265358979323846 * f;
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// FAMILY SELECTION: the evidence bar and the parameter toll (the
// snare/tom round). the raw score alone lets flexible lattices
// steal drums: the two-parameter families (membrane, plate) can
// warp their lattice through almost any small partial set, and
// with two partials they thread to MACHINE precision (the user's
// tom: membrane 4e-11 on 2 fitted partials while every one-scalar
// family -- circular included -- sat at the capped-miss floor;
// the threading is lattice geometry, not physics).
// ---------------------------------------------------------------------------

/// the family's free parameters: the one-scalar ladders (bar,
/// beam, string, rod, both tubes, circular's Bessel ladder) fit
/// one; the 2d lattices (membrane, plate) fit two (the scale
/// AND the aspect)
inline long family_fit_params(match_family fam)
{
    switch (fam) {
        case match_family::string:
        case match_family::membrane:
        case match_family::plate:
        case match_family::circular:
            return 2;
        default:
            return 1;
    }
}

/// the TOLL RATE per used parameter beyond the first: a tenth of
/// the capped-miss floor for the 2d lattices (an aspect or an
/// air strength reshapes the WHOLE ladder -- the overfitting
/// reach is the cap's own scale), a TEN-THOUSANDTH for the
/// string. its inharmonicity nudges the upper partials by
/// fractions of a percent, and the rod's f1 anchor absorbs the
/// stretch's linear part, so a genuine wire's margin over the
/// contained harmonic ladder is B-squared times the stretch's
/// VARIANCE -- small, and the toll must sit under it. the
/// anti-threading guard for a flexible B is the evidence BAR
/// (a B-moved fit needs five claims), not the toll. the field
/// evidence: a guitar string's B-fit beat the rod by 10x on the
/// raw score and the 2d-sized toll drowned it at 900x
inline double family_toll_rate(match_family fam)
{
    switch (fam) {
        case match_family::string:
            return 0.0001;
        default:
            return 0.1;
    }
}

/// the parameters the fit actually USED. a two-parameter family
/// whose fitted second parameter landed at its degenerate
/// endpoint exercised one: the string's inharmonicity at the
/// IDEAL annotation (youngs 0 -- the back-solve's floor marking)
/// is the harmonic ladder the family shipped with, and a floor-B
/// fit is a one-parameter fit for the evidence bar and the toll
/// alike. the membrane's aspect and the circular's air have no
/// one-parameter endpoint (their floor lattices are not any line
/// family's), so only the string carries the rule
inline long family_used_params(const match_result_t& r)
{
    if (r.family == match_family::string && r.params.youngs <= 0.0)
        return family_fit_params(r.family) - 1;
    return family_fit_params(r.family);
}

/// THE EVIDENCE BAR: a family's claim is only meaningful when the
/// evidence constrains the parameters its fit actually USED --
/// the claimed partials must exceed twice the used count
/// (one-parameter fits need 3, the two-parameter lattices 5,
/// with the string's inharmonicity at its ideal endpoint counted
/// as one: a harmonic string fit IS a one-parameter fit). the
/// marimba's 3 partials survive the string this way (a sparse
/// HARMONIC spectrum names the string); genuinely stretched
/// sparse spectra sit under the two-parameter bar and the fit
/// refuses, re-ringing the recording as measured partials.
/// below the bar the fit REFUSES to pick -- the honest model
/// when the ladders cannot be tested.
///
/// THE PARAMETER TOLL: each used parameter beyond the first costs
/// family_toll_rate times the capped-miss floor -- the flexible
/// lattices pay for their freedom in the ranking, at a rate sized
/// by the parameter's overfitting reach. the 2d rates are
/// calibrated so a GENUINE 2d recovery (score ~1e-10, every
/// partial claimed) still beats any capped line family, while a
/// 30x threading margin over circular (the snare: plate 1.27e-5
/// vs circular 3.78e-4) flips. the string's rate sits under a
/// real wire's stretch variance against its contained harmonic
/// rivals (the rod, the open tube); a flexible B's sparse
/// threading is the evidence BAR's business, not the toll's.
///
/// returns the winning index into `fits`, or -1 when every family
/// sits under its evidence bar. the returned ranking is the
/// tolled score -- the same number the object reports.
inline long select_family(const std::vector<match_result_t>& fits,
                          double dist_cap)
{
    long best = -1;
    double best_s = 1.0e30;
    for (size_t i = 0; i < fits.size(); ++i) {
        const match_result_t& f = fits[i];
        long nclaimed = 0;
        for (long c : f.claimed)
            if (c >= 0)
                ++nclaimed;
        const long used = family_used_params(f);
        if (nclaimed < 2 * used + 1)
            continue;   // under the evidence bar
        const double toll = family_toll_rate(f.family) * dist_cap
            * static_cast<double>(used - 1);
        const double s = f.score + toll;
        if (best < 0) {
            best = static_cast<long>(i);
            best_s = s;
            continue;
        }
        // THE NEAR-TIE MARGIN: scores within one part in a
        // million are ONE FIT. the float-path noise between
        // identical ladders runs ~1e-8 relative (the string's
        // B-floor ladder and the rod's compute the same
        // spectrum through different arithmetic -- the field
        // evidence: a guitar take at floor-B "lost" to the rod
        // by 1.4e-10), so a challenger must beat the incumbent
        // by MORE than the margin to displace it, and the SWEEP
        // ORDER decides near-ties -- the string's position is
        // the package's harmonic identity (the marimba
        // precedent; a guitar must not become a rod by float
        // dust). a genuinely better fit (10x, the stretched
        // wire) clears the margin trivially
        const double margin = 1.0e-6 * std::fabs(best_s) + 1.0e-12;
        if (s < best_s - margin) {
            best = static_cast<long>(i);
            best_s = s;
        }
    }
    return best;
}

} // namespace modal
} // namespace mlmat

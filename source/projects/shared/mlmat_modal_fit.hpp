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
#include <vector>

namespace mlmat {
namespace modal {

/// the fit knobs (the object's attributes; defaults chosen for a
/// 4096-point, 4x-overlapped hanning analysis of an isolated
/// struck or plucked note)
struct fit_config_t {
    double hop_samples = 512.0;     ///< the STFT hop (fftsize / overlap)
    double samplerate = 44100.0;
    long min_lifetime = 5;            ///< frames a partial must exist
    double fit_floor_db = 60.0;      ///< fit region floor below the peak amplitude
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
    // by ascending frequency (the decompose's convention)
    if (static_cast<long>(kept.size()) > cfg.max_modes) {
        for (size_t i = static_cast<size_t>(cfg.max_modes); i < kept.size(); ++i)
            rows[kept[i]].fitted = false;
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
    bar, beam, string, rod, tube_open, tube_stopped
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

/// the frequency ladder as ratios f_n / f_1, n modes
inline std::vector<double> family_ladder(match_family fam, size_t n)
{
    std::vector<double> q;
    q.reserve(n);
    switch (fam) {
        case match_family::string:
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
    // tube (the string and the tube carry their own canonical
    // lengths -- the wire and the pipe -- so a pinned "length"
    // routes to the active family)
    double string_area = 5.0e-8;
    double tube_length = 0.5;
    double radius = 0.01;
    double temperature = 20.0;
    bool temperature_pinned = false;
    // pinned damping (from the inbound dictionary): negative =
    /// FIT by the least squares; >= 0 = use this value and skip
    /// the fit (the round-trip contract: a dump fed back pins
    /// the fit's own damping output and reproduces it)
    double damping_pct = -1.0;
    double dampalpha_pct = -1.0;
    double dampbeta_pct = -1.0;
};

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
            return p.tension_pinned && p.length_pinned;
        case match_family::rod:
            return p.youngs_pinned && p.length_pinned;
        case match_family::tube_open:
        case match_family::tube_stopped:
            return p.length_pinned && p.temperature_pinned;
    }
    return false;
}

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
            return std::sqrt(p.tension / mu) / (2.0 * p.length);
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
    }
    return 0.0;
}

/// back-solve the free parameter from f1 (the search already
/// ran). mutates params in place
inline void backsolve_from_f1(match_family fam, structure_params_t& p, double f1)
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
            const double mu = p.density * p.string_area;
            if (p.tension_pinned && !p.length_pinned)
                p.length = std::sqrt(p.tension / mu) / (2.0 * f1);
            else
                p.tension = mu * std::pow(2.0 * p.length * f1, 2.0);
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
            const bool stopped = fam == match_family::tube_stopped;
            if (p.temperature_pinned && !p.length_pinned) {
                const double c = 331.3 + 0.606 * p.temperature;
                p.tube_length = c / (stopped ? 4.0 : 2.0) / f1;
            } else {
                const double c = p.tube_length * f1 * (stopped ? 4.0 : 2.0);
                p.temperature = (c - 331.3) / 0.606;
            }
            break;
        }
    }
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

    const std::vector<double> ladder = family_ladder(fam,
        static_cast<size_t>(std::max(2L, cfg.max_modes)));
    // the distance cap: beyond the match tolerance, a partial
    // is simply unexplained (equal weight for every miss)
    const double dist_cap = std::pow(
        std::log(1.0 + std::max(1.0e-6, cfg.match_tolerance)), 2.0);

    // the fundamental: fully pinned = evaluation; otherwise a
    // log grid over the plausible range (the lowest measured
    // partial could be any ladder mode up to the cap) with a
    // golden-section refinement on the best cell
    if (family_fully_pinned(fam, res.params)) {
        res.evaluated = true;
        res.f1 = evaluate_f1(fam, res.params);
    } else {
        const double lo = fmin / ladder.back();
        const double hi = fmin;
        const long grid = 240;
        double best_s = 1.0e30, best_f1 = lo;
        for (long i = 0; i <= grid; ++i) {
            const double f1 = std::exp(std::log(lo)
                + (std::log(hi) - std::log(lo)) * static_cast<double>(i) / grid);
            const double s = ladder_score(f1, ladder, rows, fitted_idx, dist_cap);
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
        double sc = ladder_score(std::exp(c), ladder, rows, fitted_idx, dist_cap);
        double sd = ladder_score(std::exp(d), ladder, rows, fitted_idx, dist_cap);
        for (int it = 0; it < 40; ++it) {
            if (sc < sd) {
                b = d;
                d = c;
                sd = sc;
                c = b - invphi * (b - a);
                sc = ladder_score(std::exp(c), ladder, rows, fitted_idx, dist_cap);
            } else {
                a = c;
                c = d;
                sc = sd;
                d = a + invphi * (b - a);
                sd = ladder_score(std::exp(d), ladder, rows, fitted_idx, dist_cap);
            }
        }
        res.f1 = std::exp((a + b) / 2.0);
        backsolve_from_f1(fam, res.params, res.f1);
    }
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
    // zeta(f) = z0 + a (1000/f) + b (f/1000)). 4+ claimed rows
    // fit all three; fewer fall back to the constant ratio
    // (zeta = sigma / (2 pi f), the weighted mean over the
    // claimed)
    {
        double sw = 0.0, sf = 0.0, ss = 0.0, sfs = 0.0;
        long nclaimed = 0;
        for (size_t i = 0; i < n; ++i) {
            if (res.claimed[i] < 0)
                continue;
            ++nclaimed;
            const double w = rows[i].peak_amp;
            const double f = rows[i].freq;
            const double sg = rows[i].sigma;
            sw += w;
            sf += w * (sg / (2.0 * 3.14159265358979323846 * f));
            ss += w * sg;
        }
        const double zeta_const = (sw > 0.0) ? sf / sw : 0.0;
        res.damping_pct = std::max(0.0, zeta_const) * 100.0;
        if (params.damping_pct >= 0.0) {
            // pinned (the inbound dictionary): no least squares
            res.damping_pct = params.damping_pct;
            res.dampalpha_pct = std::max(0.0, params.dampalpha_pct);
            res.dampbeta_pct = std::max(0.0, params.dampbeta_pct);
        } else if (nclaimed >= 4) {
            // the weighted 3x3 normal equations on (f, 1, f^2)
            double S[6] = {0, 0, 0, 0, 0, 0};   // 11 12 13 22 23 33
            double T[3] = {0, 0, 0};
            for (size_t i = 0; i < n; ++i) {
                if (res.claimed[i] < 0)
                    continue;
                const double w = rows[i].peak_amp;
                const double f = rows[i].freq;
                const double phi[3] = { f, 1.0, f * f };
                const double y = rows[i].sigma;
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
            // S = [s11 s12 s13; s12 s22 s23; s13 s23 s33]
            const double m[3][3] = {
                { S[0], S[1], S[2] },
                { S[1], S[3], S[4] },
                { S[2], S[4], S[5] } };
            // symmetric 3x3: cofactor inverse (the standard
            // closed form, written out explicitly -- hand-rolled
            // inverse indexing here would cost a debugging
            // session)
            const double a = m[0][0], b = m[0][1], c = m[0][2];
            const double d = m[1][1], e = m[1][2], f = m[2][2];
            const double det = a * (d * f - e * e) - b * (b * f - c * e)
                + c * (b * e - c * d);
            if (std::fabs(det) > 1.0e-12) {
                const double i00 = (d * f - e * e) / det;
                const double i01 = (c * e - b * f) / det;
                const double i02 = (b * e - c * d) / det;
                const double i11 = (a * f - c * c) / det;
                const double i12 = (b * c - a * e) / det;
                const double i22 = (a * d - b * b) / det;
                const double A = i00 * T[0] + i01 * T[1] + i02 * T[2];
                const double Bc = i01 * T[0] + i11 * T[1] + i12 * T[2];
                const double C = i02 * T[0] + i12 * T[1] + i22 * T[2];
                // back to the model: A = 2 pi z0, B = 2000 pi a
                // (2 pi * 1000 * a), C = 2 pi b / 1000
                const double z0 = std::max(0.0, A / (2.0 * 3.14159265358979323846));
                const double aa = std::max(0.0, Bc / (2000.0 * 3.14159265358979323846));
                const double bb = std::max(0.0, C * 500.0 / 3.14159265358979323846);
                // sanity: the fitted curve must stay under
                // critical over the ladder (else the LS went
                // wrong on sparse data -- fall back to zeta)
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

} // namespace modal
} // namespace mlmat

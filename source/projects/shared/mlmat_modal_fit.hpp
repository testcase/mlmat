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

} // namespace modal
} // namespace mlmat

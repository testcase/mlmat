// Regression tests for mlmat.modal_fit's estimation core
// (source/projects/shared/mlmat_modal_fit.hpp -- pure C++, so
// this grades the math headlessly with no min-api).
//
// The fit grades against synthetic partials with KNOWN answers:
// amplitude A(f) = A0 exp(-sigma t_f) sampled at the STFT frame
// times t_f = f hop / sr, exactly what mlmat.spectral_peaks'
// tracked output carries for a decaying sinusoid. Each case
// asserts the recovery of the frequency and the decay rate, the
// gate rejections, the merge and trim behavior, and the
// mode-index ordering.

#include "../../source/projects/shared/mlmat_modal_fit.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using mlmat::modal::fit_config_t;
using mlmat::modal::fit_partial_tracks;

static int g_failures = 0;

static void check(bool ok, const char* what)
{
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

static void check_close(double got, double want, double tol, const char* what)
{
    const bool ok = std::fabs(got - want) <= tol * std::fabs(want)
        + 1.0e-12;
    if (!ok) {
        std::printf("FAIL: %s (got %g, want %g, tol %g)\n", what, got, want, tol);
        ++g_failures;
    }
}

// build a decaying sinusoid's tracked column: amp 0 where the
// partial is "vanished" (drop_frames), otherwise
// A0 exp(-sigma t_f); frequency f (with optional noise)
static void fill_track(std::vector<double>& amps, std::vector<double>& freqs,
                       long frames, long tracks, long c,
                       double a0, double sigma, double freq, double hop_t,
                       long attack_frames = 0, double noise = 0.0)
{
    for (long f = 0; f < frames; ++f) {
        const double t = static_cast<double>(f) * hop_t;
        double a;
        if (attack_frames > 0 && f < attack_frames)
            a = a0 * (static_cast<double>(f) + 1.0) / static_cast<double>(attack_frames)
                * std::exp(-sigma * t);
        else
            a = a0 * std::exp(-sigma * t);
        if (a < 1.0e-9)
            a = 0.0;   // below the tracker's floor: vanished
        const size_t i = static_cast<size_t>(f * tracks + c);
        amps[i] = a;
        freqs[i] = freq * (1.0 + noise * std::sin(0.37 * static_cast<double>(f)));
    }
}

int main()
{
    const double sr = 48000.0;
    const double hop = 1024.0;   // e.g. fftsize 4096, overlap 4
    const double hop_t = hop / sr;
    const long frames = 200;

    fit_config_t cfg;
    cfg.hop_samples = hop;
    cfg.samplerate = sr;

    // 1. a clean decaying sinusoid: the slope IS the answer
    {
        std::vector<double> amps(static_cast<size_t>(frames), 0.0);
        std::vector<double> freqs(static_cast<size_t>(frames), 0.0);
        fill_track(amps, freqs, frames, 1, 0, 0.5, 6.0, 441.3, hop_t);
        const auto rows = fit_partial_tracks(amps, freqs, frames, 1, cfg);
        check(rows.size() == 1, "clean: one row");
        check(rows[0].fitted, "clean: fitted");
        check(rows[0].mode_index == 0, "clean: emitted");
        check_close(rows[0].freq, 441.3, 1.0e-9, "clean: frequency");
        check_close(rows[0].sigma, 6.0, 1.0e-6, "clean: decay rate");
        // the helper zeroes amplitudes under 1e-9 (the tracker's
        // vanish emulation), so the tail frames are absent data:
        // the lifetime is the RING, not the frame count
        check(rows[0].lifetime >= 100 && rows[0].lifetime >= cfg.min_lifetime,
              "clean: lifetime");
    }

    // 2. an attack (excitation bleed) before the decay: the fit
    // region starts after the peak, so the slope survives
    {
        std::vector<double> amps(static_cast<size_t>(frames), 0.0);
        std::vector<double> freqs(static_cast<size_t>(frames), 0.0);
        fill_track(amps, freqs, frames, 1, 0, 0.5, 3.5, 220.0, hop_t,
                   6 /* attack frames */);
        const auto rows = fit_partial_tracks(amps, freqs, frames, 1, cfg);
        check(rows[0].fitted, "attack: fitted");
        check_close(rows[0].sigma, 3.5, 1.0e-3, "attack: decay rate");
        check_close(rows[0].freq, 220.0, 1.0e-9, "attack: frequency");
    }

    // 3. a noise plateau at the bottom: the floor gate must stop
    // the region before the plateau flattens the slope
    {
        std::vector<double> amps(static_cast<size_t>(frames), 0.0);
        std::vector<double> freqs(static_cast<size_t>(frames), 0.0);
        fill_track(amps, freqs, frames, 1, 0, 1.0, 8.0, 500.0, hop_t);
        // the last 40 frames sit at the -80 dB noise floor
        for (long f = frames - 40; f < frames; ++f)
            amps[static_cast<size_t>(f)] = 1.0e-4;
        const auto rows = fit_partial_tracks(amps, freqs, frames, 1, cfg);
        check(rows[0].fitted, "plateau: fitted");
        check_close(rows[0].sigma, 8.0, 5.0e-2, "plateau: decay rate");
    }

    // 4. the gates: a too-short lifetime, a wandering frequency
    // (beating), and a growing amplitude (sustained) must all be
    // rejected unfitted
    {
        // short lifetime
        {
            std::vector<double> amps(static_cast<size_t>(frames), 0.0);
            std::vector<double> freqs(static_cast<size_t>(frames), 0.0);
            fill_track(amps, freqs, frames, 1, 0, 0.5, 4.0, 330.0, hop_t);
            for (long f = 0; f < frames; ++f)
                if (f >= 3) {   // exists 3 frames only
                    amps[static_cast<size_t>(f)] = 0.0;
                    freqs[static_cast<size_t>(f)] = 0.0;
                }
            const auto rows = fit_partial_tracks(amps, freqs, frames, 1, cfg);
            check(!rows[0].fitted && rows[0].mode_index == -1,
                  "gates: short lifetime rejected");
            check(rows[0].lifetime == 3, "gates: lifetime reported");
        }
        // frequency wander (a beating pair smeared into one track)
        {
            std::vector<double> amps(static_cast<size_t>(frames), 0.0);
            std::vector<double> freqs(static_cast<size_t>(frames), 0.0);
            fill_track(amps, freqs, frames, 1, 0, 0.5, 4.0, 660.0, hop_t,
                       0, 0.30 /* 30% wander */);
            const auto rows = fit_partial_tracks(amps, freqs, frames, 1, cfg);
            check(!rows[0].fitted, "gates: wander rejected");
            check(rows[0].fit_points >= 3, "gates: wander region built");
            check(rows[0].freq_drift > cfg.max_freq_drift,
                  "gates: drift reported");
        }
        // growing amplitude (a sustained partial: sigma <= 0)
        {
            std::vector<double> amps(static_cast<size_t>(frames), 0.0);
            std::vector<double> freqs(static_cast<size_t>(frames), 0.0);
            fill_track(amps, freqs, frames, 1, 0, 0.02, -2.0 /* grows */, 110.0, hop_t);
            const auto rows = fit_partial_tracks(amps, freqs, frames, 1, cfg);
            check(!rows[0].fitted, "gates: growing rejected");
        }
    }

    // 5. merge: a re-born track at the same frequency loses to
    // the louder original
    {
        std::vector<double> amps(static_cast<size_t>(frames * 2), 0.0);
        std::vector<double> freqs(static_cast<size_t>(frames * 2), 0.0);
        fill_track(amps, freqs, frames, 2, 0, 0.5, 5.0, 440.0, hop_t);
        // the re-birth: same frequency, quieter
        fill_track(amps, freqs, frames, 2, 1, 0.1, 5.0, 440.2, hop_t);
        fit_config_t m = cfg;
        m.merge_hz = 1.0;
        const auto rows = fit_partial_tracks(amps, freqs, frames, 2, m);
        check(rows[0].fitted && rows[0].mode_index == 0, "merge: louder emitted");
        check(!rows[1].fitted && rows[1].mode_index == -1,
              "merge: re-birth dropped");
        check_close(rows[0].freq, 440.0, 1.0e-3, "merge: survivor frequency");
    }

    // 6. the mode cap: the LOUDEST survive, and the model is
    // ascending-frequency ordered
    {
        const long n = 40;
        std::vector<double> amps(static_cast<size_t>(frames * n), 0.0);
        std::vector<double> freqs(static_cast<size_t>(frames * n), 0.0);
        for (long c = 0; c < n; ++c) {
            // loudness falls with c; frequency falls with c too
            // (so the loudest is the highest: the ascending order
            // is checked against the sort, not the luck)
            const double a0 = 1.0 / (static_cast<double>(c) + 1.0);
            const double f = 500.0 - 10.0 * static_cast<double>(c);
            fill_track(amps, freqs, frames, n, c, a0, 4.0, f, hop_t);
        }
        fit_config_t m = cfg;
        m.max_modes = 20;
        const auto rows = fit_partial_tracks(amps, freqs, frames, n, m);
        long emitted = 0;
        for (const auto& r : rows)
            if (r.mode_index >= 0)
                ++emitted;
        check(emitted == 20, "cap: 20 modes emitted");
        // the loudest 20 are c = 0..19: frequencies 500 down to
        // 310; the MODEL orders them ascending, so walk the mode
        // indices (not the track order, which is descending)
        double last = 0.0;
        for (long idx = 0; idx < 20; ++idx) {
            const mlmat::modal::fit_track_t* r = nullptr;
            for (const auto& row : rows)
                if (row.mode_index == idx)
                    r = &row;
            check(r != nullptr, "cap: dense mode indices");
            if (!r)
                continue;
            check(r->freq > last, "cap: ascending frequency order");
            last = r->freq;
            check_close(r->sigma, 4.0, 1.0e-6, "cap: decay rate");
        }
    }

    // 7. a mid-life dropout (the tracker's coasting zeroes):
    // the gap is absent data, the fit spans it
    {
        std::vector<double> amps(static_cast<size_t>(frames), 0.0);
        std::vector<double> freqs(static_cast<size_t>(frames), 0.0);
        fill_track(amps, freqs, frames, 1, 0, 0.5, 2.0, 1760.0, hop_t);
        for (long f = 30; f < 45; ++f) {
            amps[static_cast<size_t>(f)] = 0.0;
            freqs[static_cast<size_t>(f)] = 0.0;
        }
        const auto rows = fit_partial_tracks(amps, freqs, frames, 1, cfg);
        check(rows[0].fitted, "dropout: fitted");
        check_close(rows[0].sigma, 2.0, 1.0e-5, "dropout: decay rate");
        check_close(rows[0].freq, 1760.0, 1.0e-9, "dropout: frequency");
    }

    // 8. multiple partials: all recovered, ascending order,
    // indices dense from 0
    {
        const long n = 5;
        std::vector<double> amps(static_cast<size_t>(frames * n), 0.0);
        std::vector<double> freqs(static_cast<size_t>(frames * n), 0.0);
        const double fs[5] = { 311.0, 155.0, 622.0, 82.0, 933.0 };
        const double ss[5] = { 3.0, 1.5, 7.0, 0.8, 12.0 };
        for (long c = 0; c < n; ++c)
            fill_track(amps, freqs, frames, n, c, 0.5, ss[c], fs[c], hop_t);
        const auto rows = fit_partial_tracks(amps, freqs, frames, n, cfg);
        double last = 0.0;
        for (long idx = 0; idx < n; ++idx) {
            long found = -1;
            for (long c = 0; c < n; ++c)
                if (rows[static_cast<size_t>(c)].mode_index == idx)
                    found = c;
            check(found >= 0, "multi: dense mode indices");
            const auto& r = rows[static_cast<size_t>(found)];
            check(r.freq > last, "multi: ascending order");
            last = r.freq;
            check_close(r.freq, fs[found], 1.0e-9, "multi: frequency");
            check_close(r.sigma, ss[found], 1.0e-6, "multi: decay rate");
        }
    }

    if (g_failures == 0) {
        std::printf("modal_fit: all checks passed\n");
        return 0;
    }
    std::printf("modal_fit: %d check(s) FAILED\n", g_failures);
    return 1;
}

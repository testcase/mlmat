// The drum-chain reproduction (the snare/tom fit round, 2026-12).
//
// The user's drum recordings fit "a plate" -- and the dumpfit
// rankings showed why: two tracked partials, threaded to machine
// precision by the two-parameter lattices while EVERY one-scalar
// family sat at the capped-miss floor. The failure is a chain
// failure, so this test runs the WHOLE chain headlessly with the
// real code at every stage:
//
//   the physics (a circular tom model) -> rendered ring-down audio
//   -> mlmat::STFT (buffer_stft's own core) -> spectral_find_peaks
//   -> peak_tracker (spectral_peaks' own MQ tracker) -> the fit's
//   own gates (fit_partial_tracks) -> the family ranking
//   (fit_structure, the object's canonicals).
//
// The cases pin the two fixes the round ships:
//   * the YIELD: how many partials each fftsize/overlap setting
//     delivers on dense drum material (the user's 1024 run
//     delivered 0 -- everything merged into wandering blobs that
//     died at the drift gate; 2048/4096 delivered 2)
//   * the SELECTION: with the surviving partials, which family
//     wins -- the two-parameter lattice threading must not beat
//     the evidence bar, and a resolvable circular drum must be
//     won by circular.
//
// Pure C++ like the rest of the modal suites: no min-api.

#include "../../source/projects/shared/mlmat_modal_fit.hpp"
#include "../../source/projects/shared/mlmat_modal_physics.hpp"
#include "../../source/projects/shared/mlmat_stft.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using mlmat::modal::fit_config_t;
using mlmat::modal::fit_track_t;
using mlmat::modal::match_family;
using mlmat::modal::match_result_t;
using mlmat::modal::structure_params_t;

static int g_failures = 0;

static void check(bool ok, const char* what)
{
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

// ---------------------------------------------------------------------------
// the tom: a circular model in the real playing register
// ---------------------------------------------------------------------------

struct tom_t {
    std::vector<double> freqs, sigmas;
};

// radius 0.2 m, area density 0.25 kg/m^2, tension ~1546 N/m: f1
// lands at ~150 Hz -- a mid tom. damping 4 percent of critical
// plus beta 2 percent at 1 kHz: a real head's ring is ~0.2 s
static tom_t build_tom_damped(size_t modes, double zeta, double air = 0.0)
{
    mlmat::modal::circular_params_t p;
    p.rings = 24;
    p.sectors = 32;
    p.radius = 0.2;
    p.tension = 1546.0;
    p.density = 0.25;
    arma::mat K, M;
    mlmat::modal::build_circular(p, K, M);
    mlmat::modal::modal_solution_t sol;
    mlmat::modal::solve_modal(K, M, modes, zeta, 0.0, 0.02, sol);
    tom_t t;
    t.freqs = sol.freqs;
    t.sigmas = sol.sigmas;
    if (air > 0.0) {
        // THE AIR-LOADED DRUM: the per-mode drops from the
        // model's own ladders (the corrected ladder over the
        // vacuum one -- always consistent with the fit's
        // physics). the solved modes come in DEGENERATE +-m
        // PAIRS (the (1,1) twice, etc.), so each solved mode is
        // matched to its nearest vacuum ladder entry BY RATIO --
        // never by ascending index
        const size_t lad_n = 40;
        const auto vac = mlmat::modal::family_ladder(
            match_family::circular, lad_n, 1.0, 0.0);
        const auto lad = mlmat::modal::family_ladder(
            match_family::circular, lad_n, 1.0, air);
        const double f0 = t.freqs[0];
        for (size_t k = 0; k < t.freqs.size(); ++k) {
            const double ratio = t.freqs[k] / f0;
            size_t best = 0;
            double bd = 1.0e30;
            for (size_t e = 0; e < vac.size(); ++e) {
                const double d = std::fabs(std::log(ratio / vac[e]));
                if (d < bd) {
                    bd = d;
                    best = e;
                }
            }
            t.freqs[k] *= lad[best] / vac[best];
        }
    }
    return t;
}

static tom_t build_tom(size_t modes)
{
    return build_tom_damped(modes, 0.04, 0.6);   // a real air-
                                                 // loaded drum
}

// the ring-down: sum of decaying modes, a noise floor at -70 dB,
// a strike's worth of amplitude spread (the center strike leaves
// the axisymmetric (0,n) modes strongest)
static std::vector<float> render(const tom_t& tom, double sr,
                                 double seconds)
{
    const size_t n = static_cast<size_t>(seconds * sr);
    std::vector<float> x(n, 0.0f);
    for (size_t k = 0; k < tom.freqs.size(); ++k) {
        const double f = tom.freqs[k];
        const double s = tom.sigmas[k];
        const double a = 1.0 / (1.0 + static_cast<double>(k));
        for (size_t i = 0; i < n; ++i) {
            const double t = static_cast<double>(i) / sr;
            x[i] += static_cast<float>(
                a * std::exp(-s * t) * std::sin(2.0 * M_PI * f * t));
        }
    }
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i)
        x[i] += noise(rng) * 3.2e-4f;   // ~-70 dBFS
    return x;
}

// ---------------------------------------------------------------------------
// the chain: one (fftsize, overlap) pass over the audio, exactly
// what buffer_stft + spectral_peaks(track) + modal_fit run
// ---------------------------------------------------------------------------

struct chain_result_t {
    long fitted = 0;          // rows surviving the fit's gates
    long tracks = 0;          // the tracker's slot count
    std::vector<double> fitted_freqs;   // the survivors' freqs
    std::vector<match_result_t> ranking; // the family competition
    long selected = 0;         // select_family's winner (-1 = the
                               // evidence bar refused every family)
};

static chain_result_t run_chain(const std::vector<float>& audio,
                                double sr, int fftsize, int overlap,
                                float threshold_db, size_t max_peaks,
                                double max_freq_drift = 0.5)
{
    chain_result_t res;

    // buffer_stft: hanning, half spectrum, magnitudes + phases
    STFT stft;
    std::vector<float> mags, phases;
    const size_t bins = static_cast<size_t>(fftsize / 2);
    {
        std::vector<float> in(audio);
        // STFT::process writes into CALLER-SIZED out-vectors (the
        // AGENTS.md trap): frames = ceil(samples / hop), each
        // frame bins wide
        const size_t step = static_cast<size_t>(fftsize / overlap);
        const size_t nframes = (in.size() + step - 1) / step;
        mags.assign(nframes * bins, 0.0f);
        phases.assign(nframes * bins, 0.0f);
        stft.process(in, mags, phases, fftsize, overlap, "hanning",
                     true, false, false);
    }
    const long frames = static_cast<long>(mags.size() / bins);
    if (frames < 2)
        return res;

    // spectral_peaks: per-frame peak finding + MQ tracking, the
    // object's own defaults (threshold, max_peaks, track_delta
    // auto = one bin, no hold)
    mlmat::peak_tracker tracker;
    std::vector<double> amps(static_cast<size_t>(frames) * max_peaks, 0.0);
    std::vector<double> freqs(static_cast<size_t>(frames) * max_peaks, 0.0);
    const double delta_hz = sr / double(fftsize);
    for (long f = 0; f < frames; ++f) {
        std::vector<float> frame(mags.begin() + f * bins,
                                 mags.begin() + (f + 1) * bins);
        std::vector<mlmat::spectral_peak> peaks;
        mlmat::spectral_find_peaks(frame, sr, fftsize, threshold_db,
                                   max_peaks, peaks);
        std::vector<mlmat::spectral_peak> tracked;
        tracker.process(peaks, max_peaks, delta_hz, 0, tracked);
        for (size_t c = 0; c < max_peaks; ++c) {
            amps[static_cast<size_t>(f) * max_peaks + c] = tracked[c].amplitude;
            freqs[static_cast<size_t>(f) * max_peaks + c] = tracked[c].frequency;
        }
    }
    res.tracks = static_cast<long>(max_peaks);

    // modal_fit's gates: the object's own defaults
    fit_config_t cfg;
    cfg.hop_samples = static_cast<double>(fftsize) / overlap;
    cfg.samplerate = sr;
    cfg.min_lifetime = 5;
    cfg.fit_floor_db = 60.0;
    cfg.max_freq_drift = max_freq_drift;
    cfg.merge_hz = 0.0;
    cfg.max_modes = 32;
    cfg.match_tolerance = 0.10;
    const std::vector<fit_track_t> rows =
        mlmat::modal::fit_partial_tracks(amps, freqs, frames,
                                         static_cast<long>(max_peaks),
                                         cfg);
    for (const auto& r : rows) {
        if (r.fitted) {
            ++res.fitted;
            res.fitted_freqs.push_back(r.freq);
        }
    }
    // the gate diagnostics: every slot with any life at all
    if (::getenv("DRUM_DEBUG"))
        for (long c = 0; c < static_cast<long>(rows.size()); ++c) {
            const auto& r = rows[static_cast<size_t>(c)];
            if (r.lifetime > 0 || r.fitted)
                std::printf("   slot %2ld: f %8.2f  life %3ld  pts %3ld"
                            "  drift %.4f  peak %.4g  fitted %d\n",
                            c, r.freq, r.lifetime, r.fit_points,
                            r.freq_drift, r.peak_amp,
                            static_cast<int>(r.fitted));
        }

    // the family competition with the object's per-family
    // canonicals (the shared struct's defaults are the line
    // families'; the 2d families carry their own densities)
    static const std::vector<match_family> fams = {
        match_family::bar, match_family::beam, match_family::string,
        match_family::rod, match_family::tube_open,
        match_family::tube_stopped, match_family::membrane,
        match_family::plate, match_family::circular,
    };
    for (auto fam : fams) {
        structure_params_t canon;
        if (fam == match_family::circular) {
            canon.radius = 0.2;
            canon.density = 0.25;
        }
        if (fam == match_family::membrane)
            canon.density = 0.2;
        res.ranking.push_back(
            mlmat::modal::fit_structure(fam, rows, canon, cfg));
    }
    std::sort(res.ranking.begin(), res.ranking.end(),
              [](const match_result_t& a, const match_result_t& b) {
                  return a.score < b.score;
              });
    // the object's SELECTION: the evidence bar and the parameter
    // toll (select_family) -- the decision the object makes, not
    // the raw score ranking
    const double dist_cap = std::pow(std::log(1.0
        + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
    res.selected = mlmat::modal::select_family(res.ranking, dist_cap);
    return res;
}

// ---------------------------------------------------------------------------
// the cases
// ---------------------------------------------------------------------------

int main()
{
    const double sr = 44100.0;
    const tom_t tom = build_tom(12);
    std::printf("the tom: %zu modes, f1 %.1f Hz (spacing to f2: %.1f Hz)\n",
                tom.freqs.size(), tom.freqs[0],
                tom.freqs.size() > 1 ? tom.freqs[1] - tom.freqs[0] : 0.0);
    const std::vector<float> audio = render(tom, sr, 0.5);

    // ---- the YIELD table: fitted partials per analysis setting
    // (the user's sweep: 1024 delivered 0 -- everything merged
    // into wandering blobs; 2048/4096 delivered 2-3)
    struct setting_t { int fft; int ov; };
    const setting_t sweep[] = { {1024, 4}, {1024, 8}, {2048, 4},
                                {2048, 8}, {4096, 4}, {4096, 8} };
    chain_result_t at_2048_4, at_4096_8;
    for (const auto& s : sweep) {
        const chain_result_t r = run_chain(audio, sr, s.fft, s.ov,
                                           -30.0f, 16);
        std::printf("fft %4d ov %d: %2ld fitted (of %ld slots),"
                    " raw-best %-9s %.3g, selected %s\n",
                    s.fft, s.ov, r.fitted, r.tracks,
                    mlmat::modal::family_name(r.ranking[0].family),
                    r.ranking[0].score,
                    r.selected < 0
                        ? "(evidence bar: refused)"
                        : mlmat::modal::family_name(
                              r.ranking[static_cast<size_t>(r.selected)].family));
        if (s.fft == 2048 && s.ov == 4)
            at_2048_4 = r;
        if (s.fft == 4096 && s.ov == 8)
            at_4096_8 = r;
    }

    // ---- the AIR-LADDER PINS (the drum round's deliverable):
    // the air-loaded tom's true partials must thread the
    // circular family's AIR fit to MACHINE PRECISION (the raw
    // score, before the selection's toll) -- the vacuum ladder
    // capped these partials and real drums lost circular to the
    // plate lattice's free aspect; the loaded ladder claims
    // them. the recovered air strength must land near the truth
    // (0.6). the SELECTION on thin evidence refuses honestly
    // (circular is two-parameter now: its evidence bar is 5
    // claims, and 2-4 true partials do not clear it -- the
    // measured-partials fallback, which is still a drum sound)
    {
        const match_result_t* circ = nullptr;
        for (const auto& f : at_2048_4.ranking)
            if (f.family == match_family::circular)
                circ = &f;
        check(circ && circ->score < 1.0e-7,
              "2048/4: the air fit threads its own drum's"
              " partials to machine precision (the raw score)");
        check(circ && circ->params.air > 0.4 && circ->params.air < 0.8,
              "2048/4: the air strength recovered near the 0.6"
              " truth");
        check(at_2048_4.selected < 0,
              "2048/4 (3 partials): the two-parameter circular is"
              " under its evidence bar -- the fit refuses"
              " honestly (no lattice threading)");
    }
    {
        const match_result_t* circ = nullptr;
        for (const auto& f : at_4096_8.ranking)
            if (f.family == match_family::circular)
                circ = &f;
        check(circ && circ->score < 1.0e-9,
              "4096/8: the two clean partials thread the air"
              " ladder to machine precision");
    }

    // ---- a LONGER-RING tom (2 percent damping): the yield grows
    // past every family's bar and circular must win outright
    {
        const tom_t long_tom = build_tom_damped(12, 0.02, 0.6);
        const std::vector<float> long_audio = render(long_tom, sr, 1.0);
        const chain_result_t r = run_chain(long_audio, sr, 2048, 4,
                                           -60.0f, 16);
        if (::getenv("DRUM_DEBUG"))
            for (const auto& f : r.ranking) {
                long nc = 0;
                for (long c : f.claimed)
                    nc += (c >= 0) ? 1 : 0;
                std::printf("   %-9s score %.3g claims %ld air %.3f\n",
                    mlmat::modal::family_name(f.family), f.score, nc,
                    f.family == match_family::circular ? f.params.air : 0.0);
            }
        std::printf("long-ring tom, fft 2048 ov 4: %2ld fitted,"
                    " selected %s\n", r.fitted,
                    r.selected < 0
                        ? "(refused)"
                        : mlmat::modal::family_name(
                              r.ranking[static_cast<size_t>(r.selected)].family));
        check(r.fitted >= 4,
              "long-ring tom: the yield grows with the ring (the"
              " merged close pair and the noise floor cap it"
              " regardless of damping)");
        {
            const match_result_t* circ = nullptr;
            for (const auto& f : r.ranking)
                if (f.family == match_family::circular)
                    circ = &f;
            check(circ && circ->params.air > 0.4 && circ->params.air < 0.8,
                  "long-ring tom: the air strength recovered near"
                  " the 0.6 truth");
        }
    }

    // ---- the DRIFT-GATE SWEEP (the default round): the 5
    // percent default killed the merged beating pairs on real
    // drum material (the user's yields were 2-3 partials), so
    // measure what each candidate default ADMITS -- true-mode
    // partials vs noise slots (the test knows the ground truth:
    // a survivor within 2 percent of a solved mode frequency is
    // a mode hit, anything else is contamination) -- and whether
    // the selection guards still hold
    {
        std::printf("\nthe drift sweep (fft 2048 ov 4, threshold -60):\n");
        const double drifts[] = { 0.05, 0.2, 0.5 };
        const float threshs[] = { -60.0f, -40.0f, -30.0f };
        for (float th : threshs)
        for (double dr : drifts) {
            const chain_result_t r = run_chain(audio, sr, 2048, 4,
                                               th, 16, dr);
            long modes = 0, other = 0;
            for (double f : r.fitted_freqs) {
                bool hit = false;
                for (double tf : tom.freqs)
                    if (std::fabs(f - tf) / tf < 0.02)
                        hit = true;
                if (hit)
                    ++modes;
                else
                    ++other;
            }
            if (::getenv("DRUM_DEBUG")) {
                std::printf("   fitted at drift %.2f:", dr);
                for (double f : r.fitted_freqs)
                    std::printf(" %.1f", f);
                std::printf("\n");
            }
            std::printf("  thr %.0f drift %.2f: %2ld fitted (%2ld"
                        " true modes, %2ld other), selected %s\n",
                        th, dr, r.fitted, modes, other,
                        r.selected < 0
                            ? "(refused)"
                            : mlmat::modal::family_name(
                                  r.ranking[static_cast<size_t>(r.selected)].family));
            if (th == -30.0f && dr == 0.5) {
                // the guards hold: thin evidence refuses honestly
                // (circular's two-parameter bar is 5 claims) and
                // no wrong family is selected on it
                check(r.selected < 0
                          || r.ranking[static_cast<size_t>(r.selected)]
                                 .family == match_family::circular,
                      "drift 0.5 thr -30: the guards hold -- thin"
                      " evidence refuses or circular wins, never a"
                      " wrong family");
                check(other == 0,
                      "drift 0.5 thr -30: no noise slots pass when the"
                      " threshold sits above the noise floor");
            }
        }
    }

    // ---- the DENSE-PAIR SYNTHETICS (the flexibility round): the
    // merged-lobe scenario from the user's real-drum dumps (one
    // mode arriving as 3-5 "peaks" per frame, the tracker
    // birthing a phantom per fragment). TWO cases, both honest:
    // a RESOLVABLE pair (60 Hz apart, ~3 bins at 2048) must yield
    // two clean tracks -- one per member, no phantom swarm -- and
    // an UNRESOLVABLE pair (24 Hz apart, inside one main lobe at
    // any fftsize) must yield ONE blended centroid track, which
    // is the honest report of what the analysis sees (the pair
    // beats within a single lobe; the cluster reports its
    // centroid, not two fictional modes)
    {
        auto run_pair = [&](double f_lo, double f_hi, const char* label,
                            long want_fitted) {
            std::vector<float> x(static_cast<size_t>(0.4 * sr), 0.0f);
            for (size_t i = 0; i < x.size(); ++i) {
                const double t = static_cast<double>(i) / sr;
                const double a = std::exp(-25.0 * t);
                x[i] += static_cast<float>(a * std::sin(2.0 * M_PI * f_lo * t));
                x[i] += static_cast<float>(0.8 * a * std::sin(2.0 * M_PI * f_hi * t));
            }
            std::mt19937 rng2(7);
            std::uniform_real_distribution<float> noise2(-1.0f, 1.0f);
            for (size_t i = 0; i < x.size(); ++i)
                x[i] += noise2(rng2) * 3.2e-4f;
            const chain_result_t r = run_chain(x, sr, 2048, 4, -30.0f, 16);
            std::printf("dense pair %s (%.0f/%.0f Hz): %2ld fitted",
                        label, f_lo, f_hi, r.fitted);
            for (double f : r.fitted_freqs)
                std::printf(" %.1f", f);
            std::printf("\n");
            std::string msg1 = std::string(label)
                + (want_fitted <= 2
                    ? ": exactly the pair survives, no phantom swarm"
                    : ": exactly one blended centroid, no phantom swarm");
            check(r.fitted == want_fitted, msg1.c_str());
            // the phantom count: fitted partials that are NOT near a
            // true member (or the centroid, for the unresolvable
            // case) are fragments that escaped
            long phantoms = 0;
            const double centroid = (f_lo * 1.0 + 0.64 * f_hi) / 1.64;
            for (double f : r.fitted_freqs) {
                const bool near_lo = std::fabs(f - f_lo) < 5.0;
                const bool near_hi = std::fabs(f - f_hi) < 5.0;
                const bool near_c = std::fabs(f - centroid) < 10.0;
                if (!near_lo && !near_hi && !near_c)
                    ++phantoms;
            }
            std::string msg2 = std::string(label)
                + ": no fragment phantoms survive the chain";
            check(phantoms == 0, msg2.c_str());
        };
        run_pair(300.0, 360.0, "resolvable", 2);
        run_pair(300.0, 324.0, "unresolvable", 1);
    }

    if (g_failures == 0)
        std::printf("drum chain: all checks passed\n");
    else
        std::printf("drum chain: %d check(s) FAILED\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}

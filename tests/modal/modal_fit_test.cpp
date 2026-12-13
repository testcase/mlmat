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


// =========================================================================
// v2: the structure match (the ladders, the search, the damping
// fit, the claims, the pins) -- synthetic partials from the
// CLOSED-FORM ladders with known answers

static mlmat::modal::fit_track_t mrow(double f, double sigma, double amp = 1.0)
{
    mlmat::modal::fit_track_t r;
    r.freq = f;
    r.sigma = sigma;
    r.peak_amp = amp;
    r.fitted = true;
    r.lifetime = 50;
    r.fit_points = 30;
    return r;
}

static void match_tests()
{
    using namespace mlmat::modal;
    const double pi = 3.14159265358979323846;
    (void)pi;

    // the Euler roots: the classic values (Newton-refined)
    check_close(euler_beta(true, 1), 4.7300407, 1.0e-4, "beta: free-free 1");
    check_close(euler_beta(true, 2), 7.8532046, 1.0e-4, "beta: free-free 2");
    check_close(euler_beta(false, 1), 1.8751041, 1.0e-4, "beta: cantilever 1");
    check_close(euler_beta(false, 3), 7.8547574, 1.0e-4, "beta: cantilever 3");
    // the bar ladder ratios: 1 : 2.756 : 5.404
    {
        const auto q = family_ladder(match_family::bar, 4);
        check_close(q[1] / q[0], 2.756, 2.0e-3, "ladder: bar 2:1");
        check_close(q[2] / q[0], 5.404, 2.0e-3, "ladder: bar 3:1");
        const auto qs = family_ladder(match_family::tube_stopped, 3);
        check_close(qs[1] / qs[0], 3.0, 1.0e-12, "ladder: stopped tube 2:1");
    }

    // ---- the 2d families: the lattices, the aspect, the
    // two-parameter fit, the back-solves ----
    {
        // the circular's Bessel ratios: the classic drum-head
        // values (1, 1.594, 2.136, 2.296, 2.653)
        const auto q = family_ladder(match_family::circular, 8);
        check_close(q[0], 1.0, 1.0e-9, "ladder: circular base");
        check_close(q[1], 3.831706 / 2.404826, 2.0e-6, "ladder: circular 1.594");
        check_close(q[2], 5.135622 / 2.404826, 2.0e-6, "ladder: circular 2.136");
        // the membrane's aspect lattices: the square (degens
        // deduped -- sqrt(5)/sqrt(2) appears once) and the 2:1
        const auto q1 = family_ladder(match_family::membrane, 40, 1.0);
        check_close(q1[1], std::sqrt(5.0) / std::sqrt(2.0), 1.0e-9,
                    "ladder: square membrane 2nd");
        const auto q2 = family_ladder(match_family::membrane, 40, 0.5);
        check_close(q2[1], std::sqrt(1.0 + 0.25 * 4.0) / std::sqrt(1.25),
                    1.0e-9, "ladder: 2:1 membrane 2nd");
        // the plate: LINEAR in m^2 (not sqrt): the 2:1 aspect's
        // second mode is (1+4*0.25)/(1+0.25) = 2/1.25
        const auto qp = family_ladder(match_family::plate, 40, 0.5);
        check_close(qp[1], 2.0 / 1.25, 1.0e-9, "ladder: 2:1 plate 2nd");
        // the aspect derivation: the params' width/height -> rho,
        // the plate's the square
        structure_params_t pp;
        pp.width = 0.6;
        pp.height = 0.3;
        check_close(family_aspect(match_family::membrane, pp), 0.5, 1.0e-12,
                    "aspect: membrane 2:1");
        check_close(family_aspect(match_family::plate, pp), 0.5, 1.0e-12,
                    "aspect: plate h/w (the ladder parameter)");
    }

    // a synthetic MEMBRANE (aspect 2:3): partials exactly on its
    // lattice, the aspect swept by the fit -- the two-parameter
    // recovery
    {
        const double f1 = 190.0;   // the (1,1) mode
        const double aspect = 2.0 / 3.0;
        const auto q = family_ladder(match_family::membrane, 24, aspect);
        std::vector<fit_track_t> rows;
        const double z0 = 0.05;   // 5 percent (a drum head)
        for (size_t i = 0; i < 10; ++i)
            rows.push_back(mrow(f1 * q[i], 2.0 * pi * z0 * f1 * q[i],
                                1.0 / (1.0 + static_cast<double>(i))));
        fit_config_t cfg;
        cfg.max_modes = 24;
        cfg.match_tolerance = 0.02;
        structure_params_t mp;
        mp.density = 0.2;   // kg/m^2 (the shared field's default is
                            // the bar's volumetric 7850)
        match_result_t r = fit_structure(match_family::membrane, rows, mp, cfg);
        check_close(r.f1, f1, 5.0e-3, "membrane: f1 recovered");
        // the aspect: the fit's params carry it (height/width)
        check_close(family_aspect(match_family::membrane, r.params), aspect,
                    2.0e-2, "membrane: aspect recovered");
        // the claims: every partial on-lattice
        long nclaimed = 0;
        for (long c : r.claimed)
            nclaimed += (c >= 0) ? 1 : 0;
        check(nclaimed >= 8, "membrane: partials claimed");
        // the tension back-solve round-trips through evaluate_f1
        check_close(evaluate_f1(match_family::membrane, r.params), f1,
                    5.0e-3, "membrane: tension back-solved");
    }

    // a synthetic PLATE (aspect 1:2): LINEAR-in-m^2 lattice
    {
        const double f1 = 240.0;
        const double aspect = 0.5;
        const auto q = family_ladder(match_family::plate, 24, aspect);
        std::vector<fit_track_t> rows;
        const double z0 = 0.01;
        for (size_t i = 0; i < 10; ++i)
            rows.push_back(mrow(f1 * q[i], 2.0 * pi * z0 * f1 * q[i],
                                1.0 / (1.0 + static_cast<double>(i))));
        fit_config_t cfg;
        cfg.max_modes = 24;
        cfg.match_tolerance = 0.02;
        match_result_t r = fit_structure(match_family::plate, rows,
                                         structure_params_t{}, cfg);
        check_close(r.f1, f1, 5.0e-3, "plate: f1 recovered");
        check_close(family_aspect(match_family::plate, r.params), 0.5,
                    3.0e-2, "plate: aspect recovered");
        check_close(evaluate_f1(match_family::plate, r.params), f1,
                    5.0e-3, "plate: youngs back-solved");
    }

    // a synthetic CIRCULAR (one scalar -- the Bessel ladder)
    {
        const double f1 = 132.0;   // the (0,1) mode
        const auto q = family_ladder(match_family::circular, 20);
        std::vector<fit_track_t> rows;
        const double z0 = 0.04;
        for (size_t i = 0; i < 10; ++i)
            rows.push_back(mrow(f1 * q[i], 2.0 * pi * z0 * f1 * q[i],
                                1.0 / (1.0 + static_cast<double>(i))));
        fit_config_t cfg;
        cfg.max_modes = 20;
        cfg.match_tolerance = 0.02;
        structure_params_t cp;
        cp.radius = 0.2;
        cp.density = 0.25;   // kg/m^2
        match_result_t r = fit_structure(match_family::circular, rows, cp, cfg);
        check_close(r.f1, f1, 5.0e-3, "circular: f1 recovered");
        check_close(evaluate_f1(match_family::circular, r.params), f1,
                    5.0e-3, "circular: tension back-solved");
    }

    // the AIR-LOADED circular (the drum round): a real head's
    // enclosed cavity bends the Bessel ratios; the fit must
    // recover the air strength AND the fundamental, and the
    // back-solved tension must round-trip through the dropped
    // f1
    {
        const double air_test = 0.8;
        const auto q = family_ladder(match_family::circular, 20, 1.0,
                                      air_test);
        const double f1 = 132.0;   // the DROPPED fundamental
        std::vector<fit_track_t> rows;
        const double z0 = 0.04;
        for (size_t i = 0; i < 10; ++i)
            rows.push_back(mrow(f1 * q[i], 2.0 * pi * z0 * f1 * q[i],
                                1.0 / (1.0 + static_cast<double>(i))));
        fit_config_t cfg;
        cfg.max_modes = 20;
        cfg.match_tolerance = 0.02;
        structure_params_t cp;
        cp.radius = 0.2;
        cp.density = 0.25;
        match_result_t r = fit_structure(match_family::circular, rows, cp, cfg);
        check_close(r.f1, f1, 5.0e-3, "air circular: f1 recovered");
        check(r.params.air > 0.6 && r.params.air < 1.0,
              "air circular: the air strength recovered");
        check_close(evaluate_f1(match_family::circular, r.params), f1,
                    5.0e-3, "air circular: tension round-trips through"
                            " the dropped f1");
        long nclaimed = 0;
        for (long c : r.claimed)
            nclaimed += (c >= 0) ? 1 : 0;
        check(nclaimed >= 8, "air circular: the deviant partials"
                             " land on-ladder and get claimed");
    }

    // the DISCRIMINATION: a membrane's partials must fit the
    // membrane family better than any line family (the aspect
    // lattice cannot be explained by a one-scalar ladder)
    {
        const double f1 = 170.0;
        const double aspect = 0.6;
        const auto q = family_ladder(match_family::membrane, 24, aspect);
        std::vector<fit_track_t> rows;
        for (size_t i = 0; i < 10; ++i)
            rows.push_back(mrow(f1 * q[i], 2.0 * pi * 0.05 * f1 * q[i],
                                1.0 / (1.0 + static_cast<double>(i))));
        fit_config_t cfg;
        cfg.max_modes = 24;
        cfg.match_tolerance = 0.02;
        structure_params_t dp;
        dp.density = 0.2;
        const double s_mem = fit_structure(match_family::membrane, rows,
                                           dp, cfg).score;
        const double s_str = fit_structure(match_family::string, rows,
                                           structure_params_t{}, cfg).score;
        check(s_mem < s_str, "discrimination: membrane beats string");
    }

    // the AIR-LOADED drum's selection: six partials on the air
    // ladder (a genuine two-parameter circular fit, claims 6 over
    // its bar of 5) must beat every wrong family in select_family
    // -- the vacuum-ladder era's failure mode was real drums
    // losing circular to the plate lattice's free aspect
    {
        const double air_t = 0.8;
        const auto q = family_ladder(match_family::circular, 24, 1.0,
                                      air_t);
        const double f1 = 140.0;
        std::vector<fit_track_t> rows;
        for (size_t i = 0; i < 6; ++i)
            rows.push_back(mrow(f1 * q[i], 2.0 * pi * 0.04 * f1 * q[i],
                                1.0 / (1.0 + static_cast<double>(i))));
        fit_config_t cfg;
        cfg.max_modes = 24;
        cfg.match_tolerance = 0.02;
        std::vector<match_result_t> fits;
        structure_params_t cp2;
        cp2.radius = 0.2;
        cp2.density = 0.25;
        fits.push_back(fit_structure(match_family::circular, rows, cp2, cfg));
        fits.push_back(fit_structure(match_family::membrane, rows,
                                     structure_params_t{}, cfg));
        fits.push_back(fit_structure(match_family::plate, rows,
                                     structure_params_t{}, cfg));
        fits.push_back(fit_structure(match_family::string, rows,
                                     structure_params_t{}, cfg));
        const double cap = std::pow(std::log(1.0
            + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
        const long sel = select_family(fits, cap);
        check(sel == 0
              && fits[static_cast<size_t>(sel)].family
                     == match_family::circular,
              "selection: the air-loaded drum's six partials pick"
              " circular -- the vacuum-era wrong-family losses"
              " reversed");
    }

    // ---- the FAMILY SELECTION (select_family): the evidence bar
    // and the parameter toll, the drum round's guards --
    //
    // the threading refusal: two partials on a 2d lattice thread
    // to machine precision but sit under the 2-parameter bar --
    // the fit must refuse, never emit the threaded family
    {
        const double f1 = 200.0;
        const auto q = family_ladder(match_family::membrane, 24, 0.5);
        std::vector<fit_track_t> rows;
        for (int i = 0; i < 2; ++i)
            rows.push_back(mrow(f1 * q[i], 2.0 * pi * 0.04 * f1 * q[i],
                                1.0 / (1.0 + i)));
        fit_config_t cfg;
        cfg.max_modes = 24;
        cfg.match_tolerance = 0.02;
        std::vector<match_result_t> fits;
        structure_params_t mp2;
        mp2.density = 0.2;
        fits.push_back(fit_structure(match_family::membrane, rows, mp2, cfg));
        fits.push_back(fit_structure(match_family::string, rows,
                                     structure_params_t{}, cfg));
        check(fits[0].score < 1.0e-9,
              "selection: the 2d lattice threads two partials to"
              " machine precision (the bait)");
        const double cap = std::pow(std::log(1.0
            + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
        check(select_family(fits, cap) < 0,
              "selection: two partials are under the evidence bar"
              " -- the fit refuses (no lattice threading)");
    }

    // the marimba precedent survives: three partials at string
    // ladder modes 1, 4, 12 (a genuinely sparse but honest
    // spectrum) -- the one-scalar bar is 3 and string clears it
    {
        const double f1 = 400.0;
        const auto q = family_ladder(match_family::string, 24);
        std::vector<fit_track_t> rows;
        const int modes[] = { 0, 3, 11 };
        for (int i = 0; i < 3; ++i)
            rows.push_back(mrow(f1 * q[modes[i]],
                                2.0 * pi * 0.001 * f1 * q[modes[i]],
                                1.0 / (1.0 + i)));
        fit_config_t cfg;
        cfg.max_modes = 24;
        cfg.match_tolerance = 0.02;
        std::vector<match_result_t> fits;
        fits.push_back(fit_structure(match_family::string, rows,
                                    structure_params_t{}, cfg));
        fits.push_back(fit_structure(match_family::bar, rows,
                                     structure_params_t{}, cfg));
        fits.push_back(fit_structure(match_family::circular, rows,
                                     structure_params_t{}, cfg));
        const double cap = std::pow(std::log(1.0
            + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
        const long sel = select_family(fits, cap);
        check(sel == 0
              && fits[static_cast<size_t>(sel)].family
                     == match_family::string,
              "selection: the marimba's 3-partial string fit"
              " clears its evidence bar and wins");
    }

    // the toll prices flexibility without breaking genuine 2d
    // recoveries: a membrane's own 10 partials, the membrane fit
    // plus the string and circular competitors -- membrane pays
    // the toll and still wins
    {
        const double f1 = 190.0;
        const double aspect = 2.0 / 3.0;
        const auto q = family_ladder(match_family::membrane, 24, aspect);
        std::vector<fit_track_t> rows;
        for (size_t i = 0; i < 10; ++i)
            rows.push_back(mrow(f1 * q[i], 2.0 * pi * 0.05 * f1 * q[i],
                                1.0 / (1.0 + static_cast<double>(i))));
        fit_config_t cfg;
        cfg.max_modes = 24;
        cfg.match_tolerance = 0.02;
        structure_params_t mp;
        mp.density = 0.2;
        std::vector<match_result_t> fits;
        fits.push_back(fit_structure(match_family::membrane, rows, mp, cfg));
        fits.push_back(fit_structure(match_family::string, rows,
                                     structure_params_t{}, cfg));
        fits.push_back(fit_structure(match_family::circular, rows,
                                     structure_params_t{}, cfg));
        const double cap = std::pow(std::log(1.0
            + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
        const long sel = select_family(fits, cap);
        check(sel >= 0
              && fits[static_cast<size_t>(sel)].family
                     == match_family::membrane,
              "selection: a genuine membrane recovery pays the"
              " parameter toll and still wins");
    }

    // a synthetic BAR: partials exactly on the ladder
    {
        const double f1 = 520.0;
        const auto q = family_ladder(match_family::bar, 8);
        std::vector<fit_track_t> rows;
        const double z0 = 0.004;   // 0.4 percent of critical
        for (size_t i = 0; i < 8; ++i) {
            const double f = f1 * q[i];
            rows.push_back(mrow(f, z0 * 2.0 * pi * f,
                                1.0 / (1.0 + static_cast<double>(i))));
        }
        fit_config_t cfg;
        match_result_t r = fit_structure(match_family::bar, rows,
                                         structure_params_t{}, cfg);
        check_close(r.f1, f1, 1.0e-6, "bar: f1 recovered");
        check_close(r.damping_pct, 0.4, 1.0e-3, "bar: damping recovered");
        long claimed = 0;
        for (int c : r.claimed)
            if (c >= 0)
                ++claimed;
        check(claimed == 8, "bar: all claimed");
        for (size_t i = 0; i < 8; ++i)
            check(r.claimed[i] == static_cast<int>(i), "bar: the right modes");
        const double f1_check = evaluate_f1(match_family::bar, r.params);
        check_close(f1_check, f1, 1.0e-6, "bar: youngs back-solved");
        match_result_t rs = fit_structure(match_family::string, rows,
                                          structure_params_t{}, cfg);
        check(r.score < rs.score, "bar: beats the string on bar partials");
    }

    // a synthetic STRING: harmonic partials
    {
        const double f1 = 196.0;
        std::vector<fit_track_t> rows;
        for (size_t i = 0; i < 6; ++i)
            rows.push_back(mrow(f1 * static_cast<double>(i + 1),
                                2.0 * pi * 0.003 * f1 * static_cast<double>(i + 1),
                                1.0 / (1.0 + static_cast<double>(i))));
        fit_config_t cfg;
        match_result_t rs = fit_structure(match_family::string, rows,
                                          structure_params_t{}, cfg);
        match_result_t rb = fit_structure(match_family::bar, rows,
                                          structure_params_t{}, cfg);
        check_close(rs.f1, f1, 1.0e-6, "string: f1 recovered");
        check(rs.score < rb.score, "string: beats the bar on string partials");
        const double f1_check = evaluate_f1(match_family::string, rs.params);
        check_close(f1_check, f1, 1.0e-6, "string: tension back-solved");
    }

    // the damping least squares: KNOWN z0/alpha/beta over
    // harmonic partials
    {
        const double f1 = 300.0;
        const double z0 = 0.002, aa = 0.004, bb = 0.001;
        std::vector<fit_track_t> rows;
        for (size_t i = 0; i < 10; ++i) {
            const double f = f1 * static_cast<double>(i + 1);
            const double zeta = z0 + aa * (1000.0 / f) + bb * (f / 1000.0);
            rows.push_back(mrow(f, zeta * 2.0 * pi * f, 1.0));
        }
        fit_config_t cfg;
        match_result_t r = fit_structure(match_family::string, rows,
                                         structure_params_t{}, cfg);
        check_close(r.damping_pct, z0 * 100.0, 2.0e-3, "damping: z0");
        check_close(r.dampalpha_pct, aa * 100.0, 5.0e-3, "damping: alpha");
        check_close(r.dampbeta_pct, bb * 100.0, 5.0e-2, "damping: beta");
    }

    // the claim gate: a rogue partial off the ladder stays
    // unclaimed (the hybrid boundary)
    {
        const double f1 = 400.0;
        const auto q = family_ladder(match_family::rod, 6);
        std::vector<fit_track_t> rows;
        for (size_t i = 0; i < 6; ++i)
            rows.push_back(mrow(f1 * q[i], 3.0, 1.0));
        rows.push_back(mrow(f1 * 4.63, 5.0, 0.5));   // the rogue
        fit_config_t cfg;
        cfg.match_tolerance = 0.02;   // tight enough that the
                                      // rogue sits outside
        match_result_t r = fit_structure(match_family::rod, rows,
                                         structure_params_t{}, cfg);
        check(r.claimed[0] == 0 && r.claimed[5] == 5, "gate: ladder claimed");
        check(r.claimed[6] == -1, "gate: rogue unclaimed");
        check(std::fabs(r.residual[6]) > cfg.match_tolerance,
              "gate: the rogue's residual reported");
    }

    // pins: the free parameter pinned moves the back-solve to
    // its partner; both pinned is the evaluation mode
    {
        const double f1 = 500.0;
        const auto q = family_ladder(match_family::bar, 5);
        std::vector<fit_track_t> rows;
        for (size_t i = 0; i < 5; ++i)
            rows.push_back(mrow(f1 * q[i], 3.0, 1.0));
        fit_config_t cfg;

        structure_params_t pins;
        pins.youngs = 1.97e11;
        pins.youngs_pinned = true;
        match_result_t r = fit_structure(match_family::bar, rows, pins, cfg);
        check(std::fabs(r.params.length - 0.6) > 1.0e-6,
              "pins: length moved (youngs pinned)");
        check_close(r.f1, f1, 1.0e-6, "pins: f1 still fitted");
        check_close(evaluate_f1(match_family::bar, r.params), f1, 1.0e-6,
                    "pins: the pinned youngs holds");

        structure_params_t both;
        both.youngs = 1.97e11;
        both.youngs_pinned = true;
        both.length = 0.6;
        both.length_pinned = true;
        match_result_t re = fit_structure(match_family::bar, rows, both, cfg);
        check(re.evaluated, "pins: both pinned = evaluation");
        check_close(re.f1, evaluate_f1(match_family::bar, both), 1.0e-12,
                    "pins: evaluated f1 is the parameter ladder");
    }

    // THE MARIMBA CASE (the field evidence that hardened the
    // scoring): a maker-TUNED bar's partials sit at 1 : 4 : ~12
    // -- the tuning breaks the homogeneous bar ladder, so the
    // bar family must refuse honestly and the STRING family
    // must claim all three (220 = mode 1, 880 = mode 4, 2600
    // ~ mode 12). the first scoring let the bar find a
    // spurious low-f1 basin claiming ladder modes 4, 10, 19
    // (emitted as a 50 Hz soft bar: pitched low and flappy);
    // the capped distance + the below-evidence MDL kill it
    {
        std::vector<fit_track_t> rows = { mrow(220.0, 4.0, 1.0),
                                         mrow(880.0, 7.0, 0.5),
                                         mrow(2600.0, 12.0, 0.25) };
        fit_config_t cfg;
        match_result_t rb = fit_structure(match_family::bar, rows,
                                          structure_params_t{}, cfg);
        match_result_t rs = fit_structure(match_family::string, rows,
                                          structure_params_t{}, cfg);
        check(rs.score < rb.score, "marimba: string beats bar");
        check_close(rs.f1, 220.0, 5.0e-3, "marimba: string f1");
        check(rs.claimed[0] == 0 && rs.claimed[1] == 3 && rs.claimed[2] == 11,
              "marimba: string claims modes 1, 4, 12");
        // no spurious low basin: the bar's fit stays anchored
        // near the measured fundamental (its 880 partial is
        // capped-unexplained, but the fit does not dive)
        check(rb.f1 > 0.5 * 220.0, "marimba: no spurious bar basin");
        // and the interior quiet modes are NOT penalized away:
        // the string's score is small
        check(rs.score < 5.0e-3, "marimba: sparse spectrum not over-penalized");
    }

    // the tube: odd harmonics pick the stopped variant
    {
        const double f1 = 233.0;
        std::vector<fit_track_t> rows;
        for (size_t i = 0; i < 5; ++i)
            rows.push_back(mrow(f1 * (2.0 * static_cast<double>(i) + 1.0),
                                2.0, 1.0));
        fit_config_t cfg;
        match_result_t ro = fit_structure(match_family::tube_open, rows,
                                          structure_params_t{}, cfg);
        match_result_t rst = fit_structure(match_family::tube_stopped, rows,
                                           structure_params_t{}, cfg);
        // an odd-harmonic recording is honestly TIED between the
        // stopped tube and an open tube that simply was not
        // excited at its even modes -- the ranking reports the
        // tie (the MDL tie-break in ladder_score does not
        // separate them: both imply the same mode indices)
        check(rst.score <= ro.score + 1.0e-6, "tube: stopped at least ties open");
        check_close(rst.f1, f1, 1.0e-6, "tube: stopped f1 recovered");
        check_close(ro.f1, f1, 1.0e-6, "tube: open f1 recovered (the tie)");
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

    match_tests();

    if (g_failures == 0) {
        std::printf("modal_fit: all checks passed\n");
        return 0;
    }
    std::printf("modal_fit: %d check(s) FAILED\n", g_failures);
    return 1;
}

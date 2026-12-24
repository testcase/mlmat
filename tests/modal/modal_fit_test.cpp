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

    // the marimba precedent survives after all (the used-params
    // accounting): the string's inharmonicity at its IDEAL
    // endpoint exercised nothing, so a sparse harmonic spectrum
    // names the string as before; three partials at string modes
    // 1, 4, 12 clear the one-parameter bar. genuinely stretched
    // sparse spectra sit under the two-parameter bar and refuse
    {
        const double f1 = 400.0;
        const auto q = family_ladder(match_family::string, 24);
        fit_config_t cfg;
        cfg.max_modes = 24;
        cfg.match_tolerance = 0.02;
        const double cap = std::pow(std::log(1.0
            + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
        {
            std::vector<fit_track_t> rows;
            const int modes[] = { 0, 3, 11 };
            for (int i = 0; i < 3; ++i)
                rows.push_back(mrow(f1 * q[modes[i]],
                                    2.0 * pi * 0.001 * f1 * q[modes[i]],
                                    1.0 / (1.0 + i)));
            std::vector<match_result_t> fits;
            fits.push_back(fit_structure(match_family::string, rows,
                                        structure_params_t{}, cfg));
            fits.push_back(fit_structure(match_family::bar, rows,
                                         structure_params_t{}, cfg));
            fits.push_back(fit_structure(match_family::circular, rows,
                                         structure_params_t{}, cfg));
            const long sel = select_family(fits, cap);
            check(sel >= 0
                  && fits[static_cast<size_t>(sel)].family
                      == match_family::string,
                  "selection: the sparse harmonic string clears the"
                  " used-parameter bar and wins");
        }
        // a genuinely STRETCHED sparse spectrum: the floor-B
        // string cannot claim the stretched partials and the
        // B-fit's two parameters sit under their bar -- refused
        {
            const auto qs = family_ladder(match_family::string, 24, 1.0,
                                          1.0e-2);
            std::vector<fit_track_t> rows;
            const int modes[] = { 0, 3, 11 };
            for (int i = 0; i < 3; ++i)
                rows.push_back(mrow(f1 * qs[modes[i]], 2.0, 1.0));
            std::vector<match_result_t> fits;
            fits.push_back(fit_structure(match_family::string, rows,
                                        structure_params_t{}, cfg));
            fits.push_back(fit_structure(match_family::rod, rows,
                                         structure_params_t{}, cfg));
            fits.push_back(fit_structure(match_family::bar, rows,
                                         structure_params_t{}, cfg));
            check(select_family(fits, cap) < 0,
                  "selection: the sparse stretched spectrum is under"
                  " the two-parameter bar -- refused");
        }
        // five partials at string modes 1, 4, 8, 12, 16: the
        // string clears its bar and wins
        {
            std::vector<fit_track_t> rows;
            const int modes[] = { 0, 3, 7, 11, 15 };
            for (int i = 0; i < 5; ++i)
                rows.push_back(mrow(f1 * q[modes[i]],
                                    2.0 * pi * 0.001 * f1 * q[modes[i]],
                                    1.0 / (1.0 + i)));
            std::vector<match_result_t> fits;
            fits.push_back(fit_structure(match_family::string, rows,
                                        structure_params_t{}, cfg));
            fits.push_back(fit_structure(match_family::bar, rows,
                                         structure_params_t{}, cfg));
            const long sel = select_family(fits, cap);
            check(sel >= 0
                  && fits[static_cast<size_t>(sel)].family
                      == match_family::string,
                  "selection: five partials clear the string's"
                  " two-parameter bar and it wins");
        }
    }

    // THE GUITAR REGRESSION (the user's field evidence for the
    // used-params round): a real wire's stretch beat the rod's
    // contained harmonic ladder by 10x on the RAW score, and the
    // 2d-sized toll drowned it at 900x. the string's toll rate is
    // a thousandth now -- its inharmonicity's reach is a fraction
    // of a percent on the upper partials, not a lattice reshape
    {
        const double B = 1.0e-4;   // a piano wire's stretch
        const auto q = family_ladder(match_family::string, 12, 1.0, B);
        const double f1 = 300.0;
        std::vector<fit_track_t> rows;
        for (size_t i = 0; i < q.size(); ++i)
            rows.push_back(mrow(f1 * q[i], 2.0, 1.0));
        fit_config_t cfg;   // the loose default tolerance
        std::vector<match_result_t> fits;
        fits.push_back(fit_structure(match_family::string, rows,
                                     structure_params_t{}, cfg));
        fits.push_back(fit_structure(match_family::rod, rows,
                                     structure_params_t{}, cfg));
        const double cap = std::pow(std::log(1.0
            + std::max(1.0e-6, cfg.match_tolerance)), 2.0);
        const long sel = select_family(fits, cap);
        check(sel >= 0
              && fits[static_cast<size_t>(sel)].family
                  == match_family::string,
              "guitar: the stretched wire beats the rod's"
              " contained ladder through the sized toll");
        // and the accounting: the B-fit used two parameters, the
        // ideal-endpoint fit used one
        const auto& rs = fits[0];
        check(rs.params.youngs > 0.0,
              "guitar: the stretched fit carries the wire's youngs");
        check(family_used_params(rs) == 2,
              "guitar: a B-moved fit used two parameters");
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

    // ---- THE PIN SECTIONS (the pins dictionary's per-family
    // grammar): parse, overlay, and the fit behavior -- the
    // section layer over the engine's flag machinery (the
    // object-side dict traversal is Max-only; the parse/apply/
    // fit math is here) ----
    {
        // parse: the string section accepts its physical schema
        // (ONE vocabulary: the wire's cross-section is the area
        // key, routed) and refuses anything else
        {
            pin_section_t sec;
            std::vector<std::string> unknown;
            const std::vector<std::pair<std::string, double>> entries = {
                { "length", 0.35 }, { "density", 7850.0 },
                { "area", 5.0e-7 }, { "colour", 1.0 },
            };
            check(!parse_pin_section(match_family::string, entries, sec,
                                     unknown),
                  "pins parse: unknown key refuses");
            check(unknown.size() == 1 && unknown[0] == "colour",
                  "pins parse: the unknown key is reported");
            check(sec.has_length && sec.has_density && sec.has_string_area,
                  "pins parse: the present keys parsed before the refusal");
            check(parse_pin_section(match_family::string,
                                    { { "youngs", 2.0e11 } }, sec, unknown),
                  "pins parse: the string accepts a pinned youngs (the stiffness)");
            check(sec.has_youngs && sec.params.youngs == 2.0e11,
                  "pins parse: the pinned youngs holds");
            check(!parse_pin_section(match_family::string,
                                      { { "string_area", 5.0e-7 } }, sec, unknown),
                  "pins parse: the retired string_area spelling refused");
            check(!parse_pin_section(match_family::string,
                                      { { "width", 0.5 } }, sec, unknown),
                  "pins parse: width refused in a string section");
            // the ROUTED area: the string's wire cross-section
            check(parse_pin_section(match_family::string,
                                    { { "area", 5.0e-7 } }, sec, unknown),
                  "pins parse: the string's area routes");
            check(sec.has_string_area && !sec.has_area
                      && sec.params.string_area == 5.0e-7,
                  "pins parse: the wire's field holds the value");
            const auto sent = pin_entries(sec);
            check(sent.size() == 1 && std::string(sent[0].first) == "area",
                  "pins entries: the string reports the plain area name");
            // the tube's key set: both variants accept it, the
            // pipe's length ROUTED to the tube's own field
            check(parse_pin_section(match_family::tube_open,
                                    { { "length", 0.9 } }, sec, unknown),
                  "pins parse: the tube section parses (open)");
            check(parse_pin_section(match_family::tube_stopped,
                                    { { "length", 0.9 } }, sec, unknown),
                  "pins parse: the tube section parses (stopped)");
            check(sec.has_tube_length && !sec.has_length
                      && sec.params.tube_length == 0.9,
                  "pins parse: the pipe's field holds the routed length");
            // BEFORE the refused parse below -- a refusal resets
            // the section (atomic), and pin_entries would read
            // the cleared state
            const auto tent = pin_entries(sec);
            check(tent.size() == 1 && std::string(tent[0].first) == "length",
                  "pins entries: the tube reports the plain length name");
            check(!parse_pin_section(match_family::tube_open,
                                     { { "tube_length", 0.9 } }, sec, unknown),
                  "pins parse: the retired tube_length spelling refused");
            // pin_entries carries only the pinned keys
            parse_pin_section(match_family::bar,
                               { { "youngs", 1.97e11 }, { "density", 7850.0 } },
                               sec, unknown);
            const auto ents = pin_entries(sec);
            check(ents.size() == 2 && std::string(ents[0].first) == "youngs"
                      && std::string(ents[1].first) == "density",
                  "pins entries: only the pinned keys, in order");
        }
        // the string at a pinned length recovers its tension
        // (the -222 C class of canonical-anchor nonsense cured);
        // the search itself is untouched by partial pins
        {
            const double L = 0.35, T = 600.0, rho = 7850.0, sa = 5.0e-7;
            const double f1 = std::sqrt(T / (rho * sa)) / (2.0 * L);
            std::vector<fit_track_t> rows;
            for (int i = 1; i <= 6; ++i)
                rows.push_back(mrow(f1 * i, 2.0, 1.0));
            fit_config_t cfg;
            pin_section_t sec;
            std::vector<std::string> unknown;
            check(parse_pin_section(match_family::string,
                                    { { "length", L }, { "density", rho },
                                      { "area", sa } },
                                    sec, unknown),
                  "pins string: the section parses");
            structure_params_t canon;
            apply_pin_section(sec, canon);
            check(canon.length_pinned && canon.length == L,
                  "pins string: the routing flag");
            match_result_t r = fit_structure(match_family::string, rows,
                                             canon, cfg);
            check_close(r.params.tension, T, 1.0e-6,
                        "pins string: tension recovered at the pinned length");
            check_close(r.params.length, L, 1.0e-12,
                        "pins string: the length holds");
            // vs the unpinned fit: the same spectrum, the
            // canonical length, the tension absorbing the scale
            // -- but f1 and score IDENTICAL (partial pins never
            // touch the search)
            match_result_t r0 = fit_structure(match_family::string, rows,
                                              structure_params_t{}, cfg);
            check_close(r.f1, r0.f1, 1.0e-9,
                        "pins string: f1 unchanged by pins");
            check_close(r.score, r0.score, 1.0e-9,
                        "pins string: score unchanged by pins");
            check_close(r0.params.length, 0.6, 1.0e-12,
                        "pins string: the unpinned fit keeps the canonical");
        }
        // the tube at a pinned tube_length: temperature solved
        // against the real pipe
        {
            const double Lt = 0.9;
            const double c = 331.3 + 0.606 * 20.0;
            const double f1 = c / (2.0 * Lt);
            std::vector<fit_track_t> rows;
            for (int i = 1; i <= 5; ++i)
                rows.push_back(mrow(f1 * i, 2.0, 1.0));
            fit_config_t cfg;
            pin_section_t sec;
            std::vector<std::string> unknown;
            check(parse_pin_section(match_family::tube_open,
                                     { { "length", Lt } }, sec, unknown),
                  "pins tube: the section parses");
            structure_params_t canon;
            apply_pin_section(sec, canon);
            // the engine's routing: the tube's length pin lives
            // in length_pinned (the struct's own convention)
            check(canon.length_pinned && !canon.temperature_pinned,
                  "pins tube: the routing flag, temperature free");
            match_result_t r = fit_structure(match_family::tube_open, rows,
                                             canon, cfg);
            check_close(r.params.temperature, 20.0, 1.0e-6,
                        "pins tube: temperature solved at the pinned length");
            check_close(r.params.tube_length, Lt, 1.0e-12,
                        "pins tube: the length holds");
        }
        // the fully pinned bar (both members of the solve pair):
        // an evaluation, not a search
        {
            std::vector<fit_track_t> rows;
            const double f1 = 500.0;
            const auto q = family_ladder(match_family::bar, 5);
            for (size_t i = 0; i < 5; ++i)
                rows.push_back(mrow(f1 * q[i], 3.0, 1.0));
            fit_config_t cfg;
            pin_section_t sec;
            std::vector<std::string> unknown;
            check(parse_pin_section(match_family::bar,
                                    { { "length", 0.6 },
                                      { "youngs", 1.97e11 } },
                                    sec, unknown),
                  "pins bar: the section parses");
            structure_params_t canon;
            apply_pin_section(sec, canon);
            match_result_t r = fit_structure(match_family::bar, rows,
                                             canon, cfg);
            check(r.evaluated, "pins bar: fully pinned = evaluation");
            check_close(r.f1, evaluate_f1(match_family::bar, canon), 1.0e-12,
                        "pins bar: the evaluated f1 is the parameter ladder");
        }
        // the membrane at a pinned width: the aspect search still
        // runs, the back-solve derives the height, and the solve
        // is self-consistent
        {
            const double f1 = 190.0;
            const auto lad = family_ladder(match_family::membrane, 12, 0.5);
            std::vector<fit_track_t> rows;
            for (size_t i = 0; i < lad.size(); ++i)
                rows.push_back(mrow(f1 * lad[i], 3.0, 1.0));
            fit_config_t cfg;
            pin_section_t sec;
            std::vector<std::string> unknown;
            check(parse_pin_section(match_family::membrane,
                                     { { "width", 0.36 },
                                       { "density", 0.2 } },
                                     sec, unknown),
                  "pins membrane: the section parses");
            structure_params_t canon;
            apply_pin_section(sec, canon);
            match_result_t r = fit_structure(match_family::membrane, rows,
                                             canon, cfg);
            check(!r.evaluated, "pins membrane: width alone still searches");
            check_close(r.params.width, 0.36, 1.0e-12,
                        "pins membrane: the width holds");
            check_close(evaluate_f1(match_family::membrane, r.params),
                        r.f1, 1.0e-9,
                        "pins membrane: the back-solve is self-consistent");
            // the score is the search's alone
            match_result_t r0 = fit_structure(match_family::membrane, rows,
                                              structure_params_t{}, cfg);
            check_close(r.score, r0.score, 1.0e-9,
                        "pins membrane: score unchanged by pins");
        }
        // the circular's air pin skips the sweep; the radius pin
        // anchors the tension back-solve
        {
            const double f1 = 82.0;
            const auto lad = family_ladder(match_family::circular, 8, 1.0,
                                           0.5);
            std::vector<fit_track_t> rows;
            for (size_t i = 0; i < lad.size(); ++i)
                rows.push_back(mrow(f1 * lad[i], 3.0, 1.0));
            fit_config_t cfg;
            pin_section_t sec;
            std::vector<std::string> unknown;
            check(parse_pin_section(match_family::circular,
                                     { { "air", 0.5 }, { "radius", 0.18 },
                                       { "density", 0.25 } },
                                     sec, unknown),
                  "pins circular: the section parses");
            structure_params_t canon;
            apply_pin_section(sec, canon);
            match_result_t r = fit_structure(match_family::circular, rows,
                                             canon, cfg);
            check_close(r.params.air, 0.5, 1.0e-12,
                        "pins circular: the pinned air holds exactly");
            check_close(r.params.radius, 0.18, 1.0e-12,
                        "pins circular: the radius holds");
            check_close(evaluate_f1(match_family::circular, r.params),
                        r.f1, 1.0e-9,
                        "pins circular: the tension back-solve is consistent");
        }
        // the damping pin: the section's damping skips the
        // least-squares fit
        {
            const double f1 = 300.0;
            std::vector<fit_track_t> rows;
            for (int i = 1; i <= 6; ++i)
                rows.push_back(mrow(f1 * i, 2.0, 1.0));
            fit_config_t cfg;
            pin_section_t sec;
            std::vector<std::string> unknown;
            check(parse_pin_section(match_family::string,
                                     { { "damping", 1.5 } }, sec, unknown),
                  "pins damping: the section parses");
            structure_params_t canon;
            apply_pin_section(sec, canon);
            match_result_t r = fit_structure(match_family::string, rows,
                                             canon, cfg);
            check_close(r.damping_pct, 1.5, 1.0e-12,
                        "pins damping: the pinned damping holds");
        }
        // THE PIN SEMANTICS (present = held, absent = fitted,
        // PER MEMBER -- the constraints philosophy every other
        // key follows): a pinned dampbeta holds its value while
        // z0 and alpha are FITTED on the residual -- the group
        // "absent = 0" rule was the model-dict contract leaking
        // into the constraints path, and the field verdict retired
        // it
        {
            const double f1 = 300.0;
            std::vector<fit_track_t> rows;
            for (int i = 1; i <= 6; ++i)
                rows.push_back(mrow(f1 * i, 2.0, 1.0));
            fit_config_t cfg;
            pin_section_t sec;
            std::vector<std::string> unknown;
            structure_params_t canon;
            match_result_t r;
            // dampbeta only (the user's dict): beta holds, the
            // free members fitted (the constant-sigma synthetic
            // puts them in the 1/f term)
            check(parse_pin_section(match_family::string,
                                    { { "dampbeta", 0.01 } }, sec, unknown),
                  "pins: the dampbeta-only section parses");
            apply_pin_section(sec, canon);
            r = fit_structure(match_family::string, rows, canon, cfg);
            check_close(r.dampbeta_pct, 0.01, 1.0e-12,
                        "pins: the pinned dampbeta holds");
            check(r.dampalpha_pct > 0.0,
                  "pins: the free alpha is fitted, not zeroed");
            // damping only: zeta holds; the pin over-explains this
            // synthetic's decay, so the free partners clamp to 0
            parse_pin_section(match_family::string,
                              { { "damping", 1.5 } }, sec, unknown);
            canon = structure_params_t{};
            apply_pin_section(sec, canon);
            r = fit_structure(match_family::string, rows, canon, cfg);
            check_close(r.damping_pct, 1.5, 1.0e-12,
                        "pins: the pinned zeta holds");
            check(r.dampalpha_pct == 0.0 && r.dampbeta_pct == 0.0,
                  "pins: an over-explaining pin clamps its partners"
                  " to 0, never negative");
            // all three: exactly the pins, no fitting
            parse_pin_section(match_family::string,
                              { { "damping", 1.0 }, { "dampalpha", 0.2 },
                                { "dampbeta", 0.01 } }, sec, unknown);
            canon = structure_params_t{};
            apply_pin_section(sec, canon);
            r = fit_structure(match_family::string, rows, canon, cfg);
            check_close(r.damping_pct, 1.0, 1.0e-12,
                        "pins: the full triple holds (zeta)");
            check_close(r.dampalpha_pct, 0.2, 1.0e-12,
                        "pins: the full triple holds (alpha)");
            check_close(r.dampbeta_pct, 0.01, 1.0e-12,
                        "pins: the full triple holds (beta)");
            // the SPARSE FALLBACK with a pin: too few claims for
            // the free terms, the free z0 from the weighted mean
            // minus the pinned terms
            std::vector<fit_track_t> two;
            two.push_back(mrow(200.0, 2.0, 1.0));
            two.push_back(mrow(400.0, 2.0, 0.5));
            parse_pin_section(match_family::string,
                              { { "dampbeta", 0.01 } }, sec, unknown);
            canon = structure_params_t{};
            apply_pin_section(sec, canon);
            r = fit_structure(match_family::string, two, canon, cfg);
            check_close(r.dampbeta_pct, 0.01, 1.0e-12,
                        "pins: the sparse fallback keeps the pin");
            check(r.dampalpha_pct == 0.0,
                  "pins: the sparse fallback zeroes the free alpha");
            // and NOTHING pinned still fits by least squares (the
            // constant-sigma synthetic has no constant-ratio part:
            // the 1/f term absorbs it)
            canon = structure_params_t{};
            r = fit_structure(match_family::string, rows, canon, cfg);
            check(r.dampalpha_pct > 0.0,
                  "pins: an empty section fits the decay");
        }
    }

    // ---- THE STIFF STRING (the piano round): the inharmonic
    // ladder, the sweep, the pinned-youngs fixed point, and the
    // ideal endpoint. the pinned-pinned stiff string is EXACT:
    // f_n = (n/2L) sqrt(T/mu) sqrt(1 + B n^2), B = pi^2 E I /(T L^2)
    // with the wire's I = A^2 / (4 pi) ----
    {
        // the ladder: the stretched ratios
        {
            const double B = 1.0e-4;
            const auto q = family_ladder(match_family::string, 5, 1.0, B);
            check_close(q[0], 1.0, 1.0e-12, "stiff: r1 normalized");
            check_close(q[1], 2.0 * std::sqrt(1.0 + B * 4.0)
                             / std::sqrt(1.0 + B), 1.0e-12,
                        "stiff: the 2nd partial stretched");
            check_close(q[4], 5.0 * std::sqrt(1.0 + B * 25.0)
                             / std::sqrt(1.0 + B), 1.0e-12,
                        "stiff: the 5th partial stretched");
            // B = 0: the ideal harmonic ladder the family shipped with
            const auto q0 = family_ladder(match_family::string, 5, 1.0, 0.0);
            check_close(q0[4], 5.0, 1.0e-12, "stiff: B=0 is the ideal ladder");
        }
        // evaluate_f1 carries the sqrt(1+B) factor
        {
            structure_params_t p;
            p.density = 7850.0;
            p.string_area = 5.0e-7;
            p.length = 0.65;
            p.tension = 600.0;
            p.youngs = 1.291e11;
            const double B = string_stiff_b(p.youngs, p.string_area,
                                            p.tension, p.length);
            const double f_ideal = std::sqrt(p.tension
                / (p.density * p.string_area)) / (2.0 * p.length);
            check_close(evaluate_f1(match_family::string, p),
                        f_ideal * std::sqrt(1.0 + B), 1.0e-9,
                        "stiff: evaluate_f1 stretches by sqrt(1+B)");
            p.youngs = 0.0;   // the ideal annotation
            check_close(evaluate_f1(match_family::string, p), f_ideal, 1.0e-12,
                        "stiff: youngs 0 evaluates ideal");
        }
        // THE ANCHORED FIT (the piano round, second cut): the
        // material is the standard quantity and the gauge the
        // instrument's -- the default anchors youngs at the
        // canonical steel and solves the WIRE GAUGE from the
        // measured stretch (the invariants T/A and E*A). the pin
        // pair (area | youngs) flips either way
        {
            // a steel wire: the anchor reproduces the generating
            // profile exactly
            const double rho = 7850.0, A = 5.0e-7, L = 0.65;
            const double Es = 2.0e11;
            const double Bs = 1.0e-4;
            const double Ts = pi * pi * Es * string_inertia(A)
                / (Bs * L * L);
            const double f1s = std::sqrt(Ts / (rho * A)) / (2.0 * L)
                * std::sqrt(1.0 + Bs);
            const auto lad = family_ladder(match_family::string, 12, 1.0,
                                          Bs);
            std::vector<fit_track_t> rows;
            for (size_t i = 0; i < lad.size(); ++i)
                rows.push_back(mrow(f1s * lad[i], 2.0, 1.0));
            fit_config_t cfg;
            structure_params_t canon;
            canon.density = rho;
            canon.length = L;
            canon.length_pinned = true;
            match_result_t r = fit_structure(match_family::string, rows,
                                             canon, cfg);
            check_close(r.f1, f1s, 1.0e-4, "anchor: f1 recovered");
            check_close(r.params.string_area, A, 1.0e-2,
                        "anchor: the implied gauge is the steel wire");
            check_close(r.params.tension, Ts, 1.0e-2,
                        "anchor: the tension at the implied gauge");
            check(r.params.youngs == 2.0e11,
                  "anchor: the emitted youngs is the steel anchor");
            check_close(evaluate_f1(match_family::string, r.params),
                        f1s, 1.0e-6,
                        "anchor: the emission is self-consistent");
            // a NON-steel wire under the default anchor: the gauge
            // absorbs the material (the E*A invariant) and the
            // model stays exact -- constrain youngs for the true
            // profile
            const double En = 1.291e11;
            const double Tn = pi * pi * En * string_inertia(A)
                / (Bs * L * L);
            const double f1n = std::sqrt(Tn / (rho * A)) / (2.0 * L)
                * std::sqrt(1.0 + Bs);
            const auto ladn = family_ladder(match_family::string, 12, 1.0,
                                            Bs);
            std::vector<fit_track_t> rowsn;
            for (size_t i = 0; i < ladn.size(); ++i)
                rowsn.push_back(mrow(f1n * ladn[i], 2.0, 1.0));
            match_result_t rn = fit_structure(match_family::string, rowsn,
                                              canon, cfg);
            check_close(evaluate_f1(match_family::string, rn.params),
                        f1n, 1.0e-6,
                        "anchor: a non-steel wire's model stays exact");
            check_close(rn.params.string_area,
                        A * En / Es, 1.0e-2,
                        "anchor: the gauge absorbs the material");
            // the PINNED MATERIAL: the true profile recovered
            structure_params_t mat;
            mat.density = rho;
            mat.length = L;
            mat.length_pinned = true;
            mat.youngs = En;
            mat.youngs_pinned = true;
            match_result_t rm = fit_structure(match_family::string, rowsn,
                                              mat, cfg);
            check_close(rm.params.string_area, A, 1.0e-2,
                        "anchor: the pinned material recovers the gauge");
            check_close(rm.params.tension, Tn, 1.0e-2,
                        "anchor: the pinned material recovers the tension");
            // the MEASURED GAUGE: the pair flips, the material
            // solved
            structure_params_t meas;
            meas.density = rho;
            meas.length = L;
            meas.length_pinned = true;
            meas.string_area = A;
            meas.string_area_pinned = true;
            match_result_t rg = fit_structure(match_family::string, rowsn,
                                              meas, cfg);
            check_close(rg.params.youngs, En, 5.0e-3,
                        "anchor: the measured gauge solves the material");
            check_close(rg.params.tension, Tn, 1.0e-2,
                        "anchor: the measured gauge solves the tension");
            // the FIXED POINT (both stiffness pins, the scale free)
            structure_params_t both;
            both.density = rho;
            both.length = L;
            both.length_pinned = true;
            both.string_area = A;
            both.string_area_pinned = true;
            both.youngs = En;
            both.youngs_pinned = true;
            match_result_t rfix = fit_structure(match_family::string,
                                                rowsn, both, cfg);
            check_close(rfix.f1, f1n, 1.0e-4,
                        "anchor: the fixed point keeps f1");
            // fully pinned: the exact evaluation (both pairs closed)
            both.tension = Tn;
            both.tension_pinned = true;
            match_result_t re = fit_structure(match_family::string, rowsn,
                                              both, cfg);
            check(re.evaluated, "anchor: the closed pairs = evaluation");
            check_close(re.f1, evaluate_f1(match_family::string, both),
                        1.0e-12, "anchor: the evaluated f1 is the"
                        " parameters'");
        }
        // THE NEAR-TIE MARGIN (the guitar's field evidence): a
        // floor-B string and a rod compute the same spectrum
        // through different arithmetic and their scores differ by
        // float dust -- the margin keeps the sweep order (the
        // string's position is the package's harmonic identity),
        // and a genuinely better fit clears it trivially
        {
            std::vector<match_result_t> fits;
            match_result_t ms;
            ms.family = match_family::string;
            ms.score = 1.0e-3;
            ms.params.youngs = 0.0;   // the ideal annotation: used 1
            ms.claimed.assign(8, 0);
            match_result_t mr;
            mr.family = match_family::rod;
            mr.score = 1.0e-3 * (1.0 - 1.0e-8);   // better by float dust
            mr.claimed.assign(8, 0);
            fits.push_back(ms);
            fits.push_back(mr);
            check(select_family(fits, 0.009) == 0,
                  "near-tie: float dust does not displace the sweep"
                  " order (the string keeps the tie)");
            fits[1].score = 1.0e-4;   // a genuine 10x
            check(select_family(fits, 0.009) == 1,
                  "near-tie: a genuine margin displaces");
        }
        // THE ANCHORED TUBE: the default anchors the air at the
        // canonical 20 C and solves the PIPE LENGTH (the air is
        // the standard quantity, the pipe the instrument's)
        {
            const double Lgen = 1.2;
            const double c = 331.3 + 0.606 * 20.0;
            const double f1 = c / (2.0 * Lgen);   // the open pipe
            std::vector<fit_track_t> rows;
            for (int i = 1; i <= 5; ++i)
                rows.push_back(mrow(f1 * i, 2.0, 1.0));
            fit_config_t cfg;
            match_result_t r = fit_structure(match_family::tube_open, rows,
                                             structure_params_t{}, cfg);
            check_close(r.params.tube_length, Lgen, 1.0e-9,
                        "tube anchor: the implied pipe length recovered");
            check_close(r.params.temperature, 20.0, 1.0e-12,
                        "tube anchor: the air stays at the canonical");
        }
        // the ideal endpoint: a harmonic spectrum reports the IDEAL
        // annotation (youngs 0, inertia 0), not a rubber band
        {
            const double rho = 7850.0, A = 5.0e-7, L = 0.65, T = 600.0;
            const double f1 = std::sqrt(T / (rho * A)) / (2.0 * L);
            std::vector<fit_track_t> rows;
            for (int i = 1; i <= 8; ++i)
                rows.push_back(mrow(f1 * i, 2.0, 1.0));
            fit_config_t cfg;
            structure_params_t canon;
            canon.density = rho;
            canon.string_area = A;
            canon.length = L;
            canon.length_pinned = true;
            match_result_t r = fit_structure(match_family::string, rows,
                                             canon, cfg);
            check(r.params.youngs == 0.0 && r.params.inertia == 0.0,
                  "stiff: the ideal endpoint carries the ideal annotation");
            check(family_used_params(r) == 1,
                  "stiff: the ideal endpoint used one parameter");
            check_close(r.params.tension, T, 1.0e-6,
                        "stiff: the ideal endpoint recovers the tension");
        }
        // the evidence bar: the string is a two-parameter family
        // intrinsically, and its used count follows the fit
        check(family_fit_params(match_family::string) == 2,
              "stiff: the string is a two-parameter family");
        check(family_toll_rate(match_family::string) < 0.1,
              "stiff: the string's toll is sized to its reach");
    }

    // ---- THE DISPLAY UNITS (the package round): youngs GPa,
    // area mm^2, inertia mm^4 -- the one-site boundary
    // conversions, constants pinned so a silent change cannot
    // pass (the reed's kPa boundary is the precedent class) ----
    {
        check_close(youngs_from_display(200.0), 2.0e11, 1.0e-15,
                    "units: 200 GPa is steel's 2e11 Pa");
        check_close(youngs_to_display(2.0e11), 200.0, 1.0e-15,
                    "units: steel's 2e11 Pa is 200 GPa");
        check_close(area_from_display(180.0), 1.8e-4, 1.0e-15,
                    "units: the bar's 180 mm^2 profile is 1.8e-4 m^2");
        check_close(area_to_display(1.8e-4), 180.0, 1.0e-15,
                    "units: the profile's m^2 form is 180 mm^2");
        check_close(area_from_display(0.5), 5.0e-7, 1.0e-15,
                    "units: a 0.8 mm wire is 0.5 mm^2 = 5e-7 m^2");
        check_close(inertia_from_display(540.0), 5.4e-10, 1.0e-15,
                    "units: the bar's 540 mm^4 is 5.4e-10 m^4");
        check_close(inertia_to_display(5.4e-10), 540.0, 1.0e-15,
                    "units: the bar's m^4 form is 540 mm^4");
        // the round trip: display -> SI -> display is exact and
        // the decompose's documented defaults ARE the fit's
        // canonical values in their display forms
        check_close(youngs_to_display(youngs_from_display(200.0)),
                    200.0, 1.0e-12, "units: the youngs round trip");
        check_close(area_to_display(area_from_display(0.05)),
                    0.05, 1.0e-12, "units: the area round trip"
                    " (the decompose's wire default)");
        check_close(inertia_to_display(inertia_from_display(540.0)),
                    540.0, 1.0e-12, "units: the inertia round trip");
    }
}


// =========================================================================
// THE DISPERSION REGRESSION (the cello-at-F2 round): the structure
// emission must speak the ANALYTIC family ladder, never the
// discrete builders' finite-difference dispersion. the default
// 32-node string grid compresses mode 16 by ~10 percent and mode
// 30 by ~31 percent (sin(n pi/66) / (n pi/66)) -- the first
// emission reported those eigenvalues, so every structure-matched
// model the fit ever emitted (and every "partial series" printed
// from one) carried a fabricated negative inharmonicity while
// the fit's own search, claims and getfit grades spoke the exact
// ladder. each family: solve_structure_ladder's emitted
// frequencies must equal evaluate_f1 x family_ladder at the same
// params EXACTLY; the string's modes must sit at or above the
// harmonic grid (stiffness stretches, never compresses); the
// sigmas must be the damping model at the emitted frequencies.

static void emission_tests()
{
    using namespace mlmat::modal;
    const double zeta = 0.01, alpha = 0.002, beta = 0.001;
    const size_t grid_a = 12, grid_b = 8;   // the object's nx/ny defaults

    struct case_t { match_family fam; const char* name; size_t count; };
    const case_t cases[] = {
        { match_family::string,       "string",       16 },
        { match_family::string,       "string-30",    30 },
        { match_family::rod,          "rod",          16 },
        { match_family::tube_open,    "tube_open",    16 },
        { match_family::tube_stopped, "tube_stopped", 16 },
        { match_family::bar,          "bar",          16 },
        { match_family::beam,         "beam",         16 },
        { match_family::membrane,     "membrane",     16 },
        { match_family::plate,        "plate",        16 },
        { match_family::circular,     "circular",     16 },
    };

    for (const case_t& c : cases) {
        structure_params_t p;   // the canonical defaults
        std::vector<double> sf, ss, sm;
        arma::mat shapes;
        size_t gx = 0, gy = 0;
        std::string err;
        const bool ok = solve_structure_ladder(c.fam, p, zeta, alpha, beta,
            c.count, grid_a, grid_b, sf, ss, sm, shapes, gx, gy, err);
        check(ok, "emission: solve ok");
        check(err.empty(), "emission: no warning");
        check(sf.size() > 0 && sm.size() == sf.size() && ss.size() == sf.size(),
              "emission: arrays sized");
        check(shapes.n_rows > 0, "emission: shapes present");

        // the exact contract: evaluate_f1 x family_ladder
        const double f1 = evaluate_f1(c.fam, p);
        double aspect = 1.0;
        if (c.fam == match_family::membrane || c.fam == match_family::plate) {
            const double w = std::max(p.width, p.height);
            const double h = std::min(p.width, p.height);
            aspect = w > 0.0 ? h / w : 1.0;
        }
        double air = p.air;
        if (c.fam == match_family::string)
            air = string_stiff_b(p.youngs, p.string_area, p.tension, p.length);
        const auto ratios = family_ladder(c.fam, sf.size(), aspect, air);
        check(ratios.size() == sf.size(), "emission: ladder covers every mode");
        for (size_t i = 0; i < sf.size() && i < ratios.size(); ++i) {
            check_close(sf[i], f1 * ratios[i], 1.0e-9,
                        "emission: the analytic ladder, not the grid");
            check_close(ss[i], damping_sigma(sf[i], zeta, alpha, beta),
                        1.0e-12, "emission: sigma at the emitted frequency");
        }

        if (c.fam == match_family::string) {
            // THE ANTI-WARP PIN: the ladder is mode-1-normalized
            // with stretch-only inharmonicity -- mode n sits at or
            // above n x f1. the old discrete emission sat at
            // sin(n pi/66)/sin(pi/66): mode 16 read ~10 percent
            // LOW, mode 30 read ~31 percent low. this is the
            // check that failure would have caught years of fit
            // rounds ago.
            for (size_t i = 0; i < sf.size(); ++i) {
                const double n = static_cast<double>(i + 1);
                check(sf[i] >= n * f1 * (1.0 - 1.0e-9),
                      "emission: string stretch-only (no dispersion)");
            }
        }
    }

    // an absolute anchor: the canonical steel-wire string's f1
    // (T 80 N, mu 7850 x 5e-8 kg/m, L 0.6 m, B ~ 1.36e-5)
    {
        structure_params_t p;
        check_close(evaluate_f1(match_family::string, p), 376.2, 1.0e-3,
                    "emission: the canonical string f1 anchor");
    }
}


// =========================================================================
// THE TRIM-REPORT REGRESSION (the "max_modes looks broken" round): the
// loudest-N trim marks its losers with `trimmed`, NOT `fitted = false`
// alone -- getfit's "rejected" must mean GATE failures only. the
// conflation cost a debugging round: capping max_modes at 16 on a
// 27-survivor recording reported "rejected 16" and read as gate
// carnage, when 11 of them were good partials that lost the loudness
// cut.

static void trim_report_tests()
{
    using namespace mlmat::modal;
    const long frames = 200, n = 8;
    const double hop_t = 512.0 / 48000.0;
    std::vector<double> amps(static_cast<size_t>(frames * n), 0.0);
    std::vector<double> freqs(static_cast<size_t>(frames * n), 0.0);
    const double fs[8] = { 246.9, 493.9, 740.8, 987.8,
                          1234.7, 1481.7, 1728.6, 1975.5 };
    // strictly decreasing peak amplitudes: the loudness order is known
    for (long c = 0; c < n; ++c)
        fill_track(amps, freqs, frames, n, c,
                   0.9 / static_cast<double>(c + 1), 2.0, fs[c], hop_t);

    fit_config_t cfg;
    cfg.hop_samples = 512.0;
    cfg.samplerate = 48000.0;
    cfg.max_modes = 4;
    const auto rows = fit_partial_tracks(amps, freqs, frames, n, cfg);

    long n_fitted = 0, n_trimmed = 0, n_rejected = 0;
    for (const auto& r : rows) {
        if (r.fitted)
            ++n_fitted;
        else if (r.trimmed)
            ++n_trimmed;
        else if (r.lifetime > 0)
            ++n_rejected;
    }
    check(n_fitted == 4, "trim: the cap keeps exactly four");
    check(n_trimmed == 4, "trim: the losers are TRIMMED, not rejected");
    check(n_rejected == 0, "trim: no gate failures among them");
    for (long c = 0; c < 4; ++c)
        check(rows[static_cast<size_t>(c)].fitted,
              "trim: the loudest four kept");
    for (long c = 4; c < 8; ++c) {
        check(!rows[static_cast<size_t>(c)].fitted,
              "trim: the quiet four dropped");
        check(rows[static_cast<size_t>(c)].trimmed,
              "trim: dropped-but-good flagged trimmed");
        check(rows[static_cast<size_t>(c)].lifetime > 0,
              "trim: they were real tracks (lifetime nonzero)");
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
    emission_tests();
    trim_report_tests();

    if (g_failures == 0) {
        std::printf("modal_fit: all checks passed\n");
        return 0;
    }
    std::printf("modal_fit: %d check(s) FAILED\n", g_failures);
    return 1;
}

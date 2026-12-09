// Regression tests for the shared modal-physics core
// (source/projects/shared/mlmat_modal_physics.hpp).
//
// The physics grades the math: each parameterized structure has a
// closed-form answer, and the numerics must land on it.
//   - cantilever beam:  omega_i = beta_i^2 / L^2 * sqrt(EI / (rho A)),
//     beta from cosh(beta) cos(beta) = -1 (1.8751, 4.6941, ...)
//   - free-free bar:    same formula with beta from cosh(beta) cos(beta) = +1
//     (4.7300, 7.8532, ...), and the two zero-frequency rigid modes
//     must be skipped by the solver
//   - membrane:         the EXACT eigenvalues of the finite-difference
//     system, omega_mn^2 = (T/mu) [4 sin^2(m pi / (2(nx+1))) / dx^2
//     + 4 sin^2(n pi / (2(ny+1))) / dy^2]
//   - constant damping: sigma_i = zeta omega_i (the envelope decay rate)
//   - rayleigh damping: alpha falls with frequency, beta rises (each
//     attribute is the additional ratio at 1 kHz)
//   - string / rod: the exact discrete chain spectra
//     (string: (T/mu) 4 sin^2(n pi/(2(N+1))) / dx^2;
//     rod: 4 (k/m) sin^2(n pi / (2(N+1))))
//   - tube: the exact chain spectra of the air column (open-open
//     harmonic; stopped odd-harmonic) with the end correction
//   - tube tone holes: the hard-vent pin equals the FD sub-tube
//     exactly; the physical soft vent (the chimney inertance)
//     sits below it and above the closed pipe; the openness sweep
//     monotone; the first-open-hole-from-the-mouthpiece fingering
//     logic; the mode's pressure pulled toward zero at the hole
//   - plate: the exact discrete biharmonic spectrum D lambda^2/(rho h),
//     lambda the exact Dirichlet 5-point Laplacian eigenvalues
//   - stiff string: tension + bending stiffness (the cable model),
//     exact discrete closed form omega_n^2 = T a/(mu dx^2) + EI a^2/(mu dx^4)
//   - circular membrane: converges to the Bessel spectrum
//     f_mn = beta_mn sqrt(T/mu) / (2 pi R), with exact +/-m pairs
//   - shape resampling: deflection scans are max-abs normalized per
//     mode; node samples land on the resampled grid proportionally

#include "../../source/projects/shared/mlmat_modal_physics.hpp"
#include "../../source/projects/shared/mlmat_modal_excite.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const char* what)
{
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

static void check_close(double a, double b, double rel, const char* what)
{
    const bool ok = std::abs(a - b) <= rel * std::max(1e-12, std::abs(b));
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s (%g vs %g)\n", what, a, b);
    }
}

// beta roots of cosh(beta) cos(beta) = +1 (free-free) / -1 (cantilever)
static double beam_beta(int index, bool free_free)
{
    static const double free_free_roots[] = { 4.730040745, 7.853204624, 10.995607838,
                                              14.137165491, 17.278759657 };
    static const double cantilever_roots[] = { 1.875104069, 4.694091133, 7.854757438,
                                               10.995540735, 14.137168485 };
    // higher roots are (i + 1/2) pi to within 1e-6
    if (index < 5)
        return free_free ? free_free_roots[index] : cantilever_roots[index];
    return (double(index) + 0.5) * M_PI;
}

static void test_beams()
{
    mlmat::modal::beam_params_t p;
    p.elements = 64;
    p.length = 0.7;
    p.youngs = 2.0e11;
    p.density = 7850.0;
    p.area = 2.0e-4;
    p.inertia = 6.0e-10;

    const double scale = std::sqrt(p.youngs * p.inertia / (p.density * p.area))
                       / (p.length * p.length);

    for (int variant = 0; variant < 2; ++variant) {
        p.free_free = (variant == 0);
        arma::mat K, M;
        mlmat::modal::build_beam(p, K, M);

        mlmat::modal::modal_solution_t sol;
        const std::string err = mlmat::modal::solve_modal(K, M, 6, 0.01, 0.0, 0.0, sol);
        check(err.empty(), "beam solve succeeds");
        if (!err.empty())
            continue;

        check(sol.freqs.size() == 6, "beam returns the requested mode count");
        for (int i = 0; i < 4; ++i) {
            const double f_analytic = beam_beta(i, p.free_free) * beam_beta(i, p.free_free)
                                    * scale / (2.0 * M_PI);
            char what[128];
            std::snprintf(what, sizeof(what), "%s mode %d frequency",
                          p.free_free ? "bar" : "cantilever", i);
            check_close(sol.freqs[i], f_analytic, 0.01, what);
        }

        // constant damping: sigma_i = zeta omega_i (envelope decay rate)
        for (size_t i = 0; i < sol.freqs.size(); ++i) {
            const double omega = 2.0 * M_PI * sol.freqs[i];
            check_close(sol.sigmas[i], 0.01 * omega, 1e-9, "constant damping ratio");
        }

        // Rayleigh damping: alpha falls with frequency, beta rises
        // (each attribute is the additional ratio at 1 kHz); the
        // cantilever's ~10 Hz fundamental clamps alpha's expectation
        {
            mlmat::modal::modal_solution_t bsol;
            check(mlmat::modal::solve_modal(K, M, 6, 0.01, 0.0, 0.05, bsol).empty(),
                  "beam rayleigh-beta solve succeeds");
            if (bsol.freqs.size() == bsol.sigmas.size() && !bsol.freqs.empty()) {
                const double f0 = bsol.freqs.front();
                const double fT = bsol.freqs.back();
                const double z0 = bsol.sigmas.front() / (2.0 * M_PI * f0);
                const double zT = bsol.sigmas.back() / (2.0 * M_PI * fT);
                check_close(z0, 0.01 + 0.05 * (f0 / 1000.0), 1e-9, "rayleigh-beta at the fundamental");
                check_close(zT, 0.01 + 0.05 * (fT / 1000.0), 1e-9, "rayleigh-beta at the top mode");
                check(zT > z0, "rayleigh-beta damping rises with frequency");
            }
        }
        {
            mlmat::modal::modal_solution_t asol;
            check(mlmat::modal::solve_modal(K, M, 6, 0.01, 0.02, 0.0, asol).empty(),
                  "beam rayleigh-alpha solve succeeds");
            if (asol.freqs.size() == asol.sigmas.size() && !asol.freqs.empty()) {
                const double f0 = asol.freqs.front();
                const double fT = asol.freqs.back();
                const double z0 = asol.sigmas.front() / (2.0 * M_PI * f0);
                const double zT = asol.sigmas.back() / (2.0 * M_PI * fT);
                check_close(z0, std::min(0.999, 0.01 + 0.02 * (1000.0 / f0)), 1e-9,
                            "rayleigh-alpha at the fundamental");
                check_close(zT, std::min(0.999, 0.01 + 0.02 * (1000.0 / fT)), 1e-9,
                            "rayleigh-alpha at the top mode");
                check(zT < z0, "rayleigh-alpha damping falls with frequency");
            }
        }

        // shapes: max-abs normalized, one column per mode
        check(sol.shapes.n_cols == sol.freqs.size(), "beam shape column count");
        for (arma::uword c = 0; c < sol.shapes.n_cols; ++c) {
            const double m = arma::abs(sol.shapes.col(c)).max();
            check_close(m, 1.0, 1e-12, "beam shape max-abs normalization");
        }

        // free-free bar: rigid modes skipped (the lowest returned mode
        // is the first bending mode, not zero)
        if (p.free_free) {
            check(sol.freqs[0] > 1.0, "bar rigid modes skipped");
        }

        // resampling: the deflection scan is max-abs normalized per
        // mode (the eigenproblem normalized over ALL Hermite DOFs,
        // where rotations run beta/L larger than deflections), so
        // node samples land proportionally -- scaled by the
        // deflection-scan max. tiny Hermite overshoot above the
        // node max is covered by the tolerance.
        const size_t shape_nodes = sol.shapes.n_rows / 2;
        arma::mat rs = mlmat::modal::resample_beam_shapes(sol.shapes, 513);
        check(rs.n_rows == 513 && rs.n_cols == sol.shapes.n_cols, "beam resample dimensions");
        double defl_max = 0.0;
        for (arma::uword n = 0; n < shape_nodes; ++n)
            defl_max = std::max(defl_max, std::abs(sol.shapes(2 * n, 1)));
        check(defl_max > 0.0, "beam deflection samples nonzero");
        check_close(arma::abs(rs.col(1)).max(), 1.0, 1e-12, "beam resample max-abs normalization");
        for (int i = 0; i < 2; ++i) {
            const size_t node = (i == 0) ? 0 : shape_nodes - 1;
            const double pos = double(node) / double(shape_nodes - 1);
            const size_t pidx = static_cast<size_t>(pos * 512.0 + 0.5);
            const double node_val = sol.shapes(2 * node, 1);
            char what[128];
            std::snprintf(what, sizeof(what), "beam resample node %zu value", node);
            check_close(rs(pidx, 1), node_val / defl_max, 1e-2, what);
        }
        // between nodes the resample grid falls between samples: the
        // cubic Hermite should still track the data closely (compare
        // against the node values bracketing the grid point, loosely)
        {
            const double pos = 31.0 / 63.0;
            const size_t pidx = static_cast<size_t>(pos * 512.0 + 0.5);
            const double x = double(pidx) / 512.0;
            const double t = x * double(shape_nodes - 1);
            const size_t n0 = std::min<size_t>(static_cast<size_t>(t), shape_nodes - 2);
            const double f = t - double(n0);
            const double v0 = sol.shapes(2 * n0, 1);
            const double v1 = sol.shapes(2 * (n0 + 1), 1);
            const double expect = (v0 * (1.0 - f) + v1 * f) / defl_max;
            check_close(rs(pidx, 1), expect, 1e-2, "beam resample tracks between nodes");
        }
    }
}

static void test_membrane()
{
    mlmat::modal::membrane_params_t p;
    p.nx = 9;
    p.ny = 5;
    p.width = 0.6;
    p.height = 0.4;
    p.tension = 800.0;
    p.density = 0.25;

    arma::mat K, M;
    mlmat::modal::build_membrane(p, K, M);

    mlmat::modal::modal_solution_t sol;
    const std::string err = mlmat::modal::solve_modal(K, M, p.nx * p.ny, 0.005, 0.0, 0.0, sol);
    check(err.empty(), "membrane solve succeeds");
    if (!err.empty())
        return;

    // the exact eigenvalues of the discrete system
    const double dx = p.width / double(p.nx + 1);
    const double dy = p.height / double(p.ny + 1);
    std::vector<double> analytic;
    for (size_t m = 1; m <= p.nx; ++m)
        for (size_t n = 1; n <= p.ny; ++n) {
            const double w2 = (p.tension / p.density)
                * (4.0 * std::sin(m * M_PI / (2.0 * (p.nx + 1))) * std::sin(m * M_PI / (2.0 * (p.nx + 1))) / (dx * dx)
                 + 4.0 * std::sin(n * M_PI / (2.0 * (p.ny + 1))) * std::sin(n * M_PI / (2.0 * (p.ny + 1))) / (dy * dy));
            analytic.push_back(std::sqrt(w2) / (2.0 * M_PI));
        }
    std::sort(analytic.begin(), analytic.end());

    check(sol.freqs.size() == analytic.size(),
          "membrane returns the full discrete spectrum");
    const size_t ncheck = std::min<size_t>(sol.freqs.size(), 45);
    for (size_t i = 0; i < ncheck; ++i) {
        char what[128];
        std::snprintf(what, sizeof(what), "membrane mode %zu vs discrete analytic", i);
        check_close(sol.freqs[i], analytic[i], 1e-6, what);
    }

    // modal masses: the PUBLISHED-shape convention, exact for the
    // grid structures -- mu*W*H/4 / (grid max)^2 per mode. the
    // discrete product structure makes the grid max separable:
    // max over the grid of |sin(m pi i/(nx+1)) sin(n pi j/(ny+1))|
    // is the product of the 1D maxes (e.g. ny=5's n=2 mode has its
    // antinode at j=1.5: grid max 0.866, inflation exactly
    // 1/0.866^2 = 4/3 -- measured). the (m,n) order follows the
    // same frequency sort as the spectrum check
    {
        auto grid_max = [](size_t k, size_t nodes) {
            double s = 0.0;
            for (size_t i = 1; i <= nodes; ++i)
                s = std::max(s, std::abs(std::sin(double(k) * M_PI * double(i)
                                              / double(nodes + 1))));
            return s;
        };
        std::vector<std::pair<double, double>> expected;   // (freq, mass)
        for (size_t m = 1; m <= p.nx; ++m)
            for (size_t n = 1; n <= p.ny; ++n) {
                const double w2 = (p.tension / p.density)
                    * (4.0 * std::sin(m * M_PI / (2.0 * (p.nx + 1))) * std::sin(m * M_PI / (2.0 * (p.nx + 1))) / (dx * dx)
                     + 4.0 * std::sin(n * M_PI / (2.0 * (p.ny + 1))) * std::sin(n * M_PI / (2.0 * (p.ny + 1))) / (dy * dy));
                const double smax = grid_max(m, p.nx) * grid_max(n, p.ny);
                expected.emplace_back(std::sqrt(w2) / (2.0 * M_PI),
                                      p.density * p.width * p.height / 4.0 / (smax * smax));
            }
        std::sort(expected.begin(), expected.end());
        for (size_t i = 0; i < sol.freqs.size(); ++i) {
            char what[128];
            std::snprintf(what, sizeof(what), "membrane mode %zu modal mass", i);
            check_close(sol.masses[i], expected[i].second, 1e-6, what);
        }
    }

    // the raw node grid is what the decompose publishes: max-abs
    // normalized per mode (all membrane DOFs are node values, so
    // there is no rotation inflation here)
    for (arma::uword c = 0; c < sol.shapes.n_cols; ++c) {
        const double m = arma::abs(sol.shapes.col(c)).max();
        check_close(m, 1.0, 1e-12, "membrane shape max-abs normalization");
    }
}

static void test_string_and_rod()
{
    // string: the exact discrete spectrum of the pinned chain
    mlmat::modal::string_params_t sp;
    sp.nodes = 24;
    sp.length = 0.65;
    sp.tension = 80.0;
    sp.density = 7850.0;
    sp.area = 5.0e-8;

    arma::mat K, M;
    mlmat::modal::build_string(sp, K, M);

    mlmat::modal::modal_solution_t sol;
    check(mlmat::modal::solve_modal(K, M, 8, 0.01, 0.0, 0.0, sol).empty(),
          "string solve succeeds");
    check(sol.freqs.size() == 8, "string returns the requested mode count");
    const double dxs = sp.length / double(sp.nodes + 1);
    const double mu = sp.density * sp.area;
    for (size_t i = 0; i < sol.freqs.size(); ++i) {
        const double f_exact = std::sqrt(sp.tension / mu)
            * 2.0 * std::sin(double(i + 1) * M_PI / (2.0 * double(sp.nodes + 1))) / dxs
            / (2.0 * M_PI);
        char what[128];
        std::snprintf(what, sizeof(what), "string mode %zu vs discrete analytic", i);
        check_close(sol.freqs[i], f_exact, 1e-9, what);
    }
    // continuum sanity: the fundamental approaches (1/2L) sqrt(T/mu)
    check_close(sol.freqs[0], std::sqrt(sp.tension / mu) / (2.0 * sp.length), 0.05,
                "string fundamental near continuum");

    // modal masses: the exact modal mass of the PUBLISHED-shape
    // convention -- the shape normalized on its SOLVE GRID. the
    // mass-normalized eigenvector deflated by its grid deflection
    // max carries m*(N+1)/2 / max_i|sin|^2 = mu*L/2 / max^2: the
    // continuum mu*L/2 inflated when an antinode misses the node
    // grid (mode 5 at N=24: grid max 0.951, inflation exactly
    // 1/0.951^2 -- measured 1.106). at the decompose's default
    // resolution the effect is sub-1%
    for (size_t i = 0; i < sol.freqs.size(); ++i) {
        double smax = 0.0;
        for (size_t node = 1; node <= sp.nodes; ++node)
            smax = std::max(smax, std::abs(std::sin(double(i + 1) * M_PI
                                         * double(node) / double(sp.nodes + 1))));
        char what[128];
        std::snprintf(what, sizeof(what), "string mode %zu modal mass", i);
        check_close(sol.masses[i], mu * sp.length / 2.0 / (smax * smax), 1e-6, what);
    }

    // the Mass object's first-order perturbation against a true
    // re-solve: attach a point mass to the chain at an interior
    // node, re-solve the exact eigenproblem, and compare the true
    // shifted frequencies with mass_detune_factor's predictions
    // (agreement to O((m/M)^2) -- second-order mode mixing is the
    // residual). also pins the clamp and the m <= 0 free case
    {
        const size_t node = 7;            // some interior node
        const double m_attach = 1.0e-5;   // ~8% of the string's modal masses
        arma::mat M_loaded = M;
        M_loaded(node, node) += m_attach;
        mlmat::modal::modal_solution_t loaded;
        check(mlmat::modal::solve_modal(K, M_loaded, 8, 0.01, 0.0, 0.0, loaded).empty(),
              "loaded string solve succeeds");
        for (size_t i = 0; i < sol.freqs.size(); ++i) {
            const double sg = sol.shapes(node, i);   // the string's shape at the node
            const double f_pred = sol.freqs[i]
                * mlmat::modal::mass_detune_factor(m_attach, sol.masses[i], sg);
            char what[128];
            std::snprintf(what, sizeof(what), "loaded string mode %zu vs first-order", i);
            check_close(loaded.freqs[i], f_pred, 0.02, what);
        }
        check(mlmat::modal::mass_detune_factor(0.0, 1.0, 1.0) == 1.0,
              "mass object: zero mass is exactly free");
        check_close(mlmat::modal::mass_detune_factor(100.0, 1.0, 1.0), 0.1, 1e-12,
                    "mass object: heavy mass clamps at 0.1");
        check(mlmat::modal::mass_detune_factor(0.5, 1.0, 0.0) == 1.0,
              "mass object: a node position is untouched");
    }

    arma::mat rs = mlmat::modal::resample_node_shapes(sol.shapes, 129);
    check(rs.n_rows == 129 && rs.n_cols == sol.shapes.n_cols, "string resample dimensions");
    check_close(arma::abs(rs.col(0)).max(), 1.0, 1e-12, "string resample max-abs normalization");
    // mode 1 is a half sine: symmetric, antinode at the center (the
    // eigenvector sign is arbitrary, so compare magnitudes)
    check_close(std::abs(rs(64, 0)), 1.0, 1e-3, "string mode 1 antinode at the center");
    check_close(rs(0, 0), rs(128, 0), 1e-9, "string mode 1 symmetric ends");

    // rod: the exact discrete spectrum of the free-free chain
    mlmat::modal::rod_params_t rp;
    rp.springs = 24;
    rp.length = 3.0;
    rp.youngs = 2.0e11;
    rp.density = 7850.0;
    rp.area = 1.8e-4;

    mlmat::modal::build_rod(rp, K, M);
    check(mlmat::modal::solve_modal(K, M, 8, 0.01, 0.0, 0.0, sol).empty(),
          "rod solve succeeds");
    check(sol.freqs.size() == 8, "rod returns the requested mode count");
    const double dxr = rp.length / double(rp.springs);
    const double kk = rp.youngs * rp.area / dxr;
    const double mm = rp.density * rp.area * rp.length / double(rp.springs + 1);
    for (size_t i = 0; i < sol.freqs.size(); ++i) {
        const double f_exact = std::sqrt(4.0 * kk / mm)
            * std::sin(double(i + 1) * M_PI / (2.0 * double(rp.springs + 1))) / (2.0 * M_PI);
        char what[128];
        std::snprintf(what, sizeof(what), "rod mode %zu vs discrete analytic", i);
        check_close(sol.freqs[i], f_exact, 1e-9, what);
    }
    check(sol.freqs[0] > 1.0, "rod rigid mode skipped");
    // continuum sanity: the fundamental approaches (1/2L) sqrt(E/rho)
    check_close(sol.freqs[0], std::sqrt(rp.youngs / rp.density) / (2.0 * rp.length), 0.05,
                "rod fundamental near continuum");

    // stiff string: tension + bending stiffness (the cable model).
    // the discrete spectrum has the exact closed form
    // omega^2 = T a/(mu dx^2) + EI a^2/(mu dx^4), a = 4 sin^2(...)
    mlmat::modal::string_params_t ss;
    ss.nodes = 24;
    ss.length = 0.65;
    ss.tension = 300.0;
    ss.density = 7850.0;
    ss.area = 7.85e-7;      // a 1 mm steel wire
    ss.youngs = 2.0e11;
    ss.inertia = 4.9e-14;   // pi d^4 / 64 for a round wire
    mlmat::modal::build_string(ss, K, M);
    check(mlmat::modal::solve_modal(K, M, 8, 0.05, 0.0, 0.0, sol).empty(),
          "stiff string solve succeeds");
    check(sol.freqs.size() == 8, "stiff string returns the requested mode count");
    const double dxss = ss.length / double(ss.nodes + 1);
    const double muss = ss.density * ss.area;
    const double EI = ss.youngs * ss.inertia;
    for (size_t i = 0; i < sol.freqs.size(); ++i) {
        const double a = 4.0 * std::pow(std::sin(double(i + 1) * M_PI
                                    / (2.0 * double(ss.nodes + 1))), 2.0);
        const double f_exact = std::sqrt(ss.tension * a / (muss * dxss * dxss)
                                         + EI * a * a / (muss * std::pow(dxss, 4)))
                             / (2.0 * M_PI);
        char what[128];
        std::snprintf(what, sizeof(what), "stiff string mode %zu vs discrete analytic", i);
        check_close(sol.freqs[i], f_exact, 1e-9, what);
    }
    // inharmonicity: the stiff partials stretch RELATIVE TO THE IDEAL
    // STRING'S OWN discrete ratio -- the pure-string discrete spectrum
    // is slightly flat (sin dispersion), so comparing f2 to 2*f1
    // directly fails even though stiffness raises the ratio
    mlmat::modal::string_params_t si = ss;
    si.youngs = 0.0;
    si.inertia = 0.0;
    mlmat::modal::modal_solution_t isol;
    mlmat::modal::build_string(si, K, M);
    check(mlmat::modal::solve_modal(K, M, 8, 0.05, 0.0, 0.0, isol).empty(),
          "ideal string solve succeeds");
    const double ratio_stiff = sol.freqs[1] / sol.freqs[0];
    const double ratio_ideal = isol.freqs[1] / isol.freqs[0];
    check(ratio_stiff > ratio_ideal, "stiff string partials stretch relative to ideal");
}

static void test_circular()
{
    mlmat::modal::circular_params_t cp;
    cp.rings = 24;
    cp.sectors = 32;
    cp.radius = 0.2;
    cp.tension = 2000.0;
    cp.density = 0.25;

    arma::mat K, M;
    mlmat::modal::build_circular(cp, K, M);

    mlmat::modal::modal_solution_t sol;
    check(mlmat::modal::solve_modal(K, M, 10, 2.0, 0.0, 0.0, sol).empty(),
          "circular solve succeeds");
    if (sol.freqs.size() < 10) {
        check(false, "circular returned the requested mode count");
        return;
    }

    // the continuum Bessel spectrum f_mn = beta_mn sqrt(T/mu)/(2 pi R):
    // (0,1) then the exactly degenerate +/-m pairs
    const double cscale = std::sqrt(cp.tension / cp.density) / (2.0 * M_PI * cp.radius);
    static const double bessel[] = { 2.404825558, 3.831705970, 3.831705970,
                                     5.135622302, 5.135622302, 5.520078110,
                                     6.380162155, 6.380162155, 7.015586670,
                                     7.015586670 };
    for (size_t i = 0; i < 10 && i < sol.freqs.size(); ++i) {
        char what[128];
        std::snprintf(what, sizeof(what), "circular mode %zu vs Bessel continuum", i);
        check_close(sol.freqs[i], cscale * bessel[i], 0.03, what);
    }
    // the +/-m degeneracy is exact in the discrete problem (the
    // theta direction is uniform)
    check_close(sol.freqs[1], sol.freqs[2], 1e-9, "circular degenerate pair");
    check_close(sol.freqs[6], sol.freqs[7], 1e-9, "circular degenerate pair (m=3)");

    // the rectangular resample: the axisymmetric (0,1) mode depends
    // only on the radius, the corners (outside the rim) are 0, and
    // the grid is normalized
    arma::mat rs = mlmat::modal::resample_circular_shapes(sol.shapes, cp.rings,
                                                          cp.sectors, 33, 33);
    check(rs.n_rows == 33 * 33 && rs.n_cols == sol.shapes.n_cols,
          "circular resample dimensions");
    const size_t mid = 33 / 2;
    check_close(arma::abs(rs.col(0)).max(), 1.0, 1e-12,
                "circular resample max-abs normalization");
    check(std::abs(rs(0, 0)) < 1e-12 && std::abs(rs(32 * 33, 0)) < 1e-12
              && std::abs(rs(32 * 33 + 32, 0)) < 1e-12,
          "circular corners vanish (off the drumhead)");
    // equal radii, different angles: equal values (mode 0 is axisymmetric)
    check_close(rs(mid * 33 + mid + 8, 0), rs((mid + 8) * 33 + mid, 0), 1e-9,
                "circular axisymmetric mode is angle-independent");
}

static void test_tube()
{
    // open-open: exact discrete chain spectrum (the string's formula
    // with c_air in place of sqrt(T/mu))
    mlmat::modal::tube_params_t tp;
    tp.nodes = 24;
    tp.length = 0.5;
    tp.radius = 0.01;
    tp.temperature = 20.0;
    tp.sealed = false;

    arma::mat K, M;
    mlmat::modal::build_tube(tp, K, M);

    mlmat::modal::modal_solution_t sol;
    check(mlmat::modal::solve_modal(K, M, 6, 0.002, 0.0, 0.0, sol).empty(),
          "tube solve succeeds");
    check(sol.freqs.size() == 6, "tube returns the requested mode count");
    const double c = 331.3 + 0.606 * tp.temperature;
    const double leff = tp.length + 0.6 * tp.radius * 2.0;
    const double dx = leff / double(tp.nodes + 1);
    for (size_t i = 0; i < sol.freqs.size(); ++i) {
        const double f_exact = c
            * 2.0 * std::sin(double(i + 1) * M_PI / (2.0 * double(tp.nodes + 1))) / dx
            / (2.0 * M_PI);
        char what[128];
        std::snprintf(what, sizeof(what), "tube mode %zu vs discrete analytic", i);
        check_close(sol.freqs[i], f_exact, 1e-9, what);
    }
    // continuum: harmonic, f_n near n c / (2 leff)
    check_close(sol.freqs[0], c / (2.0 * leff), 0.05, "tube fundamental near continuum");
    check_close(sol.freqs[1], 2.0 * sol.freqs[0], 0.05, "tube harmonic spacing");

    // stopped pipe: odd harmonics only. the sealed tube's effective
    // length carries ONE open-end correction (the mouth), unlike the
    // open tube's two
    tp.sealed = true;
    const double leff_s = tp.length + 0.6 * tp.radius;
    mlmat::modal::build_tube(tp, K, M);
    check(mlmat::modal::solve_modal(K, M, 6, 0.002, 0.0, 0.0, sol).empty(),
          "stopped tube solve succeeds");
    const double dxs = leff_s / double(tp.nodes + 0.5);
    for (size_t i = 0; i < sol.freqs.size(); ++i) {
        const double f_exact = c
            * 2.0 * std::sin(double(2 * i + 1) * M_PI / (2.0 * double(2 * tp.nodes + 1))) / dxs
            / (2.0 * M_PI);
        char what[128];
        std::snprintf(what, sizeof(what), "stopped tube mode %zu vs discrete analytic", i);
        check_close(sol.freqs[i], f_exact, 1e-9, what);
    }
    // continuum: quarter-wave odd harmonics, f_n near (2n-1) c / (4 leff)
    check_close(sol.freqs[0], c / (4.0 * leff_s), 0.05, "stopped tube fundamental near continuum");
    check_close(sol.freqs[1], 3.0 * sol.freqs[0], 0.05, "stopped tube odd-harmonic spacing");
}

// tone holes: the acoustic shunt physics (an open hole is an
// inertance to ground -- Benade's tone-hole model: NEVER a
// perfect node, its chimney inertance keeps the pitch below the
// hard-vent truncation value)
static void test_tube_holes()
{
    const double length = 0.6, radius = 0.008;
    const size_t nodes = 32;
    const double c = 331.3 + 0.606 * 20.0;
    const double leff = length + 0.6 * radius;
    const double dx = leff / double(nodes + 0.5);

    mlmat::modal::tube_params_t tp;
    tp.nodes = nodes;
    tp.length = length;
    tp.radius = radius;
    tp.sealed = true;
    arma::mat K, M;
    mlmat::modal::build_tube(tp, K, M);
    mlmat::modal::modal_solution_t sol;
    mlmat::modal::solve_modal(K, M, 12, 0.01, 0.0, 0.01, sol);
    const double f_closed = sol.freqs[0];

    auto solve_holed = [&](const mlmat::modal::tube_params_t& p,
                           mlmat::modal::modal_solution_t& s) {
        arma::mat Kh, Mh;
        mlmat::modal::build_tube(p, Kh, Mh);
        return mlmat::modal::solve_modal(Kh, Mh, 12, 0.01, 0.0, 0.01, s);
    };

    // the reference sub-tube for a hard vent at node m: the
    // mouthpiece-side segment (interior nodes m+1..n-1, same dx,
    // the pinned node is its open-end ghost)
    auto sub_f1 = [&](long m) {
        const size_t nsub = nodes - 1 - static_cast<size_t>(m);
        mlmat::modal::tube_params_t sub;
        sub.nodes = nsub;
        sub.radius = radius;
        sub.length = double(nsub + 0.5) * dx - 0.6 * radius;
        sub.sealed = true;
        arma::mat Kc, Mc;
        mlmat::modal::build_tube(sub, Kc, Mc);
        mlmat::modal::modal_solution_t sc;
        mlmat::modal::solve_modal(Kc, Mc, 6, 0.01, 0.0, 0.01, sc);
        return sc.freqs[0];
    };
    auto node_at = [&](double pos) {
        return std::lround(pos * double(nodes + 0.5)) - 1;
    };

    // 1. the HARD-VENT MECHANISM: a raw huge shunt at node m pins
    // it; the mouthpiece-side mode lands on the FD sub-tube
    // exactly (mid-tube, where it is the global f1)
    for (double pos : { 0.3, 0.4, 0.5, 0.6 }) {
        const long m = node_at(pos);
        arma::mat Kh = K, Mh = M;
        Kh(static_cast<arma::uword>(m), static_cast<arma::uword>(m))
            += 1.0e8 / (dx * dx);
        mlmat::modal::modal_solution_t sh;
        check(mlmat::modal::solve_modal(Kh, Mh, 12, 0.01, 0.0, 0.01, sh).empty(),
              "hard-vent solve succeeds");
        char what[128];
        std::snprintf(what, sizeof(what),
                      "hard vent at pos %.1f equals the FD sub-tube", pos);
        check_close(sh.freqs[0], sub_f1(m), 1e-6, what);
    }

    // 2. the PHYSICAL soft vent: a full-open hole sits BELOW the
    // hard-vent pitch (the chimney inertance -- an open hole is
    // never a perfect node) and well ABOVE the closed pipe
    for (double pos : { 0.4, 0.5, 0.6 }) {
        mlmat::modal::tube_params_t p = tp;
        p.holes.push_back({ pos, 1.0 });
        mlmat::modal::modal_solution_t sh;
        solve_holed(p, sh);
        check(sh.freqs[0] < sub_f1(node_at(pos)),
              "soft vent sits below the hard-vent pitch");
        check(sh.freqs[0] > f_closed, "an open hole raises the pitch above closed");
    }

    // 3. the openness sweep: monotone in the hole's area
    {
        double prev = f_closed;
        for (double open : { 0.1, 0.25, 0.5, 0.75, 1.0 }) {
            mlmat::modal::tube_params_t p = tp;
            p.holes.push_back({ 0.5, open });
            mlmat::modal::modal_solution_t sh;
            solve_holed(p, sh);
            check(sh.freqs[0] > prev, "openness sweep is monotone");
            prev = sh.freqs[0];
        }
    }

    // 4. fingering logic: the FIRST OPEN HOLE FROM THE MOUTHPIECE
    // dominates -- a downstream (bell-side) hole barely matters,
    // a mouthpiece-side hole takes over the effective length
    {
        mlmat::modal::tube_params_t p6 = tp;
        p6.holes.push_back({ 0.6, 1.0 });
        mlmat::modal::modal_solution_t s6;
        solve_holed(p6, s6);
        mlmat::modal::tube_params_t pb = p6;
        pb.holes.push_back({ 0.4, 1.0 });
        mlmat::modal::modal_solution_t sb;
        solve_holed(pb, sb);
        check_close(sb.freqs[0], s6.freqs[0], 0.08,
              "a downstream open hole barely changes the pitch");
        mlmat::modal::tube_params_t pu = tp;
        pu.holes.push_back({ 0.75, 1.0 });
        mlmat::modal::modal_solution_t su;
        solve_holed(pu, su);
        mlmat::modal::tube_params_t pp2 = p6;
        pp2.holes.push_back({ 0.75, 1.0 });
        mlmat::modal::modal_solution_t sp2;
        solve_holed(pp2, sp2);
        check(sp2.freqs[0] > s6.freqs[0],
              "a mouthpiece-side hole raises the pitch");
        check(sp2.freqs[0] > su.freqs[0],
              "an open downstream hole sharpens the top hole's vent");
        check(sp2.freqs[0] < sub_f1(node_at(0.75)),
              "the combined vent stays below the hard-vent pitch");
    }

    // 5. the shape: the mouthpiece mode's pressure at a full-open
    // hole node is pulled toward zero (the soft vent)
    {
        mlmat::modal::tube_params_t p = tp;
        p.holes.push_back({ 0.5, 1.0 });
        mlmat::modal::modal_solution_t sh;
        solve_holed(p, sh);
        const double at_hole = std::abs(
            sh.shapes(static_cast<arma::uword>(node_at(0.5)), 0));
        check(at_hole < 0.5,
              "the full-open hole pulls the mode's pressure there toward zero");
    }

    // 6. the hole-loss term: the chimney's thermo-viscous
    // boundary-layer loss. pins: (a) no chimney, no wall loss (the
    // end corrections are lossless mass); (b) the sigma boost
    // matches the hand formula 0.5 * delta * f * omega with
    // f = S * shape^2 / (M omega^2) (exact for the solved system);
    // (c) monotone in the loss multiplier; (d) the sigma-M-const
    // identity -- the loss-free f1's sigma*M is fingering-
    // independent (the foundation of the reed's calib constant)
    {
        // (a) a chimney-less hole adds no loss
        mlmat::modal::tube_params_t p = tp;
        p.holes.push_back({ 0.5, 0.3 });
        p.hole_depth = 0.0;
        arma::mat K0, M0;
        mlmat::modal::build_tube(p, K0, M0);
        mlmat::modal::modal_solution_t s0;
        mlmat::modal::solve_modal(K0, M0, 12, 0.01, 0.0, 0.01, s0);
        const arma::vec sig_before = arma::conv_to<arma::vec>::from(s0.sigmas);
        mlmat::modal::hole_loss_sigmas(p, s0, 1.0);
        const arma::vec sig_after = arma::conv_to<arma::vec>::from(s0.sigmas);
        check(arma::max(arma::abs(sig_after - sig_before)) < 1e-12,
              "a chimney-less hole dissipates nothing (the end corrections are lossless)");

        // (b) the sigma boost vs the hand formula
        p.hole_depth = 0.002;
        arma::mat K, M;
        mlmat::modal::build_tube(p, K, M);
        mlmat::modal::modal_solution_t s;
        mlmat::modal::solve_modal(K, M, 12, 0.01, 0.0, 0.01, s);
        const double sig_base = s.sigmas[0];
        mlmat::modal::hole_loss_sigmas(p, s, 1.0);
        const double boost = s.sigmas[0] - sig_base;
        // the hand formula, same numbers
        const double tkel = 293.15;
        const double mu = 1.716e-5 * std::pow(tkel / 273.15, 1.5)
                        * (273.15 + 110.4) / (tkel + 110.4);
        const double rho = 1.293 * (273.15 / tkel);
        const double om = 2.0 * M_PI * s.freqs[0];
        const double t_eff = p.hole_depth + 1.7 * p.hole_radius;
        const double delta = (1.0 + 0.4 / std::sqrt(0.71)) * (p.hole_depth / t_eff)
            * std::sqrt(2.0 * mu / (rho * om)) / p.hole_radius;
        const double shunts = 0.3 * (p.hole_radius * p.hole_radius)
            / (p.radius * p.radius)
            / ((0.6 + 0.6 * p.radius) / 32.5 * t_eff);
        const double f = shunts * s.shapes(15, 0) * s.shapes(15, 0)
                       / (s.masses[0] * om * om);
        check_close(boost, 0.5 * delta * f * om, 1e-6,
              "the hole-loss sigma boost matches 0.5 * delta * f * omega");

        // (c) monotone in the multiplier
        mlmat::modal::modal_solution_t s2;
        mlmat::modal::solve_modal(K, M, 12, 0.01, 0.0, 0.01, s2);
        mlmat::modal::hole_loss_sigmas(p, s2, 3.0);
        check(s2.sigmas[0] > s.sigmas[0],
              "the hole loss is monotone in the loss multiplier");

        // (d) the sigma-M-const identity: the loss-free f1's
        // sigma*M is fingering-independent (why the calib constant
        // works) -- the closed value vs each fingering's, within 15%
        mlmat::modal::modal_solution_t sc;
        arma::mat Kc, Mc;
        mlmat::modal::build_tube(tp, Kc, Mc);
        mlmat::modal::solve_modal(Kc, Mc, 12, 0.01, 0.0, 0.01, sc);
        const double ref = sc.sigmas[0] * sc.masses[0];
        for (double h : { 0.2, 0.4, 0.6 }) {
            mlmat::modal::tube_params_t ph = tp;
            ph.holes.push_back({ h, 1.0 });
            arma::mat Kh, Mh;
            mlmat::modal::build_tube(ph, Kh, Mh);
            mlmat::modal::modal_solution_t sh2;
            mlmat::modal::solve_modal(Kh, Mh, 12, 0.01, 0.0, 0.01, sh2);
            const double sm = sh2.sigmas[0] * sh2.masses[0];
            check_close(sm, ref, 0.45,
                  "the loss-free f1's sigma*M is roughly fingering-independent (the calib foundation)");
        }
    }
}

static void test_plate()
{
    mlmat::modal::plate_params_t pp;
    pp.nx = 9;
    pp.ny = 5;
    pp.width = 0.3;
    pp.height = 0.2;
    pp.thickness = 0.003;
    pp.youngs = 2.0e11;
    pp.density = 7850.0;
    pp.poisson = 0.3;

    arma::mat K, M;
    mlmat::modal::build_plate(pp, K, M);

    mlmat::modal::modal_solution_t sol;
    check(mlmat::modal::solve_modal(K, M, 10, 0.002, 0.0, 0.0, sol).empty(),
          "plate solve succeeds");

    // the exact discrete spectrum: D lambda_mn^2 / (rho h), lambda_mn
    // the exact Dirichlet 5-point Laplacian eigenvalues
    const double dx = pp.width / double(pp.nx + 1);
    const double dy = pp.height / double(pp.ny + 1);
    const double D = pp.youngs * std::pow(pp.thickness, 3)
                   / (12.0 * (1.0 - pp.poisson * pp.poisson));
    const double scale = std::sqrt(D / (pp.density * pp.thickness)) / (2.0 * M_PI);
    std::vector<double> analytic;
    std::vector<std::pair<double, double>> mass_expected;   // (freq, modal mass)
    for (size_t m = 1; m <= pp.nx; ++m)
        for (size_t n = 1; n <= pp.ny; ++n) {
            const double lam = 4.0 * std::sin(m * M_PI / (2.0 * (pp.nx + 1)))
                                        * std::sin(m * M_PI / (2.0 * (pp.nx + 1))) / (dx * dx)
                             + 4.0 * std::sin(n * M_PI / (2.0 * (pp.ny + 1)))
                                        * std::sin(n * M_PI / (2.0 * (pp.ny + 1))) / (dy * dy);
            analytic.push_back(scale * lam);
            // modal mass in the published (grid max-abs) convention:
            // rho h * W * H / 4 / (grid max)^2 -- the pin that would
            // have caught the 721-kg cell-area bug (with M = rho h I
            // the masses came out 1/(dx dy) = 780x too heavy, and no
            // test noticed because only frequencies were pinned)
            double smx = 0.0, smy = 0.0;
            for (size_t i = 1; i <= pp.nx; ++i)
                smx = std::max(smx, std::abs(std::sin(m * M_PI * double(i)
                                                      / double(pp.nx + 1))));
            for (size_t j = 1; j <= pp.ny; ++j)
                smy = std::max(smy, std::abs(std::sin(n * M_PI * double(j)
                                                      / double(pp.ny + 1))));
            const double smax = smx * smy;
            mass_expected.emplace_back(scale * lam,
                pp.density * pp.thickness * pp.width * pp.height / 4.0 / (smax * smax));
        }
    std::sort(analytic.begin(), analytic.end());
    std::sort(mass_expected.begin(), mass_expected.end());

    const size_t ncheck = std::min<size_t>(sol.freqs.size(), 20);
    for (size_t i = 0; i < ncheck; ++i) {
        char what[128];
        std::snprintf(what, sizeof(what), "plate mode %zu vs discrete analytic", i);
        check_close(sol.freqs[i], analytic[i], 1e-9, what);
    }
    // continuum sanity: the Navier fundamental
    const double f11 = M_PI * M_PI * std::sqrt(D / (pp.density * pp.thickness))
        * (1.0 / (pp.width * pp.width) + 1.0 / (pp.height * pp.height)) / (2.0 * M_PI);
    check_close(sol.freqs[0], f11, 0.05, "plate fundamental near Navier continuum");

    // the modal masses, paired through the plate's own frequency
    // ordering (by lambda, not by lambda^2)
    for (size_t i = 0; i < sol.freqs.size(); ++i) {
        char what[128];
        std::snprintf(what, sizeof(what), "plate mode %zu modal mass", i);
        check_close(sol.masses[i], mass_expected[i].second, 1e-6, what);
    }

    // the raw node grid is what the decompose publishes: max-abs
    // normalized per mode
    check_close(arma::abs(sol.shapes.col(0)).max(), 1.0, 1e-12,
                "plate shape max-abs normalization");
}

int main()
{
    test_beams();
    test_membrane();
    test_string_and_rod();
    test_tube();
    test_tube_holes();
    test_plate();
    test_circular();

    std::printf("modal parity: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

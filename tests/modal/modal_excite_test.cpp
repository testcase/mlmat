// Regression tests for the modal interaction engine
// (source/projects/shared/mlmat_modal_excite.hpp) -- phase 0 (the
// windowed shape gains) and phase 1 (the contact models).
//
// The windowing grades against analytic sine shapes:
//   - point gains: linear / bilinear interpolation of the analytic
//     modes (known interpolation error)
//   - width 0 is EXACTLY the point interaction
//   - window taps: 9, symmetric, Hann bell, weights sum 1
//   - windowed gains == the tap-weighted sum of point gains with
//     off-structure taps dropped and survivors renormalized
//   - a constant shape windowed anywhere is still exactly 1 (the
//     renormalization invariant, including at the edges)
//   - a window wide vs a mode's wavelength suppresses it (the
//     finite-size contact); a slow mode is barely touched
//
// The contact engine grades against closed forms, on the same
// two-pole resonator form mlmat.modal~ runs (with the static-exact
// input gain, so equilibria are exact):
//   - free fall: bounce flight time sqrt(2h/g), parabola midpoint
//   - settling: a resting mass sags the string to -mg/(M omega^2)
//     and compresses the contact by mg/k
//   - elastic transfer: an equal-mass hammer stops dead and the
//     mode peaks at v0/omega (the exchange)
//   - energy: an undamped bounce conserves to a few percent; a
//     damped contact only dissipates; the over-stiff regime is
//     held bounded by the impulse clamp
//   - barrier: the pressed equilibrium (F0 + k D)/(M omega^2 + k);
//     never injects (off-range: exactly zero force); with contact
//     damping the energy only falls
//   - bow: sustains a bounded oscillation from rest (the moving
//     surface motors the string); with zero bow speed the friction
//     only dissipates; zero pressure is exactly free
//   - coupled 8-mode string (the analytic sine modes, gains through
//     the shape grid): a dropped mass stays bounded and bounces; a
//     bow sustains with stick-slip cycling

#include "../../source/projects/shared/mlmat_modal_excite.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace mlmat::modal;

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

// =========================================================================
// the test resonator: modal~'s two-pole with the static-exact input
// gain (constant input settles at x = u / omega^2 exactly), so the
// equilibria the contact tests check are the continuous ones
// =========================================================================

static const double kSR = 44100.0;
static const double kT = 1.0 / kSR;

struct mode1_t {
    double omega = 1.0;
    double a1 = 0.0, a2 = 0.0, b0 = 0.0;
    double c = 1.0, sn = 1.0;
    double y1 = 0.0, y2 = 0.0;

    void init(double f, double zeta, double T)
    {
        omega = 2.0 * M_PI * f;
        const double omegad = omega * std::sqrt(1.0 - zeta * zeta);
        const double r = std::exp(-zeta * omega * T);
        a1 = 2.0 * r * std::cos(omegad * T);
        a2 = -r * r;
        b0 = (1.0 + r * r - 2.0 * r * std::cos(omegad * T)) / (omega * omega);
        c = std::cos(omegad * T);
        sn = std::sin(omegad * T);
        y1 = y2 = 0.0;
    }

    double step(double u)   // u = modal force / modal mass
    {
        const double y = a1 * y1 + a2 * y2 + b0 * u;
        y2 = y1;
        y1 = y;
        return y;
    }

    // exact state reconstruction of the lossless two-pole:
    // v = omega (y1 cos - y2) / sin
    double velocity() const { return omega * (y1 * c - y2) / sn; }

    // the modal energy in physical units (modal mass M)
    double energy(double M) const
    {
        const double v = velocity();
        return 0.5 * M * (v * v + omega * omega * y1 * y1);
    }

    void start_amplitude(double A)   // a clean trajectory point at the peak
    {
        y1 = A;
        y2 = A * c;
    }
};

// =========================================================================
// phase 0: windowed shape gains
// =========================================================================

// a 129-position scan of the analytic string modes sin(k pi x)
static shape_grid_t sine_grid_1d(size_t n_modes, size_t n_pos)
{
    shape_grid_t g;
    g.n_modes = n_modes;
    g.n_positions = n_pos;
    g.n_y = 0;
    g.shapes.assign(n_pos * n_modes, 0.0);
    for (size_t p = 0; p < n_pos; ++p) {
        const double x = double(p) / double(n_pos - 1);
        for (size_t k = 0; k < n_modes; ++k)
            g.shapes[p * n_modes + k] = std::sin(double(k + 1) * M_PI * x);
    }
    return g;
}

// a 33 x 17 node grid of the analytic membrane modes
// sin(m pi x) sin(n pi y), mode index m + 4*(n-1) for m = 1..4, n = 1..3
static shape_grid_t sine_grid_2d()
{
    shape_grid_t g;
    g.n_modes = 12;
    g.n_positions = 33;
    g.n_y = 17;
    g.shapes.assign(33 * 17 * 12, 0.0);
    for (size_t ix = 0; ix < 33; ++ix) {
        for (size_t iy = 0; iy < 17; ++iy) {
            const double x = double(ix) / 32.0;
            const double y = double(iy) / 16.0;
            double* cell = g.shapes.data() + (ix * 17 + iy) * 12;
            for (size_t m = 1; m <= 4; ++m)
                for (size_t n = 1; n <= 3; ++n)
                    cell[(m - 1) + 4 * (n - 1)] = std::sin(m * M_PI * x) * std::sin(n * M_PI * y);
        }
    }
    return g;
}

static void test_window_1d()
{
    const size_t K = 8;
    const shape_grid_t g = sine_grid_1d(K, 129);

    std::vector<double> point, win;

    // point gains: linear interpolation of the analytic sines
    // (interp error ~ (k pi / 128)^2 / 8, worst ~1.5e-3)
    mlmat::modal::shape_gains_point(g, 0.37, 0.0, point);
    check(point.size() == K, "1d point gain count");
    for (size_t k = 0; k < K; ++k) {
        char what[128];
        std::snprintf(what, sizeof(what), "1d point gain mode %zu vs analytic sine", k);
        check_close(point[k], std::sin(double(k + 1) * M_PI * 0.37), 0.05, what);
    }

    // width 0 is exactly the point interaction
    mlmat::modal::shape_gains_windowed(g, 0.37, 0.0, 0.0, win);
    bool same = true;
    for (size_t k = 0; k < K; ++k)
        same = same && (win[k] == point[k]);
    check(same, "1d width 0 equals point gains exactly");

    // taps: 9, symmetric, within the width, weights sum to 1
    std::vector<double> ox, wx;
    mlmat::modal::window_taps(0.2, ox, wx);
    check(ox.size() == mlmat::modal::k_window_taps, "tap count");
    double wsum = 0.0;
    bool sym = true, inrange = true, nonneg = true;
    for (size_t j = 0; j < ox.size(); ++j) {
        wsum += wx[j];
        sym = sym && std::abs(ox[j] + ox[ox.size() - 1 - j]) < 1e-12;
        inrange = inrange && std::abs(ox[j]) <= 0.1 + 1e-12;
        nonneg = nonneg && wx[j] >= 0.0;
    }
    check(sym, "taps symmetric");
    check(inrange, "taps span the width");
    check(nonneg, "tap weights nonnegative");
    check_close(wsum, 1.0, 1e-12, "tap weights sum to 1");

    // quadrature identity: windowed == the tap-weighted sum of
    // point gains, off-structure taps dropped, survivors
    // renormalized -- verified at an interior and an edge position
    const double xs[2] = { 0.5, 0.03 };
    for (int ci = 0; ci < 2; ++ci) {
        const double x = xs[ci];
        mlmat::modal::shape_gains_windowed(g, x, 0.0, 0.3, win);
        // taps from the SAME width as the windowed call
        std::vector<double> ox3, wx3, acc(K, 0.0), scratch;
        mlmat::modal::window_taps(0.3, ox3, wx3);
        double wsum2 = 0.0;
        for (size_t j = 0; j < ox3.size(); ++j) {
            const double px = x + ox3[j];
            if (px < 0.0 || px > 1.0)
                continue;
            mlmat::modal::shape_gains_point(g, px, 0.0, scratch);
            for (size_t k = 0; k < K; ++k)
                acc[k] += wx3[j] * scratch[k];
            wsum2 += wx3[j];
        }
        bool ident = true;
        for (size_t k = 0; k < K; ++k)
            ident = ident && std::abs(win[k] - acc[k] / wsum2) < 1e-12;
        char what[128];
        std::snprintf(what, sizeof(what), "1d quadrature identity at x=%g", x);
        check(ident, what);
    }

    // a constant shape windowed anywhere is still exactly 1 -- the
    // renormalization invariant (including at the very edge, where
    // most taps fall off the structure)
    {
        shape_grid_t cg = sine_grid_1d(1, 129);
        std::fill(cg.shapes.begin(), cg.shapes.end(), 1.0);
        for (double x : { 0.0, 0.005, 0.5, 0.995, 1.0 }) {
            mlmat::modal::shape_gains_windowed(cg, x, 0.0, 0.4, win);
            char what[128];
            std::snprintf(what, sizeof(what), "constant shape windowed to 1 at x=%g", x);
            check_close(win[0], 1.0, 1e-12, what);
        }
    }

    // a slow mode is barely touched by a modest window; a mode that
    // oscillates within the window is suppressed
    mlmat::modal::shape_gains_windowed(g, 0.5, 0.0, 0.1, win);
    mlmat::modal::shape_gains_point(g, 0.5, 0.0, point);
    check(std::abs(win[0] - point[0]) < 0.02, "slow mode barely windowed");

    mlmat::modal::shape_gains_windowed(g, 0.19, 0.0, 0.6, win);
    mlmat::modal::shape_gains_point(g, 0.19, 0.0, point);
    // width 0.6 spans ~2.4 wavelengths of mode 8: the 9-tap Hann
    // average kills it (measured ~0.055 of the point gain)
    check(std::abs(win[7]) < 0.15 * std::abs(point[7]),
          "short-wavelength mode suppressed by a wide window");

    // antisymmetry: mode 2 about the center -- a symmetric window
    // averages an odd function to ~0
    mlmat::modal::shape_gains_windowed(g, 0.5, 0.0, 0.3, win);
    check(std::abs(win[1]) < 1e-3, "symmetric window nulls the antisymmetric mode");
}

static void test_window_2d()
{
    const shape_grid_t g = sine_grid_2d();
    const size_t K = 12;
    std::vector<double> point, win;

    // bilinear point gains against the analytic membrane modes
    // (absolute tolerance: the interpolation error is ~0.02
    // independent of the mode value, so a relative test would be
    // unpassable near a mode's small values)
    mlmat::modal::shape_gains_point(g, 0.31, 0.42, point);
    check(point.size() == K, "2d point gain count");
    for (size_t m = 1; m <= 4; ++m) {
        for (size_t n = 1; n <= 3; ++n) {
            const double analytic = std::sin(m * M_PI * 0.31) * std::sin(n * M_PI * 0.42);
            char what[128];
            std::snprintf(what, sizeof(what), "2d point gain mode (%zu,%zu) vs analytic", m, n);
            check(std::abs(point[(m - 1) + 4 * (n - 1)] - analytic) < 0.03, what);
        }
    }

    // width 0 == point
    mlmat::modal::shape_gains_windowed(g, 0.31, 0.42, 0.0, win);
    bool same = true;
    for (size_t k = 0; k < K; ++k)
        same = same && (win[k] == point[k]);
    check(same, "2d width 0 equals point gains exactly");

    // quadrature identity at a corner position (edge renormalization
    // on both axes)
    mlmat::modal::shape_gains_windowed(g, 0.04, 0.06, 0.3, win);
    std::vector<double> ox, wx, oy, wy, scratch, acc(K, 0.0);
    mlmat::modal::window_taps(0.3, ox, wx);
    mlmat::modal::window_taps(0.3, oy, wy);
    double wsum = 0.0;
    for (size_t i = 0; i < ox.size(); ++i) {
        const double px = 0.04 + ox[i];
        if (px < 0.0 || px > 1.0)
            continue;
        for (size_t j = 0; j < oy.size(); ++j) {
            const double py = 0.06 + oy[j];
            if (py < 0.0 || py > 1.0)
                continue;
            mlmat::modal::shape_gains_point(g, px, py, scratch);
            const double w = wx[i] * wy[j];
            for (size_t k = 0; k < K; ++k)
                acc[k] += w * scratch[k];
            wsum += w;
        }
    }
    bool ident = wsum > 0.0;
    for (size_t k = 0; k < K; ++k)
        ident = ident && std::abs(win[k] - acc[k] / wsum) < 1e-12;
    check(ident, "2d quadrature identity at the corner");

    // suppression: the (4,3) mode oscillates within a 0.7 window
    // (measured ~0.10 of the point gain); the (1,1) mode does not
    // (within a modest 0.25 window)
    mlmat::modal::shape_gains_windowed(g, 0.3, 0.4, 0.7, win);
    mlmat::modal::shape_gains_point(g, 0.3, 0.4, point);
    const size_t k43 = 3 + 4 * 2;
    check(std::abs(win[k43]) < 0.2 * std::abs(point[k43]),
          "2d short-wavelength mode suppressed");
    mlmat::modal::shape_gains_windowed(g, 0.3, 0.4, 0.25, win);
    check(std::abs(win[0] - point[0]) < 0.05 * std::abs(point[0]),
          "2d fundamental preserved");
}

// =========================================================================
// phase 1: the contact engine (prescribed structure motion, no bank)
// =========================================================================

static void test_free_fall()
{
    mlmat::modal::excite_params_t p;
    p.type = mlmat::modal::excite_type::bounce;
    p.mass = 0.001;
    p.stiff = 2.0e4;
    p.gravity = 9.81;
    mlmat::modal::excite_state_t s;
    s.z = 0.005;
    s.v = 0.0;

    const double h = 0.005;
    long n_contact = -1;
    double z_mid = 0.0;
    const long n_expect = long(std::sqrt(2.0 * h / 9.81) * kSR);
    for (long n = 0; n < 3 * n_expect; ++n) {
        const double f = mlmat::modal::excite_step(p, s, 0.0, 0.0, kT);
        if (f < 0.0 && n_contact < 0)
            n_contact = n;
        if (n == n_expect / 2)
            z_mid = s.z;
    }
    check(n_contact > 0, "free fall reaches contact");
    char what[128];
    std::snprintf(what, sizeof(what), "bounce flight time (%ld vs %ld)", n_contact, n_expect);
    check(std::abs(n_contact - n_expect) <= n_expect / 100, what);
    // z at t*/2 is exactly 0.75 h (the parabola's midpoint)
    check_close(z_mid, 0.75 * h, 0.005, "bounce parabola midpoint");

    // the over-stiff regime: stiff * T^2 / mass ~ 500, far past any
    // faithful spring -- the impulse clamp must hold it bounded
    mlmat::modal::excite_params_t ps = p;
    ps.stiff = 1.0e9;
    mlmat::modal::excite_state_t ss;
    ss.z = h;
    double zmax = 0.0, zmin = 0.0;
    bool touched = false;
    bool finite = true;
    for (long n = 0; n < long(0.3 * kSR); ++n) {
        const double f = mlmat::modal::excite_step(ps, ss, 0.0, 0.0, kT);
        touched = touched || (f < 0.0);
        finite = finite && std::isfinite(ss.z) && std::isfinite(ss.v);
        zmax = std::max(zmax, ss.z);
        zmin = std::min(zmin, ss.z);
    }
    check(finite, "over-stiff contact stays finite");
    check(touched, "over-stiff contact touches");
    check(zmax <= 2.0 * h && zmin >= -(h + 1e-3), "over-stiff contact stays bounded");

    // the resolved regime does rebound: a bounce with light contact
    // damping loses energy but still flies back up (the apex after
    // the FIRST contact -- measured ~0.6 h)
    mlmat::modal::excite_params_t pd = p;
    pd.stiff = 2.0e4;
    pd.damp = 0.5;
    mlmat::modal::excite_state_t sd;
    sd.z = h;
    double apex1 = 0.0;
    long contacts = 0;
    bool prev = false;
    for (long n = 0; n < long(0.5 * kSR); ++n) {
        const double f = mlmat::modal::excite_step(pd, sd, 0.0, 0.0, kT);
        const bool now = (f < 0.0);
        if (now && !prev)
            ++contacts;
        prev = now;
        if (contacts == 1 && !now)
            apex1 = std::max(apex1, sd.z);   // apex between the first two contacts
    }
    check(contacts >= 3, "damped bounce keeps bouncing");
    check(apex1 > 0.5 * h, "damped bounce rebounds most of the height");
}

// =========================================================================
// phase 1 coupled to a single resonator
// =========================================================================

static void test_bounce_settle()
{
    // a mass settling onto a damped mode: static sag
    // d* = -mg/(M omega^2), contact compression mg/k
    const double M = 0.005;   // modal mass, kg
    mode1_t mode;
    mode.init(100.0, 0.02, kT);

    mlmat::modal::excite_params_t p;
    p.type = mlmat::modal::excite_type::bounce;
    p.mass = 0.001;
    p.stiff = 2.0e4;
    p.gravity = 9.81;
    p.eff_mass = M;
    mlmat::modal::excite_state_t s;
    s.z = 0.0;
    s.v = 0.0;

    double d_last = 0.0, f_last = 0.0;
    for (long n = 0; n < long(2.0 * kSR); ++n) {
        const double d = mode.y1;   // contact at the antinode (sg = 1)
        const double vd = mode.velocity();
        const double f = mlmat::modal::excite_step(p, s, d, vd, kT);
        mode.step(f / M);
        d_last = mode.y1;
        f_last = f;
    }
    const double mg = p.mass * 9.81;
    check_close(d_last, -mg / (M * mode.omega * mode.omega), 0.02, "bounce settles the string sag");
    check_close(s.z, d_last - mg / p.stiff, 0.02, "bounce settles the contact compression");
    check_close(-f_last, mg, 0.01, "settled contact carries the weight");
}

static void test_hammer_transfer()
{
    // equal-mass elastic exchange: the hammer stops, the mode peaks
    // at v0/omega (contact at the antinode, sg = 1). the contact is
    // ~31 samples at k = 5e4 (the explicit coupling's fidelity is
    // set by that resolution; measured peak 0.96 of the exact)
    const double M = 0.005;
    const double v0 = 0.3;
    mode1_t mode;
    mode.init(100.0, 0.0, kT);   // lossless

    mlmat::modal::excite_params_t p;
    p.type = mlmat::modal::excite_type::hammer;
    p.mass = M;          // equal to the modal mass
    p.stiff = 5.0e4;
    p.stroke = 0.002;
    p.eff_mass = M;
    mlmat::modal::excite_state_t s;
    mlmat::modal::excite_fire(p, s, v0);
    check(s.fired && s.v == -v0 && s.z == p.stroke, "fire arms the hammer");

    long n_contact = -1;
    double peak = 0.0;
    double v_hammer_quarter = 0.0;
    const long quarter_period = long(0.25 / 100.0 * kSR);
    for (long n = 0; n < long(0.1 * kSR); ++n) {
        const double d = mode.y1;
        const double vd = mode.velocity();
        const double f = mlmat::modal::excite_step(p, s, d, vd, kT);
        mode.step(f / M);
        if (f < 0.0 && n_contact < 0)
            n_contact = n;
        if (n_contact >= 0) {
            peak = std::max(peak, std::abs(mode.y1));
            // at the mode's peak the string has long separated from
            // the (gravityless, freely floating) hammer
            if (n == n_contact + quarter_period)
                v_hammer_quarter = std::abs(s.v);
        }
    }
    check(n_contact > 0, "hammer reaches the string");
    check_close(peak, v0 / mode.omega, 0.08, "hammer transfer peaks at v0/omega");
    check(v_hammer_quarter < 0.15 * v0, "equal-mass hammer stops dead");
}

static void test_bounce_energy()
{
    // undamped: the total energy never grows and drains only slowly
    // (the residual of the explicit coupling, ~2% per bounce event
    // at this contact stiffness -- the old impulse clamp lost 25%
    // per event); damped contact: strictly dissipated to rest.
    // measured: emax 1.000, emin 0.825 over 0.25 s undamped
    const double M = 0.005;
    const double h = 0.005;

    auto run = [&](double cdamp, double& emax_drift, double& e_end) {
        mode1_t mode;
        mode.init(100.0, 0.0, kT);
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::bounce;
        p.mass = 0.001;
        p.stiff = 2.0e3;
        p.damp = cdamp;
        p.gravity = 9.81;
        p.eff_mass = M;
        mlmat::modal::excite_state_t s;
        s.z = h;

        const double E0 = 0.001 * 9.81 * h;
        double emax = 0.0, emin = 1e30;
        const long N = long(0.25 * kSR);
        for (long n = 0; n < N; ++n) {
            const double d = mode.y1;
            const double vd = mode.velocity();
            const double f = mlmat::modal::excite_step(p, s, d, vd, kT);
            mode.step(f / M);
            // the spring at the END-of-sample state, consistent with
            // the mode energy (mixing pre- and post-update values
            // would introduce the same O(T) wobble the midpoint force
            // just canceled)
            const double pen = std::max(0.0, mode.y1 - s.z);
            const double E = mode.energy(M) + 0.5 * p.mass * s.v * s.v + p.mass * 9.81 * s.z
                           + 0.5 * p.stiff * pen * pen;
            emax = std::max(emax, E);
            emin = std::min(emin, E);
            if (n == N - 1)
                e_end = E;
        }
        emax_drift = emax / E0;
        return emin / E0;
    };

    double drift = 0.0, e_end = 0.0;
    const double emin_ratio = run(0.0, drift, e_end);
    check(drift < 1.01, "undamped bounce never gains energy");
    check(emin_ratio > 0.75, "undamped bounce conserves energy");

    run(0.5, drift, e_end);
    check(drift < 1.01, "damped bounce never gains energy");
    check(e_end < 0.05 * 0.001 * 9.81 * h, "damped bounce dissipates to rest");
}

static void test_disturb()
{
    const double M = 0.005;

    // a barrier out of reach exerts exactly zero: free motion,
    // energy constant to roundoff
    {
        mode1_t mode;
        mode.init(100.0, 0.0, kT);
        mode.start_amplitude(2.0e-4);
        const double E0 = mode.energy(M);
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::disturb;
        p.distance = 1.0e-3;
        p.stiff = 2.0e3;
        p.eff_mass = M;
        mlmat::modal::excite_state_t s;
        double fmax = 0.0;
        for (long n = 0; n < long(0.5 * kSR); ++n) {
            const double f = mlmat::modal::excite_step(p, s, mode.y1, mode.velocity(), kT);
            mode.step(f / M);
            fmax = std::max(fmax, std::abs(f));
        }
        check(fmax == 0.0, "out-of-reach barrier exerts exactly zero");
        check_close(mode.energy(M), E0, 1e-9, "out-of-reach barrier leaves the energy alone");
    }

    // the pressed equilibrium: constant force F0 into the mode with
    // a barrier at D (F0 alone would push past it):
    // d* = (F0 + k D) / (M omega^2 + k)
    {
        mode1_t mode;
        mode.init(100.0, 0.02, kT);
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::disturb;
        p.distance = 1.0e-5;
        p.stiff = 2.0e3;
        p.eff_mass = M;
        mlmat::modal::excite_state_t s;
        const double F0 = 0.05;
        const double dstar = (F0 + p.stiff * p.distance)
            / (M * mode.omega * mode.omega + p.stiff);
        double d_end = 0.0;
        for (long n = 0; n < long(2.0 * kSR); ++n) {
            const double f = mlmat::modal::excite_step(p, s, mode.y1, mode.velocity(), kT);
            mode.step((F0 + f) / M);
            d_end = mode.y1;
        }
        check(dstar > p.distance, "pressed equilibrium actually reaches the barrier");
        check_close(d_end, dstar, 0.02, "pressed barrier equilibrium");
    }

    // energy: the baseline INCLUDES the initial spring compression
    // (the mode starts its trajectory already past the barrier -- an
    // E0 without the spring term reads as a phantom +45% "pump",
    // which cost an afternoon). clipping an undamped barrier drains
    // only slowly (the explicit coupling's residual, ~0.15% per
    // event); contact damping dissipates fast. measured: emax 1.000,
    // e_end 0.94 (c=0) / 0.12 (c=2) over 0.05 s
    {
        const double A0 = 3.0e-4;
        auto run = [&](double cdamp) {
            mode1_t mode;
            mode.init(100.0, 0.0, kT);
            mode.start_amplitude(A0);
            mlmat::modal::excite_params_t p;
            p.type = mlmat::modal::excite_type::disturb;
            p.distance = 1.0e-4;
            p.stiff = 2.0e3;
            p.damp = cdamp;
            p.eff_mass = M;
            mlmat::modal::excite_state_t s;
            const double E0 = mode.energy(M)
                + 0.5 * p.stiff * std::pow(std::max(0.0, mode.y1 - p.distance), 2.0);
            double emax = E0, e_end = E0;
            const long N = long(0.05 * kSR);
            for (long n = 0; n < N; ++n) {
                const double f = mlmat::modal::excite_step(p, s, mode.y1, mode.velocity(), kT);
                mode.step(f / M);
                // the barrier spring at the end-of-sample state
                const double pen = std::max(0.0, mode.y1 - p.distance);
                const double E = mode.energy(M) + 0.5 * p.stiff * pen * pen;
                emax = std::max(emax, E);
                if (n == N - 1)
                    e_end = E;
            }
            return std::pair<double, double>(emax / E0, e_end / E0);
        };
        const auto r0 = run(0.0);
        check(r0.first < 1.02, "undamped barrier never injects energy");
        check(r0.second > 0.9, "undamped barrier conserves (midpoint coupling)");
        const auto r1 = run(2.0);
        check(r1.first < 1.02, "damped barrier never injects energy");
        check(r1.second < 0.5, "damped barrier dissipates");
    }

    // the two-sided rattle: an oscillation larger than the gap
    // clips on both barriers and stays bounded
    {
        mode1_t mode;
        mode.init(100.0, 0.02, kT);
        mode.start_amplitude(3.0e-4);
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::disturb2;
        p.distance = 1.0e-4;
        p.stiff = 2.0e3;
        p.damp = 1.0;
        p.eff_mass = M;
        mlmat::modal::excite_state_t s;
        bool finite = true;
        double dmax = 0.0;
        for (long n = 0; n < long(1.0 * kSR); ++n) {
            const double f = mlmat::modal::excite_step(p, s, mode.y1, mode.velocity(), kT);
            mode.step(f / M);
            finite = finite && std::isfinite(mode.y1);
            dmax = std::max(dmax, std::abs(mode.y1));
        }
        check(finite, "two-sided rattle stays finite");
        check(dmax < 2.0 * 3.0e-4, "two-sided rattle stays near the gap");
    }
}

static void test_bow()
{
    const double M = 0.005;

    // sustained oscillation from rest. the self-oscillation lives in
    // the friction curve's negative-slope zone, so the bow speed
    // must be comparable to slip_speed (with speed >> slip_speed the
    // friction at the string's rest state has zero slope and the
    // string just sits at a STATIC deflection under mu_dynamic --
    // correct physics, and the trap an earlier version of this test
    // fell into, pinning "sustain" on a motionless deflection).
    // measured: stick-slip at ~1.7x the mode frequency, vd swinging
    // [stick at +speed, slip back to -3x speed]
    {
        mode1_t mode;
        mode.init(100.0, 0.01, kT);
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::bow;
        p.speed = 0.05;
        p.pressure = 1.0;
        mlmat::modal::excite_state_t s;
        double dmax = 0.0, vd_max = 0.0, vd_min = 0.0;
        double sum2 = 0.0;
        long count = 0, flips = 0;
        double vrel_prev = -p.speed;
        for (long n = 0; n < long(2.0 * kSR); ++n) {
            const double vd = mode.velocity();
            const double f = mlmat::modal::excite_step(p, s, mode.y1, vd, kT);
            mode.step(f / M);
            dmax = std::max(dmax, std::abs(mode.y1));
            vd_max = std::max(vd_max, vd);
            vd_min = std::min(vd_min, vd);
            const double vrel = vd - p.speed;
            if ((vrel < 0.0) != (vrel_prev < 0.0))
                ++flips;
            vrel_prev = vrel;
            if (n > long(1.5 * kSR)) {
                sum2 += mode.y1 * mode.y1;
                ++count;
            }
        }
        const double rms = std::sqrt(sum2 / count);
        check(rms > 1.0e-4, "bow sustains a sounding oscillation");
        check(dmax < 10.0 * p.speed / mode.omega, "bow limit cycle stays bounded");
        check(flips > 100, "bow stick-slips (the string overtakes the bow)");
        check(vd_max > 0.5 * p.speed, "bow stick phase: the string reaches the bow speed");
        check(vd_min < -p.speed, "bow slip phase: the string flies back past rest");
    }

    // zero bow speed: the bow is LIFTED. a pressed stationary bow is
    // not silent in this discretization -- the friction's steep zone
    // near zero slip is a huge conductance damper, and the explicit
    // coupling with the FOH bank chatters when the system parks in
    // it (a sample-rate limit cycle rectifying into the modes at
    // ~10% of the song's level; found simulating modal~'s exact
    // loop). so speed exactly 0 returns no force, and the free
    // oscillation is exactly conserved -- like pressure 0
    {
        mode1_t mode;
        mode.init(100.0, 0.0, kT);
        mode.start_amplitude(5.0e-4);
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::bow;
        p.speed = 0.0;
        p.pressure = 0.05;
        mlmat::modal::excite_state_t s;
        const double E0 = mode.energy(M);
        for (long n = 0; n < long(0.2 * kSR); ++n) {
            const double f = mlmat::modal::excite_step(p, s, mode.y1, mode.velocity(), kT);
            mode.step(f / M);
        }
        check_close(mode.energy(M), E0, 1e-9, "zero-speed bow is exactly free");
    }

    // zero pressure: exactly free
    {
        mode1_t mode;
        mode.init(100.0, 0.0, kT);
        mode.start_amplitude(5.0e-4);
        const double E0 = mode.energy(M);
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::bow;
        p.pressure = 0.0;
        p.speed = 0.3;
        mlmat::modal::excite_state_t s;
        for (long n = 0; n < long(0.2 * kSR); ++n) {
            const double f = mlmat::modal::excite_step(p, s, mode.y1, mode.velocity(), kT);
            mode.step(f / M);
        }
        check_close(mode.energy(M), E0, 1e-9, "zero-pressure bow is exactly free");
    }
}

// =========================================================================
// coupled to the 8-mode analytic string (gains through the shape
// grid -- phase 0 and phase 1 together)
// =========================================================================

struct bank_t {
    size_t n = 0;
    std::vector<mode1_t> modes;
    std::vector<double> mmodal;   // modal masses

    void init(const std::vector<double>& freqs, const std::vector<double>& masses, double zeta)
    {
        n = freqs.size();
        modes.resize(n);
        mmodal = masses;
        for (size_t k = 0; k < n; ++k)
            modes[k].init(freqs[k], zeta, kT);
    }

    void step(double F, const std::vector<double>& sg)
    {
        for (size_t k = 0; k < n; ++k)
            modes[k].step(sg[k] * F / mmodal[k]);
    }

    double energy() const
    {
        double E = 0.0;
        for (size_t k = 0; k < n; ++k)
            E += modes[k].energy(mmodal[k]);
        return E;
    }
};

static void test_multimode()
{
    const size_t K = 8;
    const double f1 = 110.0;
    const double Mmode = 1.0e-3;   // the sine modes' equal modal masses
    const shape_grid_t grid = sine_grid_1d(K, 129);
    std::vector<double> sg_point, sg_win;
    const double xc = 0.3;
    mlmat::modal::shape_gains_point(grid, xc, 0.0, sg_point);
    mlmat::modal::shape_gains_windowed(grid, xc, 0.0, 0.05, sg_win);

    std::vector<double> freqs(K), masses(K, Mmode);
    for (size_t k = 0; k < K; ++k)
        freqs[k] = double(k + 1) * f1;

    auto bank_state = [&](bank_t& bank, std::vector<double>& y1, std::vector<double>& y2) {
        y1.resize(K);
        y2.resize(K);
        for (size_t k = 0; k < K; ++k) {
            y1[k] = bank.modes[k].y1;
            y2[k] = bank.modes[k].y2;
        }
    };

    // --- bounce on the string (windowed gains: the full path) ---
    {
        bank_t bank;
        bank.init(freqs, masses, 0.0);   // lossless: exact energy
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::bounce;
        p.mass = 5.0e-3;
        p.stiff = 1.0e4;
        p.gravity = 9.81;
        // the structure's effective mass at the contact point, as
        // phase 2 will compute it from the bank: 1 / sum(sg^2 / M_k)
        double inv = 0.0;
        for (size_t k = 0; k < K; ++k)
            inv += sg_win[k] * sg_win[k] / Mmode;
        p.eff_mass = 1.0 / inv;
        mlmat::modal::excite_state_t s;
        s.z = 0.005;

        const double E0 = p.mass * 9.81 * 0.005;
        double emax = 0.0;
        long contacts = 0;
        bool prev = false, finite = true;
        std::vector<double> y1, y2;
        for (long n = 0; n < long(0.5 * kSR); ++n) {
            bank_state(bank, y1, y2);
            const double d = mlmat::modal::contact_displacement(y1.data(), sg_win.data(), K);
            const double vd = mlmat::modal::contact_velocity(y1.data(), y2.data(), sg_win.data(),
                                                             K, kT);
            const double f = mlmat::modal::excite_step(p, s, d, vd, kT);
            bank.step(f, sg_win);
            const bool now = (f < 0.0);
            if (now && !prev)
                ++contacts;
            prev = now;
            // the spring at the end-of-sample state (recompute the
            // displacement after the bank update)
            bank_state(bank, y1, y2);
            const double d_post = mlmat::modal::contact_displacement(y1.data(), sg_win.data(), K);
            const double pen = std::max(0.0, d_post - s.z);
            emax = std::max(emax, bank.energy() + 0.5 * p.mass * s.v * s.v
                                   + p.mass * 9.81 * s.z + 0.5 * p.stiff * pen * pen);
            finite = finite && std::isfinite(d) && std::isfinite(s.z);
        }
        check(finite, "string bounce stays finite");
        check(contacts >= 2, "string bounce makes repeated contacts");
        check(emax < 1.05 * E0, "string bounce never gains energy");
    }

    // --- bow on the string (point gains). in Helmholtz motion the
    // contact point sticks (vd ~ +bow speed) and slips back at the
    // kink velocity -speed * (1 - xc) / xc; measured slip -0.127 vs
    // the exact -0.117 at xc = 0.3 -- the pin is loose because the
    // smooth friction curve rounds the kink, but the sign and scale
    // are the physics ---
    {
        bank_t bank;
        bank.init(freqs, masses, 0.01);
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::bow;
        p.speed = 0.05;
        p.pressure = 0.3;
        mlmat::modal::excite_state_t s;

        double dmax = 0.0, sum2 = 0.0, vd_max = 0.0, vd_min = 0.0;
        long count = 0, flips = 0;
        double vrel_prev = -p.speed;
        std::vector<double> y1, y2;
        for (long n = 0; n < long(3.0 * kSR); ++n) {
            bank_state(bank, y1, y2);
            const double d = mlmat::modal::contact_displacement(y1.data(), sg_point.data(), K);
            const double vd = mlmat::modal::contact_velocity(y1.data(), y2.data(), sg_point.data(),
                                                             K, kT);
            const double f = mlmat::modal::excite_step(p, s, d, vd, kT);
            bank.step(f, sg_point);
            const double vrel = vd - p.speed;
            if (n > long(2.0 * kSR)) {
                dmax = std::max(dmax, std::abs(d));
                sum2 += d * d;
                vd_max = std::max(vd_max, vd);
                vd_min = std::min(vd_min, vd);
                ++count;
                if ((vrel < 0.0) != (vrel_prev < 0.0))
                    ++flips;
            }
            vrel_prev = vrel;
        }
        const double rms = std::sqrt(sum2 / count);
        check(rms > 1.0e-5, "bowed string sustains");
        check(rms < 0.05, "bowed string stays bounded");
        check(dmax < 0.05, "bowed string displacement bounded");
        check(flips >= 50, "bowed string stick-slips");
        check(vd_max > 0.3 * p.speed, "bowed string reaches the bow speed (stick)");
        check(vd_min < -1.5 * p.speed,
              "bowed string slips back near the Helmholtz kink velocity");
    }
}

// =========================================================================

int main()
{
    test_window_1d();
    test_window_2d();
    test_free_fall();
    test_bounce_settle();
    test_hammer_transfer();
    test_bounce_energy();
    test_disturb();
    test_bow();
    test_multimode();

    std::printf("modal excite: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

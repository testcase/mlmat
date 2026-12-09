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
//   - reed on the stopped tube (odd-harmonic modes, pressure shapes
//     sin((2k+1) pi x / 2)): zero pressure exactly free; the breath-
//     noise floor below the stiff/3 speech threshold (>= 30 dB under
//     playing); speaks from a slow attack ramp (the turbulence seed
//     -- constant pressure is a fixed point without it); sustained
//     EXACTLY at f1 over the playing range, louder with mouth
//     pressure; the register key (a touch at the 3rd harmonic's
//     node) overblows a twelfth; the register key PER FINGERING (a
//     touch at (2+h)/3, the fingering's twelfth node -- an analytic
//     identity: the fundamental's shape there is sin(pi/3) for every
//     h, the twelfth's exactly sin(pi) = 0, so the touch depth is
//     free); flutters at the closing pressure (the beat regime) and
//     exactly dead past it; a reed at a pressure node cannot drive
//     the pipe
//   - lips and jet on the open tube (sin(n pi x) harmonic modes):
//     zero pressure/drive exactly free; the lips lock near the
//     pipe modes with the real bend (the played pitch between the
//     lip setting and the mode, sharper with pressure); the jet's
//     register selection (the fundamental in its speed band, the
//     breath floor outside)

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
// the reed on the stopped tube (the volume-acceleration coupling)
// =========================================================================

// a 129-position scan of the stopped tube's pressure modes
// sin((2k+1) pi x / 2): a pressure node at the open end (x = 0), the
// antinode at the sealed end (x = 1) where the mouthpiece is
static shape_grid_t tube_grid_1d(size_t n_modes, size_t n_pos)
{
    shape_grid_t g;
    g.n_modes = n_modes;
    g.n_positions = n_pos;
    g.n_y = 0;
    g.shapes.assign(n_pos * n_modes, 0.0);
    for (size_t p = 0; p < n_pos; ++p) {
        const double x = double(p) / double(n_pos - 1);
        for (size_t k = 0; k < n_modes; ++k)
            g.shapes[p * n_modes + k] = std::sin((2.0 * double(k) + 1.0) * M_PI * x / 2.0);
    }
    return g;
}

static void test_reed()
{
    const size_t K = 6;
    const double f1 = 141.9;         // c/4L of the 0.6 m stopped tube
    const double Mmode = 1.38e-4;   // the FD tube's modal masses: equal across modes
    const double zeta = 0.002;
    const double stiff = 8.0;        // kPa closing pressure

    const shape_grid_t grid = tube_grid_1d(K, 129);
    std::vector<double> sg_mouth, sg_bell;
    mlmat::modal::shape_gains_point(grid, 0.98, 0.0, sg_mouth);   // the mouthpiece
    mlmat::modal::shape_gains_point(grid, 0.02, 0.0, sg_bell);    // the open bell

    std::vector<double> freqs(K);
    std::vector<double> masses(K, Mmode);
    for (size_t k = 0; k < K; ++k)
        freqs[k] = (2.0 * double(k) + 1.0) * f1;   // odd harmonics only

    // the d_scale calibration modal~ computes: the bank's INTRINSIC
    // peak impedance at an antinode (the published shapes are
    // max-abs normalized), G = max_k 1/(2 sigma M) --
    // position-independent, so the reed's loop margin at its
    // position is L * sg^2. L = 5 is the design margin
    double gref = 0.0;
    for (size_t k = 0; k < K; ++k) {
        const double sigma = 2.0 * M_PI * freqs[k] * zeta;
        gref = std::max(gref, 1.0 / (2.0 * sigma * Mmode));
    }
    const double L = 5.0;
    const double d_scale = 2.0 * L * std::sqrt(stiff) / gref;

    // run the bank; measure mode `mk` over an early and a late window
    // (growth vs decay) and the late window's zero-crossing frequency.
    // ramp_s > 0 ramps the mouth pressure linearly from 0 over ramp_s
    // seconds then holds (the hand-dragged slider attack)
    struct run_result_t { double early, late, freq; };
    auto run = [&](double mouth, const std::vector<double>& sg,
                   double seconds, double ramp_s = 0.0, size_t mk = 0,
                   double zeta0 = -1.0) {
        bank_t bank;
        bank.init(freqs, masses, zeta);
        if (zeta0 > 0.0)
            bank.modes[0].init(freqs[0], zeta0, kT);   // a touched mode 1
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::reed;
        p.pressure = mouth;
        p.stiff = stiff;
        p.d_scale = d_scale;
        p.mass = 0.0;   // the STATIC reed (the simple clarinet)
        mlmat::modal::excite_state_t s;
        std::vector<double> y1(K), y2(K);
        const long n = long(seconds * kSR);
        const long w0 = long(0.6 * kSR), w1 = long(1.0 * kSR);
        const long w2 = long((seconds - 0.5) * kSR);
        double e2 = 0.0, l2 = 0.0;
        long ec = 0, lc = 0, xings = 0;
        double prev = 0.0;
        for (long it = 0; it < n; ++it) {
            p.pressure = ramp_s > 0.0
                ? mouth * std::min(1.0, double(it) / (ramp_s * kSR))
                : mouth;
            for (size_t k = 0; k < K; ++k) {
                y1[k] = bank.modes[k].y1;
                y2[k] = bank.modes[k].y2;
            }
            const double d = mlmat::modal::contact_displacement(y1.data(), sg.data(), K);
            const double v = mlmat::modal::contact_velocity(y1.data(), y2.data(), sg.data(),
                                                           K, kT);
            const double F = mlmat::modal::excite_step(p, s, d, v, kT);
            bank.step(F, sg);
            if (it >= w0 && it < w1) {
                e2 += bank.modes[mk].y1 * bank.modes[mk].y1;
                ++ec;
            }
            if (it >= w2) {
                l2 += bank.modes[mk].y1 * bank.modes[mk].y1;
                ++lc;
                if (it > w2) {
                    if ((bank.modes[mk].y1 >= 0.0) != (prev >= 0.0))
                        ++xings;
                    prev = bank.modes[mk].y1;
                }
            }
        }
        run_result_t r;
        r.early = std::sqrt(e2 / ec);
        r.late = std::sqrt(l2 / lc);
        r.freq = double(xings) / 2.0 / (double(lc) / kSR);
        return r;
    };

    // zero mouth pressure: the reed is OFF, the bank exactly free
    // (a lossless bank, like the bow's zero-pressure check)
    {
        bank_t bank;
        bank.init(freqs, masses, 0.0);
        bank.modes[0].start_amplitude(1.0);
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::reed;
        p.pressure = 0.0;
        p.stiff = stiff;
        p.d_scale = d_scale;
        p.mass = 0.0;
        mlmat::modal::excite_state_t s;
        std::vector<double> y1(K), y2(K);
        const double E0 = bank.energy();
        for (long it = 0; it < long(0.2 * kSR); ++it) {
            for (size_t k = 0; k < K; ++k) {
                y1[k] = bank.modes[k].y1;
                y2[k] = bank.modes[k].y2;
            }
            const double d = mlmat::modal::contact_displacement(y1.data(), sg_mouth.data(), K);
            const double F = mlmat::modal::excite_step(p, s, d, 0.0, kT);
            bank.step(F, sg_mouth);
        }
        check_close(bank.energy(), E0, 1e-9, "zero-pressure reed is exactly free");
    }

    // the PLAYING reference (used by the noise-floor pins below)
    const run_result_t play4 = run(4.0, sg_mouth, 3.5);

    // the CHOKE: past the closing pressure the reed is seated (h=0)
    // and the dither cannot lift it -- the flow is gated exactly
    // zero and the tube stays exactly silent. AT the closing
    // pressure itself the static h = 0 and the dither flickers the
    // reed off its seat -- the beat/flap regime, and the seeded loop
    // (maximally negative slope there) sustains a loud flutter
    {
        const run_result_t r = run(1.5 * stiff, sg_mouth, 2.0);
        check(r.late == 0.0 && r.early == 0.0,
              "reed chokes past the closing pressure (exactly dead)");
        const run_result_t b = run(stiff, sg_mouth, 3.5);
        check(b.late > 1e-3, "reed flutters at the closing pressure (the beat regime)");
    }

    // below the speech threshold (~stiff/3, where the flow
    // characteristic turns negative-slope): no self-oscillation --
    // the TURBULENCE SEED's hiss floor only (a faint breath noise,
    // >= 30 dB under the playing level), with no f1 tone
    {
        const run_result_t r = run(2.0, sg_mouth, 3.5);
        check(r.late < play4.late / 30.0,
              "reed below threshold stays at the breath-noise floor (no tone)");
    }

    // the TURBULENCE SEED: a hand-dragged slider (a slow ramp, no
    // attack step) then constant pressure must SPEAK -- without
    // the dither the system is a fixed point (constant flow -> zero
    // volume acceleration -> nothing grows; found in Max: the reed
    // only sounded while the pressure slider was moving)
    {
        const run_result_t r = run(4.0, sg_mouth, 3.5, 0.2);
        check(r.late > 1e-3, "reed speaks after a slow attack ramp (the turbulence seed)");
        check_close(r.freq, f1, 0.02, "slow-attack reed still plays at f1");
    }

    // the REGISTER KEY: a touch at 2/3 of the bore is the 3rd
    // harmonic's node and the fundamental's antinode -- damping mode
    // 1 hard makes the reed jump a twelfth (mode 2, 3 f1)
    {
        // modal~'s touch: sigma_1 += depth * shape(0.66)^2; depth 80
        // with shape = sin(pi 0.66/2) ~ 0.866 gives sigma += 60/s
        const double zeta_touch = zeta + 60.0 / (2.0 * M_PI * f1);
        const run_result_t r = run(4.0, sg_mouth, 3.5, 0.0, 1, zeta_touch);
        const run_result_t f0 = run(4.0, sg_mouth, 3.5, 0.0, 0, zeta_touch);
        check_close(r.freq, 3.0 * f1, 0.03,
                    "register key: the reed overblows a twelfth to the 3rd harmonic");
        check(f0.late < play4.late / 30.0,
              "register key: the damped fundamental stays at its noise floor");
    }

    // the playing range: SUSTAINED, exactly at f1 (the in-phase
    // coupling does not detune), and louder at higher mouth pressure
    {
        const run_result_t r4 = play4;
        const run_result_t r6 = run(6.0, sg_mouth, 3.5);
        check(r4.late > 1e-3, "reed sustains in the playing range");
        const double ratio = r4.late / std::max(r4.early, 1e-30);
        check(ratio > 0.8 && ratio < 1.25,
              "reed playing range is a limit cycle (neither growing nor decaying)");
        check_close(r4.freq, f1, 0.02, "reed plays exactly at the pipe's f1");
        check_close(r6.freq, f1, 0.02, "reed stays at f1 when blown harder");
        check(r6.late > r4.late, "reed plays louder at higher mouth pressure");
    }

    // the reed at the OPEN BELL (a pressure node): physically unable
    // to drive the pipe -- the loop margin is L * sg^2 there
    {
        const run_result_t r = run(4.0, sg_bell, 3.5);
        check(r.late < play4.late / 30.0,
              "reed at a pressure node cannot drive the pipe");
    }

    // the DYNAMIC reed (mass > 0): a cane-mass second-order valve
    // still sustains at f1; the attribute's 0.001 g floor means
    // "@exNmass 0" arrives as exactly 1e-6 kg and must read as the
    // STATIC reed; and an over-heavy reed (the hammer default 5 g,
    // inherited by a slot switched from a hammer) stays FINITE
    // under the spring resolution cap -- it degrades to a slower
    // valve instead of exploding past Nyquist
    {
        for (double m : { 1.0e-6, 5.0e-5, 5.0e-3 }) {
            bank_t bank;
            bank.init(freqs, masses, zeta);
            mlmat::modal::excite_params_t p;
            p.type = mlmat::modal::excite_type::reed;
            p.pressure = 4.0;
            p.stiff = stiff;
            p.d_scale = d_scale;
            p.mass = m;
            mlmat::modal::excite_state_t s;
            std::vector<double> y1(K), y2(K);
            const long n = long(3.5 * kSR);
            const long w2 = long(3.0 * kSR);
            double l2 = 0.0;
            long lc = 0, xings = 0;
            double prev = 0.0;
            bool finite = true;
            for (long it = 0; it < n; ++it) {
                for (size_t k = 0; k < K; ++k) {
                    y1[k] = bank.modes[k].y1;
                    y2[k] = bank.modes[k].y2;
                }
                const double d = mlmat::modal::contact_displacement(y1.data(), sg_mouth.data(), K);
                const double v = mlmat::modal::contact_velocity(y1.data(), y2.data(),
                                                               sg_mouth.data(), K, kT);
                const double F = mlmat::modal::excite_step(p, s, d, v, kT);
                bank.step(F, sg_mouth);
                finite = finite && std::isfinite(d) && std::isfinite(bank.modes[0].y1);
                if (it >= w2) {
                    l2 += bank.modes[0].y1 * bank.modes[0].y1;
                    ++lc;
                    if (it > w2) {
                        if ((bank.modes[0].y1 >= 0.0) != (prev >= 0.0))
                            ++xings;
                        prev = bank.modes[0].y1;
                    }
                }
            }
            const double late = std::sqrt(l2 / lc);
            const double freq = double(xings) / 2.0 / (double(lc) / kSR);
            check(finite, "dynamic reed stays finite (the resolution cap holds)");
            if (m < 1e-4) {
                check(late > 1e-3, "static and cane-mass reeds sustain");
                check_close(freq, f1, 0.05, "static and cane-mass reeds play at f1");
            }
        }
    }
    // the REGISTER KEY PER FINGERING: with a tone hole open at h
    // the playing segment is [h, 1]; a touch at (2+h)/3 -- the
    // fingering's twelfth node -- reads sin(pi/3) = 0.866 of the
    // segment fundamental's shape and exactly sin(pi) = 0 of the
    // twelfth's (an analytic identity of the quarter-waves, true
    // for every h), so a deep touch kills the fundamental and
    // spares the twelfth for ANY fingering. neither alternative
    // can do this: a fixed vent cannot (the single-node hole
    // shunt never reaches the register-hole mode coalescence at
    // physical sizes -- t_eff >= 1.7 a floors the inertance), and
    // a fixed-POSITION touch cannot (the f1/twelfth shape ratio
    // at a fixed spot collapses as the segment shortens). the
    // position must follow the fingering; then the depth is free
    {
        const double c = 331.3 + 0.606 * 20.0;
        const double leff = 0.6 + 0.6 * 0.008;
        const double h = 0.4;
        const double seg = 1.0 - h;
        const double f1seg = c / (4.0 * seg * leff);
        const double xt = (2.0 + h) / 3.0;
        const size_t Kk = 6;
        std::vector<double> freqs(Kk), sgm(Kk), sgt(Kk);
        for (size_t k = 0; k < Kk; ++k) {
            freqs[k] = (2.0 * double(k) + 1.0) * f1seg;
            sgm[k] = std::sin((2.0 * double(k) + 1.0) * M_PI * (0.98 - h)
                              / (2.0 * seg));
            sgt[k] = std::sin((2.0 * double(k) + 1.0) * M_PI * (xt - h)
                              / (2.0 * seg));
        }
        bank_t bank;
        bank.init(freqs, std::vector<double>(Kk, Mmode * seg), zeta);
        for (size_t k = 0; k < Kk; ++k) {
            // the touch: sigma_k += depth * shape(xt)^2
            const double sigk = zeta * 2.0 * M_PI * freqs[k]
                              + 600.0 * sgt[k] * sgt[k];
            bank.modes[k].init(freqs[k], sigk / (2.0 * M_PI * freqs[k]), kT);
        }
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::reed;
        p.pressure = 5.0;
        p.stiff = stiff;
        p.d_scale = d_scale;
        p.mass = 0.0;
        mlmat::modal::excite_state_t s;
        std::vector<double> y1(Kk), y2(Kk);
        const long n = long(3.0 * kSR);
        const long w2 = long(2.5 * kSR);
        double l0 = 0.0, l1 = 0.0;
        long lc = 0, xings1 = 0;
        double prev1 = 0.0;
        for (long it = 0; it < n; ++it) {
            for (size_t k = 0; k < Kk; ++k) {
                y1[k] = bank.modes[k].y1;
                y2[k] = bank.modes[k].y2;
            }
            const double d = mlmat::modal::contact_displacement(y1.data(), sgm.data(), Kk);
            const double v = mlmat::modal::contact_velocity(y1.data(), y2.data(), sgm.data(),
                                                           Kk, kT);
            const double F = mlmat::modal::excite_step(p, s, d, v, kT);
            bank.step(F, sgm);
            if (it >= w2) {
                l0 += bank.modes[0].y1 * bank.modes[0].y1;
                l1 += bank.modes[1].y1 * bank.modes[1].y1;
                ++lc;
                if (it > w2) {
                    if ((bank.modes[1].y1 >= 0.0) != (prev1 >= 0.0))
                        ++xings1;
                    prev1 = bank.modes[1].y1;
                }
            }
        }
        const double r0 = std::sqrt(l0 / lc);
        const double r1 = std::sqrt(l1 / lc);
        check(r1 > 10.0 * r0,
              "register key per fingering: the fundamental dies, the twelfth dominates");
        check_close(double(xings1) / 2.0 / (double(lc) / kSR), 3.0 * f1seg, 0.03,
              "register key per fingering: the reed plays the twelfth");
    }
}

// =========================================================================
// the lips and the jet on the open tube (the brass and flute families)
// =========================================================================

// the open tube's analytic bank: modes sin(n pi x), the harmonic
// series, equal modal masses (the FD open tube's). the excite
// position is the open pipe's pressure ANTINODE -- pos 0.5 (the
// ends are pressure NODES for an open pipe; the stopped tube's
// mouthpiece convention does not transfer -- found headlessly: the
// jet at pos 0.98 reads sin(n pi 0.98) ~ 0.06 and its loop lands
// at 0.04, total silence at every jet speed)
static void test_lips_jet()
{
    const size_t K = 8;
    const double f1 = 282.0;
    const double Mmode = 1.38e-4;
    const double zeta = 0.011;

    std::vector<double> freqs(K), masses(K, Mmode), sg(K);
    for (size_t k = 0; k < K; ++k) {
        freqs[k] = double(k + 1) * f1;
        // pos 0.504 (the scan's rounded row 64): the odd modes
        // couple fully, the even ones only slightly -- the same
        // geometry the demo's pos 0.5 gives through interpolation
        sg[k] = std::sin(double(k + 1) * M_PI * 0.504);
    }

    // the calib convention: the loss-free f1's impedance
    const double gref = 1.0 / (2.0 * zeta * 2.0 * M_PI * f1 * Mmode);
    const double d_scale = 2.0 * 5.0 * std::sqrt(8.0) / gref;

    // run: the played frequency (mode-0 crossings) + rms levels
    struct res_t { double freq, m0, m1; };
    auto run = [&](const mlmat::modal::excite_params_t& p, double seconds) {
        bank_t bank;
        bank.init(freqs, masses, zeta);
        mlmat::modal::excite_state_t s;
        std::vector<double> y1(K), y2(K);
        const long n = long(seconds * kSR);
        const long w = long((seconds - 0.5) * kSR);
        long xings = 0, lc = 0;
        double prev = 0.0, l0 = 0.0, l1 = 0.0;
        for (long it = 0; it < n; ++it) {
            for (size_t k = 0; k < K; ++k) {
                y1[k] = bank.modes[k].y1;
                y2[k] = bank.modes[k].y2;
            }
            const double d = mlmat::modal::contact_displacement(y1.data(), sg.data(), K);
            const double v = mlmat::modal::contact_velocity(y1.data(), y2.data(), sg.data(),
                                                           K, kT);
            const double F = mlmat::modal::excite_step(p, s, d, v, kT);
            bank.step(F, sg);
            if (it >= w) {
                l0 += bank.modes[0].y1 * bank.modes[0].y1;
                l1 += bank.modes[1].y1 * bank.modes[1].y1;
                ++lc;
                if (it > w) {
                    if ((bank.modes[0].y1 >= 0.0) != (prev >= 0.0))
                        ++xings;
                    prev = bank.modes[0].y1;
                }
            }
        }
        res_t r;
        r.freq = double(xings) / 2.0 / (double(lc) / kSR);
        r.m0 = std::sqrt(l0 / lc);
        r.m1 = std::sqrt(l1 / lc);
        return r;
    };

    auto lips_params = [&](double f_lip, double mouth, double zeta_lip) {
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::lips;
        p.stiff = f_lip;           // Hz (the lip tension)
        p.pressure = mouth;        // kPa
        p.mass = 1.0e-4;           // kg (0.1 g at the attribute)
        p.damp = zeta_lip;         // the damping RATIO
        p.d_scale = d_scale;
        return p;
    };

    // zero mouth pressure: the lips are off, the bank exactly free
    {
        bank_t bank;
        bank.init(freqs, masses, 0.0);
        bank.modes[0].start_amplitude(1.0);
        auto p = lips_params(480.0, 0.0, 0.03);
        mlmat::modal::excite_state_t s;
        std::vector<double> y1(K), y2(K);
        const double E0 = bank.energy();
        for (long it = 0; it < long(0.2 * kSR); ++it) {
            for (size_t k = 0; k < K; ++k) {
                y1[k] = bank.modes[k].y1;
                y2[k] = bank.modes[k].y2;
            }
            const double d = mlmat::modal::contact_displacement(y1.data(), sg.data(), K);
            const double F = mlmat::modal::excite_step(p, s, d, 0.0, kT);
            bank.step(F, sg);
        }
        check_close(bank.energy(), E0, 1e-9, "zero-pressure lips are exactly free");
    }

    // the lips: the harmonic-series lock with the bend -- the lip
    // setting below a mode locks near it, the played pitch between
    // the lip setting and the mode (real players lip notes)
    {
        const res_t r = run(lips_params(480.0, 2.0, 0.03), 3.0);
        check(r.m0 > 0.1, "lips sustain a strong buzz near the pipe's modes");
        check(r.freq > 480.0 && r.freq < 640.0,
              "lips lock between the lip setting and the pipe mode (the bend)");
        // the pressure response: harder = louder, sharper
        const res_t r5 = run(lips_params(480.0, 5.0, 0.03), 3.0);
        check(r5.m0 > r.m0, "lips play louder at higher mouth pressure");
        check(r5.freq >= r.freq, "lips sharpen as you blow harder");
    }

    auto jet_params = [&](double speed, double drive) {
        mlmat::modal::excite_params_t p;
        p.type = mlmat::modal::excite_type::jet;
        p.speed = speed;          // m/s
        p.distance = 0.010;       // the embouchure-to-edge distance
        p.pressure = drive;       // the drive (the saturation point)
        p.d_scale = d_scale;
        return p;
    };

    // zero drive: the jet is off, exactly free
    {
        bank_t bank;
        bank.init(freqs, masses, 0.0);
        bank.modes[0].start_amplitude(1.0);
        auto p = jet_params(8.0, 0.0);
        mlmat::modal::excite_state_t s;
        std::vector<double> y1(K), y2(K);
        const double E0 = bank.energy();
        for (long it = 0; it < long(0.2 * kSR); ++it) {
            for (size_t k = 0; k < K; ++k) {
                y1[k] = bank.modes[k].y1;
                y2[k] = bank.modes[k].y2;
            }
            const double d = mlmat::modal::contact_displacement(y1.data(), sg.data(), K);
            const double F = mlmat::modal::excite_step(p, s, d, 0.0, kT);
            bank.step(F, sg);
        }
        check_close(bank.energy(), E0, 1e-9, "zero-drive jet is exactly free");
    }

    // the jet: the register selection -- the fundamental speaks in
    // its speed band, and outside the band the jet falls to its
    // breath floor (the overblow gap)
    {
        const res_t r = run(jet_params(8.0, 1.0), 3.0);
        check(r.m0 > 0.1, "the jet sustains the fundamental in its speed band");
        check_close(r.freq, f1, 0.06, "the jet plays the pipe's fundamental");
        const res_t r30 = run(jet_params(30.0, 1.0), 3.0);
        check(r30.m0 < 0.01 * r.m0,
              "outside the speed band the jet falls to its breath floor");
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
    test_reed();
    test_lips_jet();

    std::printf("modal excite: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

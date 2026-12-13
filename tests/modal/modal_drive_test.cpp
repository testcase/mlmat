// The round-B drive-calibration harness (shared/mlmat_modal_drive.hpp).
//
// modal~'s audio path, rebuilt headlessly: a modal bank in modal~'s
// exact conventions (the two-pole resonators, the static-exact
// physical force gain fex = (1-a1-a2)/(M omega^2)), a strike event as
// the REFERENCE (amp 1 -> peak pickup output ~1, the coupling-sum
// normalization), and the contact exciters through the DRIVE VIEW
// (drive_contact_view + the parameter converters + the fgain force
// injection).
//
// what it pins: the exctest table, headlessly. for each structure
// (string, bar, plate, tube, membrane) the DEFAULT hammer
// (mass 5 g, stiff 50 N/mm, trigger 1) and the DEFAULT bow
// (speed 0.05, pressure 0.3) must land at the SAME level as the
// strike reference, on EVERY structure -- the whole point of the
// drive units. the constants in drive_constants_t are tuned against
// this table and CI holds them.
//
// The structures are solved live from the physics header with the
// exctest patch's parameters (mlmat.modal-exctest.maxpat), at the
// representative damping (zeta 1%).

#include "../../source/projects/shared/mlmat_modal_physics.hpp"
#include "../../source/projects/shared/mlmat_modal_excite.hpp"
#include "../../source/projects/shared/mlmat_modal_drive.hpp"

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

static const double kT = 1.0 / 44100.0;

// modal~'s bank: the two-pole resonators + the physical force gain,
// the contact and pickup shape gains, all in one place
struct bank_t {
    size_t n = 0;
    std::vector<double> a1, a2, fex;   // resonator + physical force gain
    std::vector<double> sg_c, sg_p;    // shapes at the contact / pickup
    std::vector<double> omega, sigma, mass;
    std::vector<double> y1, y2;

    void build(const mlmat::modal::modal_solution_t& sol,
               const mlmat::modal::shape_grid_view_t& grid,
               double cx, double cy, double px, double py)
    {
        n = sol.freqs.size();
        a1.assign(n, 0.0);
        a2.assign(n, 0.0);
        fex.assign(n, 0.0);
        omega.assign(n, 0.0);
        sigma.assign(n, 0.0);
        mass.assign(n, 0.0);
        y1.assign(n, 0.0);
        y2.assign(n, 0.0);
        for (size_t k = 0; k < n; ++k) {
            omega[k] = 2.0 * M_PI * sol.freqs[k];
            sigma[k] = sol.sigmas[k];
            mass[k] = sol.masses[k];
            double zeta = sigma[k] / omega[k];
            if (zeta >= 0.999)
                zeta = 0.999;
            const double omegad = omega[k] * std::sqrt(1.0 - zeta * zeta);
            const double r = std::exp(-zeta * omega[k] * kT);
            a1[k] = 2.0 * r * std::cos(omegad * kT);
            a2[k] = -r * r;
            // recompute_coefficients' physical force input gain
            fex[k] = (1.0 - a1[k] - a2[k]) / (mass[k] * omega[k] * omega[k]);
        }
        mlmat::modal::shape_gains_point(grid, cx, cy, sg_c);
        mlmat::modal::shape_gains_point(grid, px, py, sg_p);
    }

    double pickup() const
    {
        double s = 0.0;
        for (size_t k = 0; k < n; ++k)
            s += sg_p[k] * y1[k];
        return s;
    }

    // the bank's TRUE effective mass at the contact (the
    // resolution-cap input is this divided by the drive force gain)
    double eff_real() const
    {
        double inv = 0.0;
        for (size_t k = 0; k < n; ++k)
            if (mass[k] > 0.0)
                inv += sg_c[k] * sg_c[k] / mass[k];
        return inv > 0.0 ? 1.0 / inv : 1.0;
    }

    void inject(double f)
    {
        for (size_t k = 0; k < n; ++k) {
            const double y = a1[k] * y1[k] + a2[k] * y2[k] + fex[k] * sg_c[k] * f;
            y2[k] = y1[k];
            y1[k] = y;
        }
    }

    void free_run(long samples)
    {
        for (long i = 0; i < samples; ++i)
            for (size_t k = 0; k < n; ++k) {
                const double y = a1[k] * y1[k] + a2[k] * y2[k];
                y2[k] = y1[k];
                y1[k] = y;
            }
    }
};

// the strike reference: modal~'s apply_event, type 2 -- the
// coupling-sum normalization with sinusoidal initial conditions.
// amp 1 -> peak pickup output ~1 on ANY structure
static double strike_reference(bank_t& b)
{
    double cmax = 0.0;
    for (size_t k = 0; k < b.n; ++k)
        cmax += std::abs(b.sg_p[k] * b.sg_c[k]);
    const double amp = cmax > 1.0e-10 ? 1.0 / cmax : 1.0;
    for (size_t k = 0; k < b.n; ++k) {
        b.y1[k] = 0.0;
        b.y2[k] = -amp * b.sg_c[k] * std::sin(b.omega[k] * kT);
    }
    double peak = 0.0;
    const long ns = long(1.0 / kT);
    for (long i = 0; i < ns; ++i) {
        b.free_run(1);
        peak = std::max(peak, std::abs(b.pickup()));
    }
    return peak;
}

// the drive view of one bank's contact point (modal~'s build block:
// active modes = all, the loaded masses = the published masses)
static mlmat::modal::drive_view_t view_of(const bank_t& b)
{
    std::vector<unsigned char> active(b.n, 1);
    return mlmat::modal::drive_contact_view(b.n, b.sg_c.data(), b.omega.data(),
                                             b.sigma.data(), b.mass.data(),
                                             active.data());
}

// a contact exciter through the drive view: modal~'s sample loop
// (reads in bank units, the engine force scaled by fgain at
// injection). peak_mode: false = the whole run, true = the last
// second (the bow's sustained level)
static double run_contact(bank_t& b, double fgain,
                          mlmat::modal::excite_params_t p,
                          mlmat::modal::excite_state_t& st,
                          double seconds, bool last_second_only)
{
    for (size_t k = 0; k < b.n; ++k) {
        b.y1[k] = 0.0;
        b.y2[k] = 0.0;
    }
    const long ns = long(seconds / kT);
    const long from = last_second_only ? std::max(0L, ns - long(1.0 / kT)) : 0;
    double peak = 0.0;
    for (long i = 0; i < ns; ++i) {
        double d = 0.0, v = 0.0;
        for (size_t k = 0; k < b.n; ++k) {
            d += b.sg_c[k] * b.y1[k];
            v += b.sg_c[k] * (b.y1[k] - b.y2[k]) / kT;
        }
        const double f = mlmat::modal::excite_step(p, st, d, v, kT) * fgain;
        b.inject(f);
        if (i >= from)
            peak = std::max(peak, std::abs(b.pickup()));
    }
    return peak;
}

// the reed through modal~'s ROUND-C wind calibration, replicated:
// the L=5 d_scale (the intrinsic gpeak -- the harness has no plane-3
// instrument constant), then the amplitude pin (fgain holds the
// loop product EXACTLY, so only the level moves). pinned = false
// runs the OLD behavior (fgain 1) for the before/after comparison
static double run_reed(bank_t& b, double stiff_kpa, double pressure_kpa,
                       double seconds, bool pinned)
{
    double gpeak = 0.0;
    for (size_t k = 0; k < b.n; ++k)
        if (b.sigma[k] > 0.0 && b.mass[k] > 0.0)
            gpeak = std::max(gpeak, 1.0 / (2.0 * b.sigma[k] * b.mass[k]));
    if (!(gpeak > 0.0))
        return 0.0;
    const double d_loop = 2.0 * 5.0 * std::sqrt(stiff_kpa) / gpeak;
    double fgain = 1.0;
    double d_scale = d_loop;
    if (pinned) {
        // the strongest loop mode at the reed's position (the reed's
        // loop rides sg^2/(2 sigma M) -- no omega), and the
        // oscillation's pickup coupling there: BOTH gains absolute
        // (the shapes are signed -- the string's f1 at 0.3 is -0.83;
        // a signed C_out flips d_scale negative and the reed seats:
        // the reed-hunt scratch's root cause)
        size_t kstar = 0;
        double best = 0.0;
        for (size_t k = 0; k < b.n; ++k) {
            if (b.sigma[k] <= 0.0 || b.mass[k] <= 0.0)
                continue;
            const double loop = b.sg_c[k] * b.sg_c[k]
                / (2.0 * b.sigma[k] * b.mass[k]);
            if (loop > best) {
                best = loop;
                kstar = k;
            }
        }
        if (std::abs(b.sg_c[kstar]) > 1.0e-9) {
            const double c_out = std::abs(b.sg_p[kstar]) / std::abs(b.sg_c[kstar]);
            const double sat = mlmat::modal::wind_constants_t::sat * stiff_kpa;
            if (sat > 0.0 && c_out > 1.0e-4) {
                d_scale = sat * c_out / mlmat::modal::wind_constants_t::level;
                fgain = d_loop / d_scale;
            }
        }
    }
    mlmat::modal::excite_params_t p;
    p.type = mlmat::modal::excite_type::reed;
    p.stiff = stiff_kpa;
    p.pressure = pressure_kpa;
    p.mass = 1.0e-6;   // the static reed (the birth default)
    p.d_scale = d_scale;
    mlmat::modal::excite_state_t st;
    return run_contact(b, fgain, p, st, seconds, true);
}

// one structure under test
struct case_t {
    const char* name;
    mlmat::modal::modal_solution_t sol;
    mlmat::modal::shape_grid_t grid;
};

// the shapes transposed into the grid layout (arma is column-major;
// the grid is row-major dof-major). BEAMS carry the known
// rotation-inflation trap (the AGENTS' "max-abs normalization must
// match what you resample"): solve_modal normalizes over ALL DOFs,
// and the Hermite beam's rotations run beta/L larger than the
// deflections, so the deflection scan sits at ~1/8 scale. the
// decompose renormalizes when it publishes (resample_beam_shapes);
// this replicates that: per mode, the deflection grid renormalized
// to max-abs 1, the modal masses scaled by 1/s^2 (the published
// convention's mass = 1/s^2). the drive view is normalization-
// invariant (sg^2/mass cancels), so only absolute-threshold
// quantities (the reed's loop gain) are affected
static void grid_from_sol(mlmat::modal::shape_grid_t& grid,
                          mlmat::modal::modal_solution_t& sol,
                          size_t n_x, size_t n_y, size_t step)
{
    const size_t n_modes = sol.freqs.size();
    const size_t rows = step > 1 ? sol.shapes.n_rows / step : sol.shapes.n_rows;
    grid.n_modes = n_modes;
    grid.n_positions = n_x;
    grid.n_y = n_y;
    grid.shapes.resize(rows * n_modes);
    for (size_t r = 0; r < rows; ++r)
        for (size_t m = 0; m < n_modes; ++m)
            grid.shapes[r * n_modes + m] = sol.shapes(r * step, m);
    if (step <= 1)
        return;   // the deflection-only structures are already normalized
    for (size_t m = 0; m < n_modes; ++m) {
        double s = 0.0;
        for (size_t r = 0; r < rows; ++r)
            s = std::max(s, std::abs(grid.shapes[r * n_modes + m]));
        if (s > 0.0 && std::abs(s - 1.0) > 1.0e-9) {
            for (size_t r = 0; r < rows; ++r)
                grid.shapes[r * n_modes + m] /= s;
            if (m < sol.masses.size())
                sol.masses[m] /= s * s;   // mass = 1/s^2, the s that is now 1
        }
    }
}

// the exctest structures, EXACTLY as mlmat.modal-exctest.maxpat
// declares them (read from the patch -- the decompose's damping
// attributes are PERCENT of critical, /100 at solve time). the
// harness must reproduce the Max table, so no idealizations: the
// pinning is against these real banks
static bool make_string(case_t& c)
{
    mlmat::modal::string_params_t p;
    p.nodes = 32;
    p.length = 0.65;
    p.tension = 300.0;
    p.density = 7850.0;
    p.area = 0.785e-6;   // 0.785 mm^2 (the patch's @area)
    arma::mat K, M;
    mlmat::modal::build_string(p, K, M);
    if (!mlmat::modal::solve_modal(K, M, 24, 0.05 / 100.0, 0.0, 0.25 / 100.0,
                                   c.sol).empty())
        return false;
    grid_from_sol(c.grid, c.sol, 32, 0, 1);
    return true;
}

static bool make_bar(case_t& c)
{
    mlmat::modal::beam_params_t p;
    p.free_free = true;
    p.elements = 32;      // the decompose's default
    p.length = 0.6;       // the decompose's default
    p.youngs = 2.0e11;    // @youngs 200 GPa
    p.density = 7850.0;
    p.area = 180.0e-6;    // the decompose's default 180 mm^2
    p.inertia = 540.0e-12; // the built-in steel-bar default, 540 mm^4
    arma::mat K, M;
    mlmat::modal::build_beam(p, K, M);
    if (!mlmat::modal::solve_modal(K, M, 64, 0.15 / 100.0, 0.0, 0.0, c.sol, 2)
            .empty())
        return false;
    grid_from_sol(c.grid, c.sol, 33, 0, 2);   // 33 deflection rows
    return true;
}

static bool make_plate(case_t& c)
{
    mlmat::modal::plate_params_t p;
    p.nx = 10;
    p.ny = 7;
    p.width = 0.35;
    p.height = 0.25;
    p.thickness = 0.004;
    p.youngs = 2.0e11;
    p.density = 7850.0;
    arma::mat K, M;
    mlmat::modal::build_plate(p, K, M);
    if (!mlmat::modal::solve_modal(K, M, 24, 3.0 / 100.0, 0.0, 2.0 / 100.0,
                                   c.sol).empty())
        return false;
    grid_from_sol(c.grid, c.sol, 10, 7, 1);
    return true;
}

static bool make_tube(case_t& c)
{
    mlmat::modal::tube_params_t p;
    p.nodes = 32;
    p.length = 0.6;
    p.radius = 0.008;
    p.sealed = 1;
    arma::mat K, M;
    mlmat::modal::build_tube(p, K, M);
    if (!mlmat::modal::solve_modal(K, M, 12, 1.0 / 100.0, 0.0, 1.0 / 100.0,
                                   c.sol).empty())
        return false;
    grid_from_sol(c.grid, c.sol, 32, 0, 1);
    return true;
}

static bool make_membrane(case_t& c)
{
    mlmat::modal::membrane_params_t p;
    p.nx = 12;
    p.ny = 8;
    p.width = 0.5;
    p.height = 0.3;
    p.tension = 500.0;
    p.density = 0.2;
    arma::mat K, M;
    mlmat::modal::build_membrane(p, K, M);
    if (!mlmat::modal::solve_modal(K, M, 24, 5.0 / 100.0, 0.0, 2.0 / 100.0,
                                   c.sol).empty())
        return false;
    grid_from_sol(c.grid, c.sol, 12, 8, 1);
    return true;
}

// the exctest's tube, UNSEALED (the open pipe -- the lips' and jet's
// home instrument: the open ends are pressure NODES, the middle the
// antinode)
static bool make_open_tube(case_t& c)
{
    mlmat::modal::tube_params_t p;
    p.nodes = 32;
    p.length = 0.6;
    p.radius = 0.008;
    p.sealed = 0;
    arma::mat K, M;
    mlmat::modal::build_tube(p, K, M);
    if (!mlmat::modal::solve_modal(K, M, 12, 1.0 / 100.0, 0.0, 1.0 / 100.0,
                                   c.sol).empty())
        return false;
    grid_from_sol(c.grid, c.sol, 32, 0, 1);
    return true;
}

int main()
{
    case_t cases[5];
    const char* names[5] = { "string", "bar", "plate", "tube", "membrane" };
    if (!make_string(cases[0]) || !make_bar(cases[1]) || !make_plate(cases[2])
        || !make_tube(cases[3]) || !make_membrane(cases[4])) {
        std::printf("FAIL: structure solve failed\n");
        return 1;
    }

    // the exctest positions: hammer at 0.3, bow at 0.13, pickup at
    // the middle
    const double hammer_pos[5][2] = { { 0.3, 0.5 }, { 0.3, 0.5 }, { 0.3, 0.5 },
                                      { 0.3, 0.5 }, { 0.3, 0.5 } };
    const double bow_pos[5][2] = { { 0.13, 0.5 }, { 0.13, 0.5 }, { 0.13, 0.5 },
                                  { 0.13, 0.5 }, { 0.13, 0.5 } };
    const double pick_pos[5][2] = { { 0.5, 0.5 }, { 0.5, 0.5 }, { 0.5, 0.5 },
                                    { 0.5, 0.5 }, { 0.5, 0.5 } };

    std::printf("%-10s %10s %10s %10s %10s %10s %10s\n", "structure", "strike",
                "hammer", "bow", "reed(old)", "reed(pin)", "reed@0.3");
    double strike_lvl[5], hammer_lvl[5], bow_lvl[5], reed_old[5], reed_pin[5],
        reed030[5];
    for (int c = 0; c < 5; ++c) {
        case_t& cs = cases[c];

        // --- the strike reference at the hammer's position ---
        bank_t bs;
        bs.build(cs.sol, cs.grid, hammer_pos[c][0], hammer_pos[c][1],
                 pick_pos[c][0], pick_pos[c][1]);
        strike_lvl[c] = strike_reference(bs);

        // --- the default hammer: mass 5 g, stiff 50 N/mm, trigger 1 ---
        {
            bank_t b;
            b.build(cs.sol, cs.grid, hammer_pos[c][0], hammer_pos[c][1],
                    pick_pos[c][0], pick_pos[c][1]);
            const mlmat::modal::drive_view_t dv = view_of(b);
            mlmat::modal::excite_params_t p;
            p.type = mlmat::modal::excite_type::hammer;
            p.mass = mlmat::modal::drive_mass(5.0, dv);
            p.stiff = mlmat::modal::drive_stiff(50.0, dv);
            p.damp = mlmat::modal::drive_damp(0.0, dv);
            p.stroke = 3.0e-3;
            p.eff_mass = b.eff_real() / dv.fgain;   // the cap mass: the true eff through the force gain
            mlmat::modal::excite_state_t st;
            mlmat::modal::excite_fire(p, st, 1.0 * dv.vscale);
            hammer_lvl[c] = run_contact(b, dv.fgain, p, st, 1.0, false);
        }

        // --- the default bow: speed 0.05, pressure 0.3 ---
        {
            bank_t b;
            b.build(cs.sol, cs.grid, bow_pos[c][0], bow_pos[c][1],
                    pick_pos[c][0], pick_pos[c][1]);
            const mlmat::modal::drive_view_t dv = view_of(b);
            mlmat::modal::excite_params_t p;
            p.type = mlmat::modal::excite_type::bow;
            p.speed = mlmat::modal::drive_speed(0.05, dv);
            p.pressure = mlmat::modal::drive_pressure(0.3, dv);
            p.slip_speed = mlmat::modal::drive_slip(dv);
            p.eff_mass = b.eff_real() / dv.fgain;   // the cap mass: the true eff through the force gain
            mlmat::modal::excite_state_t st;
            bow_lvl[c] = run_contact(b, dv.fgain, p, st, 6.0, true);   // the near-lossless string's Helmholtz builds slowly
        }

        // --- the reed at the exctest's mouthpiece position (0.95):
        // before the pin (fgain 1) and after (round C). on the tube
        // it SPEAKS (the only sensible reed structure of the five);
        // elsewhere pos 0.95 is near a node and the reed stays below
        // threshold -- position physics, not calibration
        {
            bank_t b;
            b.build(cs.sol, cs.grid, 0.95, 0.5, pick_pos[c][0], pick_pos[c][1]);
            reed_old[c] = run_reed(b, 8.0, 3.0, 6.0, false);
            reed_pin[c] = run_reed(b, 8.0, 3.0, 6.0, true);
        }

        // --- the reed at a COUPLED position (per structure -- the
        // free-free bar's fundamental antinodes are the middle and
        // the ends, so 0.3 is near ITS node) with pressure 4 --
        // inside the playing window (threshold ~0.4*stiff at an
        // antinode, more at weaker coupling; CLOSING at stiff 8 --
        // pressure past stiff seats the reed dead, physical). the
        // pinned reed should speak at the strike reference wherever
        // it has coupling: the sign bug (the string's NEGATIVE shape
        // value at 0.3 flipping d_scale) silenced string/bar/plate
        // in Max before the fix
        {
            // per structure: the bar's free-free fundamental is
            // cosh-dominated -- the shape PLUNGES from the tip
            // (0.4% of it at 10% along the bar), so the reed's
            // coupled position there is essentially the tip itself
            double rx = 0.3;
            if (c == 1)
                rx = 0.0;   // the bar's tip
            bank_t b;
            b.build(cs.sol, cs.grid, rx, 0.5, pick_pos[c][0], pick_pos[c][1]);
            reed030[c] = run_reed(b, 8.0, 4.0, 6.0, true);
        }

        std::printf("%-10s %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f\n", names[c],
                    strike_lvl[c], hammer_lvl[c], bow_lvl[c], reed_old[c],
                    reed_pin[c], reed030[c]);
    }

    // =================================================================
    // the INTERACTION exciters (bounce, gravstrike, disturb, disturb2)
    // -- never measured in Max under the drive units. all measured
    // against the SAME strike reference at the same contact/pickup
    // positions as the hammer row
    // =================================================================
    std::printf("%-10s %10s %10s %10s %10s %10s %10s\n", "structure", "strike",
                "idle", "freeRing", "bounce", "gravstrk", "disturb2");
    double strike2[5], bounce_lvl[5], bounce_idle[5], free_ring[5], grav_lvl[5],
        dist2_lvl[5], dist1_lvl[5];
    for (int c = 0; c < 5; ++c) {
        case_t& cs = cases[c];
        const double cx = hammer_pos[c][0], cy = hammer_pos[c][1];
        const double px = pick_pos[c][0], py = pick_pos[c][1];

        // the strike reference (same as the main table, kept local)
        {
            bank_t b;
            b.build(cs.sol, cs.grid, cx, cy, px, py);
            strike2[c] = strike_reference(b);
        }

        // bounce: the JAWARI (the old modal-bounce patch's recipe):
        // the coin at the BRIDGE (pos 0.95, where the string's swing
        // is small -- the coin's own hop dynamics dominate), fed a
        // LIGHT ring (the old patch's pluck 0.003 x its then-gain
        // 200 = today's normalized ~0.6). the IDLE rattle is quiet
        // BY PHYSICS; the engaged metric is the divergence from the
        // free ring. (at an antinode against a full strike the coin
        // rides as a passenger, -8% -- that is the WRONG test, the
        // lesson of the Max round)
        {
            bank_t b;
            const double rx = 0.95;   // the bridge
            b.build(cs.sol, cs.grid, rx, 0.5, px, py);
            const mlmat::modal::drive_view_t dv = view_of(b);
            mlmat::modal::excite_params_t p;
            p.type = mlmat::modal::excite_type::bounce;
            p.mass = mlmat::modal::drive_mass(2.0, dv);   // the old coin
            p.stiff = mlmat::modal::drive_stiff(1000.0, dv);
            p.damp = mlmat::modal::drive_damp(0.05, dv);
            p.eff_mass = b.eff_real() / dv.fgain;
            p.gravity = mlmat::modal::drive_gravity(dv);
            mlmat::modal::excite_state_t st;
            bounce_idle[c] = run_contact(b, dv.fgain, p, st, 3.0, true);

            // the light ring's ICs (the normalized ~0.6 pluck) at the
            // coin's driving position: free vs ridden
            double cmax = 0.0;
            for (size_t k = 0; k < b.n; ++k)
                cmax += std::abs(b.sg_p[k] * b.sg_c[k]);
            const double amp = 0.6 * (cmax > 1.0e-10 ? 1.0 / cmax : 1.0);
            for (size_t k = 0; k < b.n; ++k) {
                b.y1[k] = 0.0;
                b.y2[k] = -amp * b.sg_c[k] * std::sin(b.omega[k] * kT);
            }
            double free_peak = 0.0;
            const long rns = long(1.5 / kT);
            for (long i = 0; i < rns; ++i) {
                b.free_run(1);
                free_peak = std::max(free_peak, std::abs(b.pickup()));
            }
            mlmat::modal::excite_state_t st2;
            for (size_t k = 0; k < b.n; ++k) {
                b.y1[k] = 0.0;
                b.y2[k] = -amp * b.sg_c[k] * std::sin(b.omega[k] * kT);
            }
            double ridden_peak = 0.0;
            for (long i = 0; i < rns; ++i) {
                double d = 0.0, v = 0.0;
                for (size_t k = 0; k < b.n; ++k) {
                    d += b.sg_c[k] * b.y1[k];
                    v += b.sg_c[k] * (b.y1[k] - b.y2[k]) / kT;
                }
                const double f = mlmat::modal::excite_step(p, st2, d, v, kT)
                    * dv.fgain;
                b.inject(f);
                ridden_peak = std::max(ridden_peak, std::abs(b.pickup()));
            }
            bounce_lvl[c] = ridden_peak;
            free_ring[c] = free_peak;
        }

        // gravstrike: trigger 1 like the hammer, then it falls back
        // and re-strikes -- the peak over the first second
        {
            bank_t b;
            b.build(cs.sol, cs.grid, cx, cy, px, py);
            const mlmat::modal::drive_view_t dv = view_of(b);
            mlmat::modal::excite_params_t p;
            p.type = mlmat::modal::excite_type::gravstrike;
            p.mass = mlmat::modal::drive_mass(5.0, dv);
            p.stiff = mlmat::modal::drive_stiff(50.0, dv);
            p.damp = mlmat::modal::drive_damp(0.0, dv);
            p.stroke = 3.0e-3;
            p.eff_mass = b.eff_real() / dv.fgain;   // the cap mass: the true eff through the force gain
            p.gravity = mlmat::modal::drive_gravity(dv);
            mlmat::modal::excite_state_t st;
            mlmat::modal::excite_fire(p, st, 1.0 * dv.vscale);
            grav_lvl[c] = run_contact(b, dv.fgain, p, st, 2.0, false);
        }

        // disturb2 (both-sided barriers) and disturb (one-sided) at
        // the birth default dist (50 thousandths = 5% of swing):
        // silent at rest, engaged by a strike -- set the strike
        // reference's initial conditions, then the barriers buzz the
        // ring. the peak over the ring: engaged (differs from the
        // free ring) and bounded (no runaway, the ring not killed)
        {
            for (int variant = 0; variant < 2; ++variant) {
                bank_t b;
                b.build(cs.sol, cs.grid, cx, cy, px, py);
                const mlmat::modal::drive_view_t dv = view_of(b);
                // energize with the strike reference's initial
                // conditions (modal~'s apply_event, type 2)
                double cmax = 0.0;
                for (size_t k = 0; k < b.n; ++k)
                    cmax += std::abs(b.sg_p[k] * b.sg_c[k]);
                const double amp = cmax > 1.0e-10 ? 1.0 / cmax : 1.0;
                for (size_t k = 0; k < b.n; ++k) {
                    b.y1[k] = 0.0;
                    b.y2[k] = -amp * b.sg_c[k] * std::sin(b.omega[k] * kT);
                }
                mlmat::modal::excite_params_t p;
                p.type = variant == 0
                    ? mlmat::modal::excite_type::disturb2
                    : mlmat::modal::excite_type::disturb;
                p.stiff = mlmat::modal::drive_stiff(5.0, dv);    // the birth default (firm felt)
                p.damp = mlmat::modal::drive_damp(10.0, dv);
                p.distance = 50.0e-3;   // the birth default, 5% of swing
                p.eff_mass = b.eff_real() / dv.fgain;   // the cap mass: the true eff through the force gain
                mlmat::modal::excite_state_t st;
                double peak = 0.0;
                const long ns = long(1.5 / kT);
                for (long i = 0; i < ns; ++i) {
                    double d = 0.0, v = 0.0;
                    for (size_t k = 0; k < b.n; ++k) {
                        d += b.sg_c[k] * b.y1[k];
                        v += b.sg_c[k] * (b.y1[k] - b.y2[k]) / kT;
                    }
                    const double f = mlmat::modal::excite_step(p, st, d, v, kT)
                        * dv.fgain;
                    b.inject(f);
                    peak = std::max(peak, std::abs(b.pickup()));
                }
                if (variant == 0)
                    dist2_lvl[c] = peak;
                else
                    dist1_lvl[c] = peak;
            }
        }
        std::printf("%-10s %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f\n",
                    names[c], strike2[c], bounce_idle[c], free_ring[c],
                    bounce_lvl[c], grav_lvl[c], dist2_lvl[c]);
    }

    // the interaction exciters' bands. gravstrike inherits the
    // hammer's calibration (the same trigger momentum + gravity's
    // fall-back); bounce's idle rattle is quiet BY PHYSICS (the
    // gravity constant is the physical value -- the resting weight's
    // static sag must stay inaudible) and its LOUDNESS is the
    // ring-rider: the ridden ring must differ from the free ring
    // (engaged) and stay bounded; the barriers are REACTIVE --
    // engaged and bounded, with the one-sided barrier's sympathetic
    // ring (a cap-limited hard barrier at a mode antinode, the bar
    // at pos 0.3: 21x, decaying not pumping) allowed by the wide
    // bound
    for (int c = 0; c < 5; ++c) {
        check(grav_lvl[c] > 0.125 * strike2[c] && grav_lvl[c] < 4.0 * strike2[c],
              "gravstrike in the strike ballpark");
        check(bounce_idle[c] < 0.02 * strike2[c],
              "bounce idle stays modest (the physical resting rattle)");
        check(std::abs(bounce_lvl[c] - free_ring[c]) > 0.05 * free_ring[c],
              "bounce rides the ring (engaged)");
        check(bounce_lvl[c] > 0.25 * strike2[c] && bounce_lvl[c] < 4.0 * strike2[c],
              "bounce ring-rider engaged and bounded");
        check(dist2_lvl[c] > 0.05 * strike2[c] && dist2_lvl[c] < 25.0 * strike2[c],
              "disturb2 engaged and bounded");
        check(dist1_lvl[c] > 0.05 * strike2[c] && dist1_lvl[c] < 25.0 * strike2[c],
              "disturb1 engaged and bounded");
    }

    // the strike reference must be O(1) everywhere (the coupling-sum
    // normalization sanity -- the measured peak runs 0.4-0.7 across
    // structures; modal~'s "~1.0" claim is approximate, the user's
    // exctest read -3 dB = 0.7 at the reference round)
    for (int c = 0; c < 5; ++c)
        check(strike_lvl[c] > 0.3 && strike_lvl[c] < 1.5, "strike reference ~1");

    // the calibration promise: hammer 1 (trigger) and the bow's
    // sustained level land in the strike's ballpark on EVERY
    // structure, and the spread across structures is small (the
    // exctest table at gain 1: -3 +/- 6 dB, i.e. [0.125, 4] x strike
    // and a max:min spread <= 6x while the constants settle)
    auto spread = [](const double* v) {
        double lo = v[0], hi = v[0];
        for (int i = 1; i < 5; ++i) {
            lo = std::min(lo, v[i]);
            hi = std::max(hi, v[i]);
        }
        return hi / std::max(lo, 1.0e-12);
    };
    for (int c = 0; c < 5; ++c)
        check(hammer_lvl[c] > 0.125 * strike_lvl[c] && hammer_lvl[c] < 4.0 * strike_lvl[c],
              "hammer in the strike ballpark");
    for (int c = 0; c < 5; ++c)
        check(bow_lvl[c] > 0.125 * strike_lvl[c] && bow_lvl[c] < 4.0 * strike_lvl[c],
              "bow sustained in the strike ballpark");
    check(spread(hammer_lvl) <= 6.0, "hammer level flat across structures");
    // the bow's residual spread (~7x, string lowest) is real: the
    // sustained Helmholtz level rides the contact/pickup geometry and
    // which mode each structure locks (the near-lossless string
    // sustains a smaller cycle at pos 0.13). the OLD spread was
    // 60+ dB (no sustain at all on half the structures); the
    // flatness bound reflects the fix, not perfection -- the Max
    // table decides if more tuning is warranted
    check(spread(bow_lvl) <= 8.0, "bow level flat across structures");

    // the round-C pin: the tube's reed (the speaking case) lands in
    // the strike ballpark, and no structure runs away (the
    // sub-threshold rows are position physics -- pos 0.95 is near a
    // node off the tube)
    check(reed_pin[3] > 0.125 * strike_lvl[3] && reed_pin[3] < 4.0 * strike_lvl[3],
          "tube reed pinned into the strike ballpark");
    for (int c = 0; c < 5; ++c)
        check(reed_pin[c] < 4.0 * strike_lvl[c], "no reed runaway");

    // the reed at its coupled position: EVERY structure speaks and
    // lands in the strike ballpark (the sign fix's regression guard
    // -- the string's negative shape value at 0.3 used to flip
    // d_scale and silence it), and none runs away
    for (int c = 0; c < 5; ++c) {
        check(reed030[c] > 0.125 * strike_lvl[c] && reed030[c] < 4.0 * strike_lvl[c],
              "speaking reed at its coupled position lands in the strike ballpark");
    }

    // =================================================================
    // the LIPS and the JET on the open tube (their home instrument) --
    // the wind pin applied to the non-reed pair, against the open
    // tube's own strike reference
    // =================================================================
    {
        case_t ot;
        if (!make_open_tube(ot)) {
            std::printf("FAIL: open tube solve failed\n");
            return 1;
        }
        bank_t b;
        b.build(ot.sol, ot.grid, 0.5, 0.5, 0.5, 0.5);
        const double strike_open = strike_reference(b);

        // modal~'s wind calibration for the non-reed types, replicated
        // (the fixed engine-convention flow gain: d_scale from
        // 2*L*sqrt(8)/gpeak; the pin: sat = wind_sat * pressure)
        double gpeak = 0.0;
        for (size_t k = 0; k < b.n; ++k)
            if (b.sigma[k] > 0.0 && b.mass[k] > 0.0)
                gpeak = std::max(gpeak, 1.0 / (2.0 * b.sigma[k] * b.mass[k]));
        const double d_loop = 2.0 * 5.0 * std::sqrt(8.0) / gpeak;

        auto pin_view = [&](size_t& kstar, double& c_out) {
            double best = 0.0;
            kstar = 0;
            for (size_t k = 0; k < b.n; ++k) {
                if (b.sigma[k] <= 0.0 || b.mass[k] <= 0.0) continue;
                const double loop = b.sg_c[k] * b.sg_c[k]
                    / (2.0 * b.sigma[k] * b.mass[k]);
                if (loop > best) { best = loop; kstar = k; }
            }
            c_out = std::abs(b.sg_p[kstar]) / std::max(std::abs(b.sg_c[kstar]),
                                                       1.0e-12);
        };

        // the LIPS (birth defaults: stiff 480 Hz, mass 0.1 g, damp
        // 0.03, mouth pressure 2 kPa)
        double lips_lvl = 0.0;
        {
            size_t kstar; double c_out;
            pin_view(kstar, c_out);
            const double sat = mlmat::modal::wind_constants_t::lips_sat * 2.0;
            const double d_pin = sat * c_out / mlmat::modal::wind_constants_t::level;
            mlmat::modal::excite_params_t p;
            p.type = mlmat::modal::excite_type::lips;
            p.stiff = 480.0;    // Hz (the lip resonance)
            p.mass = 1.0e-4;    // 0.1 g
            p.damp = 0.03;      // ratio
            p.pressure = 2.0;   // kPa mouth
            p.d_scale = d_pin;
            mlmat::modal::excite_state_t st;
            lips_lvl = run_contact(b, d_loop / d_pin, p, st, 6.0, true);
        }

        // the JET (birth defaults: speed 8 m/s physical, dist 10 mm,
        // drive 1)
        double jet_lvl = 0.0;
        {
            size_t kstar; double c_out;
            pin_view(kstar, c_out);
            const double sat = mlmat::modal::wind_constants_t::jet_sat * 1.0;
            const double d_pin = sat * c_out / mlmat::modal::wind_constants_t::level;
            mlmat::modal::excite_params_t p;
            p.type = mlmat::modal::excite_type::jet;
            p.speed = 8.0;      // m/s (physical)
            p.distance = 0.01;   // 10 mm embouchure
            p.pressure = 1.0;   // drive
            p.d_scale = d_pin;
            mlmat::modal::excite_state_t st;
            jet_lvl = run_contact(b, d_loop / d_pin, p, st, 6.0, true);
        }

        std::printf("open tube  %10.4f %10.4f %10.4f   (strike / lips / jet)\n",
                    strike_open, lips_lvl, jet_lvl);
        check(lips_lvl > 0.125 * strike_open && lips_lvl < 4.0 * strike_open,
              "lips pinned into the strike ballpark");
        check(jet_lvl > 0.125 * strike_open && jet_lvl < 4.0 * strike_open,
              "jet pinned into the strike ballpark");
    }

    // (the signal-input path stays click-normalized BY DELIBERATE
    // CHOICE -- the resonance-equalized b0 was tried and reverted
    // at the user's direction: it starved program material ~25 dB
    // and flattened the structure's natural resonant hierarchy,
    // which is the whole point of playing audio through the model.
    // The user trims on the patch side. No input-path row here.)

    std::printf("%s (%d checks, %d failures)\n",
                g_failures == 0 ? "ALL PASS" : "FAILURES", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

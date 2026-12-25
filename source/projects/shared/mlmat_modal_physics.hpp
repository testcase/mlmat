/// @file
/// The shared modal-physics core behind mlmat.modal_decompose and the
/// modal regression tests: FEM assembly for flexural beams (free-free
/// "bar" and fixed-free cantilever "beam"), fixed rectangular
/// membranes, and the 1D string (transverse, under tension) and rod
/// (longitudinal, free-free), plus the modal solve (Cholesky
/// reduction + symmetric eigensolve). Pure armadillo, no min-api --
/// so the test harness can grade the numerics against the
/// closed-form solutions.
///
/// The closed forms used by tests/modal:
///   beam (Euler-Bernoulli, free-free / fixed-free): the characteristic
///     equation cosh(beta)cos(beta) = +/-1; omega = beta^2/L^2 sqrt(EI/(rho A))
///   membrane (fixed rectangle, finite-difference discrete system):
///     omega_mn^2 = (T/mu) [4 sin^2(m pi / (2(nx+1))) / dx^2 + same for y]
///     (the exact eigenvalues OF THE DISCRETE system; converging to the
///     continuum pi sqrt(T/mu) sqrt((m/W)^2+(n/H)^2) as the grid refines)
///   string (transverse, fixed ends, exact chain spectrum):
///     omega_n^2 = (T/mu) 4 sin^2(n pi / (2(N+1))) / dx^2
///   rod (longitudinal, free-free chain):
///     omega_n^2 = 4 (k/m) sin^2(n pi / (2(N+1)))
///   tube (air column; open-open and stopped, exact chain spectra):
///     omega_n^2 = c^2 4 sin^2(n pi/(2(N+1)))/dx^2, stopped
///     omega_n^2 = c^2 4 sin^2((2n-1) pi/(2(2N+1)))/dx^2
///   plate (simply-supported Kirchhoff; the discrete biharmonic is
///     exactly the square of the Dirichlet Laplacian):
///     omega_mn^2 = D lambda_mn^2 / (rho h), lambda_mn the exact
///     5-point Laplacian eigenvalues
///
/// @license    Use of this source code is governed by the MIT License found in the License.md file.

#pragma once

#include <armadillo>
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace mlmat {
namespace modal {
/// parameters of a 1D flexural structure (Euler-Bernoulli beam)
struct beam_params_t {
    size_t elements = 32;   ///< number of beam elements
    double length = 0.6;    ///< m
    double youngs = 2.0e11; ///< Young's modulus, Pa
    double density = 7850.; ///< kg / m^3
    double area = 1.8e-4;   ///< cross-section area, m^2
    double inertia = 5.4e-10; ///< second moment of area, m^4
    bool free_free = true;  ///< true: free-free (bar); false: fixed-free (cantilever)
};

/// parameters of a rectangular membrane, fixed on all edges
struct membrane_params_t {
    size_t nx = 12;          ///< interior nodes along x
    size_t ny = 8;           ///< interior nodes along y
    double width = 0.5;      ///< m
    double height = 0.3;     ///< m
    double tension = 500.;   ///< N / m
    double density = 0.2;    ///< mass per area, kg / m^2
};

/// parameters of a 1D string under tension (fixed at both ends);
/// nonzero youngs*inertia adds bending stiffness (the stiff-string /
/// cable model, simply-supported ends)
struct string_params_t {
    size_t nodes = 32;       ///< interior FD nodes
    double length = 0.65;    ///< m
    double tension = 80.0;   ///< N
    double density = 7850.;  ///< wire material, kg / m^3
    double area = 5.0e-8;    ///< wire cross-section, m^2 (mu = rho * A)
    double youngs = 0.0;     ///< Pa (bending stiffness; 0 = ideal)
    double inertia = 0.0;   ///< m^4 (bending stiffness; 0 = ideal)
};

/// parameters of a free-free rod (1D longitudinal waves)
struct rod_params_t {
    size_t springs = 32;     ///< number of FD elements
    double length = 0.6;     ///< m
    double youngs = 2.0e11;  ///< Young's modulus, Pa
    double density = 7850.;  ///< kg / m^3
    double area = 1.8e-4;    ///< cross-section, m^2
};

struct tube_params_t {
    size_t nodes = 32;          ///< interior FD nodes
    double length = 0.5;         ///< m, physical length
    double radius = 0.01;        ///< m, inner radius (end correction)
    double temperature = 20.0;  ///< degrees Celsius (c = 331.3 + 0.606 T)
    bool sealed = false;        ///< one end closed: odd harmonics only
    /// tone holes: (position, openness) pairs, position 0-1 in the
    /// same space as everything else (0 = the open end, 1 = the
    /// sealed/mouthpiece end), openness 0 (closed, no effect) to 1
    /// (the full hole area). a hole is an acoustic shunt to
    /// atmosphere at its grid node -- below its own resonance an
    /// INERTANCE to ground (the standard tone-hole model: p = L_h
    /// U' through the chimney), which in the pressure formulation
    /// adds a grounded spring K(i,i) += open * (a_h^2/r^2) /
    /// (dx * t_eff), t_eff = hole_depth + 1.7 * hole_radius (the
    /// chimney plus both end corrections). the density cancels --
    /// the shunt is pure geometry. a hard vent (shunt >> 2/dx^2)
    /// pins the node: the pipe effectively ends at the hole (one
    /// fully open hole at x_h puts the fundamental near c/(4 x_h),
    /// a stopped pipe of length x_h); realistic hole sizes give a
    /// soft vent -- the pitch sits below the hard-vent value, and
    /// holes past the first open one shade it further (the
    /// cross-fingering of real woodwinds)
    std::vector<std::pair<double, double>> holes;
    double hole_radius = 0.003;   ///< m, the tone holes' radius
    double hole_depth = 0.002;    ///< m, the tone holes' chimney depth
};

/// parameters of a simply-supported rectangular plate (Kirchhoff)
struct plate_params_t {
    size_t nx = 12;             ///< interior nodes along x
    size_t ny = 8;              ///< interior nodes along y
    double width = 0.5;         ///< m
    double height = 0.3;        ///< m
    double thickness = 0.003;   ///< m
    double youngs = 2.0e11;     ///< Pa
    double density = 7850.;     ///< kg / m^3
    double poisson = 0.3;       ///< dimensionless
};

/// parameters of a circular membrane (a drum head), fixed at the rim
struct circular_params_t {
    size_t rings = 24;        ///< interior radial rings
    size_t sectors = 32;     ///< angular sectors
    double radius = 0.2;      ///< m
    double tension = 2000.;  ///< N / m
    double density = 0.25;    ///< kg / m^2 (mass per area)
};

/// a solved modal set: frequencies, decay rates and (unresampled)
/// mode shapes at the structure's degrees of freedom
struct modal_solution_t {
    std::vector<double> freqs;  ///< Hz
    std::vector<double> sigmas; ///< envelope decay rates (sigma = zeta * omega), 1/s
    std::vector<double> masses; ///< modal mass per mode, kg, in the
                                ///< PUBLISHED-shape convention (the
                                ///< shape as output, max-abs 1: its
                                ///< kinetic energy is 1/2 mass
                                ///< qdot^2) -- the physical anchor
                                ///< for force-driving the bank
    arma::mat shapes;           ///< (dof x modes), max-abs normalized
};
    
/// assemble the beam stiffness and mass matrices (Hermite elements,
/// 2 DOF per node: deflection + rotation). for the cantilever the
/// fixed-end DOFs are eliminated.
    inline void build_beam(const beam_params_t& p, arma::mat& K, arma::mat& M) {
        const size_t nodes = p.elements + 1;
        const size_t dofs = 2 * nodes;
        const double Le = p.length / double(p.elements);
        const double EI = p.youngs * p.inertia;
        const double rhoA = p.density * p.area;
        
        // Hermite beam element matrices (any FEM text; the classic 4x4 pair)
        arma::mat Ke = arma::zeros<arma::mat>(4, 4);
        arma::mat Me = arma::zeros<arma::mat>(4, 4);
        const double c3 = EI / (Le * Le * Le);
        Ke(0, 0) = 12 * c3;  Ke(0, 1) = 6 * c3 * Le;   Ke(0, 2) = -12 * c3;  Ke(0, 3) = 6 * c3 * Le;
        Ke(1, 0) = 6 * c3 * Le; Ke(1, 1) = 4 * c3 * Le * Le; Ke(1, 2) = -6 * c3 * Le; Ke(1, 3) = 2 * c3 * Le * Le;
        Ke(2, 0) = -12 * c3; Ke(2, 1) = -6 * c3 * Le;  Ke(2, 2) = 12 * c3;   Ke(2, 3) = -6 * c3 * Le;
        Ke(3, 0) = 6 * c3 * Le; Ke(3, 1) = 2 * c3 * Le * Le; Ke(3, 2) = -6 * c3 * Le; Ke(3, 3) = 4 * c3 * Le * Le;

        const double m3 = rhoA * Le / 420.;
        Me(0, 0) = 156 * m3;  Me(0, 1) = 22 * m3 * Le;  Me(0, 2) = 54 * m3;   Me(0, 3) = -13 * m3 * Le;
        Me(1, 0) = 22 * m3 * Le; Me(1, 1) = 4 * m3 * Le * Le; Me(1, 2) = 13 * m3 * Le; Me(1, 3) = -3 * m3 * Le * Le;
        Me(2, 0) = 54 * m3;   Me(2, 1) = 13 * m3 * Le;  Me(2, 2) = 156 * m3;  Me(2, 3) = -22 * m3 * Le;
        Me(3, 0) = -13 * m3 * Le; Me(3, 1) = -3 * m3 * Le * Le; Me(3, 2) = -22 * m3 * Le; Me(3, 3) = 4 * m3 * Le * Le;

        size_t ndofs = dofs;
        if (!p.free_free)
            ndofs = dofs - 2; // fixed end (DOFs 0 and 1) eliminated
        
        K = arma::zeros<arma::mat>(ndofs, ndofs);
        M = arma::zeros<arma::mat>(ndofs, ndofs);
        
        for (size_t e = 0; e < p.elements; ++e) {
            const size_t doff[4] = { 2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3 };
            for (size_t a = 0; a < 4; ++a) {
                for (size_t b = 0; b < 4; ++b) {
                    const size_t ia = doff[a];
                    const size_t ib = doff[b];
                    if (!p.free_free) {
                        if (ia < 2 || ib < 2)
                            continue;
                    }
                    const size_t row = p.free_free ? ia : ia - 2;
                    const size_t col = p.free_free ? ib : ib - 2;
                    K(row, col) += Ke(a, b);
                    M(row, col) += Me(a, b);
                }
            }
        }
    }

/// assemble the fixed rectangular membrane (5-point Laplacian via edge
/// stiffnesses, consistent diagonal mass)
    inline void build_membrane(const membrane_params_t& p, arma::mat& K, arma::mat& M) {
        const size_t n = p.nx * p.ny;
        const double dx = p.width / double(p.nx + 1);
        const double dy = p.height / double(p.ny + 1);
        const double kx = p.tension * dy / dx; // horizontal edge stiffness
        const double ky = p.tension * dx / dy; // vertical edge stiffness
        const double mass = p.density * dx * dy;
        
        K = arma::zeros<arma::mat>(n, n);
        M = mass * arma::eye<arma::mat>(n, n);
        
        auto idx = [&](size_t i, size_t j) { return i * p.ny + j; };
        for (size_t i = 0; i < p.nx; ++i) {
            for (size_t j = 0; j < p.ny; ++j) {
                const size_t c = idx(i, j);
                
                // Dirichlet boundaries: every interior node is tied to its
                // four neighbors INCLUDING the fixed edges, so the
                // diagonal is 2 kx + 2 ky everywhere (the fixed-edge
                // springs contribute their full stiffness to the diagonal
                // with no off-diagonal -- omitting them turns K into a
                // graph Laplacian: singular, with a zero mode and a
                // free-boundary spectrum)
                if (i == 0)
                    K(c, c) += kx;               // left fixed edge
                if (i == p.nx - 1)
                    K(c, c) += kx;               // right fixed edge
                if (j == 0)
                    K(c, c) += ky;               // bottom fixed edge
                if (j == p.ny - 1)
                    K(c, c) += ky;               // top fixed edge
                
                // interior edges: [[k, -k], [-k, k]]
                if (i > 0) {
                    K(c, c) += kx;
                    K(c, idx(i - 1, j)) -= kx;
                    K(idx(i - 1, j), c) -= kx;
                    K(idx(i - 1, j), idx(i - 1, j)) += kx;
                }
                if (j > 0) {
                    K(c, c) += ky;
                    K(c, idx(i, j - 1)) -= ky;
                    K(idx(i, j - 1), c) -= ky;
                    K(idx(i, j - 1), idx(i, j - 1)) += ky;
                }
            }
        }
    }
    

/// assemble the fixed-end string (1D wave equation), optionally
/// with bending stiffness (the stiff-string / cable model). the
/// tension term is the tridiagonal second difference; for fixed
/// ends the discrete biharmonic is exactly its square, so the
/// stiffness term is EI/dx^3 * A^2 (simply-supported ends: w = 0
/// and w'' = 0). the pure-tension spectrum has the exact closed
/// form omega_n^2 = (T/mu) 4 sin^2(n pi/(2(N+1))) / dx^2; with
/// stiffness, omega_n^2 = T a_n/(mu dx^2) + EI a_n^2/(mu dx^4)
/// with a_n the same 4 sin^2 -- converging to the stiff-string
/// continuum omega_n^2 = (T/mu)(n pi/L)^2 + (EI/mu)(n pi/L)^4.
    inline void build_string(const string_params_t& p, arma::mat& K, arma::mat& M) {
        const size_t n = p.nodes;
        const double dx = p.length / double(n + 1);
        const double mu = p.density * p.area;   // kg / m
        const double EI = p.youngs * p.inertia; // 0 = the ideal string
        const double m = mu * dx;
        
        // dimensionless second difference A with exact eigenvalues
        // a_n = 4 sin^2(n pi/(2(N+1)))
        arma::mat A = arma::zeros<arma::mat>(n, n);
        for (size_t i = 0; i < n; ++i) {
            A(i, i) = 2.0;
            if (i > 0) {
                A(i, i - 1) = -1.0;
                A(i - 1, i) = -1.0;
            }
        }
        K = (p.tension / dx) * A;
        if (EI > 0.0)
            K += (EI / (dx * dx * dx)) * (A * A);
        M = m * arma::eye<arma::mat>(n, n);
    }
    
/// assemble the free-free rod (1D longitudinal waves) as an exact
/// mass-spring chain: N springs of EA/dx, N+1 equal masses totalling
/// rho A L. the discrete spectrum has the exact closed form
/// omega_n^2 = 4 (k/m) sin^2(n pi / (2(N+1))), n = 1..N, plus one
/// rigid mode (uniform translation) that solve_modal filters;
/// converging to the continuum omega_n = n pi/L sqrt(E/rho).
    inline void build_rod(const rod_params_t& p, arma::mat& K, arma::mat& M) {
        const size_t n = p.springs + 1;   // masses
        const double dx = p.length / double(p.springs);
        const double k = p.youngs * p.area / dx;
        const double m = p.density * p.area * p.length / double(n);   // exact total mass
        
        K = arma::zeros<arma::mat>(n, n);
        M = m * arma::eye<arma::mat>(n, n);
        for (size_t i = 0; i < p.springs; ++i) {
            K(i, i) += k;
            K(i + 1, i + 1) += k;
            K(i, i + 1) -= k;
            K(i + 1, i) -= k;
        }
    }

/// parameters of an air column (tube; open at both ends, or a
/// stopped pipe with one sealed end)
    
/// assemble the air column of a tube (pressure formulation: an open
/// end is a pressure node, a sealed end reflects). the effective
/// length includes the open-end correction (+0.6 r per open end).
/// exact discrete spectra: open-open omega_n^2 = c^2 4 sin^2(n pi /
/// (2(N+1)))/dx^2 (harmonic), stopped omega_n^2 = c^2 4 sin^2((2n-1)
/// pi / (2(2N+1)))/dx^2 (odd harmonics only).
/// the tone holes' node mapping: (grid node, shunt stiffness) per
/// hole with open > 0 -- shared by build_tube's shunt application
/// and hole_loss_sigmas, so the two can never diverge. the shunt
/// is the hole's inertance turned inside out (see tube_params_t):
/// open * (a_h^2/r^2) / (dx * t_eff)
    inline std::vector<std::pair<arma::uword, double>> tube_hole_shunts(
        const tube_params_t& p) {
        std::vector<std::pair<arma::uword, double>> out;
        if (p.holes.empty() || p.hole_radius <= 0.0 || p.radius <= 0.0)
            return out;
        const size_t n = p.nodes;
        const double leff = p.length + 0.6 * p.radius * (p.sealed ? 1.0 : 2.0);
        const double dx = p.sealed ? leff / double(n + 0.5) : leff / double(n + 1);
        const double t_eff = std::max(p.hole_depth + 1.7 * p.hole_radius, 1e-9);
        const double area_ratio =
            (p.hole_radius * p.hole_radius) / (p.radius * p.radius);
        const double denom = dx * t_eff;
        const double span = p.sealed ? double(n + 0.5) : double(n + 1);
        for (const auto& hole : p.holes) {
            double open = std::min(hole.second, 1.0);
            if (open <= 0.0)
                continue;
            long i = std::lround(hole.first * span) - 1;
            if (i < 0)
                i = 0;
            if (i >= long(n))
                i = long(n) - 1;
            out.push_back({ static_cast<arma::uword>(i),
                            open * area_ratio / denom });
        }
        return out;
    }
    
/// the tone holes' DISSIPATION: an open hole's acoustic impedance
/// is Z_h = R_h + i omega L_h -- the inertance L_h is the shunt
/// build_tube adds; the resistance R_h is the chimney's
/// thermo-viscous boundary-layer loss, and it is a FIRST-ORDER
/// term (Benade: the open-hole lattice dominates a woodwind's
/// low-register damping). the loss angle delta = R/(omega L)
/// = (1 + (gamma-1)/sqrt(Pr)) * sqrt(2 mu/(rho omega)) / a_h --
/// the oscillatory wall shear tau = sqrt(mu rho omega / 2) * u,
/// through the same t_eff as the inertance (the wall and entry
/// losses trade against the end corrections; the multiplier
/// covers the rest). for air at 20 C, a 3 mm chimney and 142 Hz
/// it is ~9 percent, scaling as 1/(a sqrt(f)).
///
/// the modal consequence is EXACT for the solved system: the
/// fraction of mode k's strain energy stored in hole i's shunt is
///   f_ki = S_i * shape_k(x_i)^2 / (M_k omega_k^2)
/// (the solved modes carry the big perturbation; no first-order
/// approximation), and a damped spring with loss angle delta
/// contributes
///   sigma_k += 0.5 * delta_i(omega_k) * f_ki * omega_k.
///
/// the geometry is self-consistent: an open TONE hole sits near
/// the fundamental's pressure node (f ~ small -- fingerings keep
/// their fundamentals) while damping the higher modes that have
/// antinodes there (the open-hole-lattice cutoff of real
/// woodwinds); a REGISTER-position hole sits at the fundamental's
/// antinode and the twelfth's node -- its loss kills the
/// fundamental and spares the twelfth, the register key emerging
/// from the solve itself. loss_scale multiplies the
/// boundary-layer estimate (1 = clean machined holes; raise it
/// for dirty/leaky ones)
    inline void hole_loss_sigmas(const tube_params_t& p, modal_solution_t& sol,
                                 double loss_scale = 1.0) {
        const auto shunts = tube_hole_shunts(p);
        if (shunts.empty() || loss_scale <= 0.0)
            return;
        // air at the tube's temperature (the same convention as
        // c = 331.3 + 0.606 T): dynamic viscosity by Sutherland's law,
        // density by the ideal gas at 1 atm
        const double tkel = p.temperature + 273.15;
        const double mu = 1.716e-5 * std::pow(tkel / 273.15, 1.5)
            * (273.15 + 110.4) / (tkel + 110.4);
        const double rho = 1.293 * (273.15 / tkel);
        const double thermal = 1.0 + (1.4 - 1.0) / std::sqrt(0.71);
        // the dissipation lives on the chimney's PHYSICAL walls
        // (t_wall = hole_depth); the inertance carries the end
        // corrections (t_eff) -- they are lossless mass, so the loss
        // angle scales by t_wall/t_eff (~0.28 for the default hole).
        // the entry/exit and vortex losses of real holes sit beyond
        // the linear model -- loss_scale covers them
        const double t_eff = std::max(p.hole_depth + 1.7 * p.hole_radius, 1e-9);
        const double wall_frac = p.hole_depth <= 0.0
            ? 0.0
            : std::min(1.0, p.hole_depth / t_eff);
        for (size_t k = 0; k < sol.freqs.size(); ++k) {
            if (sol.freqs[k] <= 0.0 || k >= sol.masses.size() || k >= sol.sigmas.size()
                || sol.masses[k] <= 0.0)
                continue;
            const double om = 2.0 * M_PI * sol.freqs[k];
            const double delta = loss_scale * thermal * wall_frac
                * std::sqrt(2.0 * mu / (rho * om)) / p.hole_radius;
            for (const auto& sh : shunts) {
                const double sg = sol.shapes(sh.first, k);
                const double f = sh.second * sg * sg / (sol.masses[k] * om * om);
                if (f > 0.0 && f < 10.0)
                    sol.sigmas[k] += 0.5 * delta * f * om;
            }
        }
    }
    
/// assemble the air column of a tube (pressure formulation: an open
/// end is a pressure node, a sealed end reflects). the effective
/// length includes the open-end correction (+0.6 r per open end).
/// exact discrete spectra: open-open omega_n^2 = c^2 4 sin^2(n pi /
/// (2(N+1)))/dx^2 (harmonic), stopped omega_n^2 = c^2 4 sin^2((2n-1)
/// pi / (2(2N+1)))/dx^2 (odd harmonics only).
    inline void build_tube(const tube_params_t& p, arma::mat& K, arma::mat& M) {
        const size_t n = p.nodes;
        const double c = 331.3 + 0.606 * p.temperature;
        
        K = arma::zeros<arma::mat>(n, n);
        M = arma::zeros<arma::mat>(n, n);
        const double leff = p.length + 0.6 * p.radius * (p.sealed ? 1.0 : 2.0);
        const double dx = p.sealed ? leff / double(n + 0.5) : leff / double(n + 1);
        const double kk = 1.0 / (dx * dx);
        for (size_t i = 0; i < n; ++i) {
            // the sealed end's node carries a Neumann ghost (half the
            // diagonal); every other node sees the open-end Dirichlet
            K(i, i) = (p.sealed && i == n - 1) ? kk : 2.0 * kk;
            M(i, i) = 1.0 / (c * c);
            if (i > 0) {
                K(i, i - 1) -= kk;
                K(i - 1, i) -= kk;
            }
        }
        
        // the tone holes: grounded springs at their nodes (the shared
        // mapping -- hole_loss_sigmas reads the same shunts)
        for (const auto& sh : tube_hole_shunts(p))
            K(sh.first, sh.first) += sh.second;
    }
    
/// assemble the simply-supported rectangular plate (Kirchhoff). for
/// simply-supported edges (w = 0 AND laplacian(w) = 0 on the
/// boundary) the discrete biharmonic is EXACTLY the square of the
/// Dirichlet 5-point Laplacian, so K = D L^2 with the exact discrete
/// spectrum omega_mn^2 = D lambda_mn^2 / (rho h), lambda_mn the exact
/// Laplacian eigenvalues -- converging to the Navier continuum
/// omega_mn = pi^2 sqrt(D/(rho h)) ((m/W)^2 + (n/H)^2). free edges
/// are NOT modeled (they are the research-literature hard case).
    inline void build_plate(const plate_params_t& p, arma::mat& K, arma::mat& M) {
        const size_t n = p.nx * p.ny;
        const double dx = p.width / double(p.nx + 1);
        const double dy = p.height / double(p.ny + 1);
        const double D = p.youngs * std::pow(p.thickness, 3)
            / (12.0 * (1.0 - p.poisson * p.poisson));
        
        arma::mat L = arma::zeros<arma::mat>(n, n);
        auto idx = [&](size_t i, size_t j) { return i * p.ny + j; };
        for (size_t i = 0; i < p.nx; ++i) {
            for (size_t j = 0; j < p.ny; ++j) {
                const size_t c = idx(i, j);
                L(c, c) += 2.0 / (dx * dx) + 2.0 / (dy * dy);
                if (i > 0) {
                    L(c, idx(i - 1, j)) -= 1.0 / (dx * dx);
                    L(idx(i - 1, j), c) -= 1.0 / (dx * dx);
                }
                if (j > 0) {
                    L(c, idx(i, j - 1)) -= 1.0 / (dy * dy);
                    L(idx(i, j - 1), c) -= 1.0 / (dy * dy);
                }
            }
        }
        // BOTH matrices carry the cell area dx*dy: the frequencies are
        // unchanged (the areas cancel in K/M -- the pure-FD form
        // K = D L^2, M = rho h I gives the same spectrum), but the modal
        // masses come out in PHYSICAL kg instead of per-area units.
        // this was the 721-kg trap: with M = rho h I the published modal
        // mass is rho h * sum(v^2) -- exactly 1/(dx dy) = 780x too heavy
        // for the default grid -- which silently broke every physical
        // force calculation on plates (a bowed plate could never
        // sustain; found while measuring the bowed-plate patch defaults)
        const double cell = dx * dy;
        K = D * cell * L * L;
        M = (p.density * p.thickness * cell) * arma::eye<arma::mat>(n, n);
    }
    
    
/// assemble the circular membrane on a polar grid: rings x sectors
/// plus the center node, fixed rim (Dirichlet at r = R). assembled
/// as the symmetric finite-volume Laplacian -- the face fluxes
/// between cells (the naive node stencil is NOT symmetric at the
/// origin, and the eigensolve requires symmetric K). the discrete
/// spectrum has no closed form; it converges to the Bessel
/// continuum f_mn = beta_mn sqrt(T/mu) / (2 pi R), with the +/-m
/// angular modes forming exactly degenerate pairs in the discrete
/// problem (the theta direction is uniform).
    inline void build_circular(const circular_params_t& p, arma::mat& K, arma::mat& M) {
        const size_t nr = p.rings, ns = p.sectors;
        const size_t n = 1 + nr * ns;    // center + ring nodes
        const double dr = p.radius / double(nr + 1);
        const double dth = 2.0 * M_PI / double(ns);
        
        K = arma::zeros<arma::mat>(n, n);
        M = arma::zeros<arma::mat>(n, n);
        
        auto idx = [&](size_t ring, size_t j) { return 1 + (ring - 1) * ns + j; };
        
        // lumped cell masses: the center cell is a disk of radius dr/2;
        // each ring cell is its annulus sector (mu times area)
        M(0, 0) = p.density * M_PI * (dr / 2.0) * (dr / 2.0);
        
        // symmetric finite-volume couplings (per cell face): radial
        // faces carry T * r_half * dtheta / dr, angular faces
        // T * dr / (r * dtheta). the center couples to every ring-1
        // sector with T * (dr/2) * dtheta / dr. NOTE the positive
        // sign convention: diagonal += face sums, off-diagonal -=
        // couplings (the first assembly used the Laplacian convention
        // and came out negative-definite -- every mode fell to the
        // rigid filter)
        const double c_center = p.tension * dth / 2.0;
        
        for (size_t i = 1; i <= nr; ++i) {
            const double r = double(i) * dr;
            const double c_out = p.tension * (r + dr / 2.0) * dth / dr;
            const double c_in = (i == 1) ? c_center : p.tension * (r - dr / 2.0) * dth / dr;
            const double c_ang = p.tension * dr / (r * dth);
            for (size_t j = 0; j < ns; ++j) {
                const size_t c = idx(i, j);
                M(c, c) = p.density * r * dr * dth;
                
                // the diagonal carries the full face sum: for the outer
                // ring that includes the flux to the FIXED rim (whose
                // displacement is zero, so it appears on the diagonal
                // only -- this is what makes the pencil positive
                // definite)
                K(c, c) += (c_out + c_in + 2.0 * c_ang);
                if (i == 1) {
                    K(c, 0) -= c_center;
                    K(0, c) -= c_center;
                }
                if (i < nr) {
                    K(c, idx(i + 1, j)) -= c_out;
                    K(idx(i + 1, j), c) -= c_out;
                }
                // one angular direction per pass: the neighbor's pass
                // adds the mirrored entry (with wraparound), so each
                // pair is added exactly once
                const size_t jn = (j == ns - 1 ? 0 : j + 1);
            K(c, idx(i, jn)) -= c_ang;
            K(idx(i, jn), c) -= c_ang;
            }
        }
        // the center's diagonal: the sum of its couplings (= T * pi)
        K(0, 0) = c_center * double(ns);
    }

/// solve the generalized symmetric eigenproblem K phi = omega^2 M phi,
/// apply damping (constant + Rayleigh terms, each Rayleigh attribute
/// reading as the additional ratio at 1 kHz: alpha falls with
/// frequency -- boundary/clamp losses; beta grows with frequency --
/// air and internal losses), normalize shapes, keep the lowest
/// `count` non-rigid modes. returns an error string on failure.
///
/// deflection_step selects the deflection DOFs among the raw
/// eigenvector's rows (0, step, 2*step, ...): 1 for the structures
/// whose every DOF is a deflection (string, rod, tube, membrane,
/// plate, circular), 2 for the Hermite beam (even rows are node
/// deflections, odd rows the rotations, which run beta/L larger --
/// the same rotation inflation the scan renormalization fixes).
/// the modal masses are computed in the PUBLISHED-shape convention:
/// the Cholesky-reduced eigenvectors are mass-normalized (phi^T M
/// phi = 1), so the shape u = phi / s (s = the DEFLECTION-GRID max)
/// carries modal mass 1/s^2 -- u's kinetic energy exactly
/// 1/2 (1/s^2) qdot^2. this is exact for the grid-published
/// structures (membrane, plate, circular); for the chain structures
/// the dense scan's renormalization can exceed the grid max when an
/// antinode falls between nodes (sub-1% at the decompose's default
/// resolution), and for the beam the rotation energy is correctly
/// included through the full-DOF deflation. the mass anchors
/// mlmat.modal~'s physical force input.
    inline std::string solve_modal(const arma::mat& K, const arma::mat& M,
                                   size_t count, double damping_zeta,
                                   double damping_alpha, double damping_beta,
                                   modal_solution_t& out,
                                   size_t deflection_step = 1) {
        if (K.n_rows != K.n_cols || M.n_rows != M.n_cols || K.n_rows != M.n_rows)
            return "internal matrix size mismatch.";
        if (!K.is_symmetric())
            return "stiffness matrix is not symmetric.";
        if (!M.is_sympd())
            return "mass matrix is not symmetric positive definite.";
        
        // Cholesky reduction to a standard symmetric problem:
        //   M = L L^T,  A = L^-1 K L^-T,  A psi = lambda psi,  phi = L^-T psi
        arma::mat L;
        if (!arma::chol(L, M, "lower"))
            return "mass matrix Cholesky failed.";
        
        const arma::mat Y = arma::solve(arma::trimatl(L), K);          // L^-1 K
        const arma::mat A = arma::solve(arma::trimatl(L), Y.t()).t();  // Y L^-T
        
        arma::vec eigval;
        arma::mat eigvec;
        if (!arma::eig_sym(eigval, eigvec, A))
            return "eigensolve failed.";
        
        // physical shapes: phi = L^-T psi
        const arma::mat phi = arma::solve(arma::trimatu(L.t()), eigvec);
        
        // collect the lowest non-rigid modes ascending (free-free
        // structures carry two zero-frequency rigid modes). rigid modes
        // compute to roundoff scale (~ lambda_max * eps_machine * n), so
        // the filter is relative at machine level -- a coarser threshold
        // would eat real low modes on fine meshes, where lambda_max grows
        // like the mesh spacing to the fourth power (observed: 1e-9 *
        // lambda_max swallowed a 9.98 Hz fundamental at 64 elements)
        out.freqs.clear();
        out.sigmas.clear();
        out.masses.clear();
        const double lam_max = (eigval.size() ? eigval.max() : 0.0);
        const double eps = std::max(1e-30, 1e-11 * std::abs(lam_max));
        std::vector<arma::uword> kept;
        for (arma::uword i = 0; i < eigval.n_elem && kept.size() < count; ++i) {
            if (eigval(i) <= eps)
                continue;
            const double omega = std::sqrt(eigval(i));
            const double f = omega / (2.0 * M_PI);
            double zeta = damping_zeta;
            if (damping_alpha != 0.)
                zeta += damping_alpha * (1000. / f);
            if (damping_beta != 0.)
                zeta += damping_beta * (f / 1000.);
            if (zeta > 0.999)
                zeta = 0.999;   // over/critically damped: clamp
            out.freqs.push_back(f);
            out.sigmas.push_back(zeta * omega);
            // modal mass in the published-shape convention: the raw
            // eigenvector is mass-normalized (phi^T M phi = 1), so the
            // deflection-max-normalized shape carries 1 / s_defl^2
            double s_defl = 0.0;
            const size_t step = std::max<size_t>(1, deflection_step);
            for (arma::uword r = 0; r < phi.n_rows; r += step)
                s_defl = std::max(s_defl, std::abs(phi(r, i)));
            out.masses.push_back(s_defl > 0.0 ? 1.0 / (s_defl * s_defl) : 1.0);
            kept.push_back(i);
        }
        if (kept.empty())
            return "no non-rigid modes found.";
        const arma::uvec idx = arma::conv_to<arma::uvec>::from(kept);
        out.shapes = phi.cols(idx);
        
        // max-abs normalize each shape
        for (arma::uword c = 0; c < out.shapes.n_cols; ++c) {
            const double m = arma::abs(out.shapes.col(c)).max();
            if (m > 0.)
                out.shapes.col(c) /= m;
        }
        return {};
    }
    
/// max-abs normalize each column (mode) of a resampled position
/// scan. the eigenproblem normalizes over ALL degrees of freedom --
/// for a Hermite beam those include rotations, which run beta/L
/// larger than the deflections, so without this the deflection scan
/// sits at ~1/8 scale (hit in testing: plucks measured ~60x too
/// quiet). call after resampling, on the deflection scan only.
    inline void normalize_shape_columns(arma::mat& out) {
        for (arma::uword c = 0; c < out.n_cols; ++c) {
            const double m = arma::abs(out.col(c)).max();
            if (m > 0.)
                out.col(c) /= m;
        }
    }
    
/// resample single-dof-per-node 1D shapes (string / rod) onto the
/// normalized position grid with cubic Hermite interpolation and
/// finite-difference tangents. input: (nodes x modes); output:
/// (positions x modes), max-abs normalized per mode.
    inline arma::mat resample_node_shapes(const arma::mat& node_shapes, size_t n_positions) {
        const size_t nodes = node_shapes.n_rows;
        const size_t modes = node_shapes.n_cols;
        
        arma::mat out(n_positions, modes, arma::fill::zeros);
        if (nodes < 2 || n_positions < 2)
            return out;
        
        const double step = 1.0 / double(n_positions - 1);
        const double node_step = 1.0 / double(nodes - 1);
        
        for (size_t p = 0; p < n_positions; ++p) {
            const double x = double(p) * step;
            const double t = x / node_step;
            long i0 = std::min<long>(static_cast<long>(t), static_cast<long>(nodes) - 2);
            long i1 = i0 + 1;
            double f = t - double(i0);
            if (i0 < 0) { i0 = 0; i1 = 1; f = 0.; }
            f = std::max(0., std::min(1., f));
            
            // cubic Hermite tangents from finite differences of samples
            const auto slope = [&](long i) {
                const long a = std::max<long>(i - 1, 0);
                const long b = std::min<long>(i + 1, static_cast<long>(nodes) - 1);
                return arma::conv_to<arma::rowvec>::from(
                    (node_shapes.row(b) - node_shapes.row(a)) / double(b - a));
            };
            const arma::rowvec m0 = slope(i0) * node_step;
            const arma::rowvec m1 = slope(i1) * node_step;
            const arma::rowvec v0 = node_shapes.row(i0);
            const arma::rowvec v1 = node_shapes.row(i1);
            const double f2 = f * f;
            const double f3 = f2 * f;
            out.row(p) = v0 * (2. * f3 - 3. * f2 + 1.)
                + m0 * (f3 - 2. * f2 + f)
                + v1 * (-2. * f3 + 3. * f2)
                + m1 * (f3 - f2);
        }
        
        normalize_shape_columns(out);
        return out;
    }
    
/// resample a circular membrane's polar shapes (the build_circular
/// dof order: center + rings x sectors) onto a rectangular grid
/// covering the bounding square, matching the (x, y) output contract
/// of the rectangular 2D structures. points outside the rim are 0
/// (off the drumhead); the values fade linearly to 0 at the rim.
/// output: (n_x * n_y x modes), row-major x-major cells.
    inline arma::mat resample_circular_shapes(const arma::mat& polar_shapes,
                                              size_t rings, size_t sectors,
                                              size_t n_x, size_t n_y) {
        const size_t modes = polar_shapes.n_cols;
        arma::mat out(n_x * n_y, modes, arma::fill::zeros);
        if (rings < 2 || sectors < 4 || n_x < 2 || n_y < 2)
            return out;
        
        const double dth = 2.0 * M_PI / double(sectors);
        const double rim = double(rings) / double(rings + 1);   // the last ring, rim-normalized
        auto center_row = [&polar_shapes]() { return polar_shapes.row(0); };
        auto ring_row = [&polar_shapes, sectors](size_t ring1, size_t j) {
            return polar_shapes.row(1 + (ring1 - 1) * sectors + j);
        };
        
        for (size_t iy = 0; iy < n_y; ++iy) {
            for (size_t ix = 0; ix < n_x; ++ix) {
                // normalized [0,1] square -> physical [-1,1]; r is in
                // rim units (the rim sits at r = 1)
                const double u = (double(ix) / double(n_x - 1)) * 2.0 - 1.0;
                const double v = (double(iy) / double(n_y - 1)) * 2.0 - 1.0;
                const double r = std::sqrt(u * u + v * v);
                if (r > 1.0)
                    continue;   // outside the drumhead
                
                const double theta = std::atan2(v, u);
                double jf = (theta < 0.0 ? theta + 2.0 * M_PI : theta) / dth;
                size_t j0 = static_cast<size_t>(jf) % sectors;
                size_t j1 = (j0 + 1) % sectors;
                const double fth = jf - std::floor(jf);
                
                arma::rowvec inner = arma::zeros<arma::rowvec>(modes);
                arma::rowvec outer = arma::zeros<arma::rowvec>(modes);
                double fw = 0.0;
                
                if (r >= rim) {
                    // fade linearly from the last ring to the fixed rim
                    inner = ring_row(rings, j0) * (1.0 - fth) + ring_row(rings, j1) * fth;
                    fw = (r - rim) / (1.0 - rim);
                } else if (r <= 0.0) {
                    inner = center_row();
                    fw = 0.0;
                } else {
                    // radial position in ring units: rings at 1, 2, ...
                    // with the center at 0
                    const double rf = r * double(rings + 1);
                    const size_t i0 = static_cast<size_t>(rf);
                    const double fr = rf - double(i0);
                    const size_t ia = (i0 == 0) ? 0 : i0;        // 0 = the center
                    const size_t ib = (ia == 0) ? 1 : ia + 1;
                    auto row_at = [&](size_t ring0) -> arma::rowvec {
                        if (ring0 == 0)
                            return center_row();
                        return ring_row(ring0, j0) * (1.0 - fth) + ring_row(ring0, j1) * fth;
                    };
                    inner = row_at(ia);
                    outer = row_at(ib);
                    fw = fr;
                }
                out.row(iy * n_x + ix) = inner * (1.0 - fw) + outer * fw;
            }
        }
        normalize_shape_columns(out);
        return out;
    }
    
/// resample a beam's deflection DOFs onto a normalized position grid
/// with cubic Hermite interpolation. input: one shape per column
/// (DOF x modes, even rows = node deflections); output: (positions x
/// modes), max-abs normalized per mode.
    inline arma::mat resample_beam_shapes(const arma::mat& dof_shapes, size_t n_positions)
    {
        const size_t nodes = dof_shapes.n_rows / 2;
        const size_t modes = dof_shapes.n_cols;
        
        // deflection values at the nodes, normalized x in [0, 1]
        arma::mat node_shapes(nodes, modes);
        for (size_t r = 0; r < nodes; ++r)
            node_shapes.row(r) = dof_shapes.row(2 * r);
        
        return resample_node_shapes(node_shapes, n_positions);
    }
    
} // namespace modal
} // namespace mlmat

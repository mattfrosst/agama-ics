"""
Triaxial, tilted live dark-matter halo for the disc + halo models of run_AGAMA_model.py.

The halo is a Dehnen (Hernquist for gamma = 1) profile stratified on ellipsoids whose axis
ratios and orientation may vary with radius, e.g. a triaxial inner halo tilted with respect to
the disc (GSE-like; Han et al. 2022, 2023) inside an aligned outer halo:

    rho(x) = rho_Dehnen(m),   m^2 = (p q)^(2/3) [X^2 + Y^2/p^2 + Z^2/q^2],   X = R(r) x
    (p, q, theta)(r) = outer + (inner - outer) w(r),   w(r) = 1 / (1 + (r / r_t)^k)

The (p q)^(2/3) factor keeps the volume inside each ellipsoid equal to that of the sphere of
radius m, so M(<m) is the spherical Dehnen M(r) for any shape. r_t = inf tilts the whole halo.
theta tilts the halo's major axis out of the disc plane (rotation about the halo's intermediate
axis, tilt_axis='y'; Han et al. 2022 geometry) or its intermediate axis (rotation about the
major axis, tilt_axis='x'); phi then sets the azimuth of the halo's major axis in the disc plane.
The model has only point (inversion) symmetry, which is all the method below needs.

Construction (the disc + halo system has no axisymmetry, so the halo cannot be a DF f(J)):
  1. The disc DF is made self-consistent (in run_AGAMA_model.build_model) in the potential of
     the azimuthally averaged halo (static SCM component) + disc. The non-axisymmetric part of
     the halo potential (the m = 2 'seed' and the tilt torque) therefore acts on the disc as a
     perturbation from t = 0 -- the physics being studied.
  2. The halo is a Schwarzschild orbit-superposition model in the full potential
     (full tilted halo Multipole + disc CylSpline): orbits from the halo density with
     Jeans-like velocities, integrated for n_periods orbital periods; non-negative orbit weights
     reproduce the halo density, projected onto hat functions in r times real spherical
     harmonics (even l <= lmax, all m), optionally with a velocity-anisotropy constraint;
     regularised towards equal weights. AGAMA's built-in density Targets require triaxial
     symmetry, and solveOpt needs CVXOPT/GLPK, so both are done here in numpy/scipy.
  3. N-body particles: integer orbit counts by systematic resampling of the weights, positions
     at evenly spaced times along each orbit, then point-mirrored (x, v) -> (-x, -v), which is
     exact for this potential.
"""
import time

import numpy as np
import agama
from scipy.optimize import minimize

TIME_UNIT_GYR = 0.9778  # kpc / (km/s) in Gyr


# --------------------------------------------------------------------------------------------
# halo density
# --------------------------------------------------------------------------------------------
class TiltedHalo:
    def __init__(self, mass, scale_radius, gamma=1.0, p=1.0, q=1.0, tilt=0.0, tilt_axis='y',
                 phi=0.0, p_out=None, q_out=None, tilt_out=0.0, r_tilt=np.inf, sharpness=4.0):
        """Angles in degrees. p = b/a, q = c/a (inner values); *_out = outer values
        (default p_out, q_out = p, q). r_tilt = radius of the inner -> outer transition
        (inf = the whole halo has the inner shape and tilt)."""
        self.M, self.a, self.gamma = float(mass), float(scale_radius), float(gamma)
        self.p_in, self.q_in = float(p), float(q)
        self.p_out = self.p_in if p_out is None else float(p_out)
        self.q_out = self.q_in if q_out is None else float(q_out)
        self.th_in, self.th_out = np.radians(tilt), np.radians(tilt_out)
        if tilt_axis not in ('x', 'y'):
            raise ValueError("tilt_axis must be 'x' or 'y'")
        self.tilt_axis, self.phi = tilt_axis, np.radians(phi)
        self.r_t, self.k = float(r_tilt), float(sharpness)
        for v in (self.p_in, self.q_in, self.p_out, self.q_out):
            if not 0 < v <= 1:
                raise ValueError('axis ratios must be in (0, 1]')
        self.density_obj = agama.Density(self.density, symmetry='r')

    def summary(self):
        s = ('Dehnen gamma=%g, M=%.4g Msun, a=%.4g kpc; inner p=%.3g q=%.3g tilt=%.1f deg about the '
             'halo %s axis, major-axis azimuth %.1f deg' %
             (self.gamma, self.M, self.a, self.p_in, self.q_in, np.degrees(self.th_in),
              'intermediate (y)' if self.tilt_axis == 'y' else 'major (x)', np.degrees(self.phi)))
        if np.isfinite(self.r_t):
            s += '; outer p=%.3g q=%.3g tilt=%.1f deg, transition r_t=%.3g kpc (k=%g)' % (
                self.p_out, self.q_out, np.degrees(self.th_out), self.r_t, self.k)
        else:
            s += '; whole halo'
        return s

    @property
    def is_spherical(self):
        return self.p_in == self.q_in == self.p_out == self.q_out == 1

    def weight(self, r):
        if not np.isfinite(self.r_t):
            return np.ones_like(r)
        return 1.0 / (1.0 + (r / self.r_t) ** self.k)

    def shape_at(self, r):
        """(p, q, theta[rad]) at spherical radius r."""
        w = self.weight(np.asarray(r, dtype=float))
        return (self.p_out + (self.p_in - self.p_out) * w, self.q_out + (self.q_in - self.q_out) * w,
                self.th_out + (self.th_in - self.th_out) * w)

    def to_halo_frame(self, x):
        """Coordinates along the local halo principal axes (X major, Y intermediate, Z minor)."""
        x = np.atleast_2d(x)
        r = np.sqrt(np.sum(x ** 2, axis=1))
        p, q, th = self.shape_at(r)
        cf, sf = np.cos(self.phi), np.sin(self.phi)
        x0 = cf * x[:, 0] + sf * x[:, 1]   # rotate by -phi about the disc z axis
        y0 = -sf * x[:, 0] + cf * x[:, 1]
        z0 = x[:, 2]
        c, s = np.cos(th), np.sin(th)
        if self.tilt_axis == 'y':  # major axis e1 = (c, 0, s), minor e3 = (-s, 0, c)
            X, Y, Z = c * x0 + s * z0, y0, -s * x0 + c * z0
        else:                      # intermediate e2 = (0, c, s), minor e3 = (0, -s, c)
            X, Y, Z = x0, c * y0 + s * z0, -s * y0 + c * z0
        return X, Y, Z, p, q

    def axes(self, r=0.0):
        """Unit vectors of the local halo principal axes (major, intermediate, minor) at radius r,
        in disc coordinates (columns of the returned 3x3 matrix)."""
        th = float(self.shape_at(r)[2])
        c, s = np.cos(th), np.sin(th)
        if self.tilt_axis == 'y':
            e = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T
        else:
            e = np.array([[1, 0, 0], [0, c, s], [0, -s, c]]).T
        cf, sf = np.cos(self.phi), np.sin(self.phi)
        Rz = np.array([[cf, -sf, 0], [sf, cf, 0], [0, 0, 1]])  # rotate by +phi about the disc axis
        return Rz.dot(e)

    def ellipsoidal_radius(self, x):
        """m(x): the density is the spherical Dehnen profile evaluated at m, and the ellipsoid m
        encloses the same volume (and mass) as the sphere r = m."""
        with np.errstate(over='ignore', invalid='ignore'):
            X, Y, Z, p, q = self.to_halo_frame(x)
            return np.sqrt((p * q) ** (2. / 3) * (X ** 2 + (Y / p) ** 2 + (Z / q) ** 2))

    def spherical_profile(self):
        """The spherical Dehnen density with the same M(<m)."""
        return agama.Density(type='Dehnen', mass=self.M, scaleRadius=self.a, gamma=self.gamma)

    def density(self, x):
        with np.errstate(over='ignore', invalid='ignore'):  # AGAMA probes radii up to ~1e30
            m = np.maximum(self.ellipsoidal_radius(x), 1e-6 * self.a)
            g = self.gamma
            rho = (3 - g) * self.M / (4 * np.pi) * self.a / (m ** g * (m + self.a) ** (4 - g))
        return np.where(np.isfinite(rho), rho, 0.0)

    def radius_enclosing(self, frac):
        """Radius containing a fraction frac of the mass (Dehnen: M(<r)/M = (r/(r+a))^(3-gamma))."""
        y = frac ** (1. / (3 - self.gamma))
        return self.a * y / (1 - y)

    def potential(self, lmax=8, rmin=0.01, rmax=5000., gridsize=60):
        """Multipole potential of the full (point-symmetric) halo."""
        sym = 's' if (self.is_spherical) else 'r'
        return agama.Potential(type='Multipole', density=self.density_obj, lmax=lmax, mmax=lmax,
                               symmetry=sym, rmin=rmin, rmax=rmax, gridSizeR=gridsize)

    def axisymmetric_density(self, lmax=8, nphi=48, rmin=0.01, rmax=5000., gridsize=60):
        """Azimuthal average of the halo density about the disc axis (as a Multipole expansion),
        used as the static halo component of the disc's self-consistent model."""
        ang = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi

        def rho_avg(x):
            x = np.atleast_2d(x)
            R = np.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2)
            pts = np.column_stack((np.outer(R, np.cos(ang)).ravel(), np.outer(R, np.sin(ang)).ravel(),
                                   np.repeat(x[:, 2], nphi)))
            return self.density(pts).reshape(len(x), nphi).mean(axis=1)

        return agama.Potential(type='Multipole', density=agama.Density(rho_avg, symmetry='a'),
                               lmax=lmax, symmetry='a', rmin=rmin, rmax=rmax, gridSizeR=gridsize)


# --------------------------------------------------------------------------------------------
# Schwarzschild target: hat functions in r x real spherical harmonics (even l, all m)
# --------------------------------------------------------------------------------------------
class SphHarmTarget:
    def __init__(self, gridr, lmax=6, beta=0.0):
        self.gridr = np.asarray(gridr, dtype=float)
        if self.gridr[0] != 0:
            self.gridr = np.r_[0.0, self.gridr]
        self.nr = len(self.gridr)
        self.lmax = int(lmax) - int(lmax) % 2
        # (l, m, part): part 0 = cos (m >= 0), 1 = sin (m > 0)
        self.terms = [(l, m, c) for l in range(0, self.lmax + 1, 2) for m in range(l + 1)
                      for c in ((0,) if m == 0 else (0, 1))]
        self.nY = len(self.terms)
        self.beta = float(beta)

    def __len__(self):
        return self.nr * self.nY

    def harmonics(self, xyz):
        """Real orthonormal spherical harmonics Y[npts, nY] of the direction of xyz."""
        r = np.sqrt(np.sum(xyz ** 2, axis=1))
        r = np.where(r > 0, r, 1.0)
        ct = xyz[:, 2] / r
        e = (xyz[:, 0] + 1j * xyz[:, 1]) / r  # sin(theta) e^{i phi}
        L = self.lmax
        Y = np.empty((len(xyz), self.nY))
        col = {t: i for i, t in enumerate(self.terms)}
        em = np.ones(len(xyz), dtype=complex)  # sin^m(theta) e^{i m phi}
        pmm = np.full(len(xyz), np.sqrt(1 / (4 * np.pi)))
        for m in range(L + 1):
            if m > 0:
                em = em * e
                pmm = pmm * (-np.sqrt((2 * m + 1) / (2. * m)))  # Pbar_m^m / sin^m(theta)
            # upward recursion in l for fixed m (all without the sin^m factor)
            plm2, plm1 = None, pmm
            for l in range(m, L + 1):
                if l == m:
                    pl = pmm
                elif l == m + 1:
                    pl = ct * np.sqrt(2 * m + 3) * pmm
                else:
                    a = np.sqrt((4. * l * l - 1) / (l * l - m * m))
                    b = np.sqrt(((l - 1.) ** 2 - m * m) / (4. * (l - 1) ** 2 - 1))
                    pl = a * (ct * plm1 - b * plm2)
                if l > m:
                    plm2, plm1 = plm1, pl
                if l % 2 == 0:
                    if m == 0:
                        Y[:, col[(l, 0, 0)]] = pl
                    else:
                        Y[:, col[(l, m, 0)]] = np.sqrt(2) * pl * em.real
                        Y[:, col[(l, m, 1)]] = np.sqrt(2) * pl * em.imag
        return Y

    def radial(self, r):
        """Index of the left node and linear weight of the left node (0 beyond the grid)."""
        i = np.clip(np.searchsorted(self.gridr, r, side='right') - 1, 0, self.nr - 2)
        f = (self.gridr[i + 1] - r) / (self.gridr[i + 1] - self.gridr[i])
        inside = r < self.gridr[-1]
        return i, np.where(inside, f, 0.0), inside

    def project(self, xv, group, ngroup, w=None):
        """Sum over points (weights w) of [hat_k(r) Y_lm] and of the kinematic terms
        hat_k(r) [2(1-beta) v_r^2 - v_t^2], hat_k(r) (v_r^2 + v_t^2), accumulated per group.
        Returns D[ngroup, nr*nY], K[ngroup, nr], S[ngroup, nr]."""
        w = np.ones(len(xv)) if w is None else w
        pos, vel = xv[:, :3].astype(float), xv[:, 3:6].astype(float)
        r = np.sqrt(np.sum(pos ** 2, axis=1))
        i, f, inside = self.radial(r)
        Y = self.harmonics(pos)
        rs = np.where(r > 0, r, 1.0)
        vr2 = (np.sum(pos * vel, axis=1) / rs) ** 2
        vt2 = np.sum(vel ** 2, axis=1) - vr2
        D = np.zeros((ngroup, self.nr * self.nY))
        K = np.zeros((ngroup, self.nr))
        S = np.zeros((ngroup, self.nr))
        for node, wr in ((i, f * w), (i + 1, (1 - f) * inside * w)):
            idx = group * self.nr + node
            K += np.bincount(idx, wr * (2 * (1 - self.beta) * vr2 - vt2), minlength=ngroup * self.nr).reshape(ngroup, self.nr)
            S += np.bincount(idx, wr * (vr2 + vt2), minlength=ngroup * self.nr).reshape(ngroup, self.nr)
            for j in range(self.nY):
                D[:, j::self.nY] += np.bincount(idx, wr * Y[:, j],
                                                minlength=ngroup * self.nr).reshape(ngroup, self.nr)
        return D, K, S

    def density_rhs(self, density, nrad=12, ntheta=40, nphi=80):
        """Integrals of rho(x) hat_k(r) Y_lm(x) over the volume, by quadrature."""
        tl, wl = np.polynomial.legendre.leggauss(nrad)
        ct, wct = np.polynomial.legendre.leggauss(ntheta)
        ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
        st = np.sqrt(1 - ct ** 2)
        dirs = np.column_stack((np.outer(st, np.cos(ph)).ravel(), np.outer(st, np.sin(ph)).ravel(),
                                np.repeat(ct, nphi)))
        wang = np.repeat(wct, nphi) * (2 * np.pi / nphi)
        Ydir = self.harmonics(dirs) * wang[:, None]
        out = np.zeros((self.nr, self.nY))
        for k in range(self.nr - 1):
            r0, r1 = self.gridr[k], self.gridr[k + 1]
            rr = r0 + (r1 - r0) * 0.5 * (tl + 1)
            wr = (r1 - r0) * 0.5 * wl * rr ** 2
            rho = density.density((rr[:, None, None] * dirs[None]).reshape(-1, 3)).reshape(len(rr), -1)
            proj = rho.dot(Ydir)  # [nrad, nY] angular projections
            fl = (r1 - rr) / (r1 - r0)
            out[k] += (wr * fl).dot(proj)
            out[k + 1] += (wr * (1 - fl)).dot(proj)
        return out.ravel()


# --------------------------------------------------------------------------------------------
# Schwarzschild model
# --------------------------------------------------------------------------------------------
def systematic_counts(weights, n, rng):
    """Integer counts summing to n with E[count_i] = n w_i / sum(w) and |error| < 1."""
    c = np.cumsum(weights) / np.sum(weights) * n
    u = rng.uniform()
    edges = np.floor(np.r_[0.0, c] + u)
    edges[-1] = np.floor(n + u)
    cnt = np.diff(edges).astype(np.int64)
    return cnt


def solve_weights(D, K, S, rhs, nY, w0, tol_dens=2e-3, tol_kin=2e-2, reg=2.0, kinematic=True,
                  maxiter=20000, verbose=True):
    """Non-negative orbit weights w = u w0 minimising
        sum_j ((D w - rhs)_j / sig_j)^2 + [sum_k ((K w)_k / sigk_k)^2] + reg (Ncon/Norb) sum_i (u_i - 1)^2
    with the total mass fixed (mass is renormalised exactly afterwards). With this scaling, reg = 1
    means that an rms weight deviation |u - 1| = 1 costs as much as all Ncon constraints missed
    by 1 sigma, independent of the number of orbits. sig_j = tol_dens x the l=0
    term of the same radial node (so all harmonics are fitted relative to the local mass);
    sigk_k = tol_kin x the density-weighted v^2 at node k. Solved with L-BFGS-B (bound u >= 0)."""
    mono = np.maximum(rhs[::nY], 1e-300)
    Mtot = w0.sum()
    sig = tol_dens * np.repeat(mono, nY)
    rows, b = [(D * w0[:, None]).T / sig[:, None]], [rhs / sig]
    rows.append((w0 / (1e-3 * Mtot))[None, :]); b.append(np.array([1e3]))
    if kinematic:
        sigk = tol_kin * np.maximum(S.T.dot(w0), 1e-300)
        rows.append((K * w0[:, None]).T / sigk[:, None]); b.append(np.zeros(K.shape[1]))
    A, bb = np.vstack(rows), np.concatenate(b)
    nrow = len(bb)
    lam = reg * nrow / len(w0)

    def f(u):
        r = A.dot(u) - bb
        d = u - 1
        return r.dot(r) + lam * d.dot(d), 2 * A.T.dot(r) + 2 * lam * d

    t0 = time.time()
    res = minimize(f, np.ones(len(w0)), jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(w0),
                   options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-14, gtol=1e-10, maxcor=30))
    u = res.x
    w = u * w0 * (Mtot / np.sum(u * w0))
    r = A.dot(u) - bb
    if verbose:
        print('  weights solved in %.1f s (L-BFGS-B, %d iterations, %s): chi2/Nconstraint = %.3g, '
              'regularisation term / Norb = %.3g' %
              (time.time() - t0, res.nit, 'converged' if res.success else res.message, r.dot(r) / nrow,
               np.mean((u - 1) ** 2)))
    return w, u


def build_schwarzschild(halo, pot_total, halo_pot=None, norb=50000, n_periods=50, ntraj=500, lmax=6, nr=30,
                        rmin=None, rmax=None, beta=0.0, tol_dens=2e-3, tol_kin=2e-2, reg=2.0,
                        kinematic=True, chunk=2000, verbose=True, target_density=None, prior_factor=None):
    """Orbit library for the halo in the fixed total potential. Returns a dict with ic, inttime,
    weights (masses of the orbits), prior, the recorded orbit data and fit diagnostics.
    Default constraint grid: from the radius enclosing ~30 orbits' worth of mass to 30 a.
    The orbit initial conditions are always drawn from the full halo; target_density (default the
    halo itself) is the density the weights are fitted to, e.g. the smooth part of a halo with
    substructure, with prior_factor(x) = target / halo density at the orbit's initial position.
    Further densities can be fitted on the same library with reweight()."""
    rmin = rmin or max(halo.radius_enclosing(30. / norb), 1e-3 * halo.a)
    rmax = rmax or 30 * halo.a
    tgt = SphHarmTarget(agama.nonuniformGrid(nr, rmin, rmax), lmax=lmax, beta=beta)
    halo_pot = halo.potential() if halo_pot is None else halo_pot
    t0 = time.time()
    ic, prior = halo_pot.sample(int(norb), potential=pot_total)  # Jeans-like velocities
    norb = len(ic)
    T = n_periods * pot_total.Tcirc(ic)
    if verbose:
        print('  Schwarzschild: %d orbits, %g periods each, %d trajectory samples; target %d radial '
              'nodes (%.3g-%.3g kpc) x %d harmonics (l <= %d)' %
              (norb, n_periods, ntraj, tgt.nr, tgt.gridr[1], tgt.gridr[-1], tgt.nY, tgt.lmax))
    D = np.zeros((norb, len(tgt))); K = np.zeros((norb, tgt.nr)); S = np.zeros((norb, tgt.nr))
    Lmean = np.zeros((norb, 3))  # time-averaged angular momentum of each orbit (for --halo-spin)
    for s in range(0, norb, chunk):
        e = min(s + chunk, norb)
        _, traj = agama.orbit(potential=pot_total, ic=ic[s:e], time=T[s:e], trajsize=ntraj,
                              separateTime=True, verbose=False)
        n = e - s
        grp = np.repeat(np.arange(n), ntraj)
        d, k, sv = tgt.project(traj.reshape(-1, 6), grp, n)
        D[s:e], K[s:e], S[s:e] = d / ntraj, k / ntraj, sv / ntraj
        tr = np.asarray(traj, dtype=float).reshape(n, ntraj, 6)
        Lmean[s:e] = np.cross(tr[..., :3], tr[..., 3:]).mean(axis=1)
        if verbose and (s // chunk) % 5 == 4:
            print('    integrated %d / %d orbits (%.0f s)' % (e, norb, time.time() - t0), flush=True)
    if verbose:
        print('    orbit library done in %.0f s' % (time.time() - t0))

    lib = dict(ic=ic, inttime=T, prior_halo=prior.astype(float), gridr=tgt.gridr, target=tgt, D=D, K=K, S=S, Lmean=Lmean,
               fit_opts=dict(tol_dens=tol_dens, tol_kin=tol_kin, reg=reg, kinematic=kinematic, beta=beta))
    w, w0, rhs, rep = reweight(lib, halo.density_obj if target_density is None else target_density, prior_factor, verbose=verbose)
    lib.update(weights=w, prior=w0, rhs=rhs, **rep)
    return lib


def reweight(lib, density, prior_factor=None, verbose=True, maxiter=20000):
    """Fit a new set of orbit weights on an existing library to `density` (an agama.Density with
    the same symmetry as the library's potential). prior_factor(x): expected ratio of `density`
    to the library's halo at the orbit's initial position (sets the prior weights and thus the total
    mass: the weights sum to ~ the mass of `density`). Returns (weights, prior, rhs, fit report)."""
    tgt, o = lib['target'], lib['fit_opts']
    w0 = lib['prior_halo'].copy()
    if prior_factor is not None:
        w0 *= prior_factor(lib['ic'][:, :3])
    w0 = np.maximum(w0, 1e-12 * w0.max())  # keep every orbit available to the fit
    rhs = tgt.density_rhs(density)
    w, _ = solve_weights(lib['D'], lib['K'], lib['S'], rhs, tgt.nY, w0, tol_dens=o['tol_dens'],
                         tol_kin=o['tol_kin'], reg=o['reg'], kinematic=o['kinematic'], verbose=verbose,
                         maxiter=maxiter)
    rep = fit_report(dict(lib, weights=w, prior=w0, rhs=rhs), beta=o['beta'], verbose=verbose)
    return w, w0, rhs, rep


def fit_report(lib, beta=0.0, verbose=True):
    """Density errors relative to the local l = 0 term, and beta(r) of the weighted library."""
    tgt, w, w0 = lib['target'], lib['weights'], lib['prior']
    nY = tgt.nY
    mono = np.maximum(lib['rhs'][::nY], 1e-300)
    err = (lib['D'].T.dot(w) - lib['rhs']).reshape(tgt.nr, nY) / mono[:, None]
    num, den = lib['K'].T.dot(w), lib['S'].T.dot(w)
    sr2 = (num + den) / (3 - 2 * beta)
    with np.errstate(divide='ignore', invalid='ignore'):
        beta_fit = 1 - (den - sr2) / (2 * sr2)
    u = w / w0
    if verbose:
        inner = slice(1, tgt.nr - 1)  # skip the r = 0 node and the outermost node
        print('    density error relative to local l=0, nodes %.3g-%.3g kpc: monopole max %.2e (rms %.2e), '
              'l>0 max %.2e (rms %.2e)' %
              (tgt.gridr[1], tgt.gridr[-2], np.max(np.abs(err[inner, 0])), np.sqrt(np.mean(err[inner, 0] ** 2)),
               np.max(np.abs(err[inner, 1:])), np.sqrt(np.mean(err[inner, 1:] ** 2))))
        print('    weights / prior: median %.3f, 5-95%% %.3f-%.3f, max %.2f, zero-weight fraction %.3f' %
              ((np.median(u),) + tuple(np.percentile(u, [5, 95])) + (u.max(), np.mean(u < 1e-3))))
        r_show = tgt.gridr[1:-1:max(1, (tgt.nr - 2) // 8)]
        print('    anisotropy beta(r) at r = %s kpc: %s' %
              (np.array2string(r_show, precision=3),
               np.array2string(np.interp(r_show, tgt.gridr, beta_fit), precision=3)))
    return dict(err_dens=err, beta=beta_fit)


def spin_flip(lib, axis, frac, rng, verbose=True):
    """Choose orbits to time-reverse so that the halo streams about `axis`: each orbit whose
    time-averaged L.axis < 0 is reversed with probability frac (frac < 0: those with L.axis > 0,
    i.e. spin about -axis). A reversed orbit visits the same positions with the same time-averaged
    density, so the model stays in equilibrium exactly (flipping individual particles would not:
    in a triaxial potential L.axis is not conserved along box orbits). Only orbits that circulate
    about `axis` (tubes) carry net L.axis, which limits the attainable spin.
    Returns a boolean mask over the library's orbits."""
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    Ln = lib['Lmean'].dot(axis)
    cand = Ln < 0 if frac >= 0 else Ln > 0
    flip = cand & (rng.random(len(Ln)) < abs(frac))
    if verbose:
        w = lib['weights']
        j_now = np.sum(w * np.where(flip, -Ln, Ln)) / w.sum()
        j_max = np.sum(w * np.abs(Ln)) / w.sum() * np.sign(frac or 1)
        print('  halo spin: reversed %d of %d orbits (%.1f%% of the mass); mean specific angular momentum '
              'along the spin axis j_n = %.1f kpc km/s (%.0f%% of the maximum %.1f at |--halo-spin| = 1)' %
              (flip.sum(), len(flip), 100 * w[flip].sum() / w.sum(), j_now, 100 * j_now / j_max if j_max else 0, j_max))
    return flip


def spin_to_lambda(xv, mass, oid, lib, axis, lam_target, rng, H=0.07, verbose=True):
    """Time-reverse whole orbits (in random order, among those whose time-averaged L.axis has the
    opposite sign to lam_target) until the Bullock spin along `axis` within r200 equals lam_target.
    Works on already sampled particles (orbit index oid); r200 does not change, since positions
    are untouched. Modifies xv in place and returns the boolean flip mask over the orbits."""
    G = 4.30091727067736e-06
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    r = np.linalg.norm(xv[:, :3], axis=1)
    o = np.argsort(r)
    M = np.cumsum(mass[o])
    rho_c = 3 * H ** 2 / (8 * np.pi * G)
    i = max(np.searchsorted(-(M / (4. / 3 * np.pi * r[o] ** 3)), -200 * rho_c) - 1, 0)
    R, Mi = r[o][i], M[i]
    norm = np.sqrt(2) * Mi * np.sqrt(G * Mi / R) * R
    inside = r <= R
    Ln = np.cross(xv[:, :3], xv[:, 3:]).dot(axis) * mass
    c = np.bincount(oid[inside], weights=Ln[inside], minlength=len(lib['weights']))  # per-orbit J_n within r200
    lam0 = c.sum() / norm
    sgn = np.sign(lam_target - lam0)
    cand = np.where(np.sign(lib['Lmean'].dot(axis)) == -sgn)[0]
    cand = cand[rng.permutation(len(cand))]
    lam = lam0 - 2 * np.cumsum(c[cand]) / norm  # spin after reversing the first k candidates
    reach = np.where(sgn * (lam - lam_target) >= 0)[0]
    if len(reach) == 0:
        raise ValueError('lambda\'=%.4f is not reachable about this axis: the maximum is %.4f' %
                         (lam_target, lam0 - 2 * np.sum(c[cand][sgn * c[cand] < 0]) / norm))
    k = reach[0] + 1
    flip = np.zeros(len(lib['weights']), bool)
    flip[cand[:k]] = True
    xv[flip[oid], 3:] *= -1
    if verbose:
        w = lib['weights']
        print('  halo spin: reversed %d of %d orbits (%.1f%% of the mass) to reach lambda\'=%.4f within '
              'r200=%.0f kpc (target %.4f; %.4f before)' %
              (k, len(flip), 100 * w[flip].sum() / w.sum(), lam[k - 1], R, lam_target, lam0))
    return flip


def spin_parameter(xv, mass, axis, radii=(10., 20., 50., 100.), H=0.07, verbose=True):
    """Bullock et al. (2001) spin lambda' = J / (sqrt(2) M V R) within r200 (mean density 200 rho_crit,
    H in km/s/kpc), for the component of J along `axis` and for |J|, plus j_n(<r) = J.axis / M at `radii`."""
    G = 4.30091727067736e-06
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    r = np.linalg.norm(xv[:, :3], axis=1)
    o = np.argsort(r)
    r, x, m = r[o], xv[o], mass[o]
    J = np.cumsum(np.cross(x[:, :3], x[:, 3:]) * m[:, None], axis=0)
    M = np.cumsum(m)
    rho_c = 3 * H ** 2 / (8 * np.pi * G)
    i = max(np.searchsorted(-(M / (4. / 3 * np.pi * r ** 3)), -200 * rho_c) - 1, 0)
    R, Mi = r[i], M[i]
    V = np.sqrt(G * Mi / R)
    lam_n = J[i].dot(axis) / (np.sqrt(2) * Mi * V * R)
    lam = np.linalg.norm(J[i]) / (np.sqrt(2) * Mi * V * R)
    jn = [J[max(np.searchsorted(r, rr) - 1, 0)].dot(axis) / M[max(np.searchsorted(r, rr) - 1, 0)] for rr in radii]
    if verbose:
        ang = np.degrees(np.arccos(np.clip(J[i].dot(axis) / np.linalg.norm(J[i]), -1, 1)))
        print('    spin within r200 = %.0f kpc: lambda\'(along axis) = %.4f, lambda\'(|J|) = %.4f, angle(J, axis) = %.1f deg; '
              'j_n(<r) at r = %s kpc: %s kpc km/s' % (R, lam_n, lam, ang, np.array2string(np.array(radii), precision=0),
                                                    np.array2string(np.array(jn), precision=1)))
    return dict(r200=R, lam_n=lam_n, lam=lam, jn=np.array(jn))


def sample_orbits(lib, pot_total, nbody, rng, chunk=20000, verbose=True, flip=None, return_orbit=False):
    """2 * (nbody // 2) equal-mass particles: nbody/2 drawn from the orbit library at evenly
    spaced times along each orbit, plus their point-mirrored copies. flip: boolean mask of orbits
    whose velocities are reversed (spin_flip); mirroring (x, v) -> (-x, -v) keeps L, so the
    mirrored copies spin the same way. return_orbit: also return each particle's orbit index."""
    nhalf = nbody // 2
    cnt = systematic_counts(lib['weights'], nhalf, rng)
    use = np.where(cnt > 0)[0]
    out, oid = [], []
    for s in range(0, len(use), chunk):
        idx = use[s:s + chunk]
        # trajsize = n + 1 stores t = 0, T/n, ..., T; dropping t = 0 leaves n evenly spaced times
        _, traj = agama.orbit(potential=pot_total, ic=lib['ic'][idx], time=lib['inttime'][idx],
                              trajsize=cnt[idx] + 1, dtype='float64', separateTime=True, verbose=False)
        for i, t in zip(idx, traj):
            t = np.array(t[1:])
            if flip is not None and flip[i]:
                t[:, 3:] *= -1
            out.append(t)
            oid.append(np.full(len(t), i))
    xv = np.concatenate(out)
    if verbose:
        print('  halo: %d particles from %d orbits (max %d per orbit), + mirror' %
              (len(xv), len(use), cnt.max()))
    xv = np.concatenate((xv, -xv))
    mass = np.full(len(xv), lib['weights'].sum() / len(xv))
    if return_orbit:
        oid = np.concatenate(oid)
        return xv, mass, np.concatenate((oid, oid))
    return xv, mass


def sample_points(ic, inttime, weights, pot_total, n, rng, chunk=20000):
    """n independent phase-space points: an orbit drawn with probability ~ weight, then a
    uniformly random time along it (no mirroring; e.g. subhalo centres)."""
    idx = rng.choice(len(weights), size=n, p=weights / weights.sum())
    t = rng.uniform(0, 1, n) * inttime[idx]
    out = np.empty((n, 6))
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        _, traj = agama.orbit(potential=pot_total, ic=ic[idx[s:e]], time=t[s:e], trajsize=1,
                              dtype='float64', separateTime=True, verbose=False)
        out[s:e] = np.array([tr[-1] for tr in traj])
    return out


# --------------------------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------------------------
def getaxes(pos, mass, radius):
    """Principal axes of the moment of inertia within ellipsoidal radius < radius (iterative,
    as AGAMA's py/measureshape.py; Zemp et al. 2011 method E1). Returns axis ratios (1, b/a, c/a),
    the major and minor axis vectors, and the number of particles used."""
    evec, axes = np.eye(3), np.ones(3)
    for _ in range(100):
        ell = pos.dot(evec) / axes
        sel = np.sum(ell ** 2, axis=1) < radius ** 2
        I = pos[sel].T.dot(pos[sel] * mass[sel][:, None])
        val, vec = np.linalg.eigh(I)
        o = np.argsort(-val)
        evec = vec[:, o]
        new = (val[o] / np.prod(val) ** (1. / 3)) ** 0.5
        if np.sum(np.abs(new - axes)) < 1e-3:
            break
        axes = new
    return new / new[0], evec[:, 0], evec[:, 2], sel.sum()


def shape_table(pos, mass, radii):
    """Axis ratios and tilt (angle of the major axis above the disc plane, angle between the
    minor axis and the disc normal) inside each ellipsoidal radius."""
    rows = []
    for R in radii:
        ax, e1, e3, n = getaxes(pos, mass, R)
        rows.append((R, ax[1], ax[2], np.degrees(np.arcsin(min(1, abs(e1[2])))),
                     np.degrees(np.arccos(min(1, abs(e3[2])))), n))
    return np.array(rows)


def halo_shape_profile(halo, radii, nsamp=400000):
    """Shape of the analytic target, measured with the same estimator as the particles."""
    xv, m = halo.density_obj.sample(int(nsamp))
    return shape_table(xv[:, :3], m, radii)


def forcing_profile(pot_total, radii, nphi=72):
    """Non-axisymmetric forcing in the disc midplane: Q_T = max|F_phi| / <|F_R|> (the usual
    bar-strength measure) and max|F_z| / <|F_R|> (torque from the tilt)."""
    ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    out = []
    for R in radii:
        pts = np.column_stack((R * np.cos(ph), R * np.sin(ph), 0 * ph))
        F = pot_total.force(pts)
        FR = F[:, 0] * np.cos(ph) + F[:, 1] * np.sin(ph)
        Fp = -F[:, 0] * np.sin(ph) + F[:, 1] * np.cos(ph)
        out.append((R, np.max(np.abs(Fp)) / np.mean(np.abs(FR)), np.max(np.abs(F[:, 2])) / np.mean(np.abs(FR))))
    return np.array(out)


def check_equilibrium(pot_total, xv, mass, radii_shape=(5., 10., 20., 40.), radii_mass=(1., 2., 5., 10., 20., 50.),
                      times_gyr=(0., 0.5, 1., 2.), nsub=200000, rng=None, target=None, verbose=True,
                      spin_axis=None):
    """Integrate a (mirrored) subsample of halo particles in the fixed total potential and
    report M(<r) and the inner shape / tilt at several times. In equilibrium these stay constant
    up to particle noise."""
    rng = np.random.default_rng() if rng is None else rng
    nh = min(nsub // 2, len(xv) // 2)
    sel = rng.choice(len(xv) // 2, nh, replace=False)  # the first half; mirror it for symmetry
    ic = np.concatenate((xv[sel], -xv[sel]))
    m = np.full(len(ic), mass.sum() / len(ic))
    tmax = max(times_gyr) / TIME_UNIT_GYR
    nt = len(times_gyr)
    t0 = time.time()
    tt = np.array(times_gyr) / TIME_UNIT_GYR
    # store at the requested times: integrate to tmax with trajsize on a uniform grid that contains them
    step = np.gcd.reduce(np.round(np.array(times_gyr) * 100).astype(int)) / 100.
    nstore = int(round(max(times_gyr) / step)) + 1
    times, traj = agama.orbit(potential=pot_total, ic=ic, time=tmax, trajsize=nstore,
                              dtype='float64', separateTime=True, verbose=False)
    store_idx = np.round(np.array(times_gyr) / step).astype(int)
    res = dict(times=np.array(times_gyr), mass=[], shape=[])
    for j in store_idx:
        p = traj[:, j, :3]
        r = np.sqrt(np.sum(p ** 2, axis=1))
        res['mass'].append([m[r < R].sum() for R in radii_mass])
        res['shape'].append(shape_table(p, m, radii_shape))
        if spin_axis is not None:  # j_n(<r) = J.axis / M within r
            Ln = np.cross(p, traj[:, j, 3:]).dot(np.asarray(spin_axis) / np.linalg.norm(spin_axis))
            res.setdefault('jn', []).append([np.sum((m * Ln)[r < R]) / m[r < R].sum() for R in radii_mass])
    res['mass'] = np.array(res['mass']); res['shape'] = np.array(res['shape'])
    if verbose:
        print('  halo equilibrium check: %d particles integrated for %.3g Gyr in the fixed potential (%.0f s)' %
              (len(ic), max(times_gyr), time.time() - t0))
        print('    M(<r) / M(<r, t=0) at r = %s kpc' % (np.array2string(np.array(radii_mass), precision=3)))
        for i, t in enumerate(times_gyr):
            print('      t = %4.2f Gyr: %s' % (t, np.array2string(res['mass'][i] / res['mass'][0], precision=4)))
        if spin_axis is not None:
            print('    spin j_n(<r) = J.axis / M [kpc km/s] at r = %s kpc' % np.array2string(np.array(radii_mass), precision=3))
            for i, t in enumerate(times_gyr):
                print('      t = %4.2f Gyr: %s' % (t, np.array2string(np.array(res['jn'][i]), precision=1)))
        print('    shape within ellipsoidal radius R: b/a, c/a, major-axis elevation above the disc plane [deg],'
              ' minor-axis angle to the disc normal [deg]')
        if target is not None:
            for row in target:
                print('      target   R=%5.1f: b/a=%.3f c/a=%.3f  elev=%5.1f  minor=%5.1f' % tuple(row[:5]))
        for i, t in enumerate(times_gyr):
            for row in res['shape'][i]:
                print('      t=%4.2f  R=%5.1f: b/a=%.3f c/a=%.3f  elev=%5.1f  minor=%5.1f  (N=%d)' %
                      ((t,) + tuple(row[:5]) + (int(row[5]),)))
    return res

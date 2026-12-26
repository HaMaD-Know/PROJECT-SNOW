"""Level-3 (L3) anelastic, nonhydrostatic large-eddy model with Lagrangian hydrometeors (2-D or 3-D).

Dynamics   Lipps & Hemler (1982) anelastic equations, C-grid, Wicker-Skamarock RK3,
           third-order upwind-biased momentum advection, Koren-limited (monotone) scalars,
           exact discrete projection by FFT + tridiagonal solves.
Turbulence Smagorinsky-Lilly with Richardson-number correction, or constant K for test cases.
           Diffusion is applied as div(K grad phi), not the full stress tensor.
Particles  Super-particles advected by the resolved wind, using the shared melting kernel, with
           two-way coupling: latent heat, vapour and condensate loading are returned to the cell.
Boundaries Periodic in y.  In x the outer 12% of the domain is relaxed to the undisturbed sounding, so
           fresh environmental air continually enters.  Flat ground with bulk drag and heat exchange
           (SRTM relief is only a few metres at the site); damping layer aloft.

Validated against the Straka et al. (1993) density current; see tests/test_les.py.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.fft as sfft
from numba import njit

from ..constants import CPD, EPS, G, KARMAN, LF0, LS0, LV0, P00, RD, T0
from ..thermo import qsat
from . import particles as pt
from .particles import SNOW, core, rates, step

_o = dict(cache=True, nogil=True)


@njit(**_o)
def _lim(uu, c, d):
    """Koren (1993) limited third-order upwind face value."""
    e = d - c
    if e == 0.0:
        return c
    r = (c - uu) / e
    return c + 0.5 * max(0.0, min(2.0 * r, min((1.0 + 2.0 * r) / 3.0, 2.0))) * e


@njit(**_o)
def _up3(uu, c, d):
    return (2.0 * d + 5.0 * c - uu) / 6.0


@njit(**_o)
def scalar_tend(s, u, v, w, rho, rhof, dx, dy, dz, K, sgs_fac, out):
    """-(1/rho) div(rho u s) + (1/rho) div(rho K grad s)."""
    nx, ny, nz = s.shape
    out[:] = 0.0
    for i in range(nx):
        im, imm, ip = (i - 1) % nx, (i - 2) % nx, (i + 1) % nx
        for j in range(ny):
            for k in range(nz):
                uf = u[i, j, k]
                a = _lim(s[imm, j, k], s[im, j, k], s[i, j, k]) if uf > 0 else _lim(s[ip, j, k], s[i, j, k], s[im, j, k])
                Kf = 0.5 * (K[i, j, k] + K[im, j, k]) * sgs_fac
                fl = (uf * a - Kf * (s[i, j, k] - s[im, j, k]) / dx) / dx
                out[i, j, k] += fl
                out[im, j, k] -= fl
    if ny > 1:
        for i in range(nx):
            for j in range(ny):
                jm, jmm, jp = (j - 1) % ny, (j - 2) % ny, (j + 1) % ny
                for k in range(nz):
                    vf = v[i, j, k]
                    a = _lim(s[i, jmm, k], s[i, jm, k], s[i, j, k]) if vf > 0 else _lim(s[i, jp, k], s[i, j, k], s[i, jm, k])
                    Kf = 0.5 * (K[i, j, k] + K[i, jm, k]) * sgs_fac
                    fl = (vf * a - Kf * (s[i, j, k] - s[i, jm, k]) / dy) / dy
                    out[i, j, k] += fl
                    out[i, jm, k] -= fl
    for i in range(nx):
        for j in range(ny):
            for k in range(1, nz):
                wf = w[i, j, k]
                if wf > 0:
                    a = _lim(s[i, j, k - 2] if k > 1 else s[i, j, k - 1], s[i, j, k - 1], s[i, j, k])
                else:
                    a = _lim(s[i, j, k + 1] if k < nz - 1 else s[i, j, k], s[i, j, k], s[i, j, k - 1])
                Kf = 0.5 * (K[i, j, k] + K[i, j, k - 1]) * sgs_fac
                fl = rhof[k] * (wf * a - Kf * (s[i, j, k] - s[i, j, k - 1]) / dz) / dz
                out[i, j, k] += fl / rho[k]
                out[i, j, k - 1] -= fl / rho[k - 1]


@njit(**_o)
def momentum_tend(u, v, w, rho, rhof, dx, dy, dz, K, buoy, cd, fu, fv, fw):
    nx, ny, nz = u.shape
    fu[:] = 0.0
    fv[:] = 0.0
    fw[:] = 0.0
    for i in range(nx):
        im, imm, ip = (i - 1) % nx, (i - 2) % nx, (i + 1) % nx
        for j in range(ny):
            jm, jp, jmm = (j - 1) % ny, (j + 1) % ny, (j - 2) % ny
            for k in range(nz):
                # u: x-flux at cell centre i
                c = 0.5 * (u[i, j, k] + u[ip, j, k])
                a = _up3(u[im, j, k], u[i, j, k], u[ip, j, k]) if c > 0 else _up3(u[(i + 2) % nx, j, k], u[ip, j, k], u[i, j, k])
                fl = (c * a - K[i, j, k] * (u[ip, j, k] - u[i, j, k]) / dx) / dx
                fu[ip, j, k] += fl
                fu[i, j, k] -= fl
                # v: x-flux at corner (i-1/2, j-1/2)
                c = 0.5 * (u[i, j, k] + u[i, jm, k])
                a = _up3(v[imm, j, k], v[im, j, k], v[i, j, k]) if c > 0 else _up3(v[ip, j, k], v[i, j, k], v[im, j, k])
                Kc = 0.25 * (K[i, j, k] + K[im, j, k] + K[i, jm, k] + K[im, jm, k])
                fl = (c * a - Kc * (v[i, j, k] - v[im, j, k]) / dx) / dx
                fv[i, j, k] += fl
                fv[im, j, k] -= fl
                if ny > 1:
                    c = 0.5 * (v[i, j, k] + v[im, j, k])
                    a = _up3(u[i, jmm, k], u[i, jm, k], u[i, j, k]) if c > 0 else _up3(u[i, jp, k], u[i, j, k], u[i, jm, k])
                    fl = (c * a - Kc * (u[i, j, k] - u[i, jm, k]) / dy) / dy
                    fu[i, j, k] += fl
                    fu[i, jm, k] -= fl
                    c = 0.5 * (v[i, j, k] + v[i, jp, k])
                    a = _up3(v[i, jm, k], v[i, j, k], v[i, jp, k]) if c > 0 else _up3(v[i, (j + 2) % ny, k], v[i, jp, k], v[i, j, k])
                    fl = (c * a - K[i, j, k] * (v[i, jp, k] - v[i, j, k]) / dy) / dy
                    fv[i, jp, k] += fl
                    fv[i, j, k] -= fl
                if k > 0:
                    # u and v: vertical flux at face k
                    for comp in range(2):
                        q = u if comp == 0 else v
                        f = fu if comp == 0 else fv
                        c = 0.5 * (w[i, j, k] + (w[im, j, k] if comp == 0 else w[i, jm, k]))
                        if c > 0:
                            a = _up3(q[i, j, k - 2] if k > 1 else q[i, j, k - 1], q[i, j, k - 1], q[i, j, k])
                        else:
                            a = _up3(q[i, j, k + 1] if k < nz - 1 else q[i, j, k], q[i, j, k], q[i, j, k - 1])
                        o = im if comp == 0 else i
                        oj = j if comp == 0 else jm
                        Kc = 0.25 * (K[i, j, k] + K[i, j, k - 1] + K[o, oj, k] + K[o, oj, k - 1])
                        fl = rhof[k] * (c * a - Kc * (q[i, j, k] - q[i, j, k - 1]) / dz) / dz
                        f[i, j, k] += fl / rho[k]
                        f[i, j, k - 1] -= fl / rho[k - 1]
                    # w: x-flux at (i-1/2, k face)
                    c = 0.5 * (rho[k] * u[i, j, k] + rho[k - 1] * u[i, j, k - 1]) / rhof[k]
                    a = _up3(w[imm, j, k], w[im, j, k], w[i, j, k]) if c > 0 else _up3(w[ip, j, k], w[i, j, k], w[im, j, k])
                    Kc = 0.25 * (K[i, j, k] + K[im, j, k] + K[i, j, k - 1] + K[im, j, k - 1])
                    fl = (c * a - Kc * (w[i, j, k] - w[im, j, k]) / dx) / dx
                    fw[i, j, k] += fl
                    fw[im, j, k] -= fl
                    if ny > 1:
                        c = 0.5 * (rho[k] * v[i, j, k] + rho[k - 1] * v[i, j, k - 1]) / rhof[k]
                        a = _up3(w[i, jmm, k], w[i, jm, k], w[i, j, k]) if c > 0 else _up3(w[i, jp, k], w[i, j, k], w[i, jm, k])
                        Kc = 0.25 * (K[i, j, k] + K[i, jm, k] + K[i, j, k - 1] + K[i, jm, k - 1])
                        fl = (c * a - Kc * (w[i, j, k] - w[i, jm, k]) / dy) / dy
                        fw[i, j, k] += fl
                        fw[i, jm, k] -= fl
                    fw[i, j, k] += 0.5 * (buoy[i, j, k] + buoy[i, j, k - 1])
                # w: z-flux at cell centre k
                c = 0.5 * (rhof[k] * w[i, j, k] + rhof[k + 1] * w[i, j, k + 1])
                if c > 0:
                    a = _up3(w[i, j, k - 1] if k > 0 else w[i, j, k], w[i, j, k], w[i, j, k + 1])
                else:
                    a = _up3(w[i, j, k + 2] if k < nz - 1 else w[i, j, k + 1], w[i, j, k + 1], w[i, j, k])
                fl = (c * a - rho[k] * K[i, j, k] * (w[i, j, k + 1] - w[i, j, k]) / dz) / dz
                if k > 0:
                    fw[i, j, k] -= fl / rhof[k]
                if k < nz - 1:
                    fw[i, j, k + 1] += fl / rhof[k + 1]
            if cd > 0.0:
                s = math.sqrt(u[i, j, 0] ** 2 + v[i, j, 0] ** 2)
                fu[i, j, 0] -= cd * s * u[i, j, 0] / dz
                fv[i, j, 0] -= cd * s * v[i, j, 0] / dz


@njit(**_o)
def smagorinsky(u, v, w, th, th0, dx, dy, dz, cs, K):
    nx, ny, nz = u.shape
    delta = (dx * dz) ** 0.5 if ny == 1 else (dx * dy * dz) ** (1.0 / 3.0)
    for i in range(nx):
        ip, im = (i + 1) % nx, (i - 1) % nx
        for j in range(ny):
            jp, jm = (j + 1) % ny, (j - 1) % ny
            for k in range(nz):
                ku, kd = min(k + 1, nz - 1), max(k - 1, 0)
                h = (ku - kd) * dz
                s11 = (u[ip, j, k] - u[i, j, k]) / dx
                s33 = (w[i, j, k + 1] - w[i, j, k]) / dz
                s22 = (v[i, jp, k] - v[i, j, k]) / dy if ny > 1 else 0.0
                wc = lambda a, b: 0.5 * (w[a, b, k] + w[a, b, k + 1])
                s13 = 0.5 * ((u[i, j, ku] + u[ip, j, ku] - u[i, j, kd] - u[ip, j, kd]) / (2 * h)
                             + (wc(ip, j) - wc(im, j)) / (2 * dx))
                s23 = 0.5 * ((v[i, j, ku] + v[i, jp, ku] - v[i, j, kd] - v[i, jp, kd]) / (2 * h)
                             + ((wc(i, jp) - wc(i, jm)) / (2 * dy) if ny > 1 else 0.0))
                S2 = 2 * (s11 ** 2 + s22 ** 2 + s33 ** 2) + 4 * (s13 ** 2 + s23 ** 2)
                N2 = G / th0[k] * (th[i, j, ku] - th[i, j, kd]) / h
                zc = (k + 0.5) * dz
                l = 1.0 / (1.0 / (cs * delta) + 1.0 / (KARMAN * zc))
                K[i, j, k] = min(l * l * math.sqrt(max(S2 - 3.0 * N2, 0.0)), 0.1 * min(dx, dz) ** 2 / 0.5) + 1e-3


@njit(**_o)
def _solve_modes(hat, lam, rho, rhof, dz):
    """Tridiagonal solve in z for every horizontal wavenumber; hat overwritten."""
    nm, nz = hat.shape
    c = np.empty(nz)
    for m in range(nm):
        beta = 0.0
        for k in range(nz):
            lo = rhof[k] / (dz * dz) if k > 0 else 0.0
            hi = rhof[k + 1] / (dz * dz) if k < nz - 1 else 0.0
            b = -lo - hi - lam[m] * rho[k]
            if m == 0 and k == 0:        # fix the arbitrary constant of the mean mode
                b = -hi - 1.0
            if k == 0:
                beta = b
                hat[m, 0] /= beta
            else:
                beta = b - lo * c[k - 1]
                hat[m, k] = (hat[m, k] - lo * hat[m, k - 1]) / beta
            c[k] = hi / beta
        for k in range(nz - 2, -1, -1):
            hat[m, k] -= c[k] * hat[m, k + 1]


@njit(**_o)
def _divergence(u, v, w, rho, rhof, dx, dy, dz, out):
    nx, ny, nz = u.shape
    for i in range(nx):
        ip = (i + 1) % nx
        for j in range(ny):
            jp = (j + 1) % ny
            for k in range(nz):
                out[i, j, k] = (rho[k] * ((u[ip, j, k] - u[i, j, k]) / dx + (v[i, jp, k] - v[i, j, k]) / dy)
                                + (rhof[k + 1] * w[i, j, k + 1] - rhof[k] * w[i, j, k]) / dz)


@njit(**_o)
def _correct(u, v, w, pi, dx, dy, dz):
    nx, ny, nz = u.shape
    for i in range(nx):
        im = (i - 1) % nx
        for j in range(ny):
            jm = (j - 1) % ny
            for k in range(nz):
                u[i, j, k] -= (pi[i, j, k] - pi[im, j, k]) / dx
                v[i, j, k] -= (pi[i, j, k] - pi[i, jm, k]) / dy
                if k > 0:
                    w[i, j, k] -= (pi[i, j, k] - pi[i, j, k - 1]) / dz


@njit(**_o)
def particle_update(x, y, zz, mi, ml, num, mc, n, u, v, w, th, qv, load, exner, p, rho, dx, dy, dz, dt,
                    cap_fac, dens, land, nland):
    """Move, melt and couple super-particles.  Returns (live count, landed count, heat J, vapour kg)."""
    nx, ny, nz = th.shape
    Lx, Ly = nx * dx, ny * dy
    vol = dx * dy * dz
    load[:] = 0.0
    a = 0
    heat = vap = 0.0
    for q in range(n):
        i = min(int(x[q] / dx), nx - 1)
        j = min(int(y[q] / dy), ny - 1)
        k = min(int(zz[q] / dz), nz - 1)
        T = th[i, j, k] * exner[k]
        a1, b1, dm, dl, di, vf = step(mi[q], ml[q], SNOW, T, qv[i, j, k], p[k], dt, cap_fac, dens)
        c1 = core(mc[q], a1, di)
        s = num[q] / (rho[k] * vol)
        dH = LF0 * dm - LV0 * dl - LS0 * di
        th[i, j, k] -= s * dH / (CPD * exner[k])
        qv[i, j, k] -= s * (dl + di)
        heat -= num[q] * dH
        vap -= num[q] * (dl + di)
        ip, jp = (i + 1) % nx, (j + 1) % ny
        fx = x[q] / dx - i
        uu = u[i, j, k] * (1 - fx) + u[ip, j, k] * fx
        vv = 0.5 * (v[i, j, k] + v[i, jp, k])
        fz = zz[q] / dz - k
        ww = w[i, j, k] * (1 - fz) + w[i, j, k + 1] * fz
        xn = (x[q] + uu * dt) % Lx
        yn = (y[q] + vv * dt) % Ly
        zn = zz[q] + (ww - vf) * dt
        if a1 + b1 <= 1e-13:
            qv[i, j, k] += s * (a1 + b1)
            th[i, j, k] -= s * (LS0 * a1 + LV0 * b1) / (CPD * exner[k])
            vap += num[q] * (a1 + b1)
            heat -= num[q] * (LS0 * a1 + LV0 * b1)
            continue
        if zn <= 0.0:
            if nland < land.shape[0]:
                land[nland, 0], land[nland, 1] = xn, yn
                land[nland, 2], land[nland, 3] = c1 * num[q], (a1 - c1 + b1) * num[q]
                land[nland, 4] = (a1 - c1) * num[q]
            nland += 1
            continue
        if zn >= nz * dz:
            zn = nz * dz - 1e-3
        load[i, j, k] += s * (a1 + b1)
        x[a], y[a], zz[a], mi[a], ml[a], num[a], mc[a] = xn, yn, zn, a1, b1, num[q], c1
        a += 1
    return a, nland, heat, vap


@njit(**_o)
def condense(th, qv, qc, exner, p):
    """Saturation adjustment (liquid cloud); conserves cp*T + Lv*qv."""
    nx, ny, nz = th.shape
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for _ in range(2):
                    T = th[i, j, k] * exner[k]
                    qs = qsat(T, p[k])
                    if qv[i, j, k] <= qs and qc[i, j, k] <= 0.0:
                        break
                    dq = (qv[i, j, k] - qs) / (1.0 + LV0 * LV0 * qs / (CPD * 461.52 * T * T))
                    dq = max(dq, -qc[i, j, k])
                    qv[i, j, k] -= dq
                    qc[i, j, k] += dq
                    th[i, j, k] += LV0 * dq / (CPD * exner[k])


class Anelastic:
    def __init__(self, z_env, th_env, qv_env, u_env, v_env, p_sfc=1e5, nx=128, ny=1, nz=64, dx=50.0,
                 dy=None, dz=50.0, K_const=None, cs=0.18, free_slip=False, open_x=True, sponge=0.2,
                 ref_isentropic=False, z0=0.1, t_ground=None):
        self.nx, self.ny, self.nz, self.dx, self.dy, self.dz = nx, ny, nz, dx, dy or dx, dz
        self.zc = (np.arange(nz) + 0.5) * dz
        self.zf = np.arange(nz + 1) * dz
        self.th0 = np.interp(self.zc, z_env, th_env)
        self.q0 = np.interp(self.zc, z_env, qv_env)
        self.u0 = np.interp(self.zc, z_env, u_env)
        self.v0 = np.interp(self.zc, z_env, v_env)
        thv = self.th0 * (1 + 0.608 * self.q0)
        ex = np.empty(nz)
        ex[0] = (p_sfc / P00) ** (RD / CPD) - G * self.zc[0] / (CPD * thv[0])
        for k in range(1, nz):
            ex[k] = ex[k - 1] - G * dz / (CPD * 0.5 * (thv[k] + thv[k - 1]))
        self.exner = ex
        self.p = P00 * ex ** (CPD / RD)
        self.rho = self.p / (RD * thv * ex)
        rf = np.empty(nz + 1)
        rf[1:-1] = 0.5 * (self.rho[1:] + self.rho[:-1])
        rf[0] = 1.5 * self.rho[0] - 0.5 * self.rho[1]
        rf[-1] = 1.5 * self.rho[-1] - 0.5 * self.rho[-2]
        self.rhof = rf
        sh = (nx, ny, nz)
        self.u = np.broadcast_to(self.u0, sh).copy()
        self.v = np.broadcast_to(self.v0, sh).copy()
        self.w = np.zeros((nx, ny, nz + 1))
        self.th = np.broadcast_to(self.th0, sh).copy()
        self.qv = np.broadcast_to(self.q0, sh).copy()
        self.qc = np.zeros(sh)
        self.load = np.zeros(sh)
        self.K = np.full(sh, K_const if K_const is not None else 0.0)
        self.K_const, self.cs = K_const, cs
        self.cd = 0.0 if free_slip else (KARMAN / math.log(0.5 * dz / z0)) ** 2
        self.t_ground = t_ground
        lx = (2 - 2 * np.cos(2 * np.pi * np.arange(nx // 2 + 1) / nx)) / dx ** 2
        ly = (2 - 2 * np.cos(2 * np.pi * np.arange(ny) / ny)) / self.dy ** 2
        self.lam = (lx[:, None] + ly[None, :]).reshape(-1)
        self.time = 0.0
        # lateral relaxation towards the environment and upper damping layer (rates, 1/s)
        x = (np.arange(nx) + 0.5) / nx
        edge = np.minimum(x, 1 - x)
        b = 0.12
        speed = max(np.abs(self.u0).max(), 2.0)
        self.rx = np.where(edge < b, np.sin(0.5 * np.pi * (1 - edge / b)) ** 2, 0.0) * speed / (0.06 * nx * dx) if open_x else np.zeros(nx)
        H = nz * dz
        self.rz = np.where(self.zc > (1 - sponge) * H, np.sin(0.5 * np.pi * (self.zc / H - 1 + sponge) / max(sponge, 1e-9)) ** 2 / 60.0, 0.0) if sponge > 0 else np.zeros(nz)
        self.parts = [np.empty(0) for _ in range(7)]
        self.land = np.empty((0, 5))
        self.land_time = np.empty(0)
        self.heat_part = 0.0
        self.sink = None
        self.sink_power = 0.0
        self.sink_energy = 0.0
        self.injector = None
        self._t = [np.empty(sh) for _ in range(5)] + [np.empty((nx, ny, nz + 1))]

    # -- pressure projection --------------------------------------------------
    def project(self, u, v, w):
        d = self._t[4]
        w[:, :, 0] = 0.0
        w[:, :, -1] = 0.0
        _divergence(u, v, w, self.rho, self.rhof, self.dx, self.dy, self.dz, d)
        h = sfft.fft(sfft.rfft(d, axis=0), axis=1)
        m = h.reshape(-1, self.nz)
        _solve_modes(m, self.lam, self.rho, self.rhof, self.dz)
        pi = sfft.irfft(sfft.ifft(m.reshape(h.shape), axis=1), n=self.nx, axis=0)
        _correct(u, v, w, np.ascontiguousarray(pi), self.dx, self.dy, self.dz)

    def divergence_max(self):
        d = np.empty_like(self.th)
        _divergence(self.u, self.v, self.w, self.rho, self.rhof, self.dx, self.dy, self.dz, d)
        return float(np.abs(d).max())

    def buoyancy(self, th, qv, qc):
        return G * ((th - self.th0) / self.th0 + 0.608 * (qv - self.q0) - qc - self.load)

    def step(self, dt):
        if self.K_const is None:
            smagorinsky(self.u, self.v, self.w, self.th, self.th0, self.dx, self.dy, self.dz, self.cs, self.K)
        pr = 1.0 if self.K_const is not None else 3.0
        u0, v0, w0, a0, b0, c0 = self.u, self.v, self.w, self.th, self.qv, self.qc
        u, v, w, a, b, c = u0, v0, w0, a0, b0, c0
        moist = self.q0.max() > 0
        g = (self.rho, self.rhof, self.dx, self.dy, self.dz, self.K, pr)
        for frac in (1 / 3, 1 / 2, 1.0):
            h = dt * frac
            fu, fv, fs, _, _, fw = self._t
            momentum_tend(u, v, w, self.rho, self.rhof, self.dx, self.dy, self.dz, self.K,
                          self.buoyancy(a, b, c), self.cd, fu, fv, fw)
            un, vn, wn = u0 + h * fu, v0 + h * fv, w0 + h * fw
            scalar_tend(a, u, v, w, *g, fs)
            an = a0 + h * fs
            if moist:
                scalar_tend(b, u, v, w, *g, fs)
                bn = b0 + h * fs
                scalar_tend(c, u, v, w, *g, fs)
                cn = c0 + h * fs
            else:
                bn, cn = b0, c0
            self.project(un, vn, wn)
            u, v, w, a, b, c = un, vn, wn, an, bn, cn
        self.u, self.v, self.w, self.th, self.qv, self.qc = u, v, w, a, b, c
        # sources and boundary relaxation
        if self.sink is not None and self.sink_power:
            # thermostat at -10 degC, as in the column model
            d = np.clip(dt * self.sink_power * self.sink / (CPD * self.exner), 0.0,
                        np.maximum(self.th - 263.15 / self.exner, 0.0))
            self.th -= d
            self.sink_energy += float((d * self.exner * self.rho).sum() * CPD * self.dx * self.dy * self.dz)
        if self.t_ground is not None:
            s = np.hypot(self.u[:, :, 0], self.v[:, :, 0]) + 0.3
            self.th[:, :, 0] += dt * self.cd * s * (self.t_ground / self.exner[0] - self.th[:, :, 0]) / self.dz
        if self.rx.any() or self.rz.any():
            r = 1 - np.exp(-dt * (self.rx[:, None, None] + self.rz[None, None, :]))
            self.u += r * (self.u0 - self.u)
            self.v += r * (self.v0 - self.v)
            self.th += r * (self.th0 - self.th)
            self.qv += r * (self.q0 - self.qv)
            self.qc *= 1 - r
            self.w[:, :, 1:] *= 1 - r
            self.project(self.u, self.v, self.w)
        if moist:
            condense(self.th, self.qv, self.qc, self.exner, self.p)
        self._particles(dt)
        self.time += dt

    # -- hydrometeors ---------------------------------------------------------
    def add_particles(self, x, y, z, mi, ml, num, mc=None):
        """mc: never-melted part of the ice (default: all of it)."""
        new = [np.concatenate([o, np.asarray(a, float)])
               for o, a in zip(self.parts, (x, y, z, mi, ml, num, mi if mc is None else mc))]
        self.parts = new

    def _particles(self, dt):
        if self.injector is not None:
            self.injector(self, dt)
        n = len(self.parts[0])
        if n == 0:
            self.load[:] = 0.0
            return
        land = np.empty((n, 5))                  # x, y, snow, everything else, of which refrozen (kg)
        x, y, z, mi, ml, num, mc = self.parts
        a, nl, heat, _ = particle_update(x, y, z, mi, ml, num, mc, n, self.u, self.v, self.w, self.th, self.qv, self.load,
                                         self.exner, self.p, self.rho, self.dx, self.dy, self.dz, dt, 1.0, 1.0, land, 0)
        self.parts = [q[:a] for q in self.parts]
        self.heat_part += heat
        if nl:
            self.land = np.vstack([self.land, land[:nl]])
            self.land_time = np.concatenate([self.land_time, np.full(nl, self.time + dt)])

    def max_dt(self, cfl=0.6, dt_max=5.0):
        c = (np.abs(self.u).max() / self.dx + np.abs(self.v).max() / self.dy * (self.ny > 1)
             + np.abs(self.w).max() / self.dz + 1e-9)
        d = 0.2 * min(self.dx, self.dz) ** 2 / (3.0 * self.K.max() + 1e-9) if self.K_const is None else 0.2 * min(self.dx, self.dz) ** 2 / self.K_const
        return min(cfl / c, d if d > 0 else dt_max, dt_max)

    def kinetic_energy(self):
        r = self.rho[None, None, :]
        wc = 0.5 * (self.w[:, :, 1:] + self.w[:, :, :-1])
        return float(0.5 * (r * (self.u ** 2 + self.v ** 2 + wc ** 2)).sum() * self.dx * self.dy * self.dz)


def straka(dx=100.0, t_end=900.0, dt=None):
    """Straka et al. (1993) density current.  Reference at 900 s: front (-1 K) near 15.5 km."""
    nx, nz = int(51200 / dx), int(6400 / dx)
    z = np.array([0.0, 6400.0])
    m = Anelastic(z, np.full(2, 300.0), np.zeros(2), np.zeros(2), np.zeros(2), nx=nx, ny=1, nz=nz, dx=dx, dz=dx,
                  K_const=75.0, free_slip=True, open_x=False, sponge=0.0)
    x = (np.arange(nx) + 0.5) * dx - 25600.0
    L = np.sqrt((x[:, None] / 4000.0) ** 2 + ((m.zc[None, :] - 3000.0) / 2000.0) ** 2)
    dT = np.where(L <= 1, -15.0 * (np.cos(np.pi * L) + 1) / 2, 0.0)
    m.th[:, 0, :] += dT / m.exner
    m0 = float((m.rho * (m.th - 300.0)).sum())
    while m.time < t_end - 1e-6:
        h = min(dt or m.max_dt(dt_max=2.0 * dx / 100), t_end - m.time)
        m.step(h)
    p = m.th[:, 0, :] - 300.0
    cold = np.nonzero((p <= -1.0).any(axis=1))[0]
    return {"front_m": float(x[cold[-1]]), "theta_min": float(p.min()), "u_max": float(m.u.max()),
            "mass_drift": abs(float((m.rho * p[:, None, :]).sum()) - m0) / abs(m0), "div_max": m.divergence_max(),
            "model": m}

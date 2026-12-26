"""Single-particle physics and the level-1 (L1) falling-spectrum model.

One hydrometeor is described by its ice mass ``mi`` and liquid mass ``ml``.  The same
kernel (``rates``) drives L1 (steady fall through a sounding), L2 (time-dependent column)
and L3 (Lagrangian particles in the 3-D flow), so all levels share identical microphysics.

Sources
  mass-size      m = 0.069 D^2 (SI)                         Wilson & Ballard (1999)
  dry fall speed 0.8 D_mm^0.16 m/s, unrimed dendrite aggregates  Locatelli & Hobbs (1974)
  rain speed     9.65 - 10.3 exp(-600 D)                    Atlas et al. (1973)
  melting speed  v = vs + (vr - vs)(0.246 f + 0.754 f^7)    Mitra et al. (1990)
  capacitance    0.8 x oblate spheroid, axis ratio 0.3 -> 1  Mitra et al. (1990)
  ventilation    Hall & Pruppacher (1976), Beard & Pruppacher (1971)
  spectrum       Gunn & Marshall (1958) in melted diameter

Simplifications (all listed in docs/ASSUMPTIONS.md): no collisions/break-up below the
melting level, no particle sensible heat, particle surface at 0 degC while ice and
liquid coexist.  Neglecting break-up lets large flakes survive longer: it favours snow.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..constants import G, LF0, LS0, LV0, RHO_I, RHO_W, RV, T0
from ..thermo import (conductivity, diffusivity, esat_ice, esat_liq, rho_air, vapour_pressure, viscosity)

_o = dict(cache=True, nogil=True)
SNOW, GRAUPEL, HAIL = 0, 1, 2
E0_LIQ = 611.657       # saturation vapour pressure at the melting point, Pa


@njit(**_o)
def rain_speed(D):
    """Terminal speed of a water drop in sea-level air, m/s."""
    if D < 1e-4:
        return 3.0e7 * D * D
    return max(9.65 - 10.3 * math.exp(-600.0 * D), 0.3 * (D / 1e-4) ** 2 if D < 1.1e-4 else 0.0)


@njit(**_o)
def _oblate_cap(D, a):
    """Capacitance of an oblate spheroid of maximum dimension D and axis ratio a, m."""
    if a > 0.999:
        return 0.5 * D
    s = math.sqrt(1.0 - a * a)
    return 0.5 * D * s / math.asin(s)


@njit(**_o)
def geometry(mi, ml, kind, dens):
    """(max dimension, capacitance, sea-level fall speed, melted fraction)."""
    m = mi + ml
    f = ml / m
    dmelt = (6.0 * m / (math.pi * RHO_W)) ** (1.0 / 3.0)
    if kind == SNOW:
        d_dry = math.sqrt(m / (0.069 * dens))
        d_dry = max(d_dry, dmelt * (RHO_W / RHO_I) ** (1.0 / 3.0))
        rho_s = min(6.0 * m / (math.pi * d_dry ** 3), RHO_I)
        rho = rho_s + (RHO_W - rho_s) * f
        D = (6.0 * m / (math.pi * rho)) ** (1.0 / 3.0)
        a = 0.3 + 0.7 * f
        cap = (0.8 + 0.2 * f) * _oblate_cap(D, a)
        vs = 0.8 * (d_dry * 1e3) ** 0.16
        v = vs + (rain_speed(dmelt) - vs) * (0.246 * f + 0.754 * f ** 7)
    else:
        rho_p = 400.0 if kind == GRAUPEL else 900.0
        D = (6.0 * (mi / rho_p + ml / RHO_W) / math.pi) ** (1.0 / 3.0)
        cap = 0.5 * D
        vi = math.sqrt(4.0 * rho_p * G * D / (3.0 * 1.225 * (0.8 if kind == GRAUPEL else 0.6)))
        v = vi + (rain_speed(min(dmelt, 6e-3)) - vi) * f ** 3
        v = max(v, 0.05)
    return D, cap, v, f


@njit(**_o)
def rates(mi, ml, kind, T, q, p, cap_fac, dens):
    """Exchange rates of one particle with the air.

    Returns (melt, dvap_liq, dvap_ice, v):
      melt      kg/s ice -> liquid (negative: refreezing)
      dvap_liq  kg/s vapour -> liquid (negative: evaporation)
      dvap_ice  kg/s vapour -> ice    (negative: sublimation)
      v         fall speed, m/s
    The heat drawn from the air is exactly  LF0*melt - LV0*dvap_liq - LS0*dvap_ice.
    """
    rho = rho_air(T, p, q)
    D, cap, v0, f = geometry(mi, ml, kind, dens)
    v = v0 * (1.225 / rho) ** 0.4
    mu = viscosity(T)
    dv = diffusivity(T, p)
    ka = conductivity(T)
    X = (mu / (rho * dv)) ** (1.0 / 3.0) * math.sqrt(rho * v * D / mu)
    if mi > 0.0:
        fv = 1.0 + 0.14 * X * X if X < 1.0 else 0.86 + 0.28 * X
    else:
        fv = 1.0 + 0.108 * X * X if X < 1.4 else 0.78 + 0.308 * X
    c4 = 4.0 * math.pi * cap * cap_fac * fv
    e = vapour_pressure(q, p)
    if mi > 0.0:
        # Balance for a surface held at the melting point
        dvap = c4 * dv * (e / (RV * T) - E0_LIQ / (RV * T0))
        heat = c4 * ka * (T - T0) + LV0 * dvap
        if heat > 0.0:
            return heat / LF0, dvap, 0.0, v
        if ml > 0.0:
            return heat / LF0, dvap, 0.0, v
        es = esat_ice(T)
        s = e / es - 1.0
        a = (LS0 / (RV * T) - 1.0) * LS0 / (ka * T) + RV * T / (dv * es)
        return 0.0, 0.0, c4 * s / a, v
    es = esat_liq(T)
    s = e / es - 1.0
    a = (LV0 / (RV * T) - 1.0) * LV0 / (ka * T) + RV * T / (dv * es)
    return 0.0, c4 * s / a, 0.0, v


@njit(**_o)
def step(mi, ml, kind, T, q, p, dt, cap_fac, dens):
    """Advance one particle by dt.  Returns (mi, ml, melted, vap_liq, vap_ice, v) with the
    actually realised transfers, so callers can close their heat and water budgets exactly."""
    if mi + ml <= 1e-13:
        # residual mass is returned to vapour by the caller
        return mi, ml, 0.0, 0.0, 0.0, 0.05
    melt, dl, di, v = rates(mi, ml, kind, T, q, p, cap_fac, dens)
    dm = melt * dt
    dvl = dl * dt
    dvi = di * dt
    if dm > mi:
        dm = mi
    elif dm < -ml:
        dm = -ml
    mi -= dm
    ml += dm
    if dvl < -ml:
        dvl = -ml
    ml += dvl
    if dvi < -mi:
        dvi = -mi
    mi += dvi
    if 0.0 < mi < 1e-3 * ml:      # vanishing core melts at once
        dm += mi
        ml += mi
        mi = 0.0
    if kind != SNOW and mi > 0 and ml > 0.25 * mi:
        pass                      # shedding is handled in fall_one (it splits the particle)
    return mi, ml, dm, dvl, dvi, v


@njit(**_o)
def core(mc, mi, dvi):
    """Ice that has never been liquid.  It takes its share of deposition and shrinks by melting and sublimation;
    refrozen meltwater never rejoins it (and is assumed to melt first, which favours snow).  Only this ice
    counts as snow: rain that refreezes near a chilled surface is ice pellets, not snowfall."""
    if mc > 0.0 and dvi > 0.0:
        mc *= mi / (mi - dvi)             # deposition only happens when nothing melts or freezes
    return min(mc, mi)


@njit(**_o)
def interp1(z, a, x):
    if x <= z[0]:
        return a[0]
    n = z.shape[0]
    if x >= z[n - 1]:
        return a[n - 1]
    i = np.searchsorted(z, x) - 1
    w = (x - z[i]) / (z[i + 1] - z[i])
    return a[i] + w * (a[i + 1] - a[i])


@njit(**_o)
def fall_spectrum(z, T, q, p, u, v, w_air, zstart, dmelt, flux, kind, cap_fac, dens, dz):
    """Steady fall of a particle spectrum from ``zstart`` to the ground (z in m AGL).

    dmelt: melted diameters (m); flux: mass flux carried by each bin at zstart (kg m-2 s-1).
    Returns ice, liquid and snow (never-melted ice) flux on ``z``; surface ice mass per bin; fall time and
    horizontal drift per bin; and the heat extracted from the air per unit area (W m-2)
    in each layer z[k]..z[k+1].
    """
    nb, nz = dmelt.shape[0], z.shape[0]
    fice = np.zeros(nz)
    fliq = np.zeros(nz)
    fsnow = np.zeros(nz)
    heat = np.zeros(nz)
    mice = np.zeros(nb)
    time = np.zeros(nb)
    dx = np.zeros(nb)
    dy = np.zeros(nb)
    for b in range(nb):
        m0 = math.pi / 6.0 * RHO_W * dmelt[b] ** 3
        num = flux[b] / m0
        mi, ml, mc = m0, 0.0, m0
        zz = zstart
        k = nz - 1
        while k >= 0 and z[k] > zz:
            k -= 1
        while zz > z[0] and mi + ml > 1e-13:
            h = min(dz, zz - z[0])
            if k >= 0 and zz - h < z[k] and zz > z[k]:
                h = zz - z[k]
            zm = zz - 0.5 * h
            Tz = interp1(z, T, zm)
            qz = interp1(z, q, zm)
            pz = interp1(z, p, zm)
            _, _, v0, _ = geometry(mi, ml, kind, dens)
            vf = v0 * (1.225 / rho_air(Tz, pz, qz)) ** 0.4 - w_air
            if vf < 0.05:          # held aloft by the updraught
                break
            dt = h / vf
            mi, ml, dm, dl, di, _ = step(mi, ml, kind, Tz, qz, pz, dt, cap_fac, dens)
            mc = core(mc, mi, di)
            if kind != SNOW and mi > 0 and ml > 0.25 * mi:
                ml = 0.25 * mi     # shed water falls as rain; heat already accounted for
            time[b] += dt
            dx[b] += dt * interp1(z, u, zm)
            dy[b] += dt * interp1(z, v, zm)
            zz -= h
            j = min(max(np.searchsorted(z, zz + 0.5 * h) - 1, 0), nz - 1)
            heat[j] += num * (LF0 * dm - LV0 * dl - LS0 * di)
            if k >= 0 and zz <= z[k] + 1e-6:
                fice[k] += num * mi
                fliq[k] += num * ml
                fsnow[k] += num * mc
                k -= 1
        if zz <= z[0] + 1e-6:
            mice[b] = mi
        else:
            mice[b] = -1.0         # never reached the ground
    return fice, fliq, fsnow, mice, time, dx, dy, heat


def spectrum(rate_mm_h: float, nbins: int = 24, dmax: float = 5.0e-3, kind: int = SNOW,
             d_single: float | None = None):
    """Melted diameters (m) and mass-flux per bin (kg m-2 s-1) for a precipitation rate in mm/h."""
    total = rate_mm_h / 3600.0
    if d_single is not None:
        return np.array([d_single]), np.array([total])
    r = max(rate_mm_h, 0.02)
    lam = 2.55 * r ** -0.48                          # mm-1
    d = np.linspace(0.15, dmax * 1e3, nbins)
    m = d ** 3
    vs = np.array([geometry(math.pi / 6 * RHO_W * (x * 1e-3) ** 3, 0.0, kind, 1.0)[2] for x in d])
    w = np.exp(-lam * d) * m * vs
    return d * 1e-3, total * w / w.sum()


def run_l1(prof: dict, rate_mm_h: float = 2.0, zstart: float | None = None, kind: int = SNOW,
           cap_fac: float = 1.0, dens: float = 1.0, dz: float = 10.0, nbins: int = 24,
           dT: float = 0.0, w_air: float = 0.0, d_single: float | None = None) -> dict:
    """Drop a snow spectrum through a profile {z,T,q,p,u,v} (z in m above ground)."""
    z, T, q, p = (np.asarray(prof[k], float) for k in ("z", "T", "q", "p"))
    if dT:
        T, q = shift_temperature(T, q, p, dT)
    if zstart is None:
        zstart = start_height(z, T, q, p)
    d, fl = spectrum(rate_mm_h, nbins, kind=kind, d_single=d_single)
    u = np.nan_to_num(np.asarray(prof.get("u", np.zeros_like(z)), float))
    v = np.nan_to_num(np.asarray(prof.get("v", np.zeros_like(z)), float))
    fi, fq, fs, mice, t, dx, dy, heat = fall_spectrum(z, T, q, p, u, v, w_air, zstart, d, fl, kind, cap_fac, dens, dz)
    tot0 = fl.sum()
    below = z <= zstart
    reach10 = below & (fs >= 0.10 * tot0)
    reach50 = below & (fs >= 0.50 * tot0)
    sfc = fi[0] + fq[0]
    return {"ice_flux": fi, "liq_flux": fq, "snow_flux": fs, "survival": float(fs[0] / tot0), "zstart": float(zstart),
            "frozen_fraction": float(fs[0] / sfc) if sfc > 0 else 0.0,
            "refrozen_fraction": float((fi[0] - fs[0]) / sfc) if sfc > 0 else 0.0,
            "precip_mm_h": float(sfc * 3600), "snow_mm_h": float(fs[0] * 3600),
            "z10": float(z[reach10][0]) if reach10.any() else float(zstart),
            "z50": float(z[reach50][0]) if reach50.any() else float(zstart),
            "bin_d": d, "bin_time": t, "bin_dx": dx, "bin_dy": dy, "bin_ice": mice, "heat": heat}


def shift_temperature(T, q, p, dT):
    """Uniformly shift a temperature profile holding relative humidity fixed."""
    from ..constants import EPS
    from ..thermo import esat_liq_a
    rh = (q * p / (EPS + q)) / esat_liq_a(T)
    T2 = T + dT
    e = np.minimum(rh * esat_liq_a(T2), 0.5 * p)
    return T2, EPS * e / (p - e)


def wet_bulb_zero(z, T, q, p) -> float:
    """Lowest height above which the wet-bulb temperature stays below 0 degC (m AGL; 0 if all below)."""
    from ..thermo import wet_bulb_a
    tw = wet_bulb_a(T, q, p) - T0
    pos = np.nonzero(tw > 0)[0]
    if len(pos) == 0:
        return 0.0
    k = pos[-1]
    if k == len(z) - 1:
        return float(z[-1])
    return float(z[k] + (z[k + 1] - z[k]) * tw[k] / (tw[k] - tw[k + 1]))


def freezing_level(z, T) -> float:
    pos = np.nonzero(T > T0)[0]
    if len(pos) == 0:
        return 0.0
    k = pos[-1]
    if k == len(z) - 1:
        return float(z[-1])
    return float(z[k] + (z[k + 1] - z[k]) * (T[k] - T0) / (T[k] - T[k + 1]))


def start_height(z, T, q, p) -> float:
    """Release height: 1 km above the wet-bulb zero, so sublimation aloft is counted but modest."""
    return float(min(max(wet_bulb_zero(z, T, q, p) + 1000.0, 1000.0), z[-1]))


def cooling_needed(prof: dict, target: float = 0.5, rate_mm_h: float = 2.0, lo: float = 40.0, **kw) -> float:
    """Uniform cooling of the entire profile (K, RH fixed) for the surface precipitation to be at least
    ``target`` frozen, with at least 10% of the mass leaving the cloud reaching the ground.
    0 if that already holds.  A diagnostic 'distance from snow'; it is not a mechanism."""
    def lands(d):
        r = run_l1(prof, rate_mm_h, dT=-d, **kw)
        return r["frozen_fraction"] >= target and r["survival"] >= 0.1
    if lands(0.0):
        return 0.0
    a, b = 0.0, lo
    for _ in range(12):
        m = 0.5 * (a + b)
        if lands(m):
            b = m
        else:
            a = m
    return b

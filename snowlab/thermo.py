"""Moist thermodynamics (SI units).  Scalar Numba kernels, usable as ufunc-like maps.

Saturation vapour pressure: Murphy & Koop (2005, QJRMS 131, 1539) eqs. 7 and 10.
Transport properties of air: Pruppacher & Klett (1997) ch. 13.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, vectorize

from .constants import CI, CL, CPD, CPV, EPS, G, LF0, LV0, P00, RD, RV, T0

_o = dict(cache=True, nogil=True)


@njit(**_o)
def esat_liq(T):
    """Saturation vapour pressure over (super-cooled) liquid water, Pa."""
    lt = math.log(T)
    return math.exp(54.842763 - 6763.22 / T - 4.210 * lt + 0.000367 * T
                    + math.tanh(0.0415 * (T - 218.8))
                    * (53.878 - 1331.22 / T - 9.44523 * lt + 0.014025 * T))


@njit(**_o)
def esat_ice(T):
    """Saturation vapour pressure over ice, Pa."""
    return math.exp(9.550426 - 5723.265 / T + 3.53068 * math.log(T) - 0.00728332 * T)


@njit(**_o)
def lv(T):
    return LV0 + (CPV - CL) * (T - T0)


@njit(**_o)
def lf(T):
    return LF0 + (CL - CI) * (T - T0)


@njit(**_o)
def ls(T):
    return lv(T) + lf(T)


@njit(**_o)
def qsat(T, p):
    """Saturation mixing ratio over liquid, kg/kg."""
    e = min(esat_liq(T), 0.5 * p)
    return EPS * e / (p - e)


@njit(**_o)
def qsat_ice(T, p):
    e = min(esat_ice(T), 0.5 * p)
    return EPS * e / (p - e)


@njit(**_o)
def vapour_pressure(q, p):
    return q * p / (EPS + q)


@njit(**_o)
def rho_air(T, p, q):
    """Density of moist air (vapour mixing ratio q)."""
    return p / (RD * T * (1.0 + q / EPS) / (1.0 + q))


@njit(**_o)
def dewpoint(e):
    """Dew point (K) from vapour pressure by Newton iteration on esat_liq."""
    e = max(e, 1e-3)
    x = math.log(e / 611.2)
    T = 243.5 * x / (17.67 - x) + T0 if x < 17 else 330.0
    for _ in range(6):
        f = math.log(esat_liq(T)) - math.log(e)
        T -= f * RV * T * T / lv(T)
    return T


@njit(**_o)
def wet_bulb(T, q, p):
    """Isobaric (thermodynamic) wet-bulb temperature by bisection.

    Solves (cpd + q cpv)(T - Tw) = Lv (qs(Tw) - q): water evaporated into the parcel
    at constant pressure, i.e. exact enthalpy conservation at constant Lv(Tw).
    """
    if q >= qsat(T, p):
        return T
    lo, hi = T - 60.0, T
    cp = CPD + q * CPV
    for _ in range(45):
        m = 0.5 * (lo + hi)
        if cp * (T - m) - lv(m) * (qsat(m, p) - q) > 0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


@njit(**_o)
def theta(T, p):
    return T * (P00 / p) ** (RD / CPD)


@njit(**_o)
def viscosity(T):
    """Dynamic viscosity of air, Pa s."""
    c = T - T0
    return (1.718 + 0.0049 * c - (1.2e-5 * c * c if c < 0 else 0.0)) * 1e-5


@njit(**_o)
def conductivity(T):
    """Thermal conductivity of air, W m-1 K-1."""
    return (5.69 + 0.017 * (T - T0)) * 418.4e-5


@njit(**_o)
def diffusivity(T, p):
    """Diffusivity of water vapour in air, m2 s-1."""
    return 2.11e-5 * (T / T0) ** 1.94 * (101325.0 / p)


# ---- array versions -------------------------------------------------------
@vectorize(["f8(f8)"], cache=True)
def esat_liq_a(T): return esat_liq(T)


@vectorize(["f8(f8)"], cache=True)
def esat_ice_a(T): return esat_ice(T)


@vectorize(["f8(f8,f8)"], cache=True)
def qsat_a(T, p): return qsat(T, p)


@vectorize(["f8(f8,f8,f8)"], cache=True)
def wet_bulb_a(T, q, p): return wet_bulb(T, q, p)


@vectorize(["f8(f8,f8,f8)"], cache=True)
def rho_a(T, p, q): return rho_air(T, p, q)


@vectorize(["f8(f8)"], cache=True)
def dewpoint_a(e): return dewpoint(e)


@njit(**_o)
def moist_lapse(T, p):
    """dT/dp along a saturated pseudo-adiabat (AMS Glossary)."""
    r = qsat(T, p)
    L = lv(T)
    return (RD * T + L * r) / (p * (CPD + L * L * r * EPS / (RD * T * T)))


@njit(**_o)
def cape_cin(p, T, q, z):
    """Surface-based pseudo-adiabatic CAPE and CIN (J/kg) with virtual-temperature correction."""
    n = p.shape[0]
    Tp, qp = T[0], q[0]
    sat = qp >= qsat(Tp, p[0])
    cape = 0.0
    cin = 0.0
    neg = 0.0
    b_prev = 0.0
    for k in range(1, n):
        m = 20
        dp = (p[k] - p[k - 1]) / m
        pp = p[k - 1]
        for _ in range(m):
            if not sat:
                Tp *= ((pp + dp) / pp) ** (RD / CPD)
                if qp >= qsat(Tp, pp + dp):
                    sat = True
            else:
                k1 = moist_lapse(Tp, pp)
                Tp += dp * moist_lapse(Tp + 0.5 * dp * k1, pp + 0.5 * dp)
                qp = qsat(Tp, pp + dp)
            pp += dp
        tvp = Tp * (1 + qp / EPS) / (1 + qp)
        tve = T[k] * (1 + q[k] / EPS) / (1 + q[k])
        b = G * (tvp - tve) / tve
        a = 0.5 * (b + b_prev) * (z[k] - z[k - 1])
        if a >= 0:
            if cape == 0.0:
                cin = neg
            cape += a
        else:
            neg += a
        b_prev = b
    if cape == 0.0:
        cin = neg
    return cape, cin


def hydrostatic_pressure(z: np.ndarray, T: np.ndarray, q: np.ndarray, p_sfc: float) -> np.ndarray:
    """Pressure on levels z from the hypsometric equation."""
    tv = T * (1 + q / EPS) / (1 + q)
    p = np.empty_like(z)
    p[0] = p_sfc
    p[1:] = p_sfc * np.exp(-np.cumsum(G * np.diff(z) / (RD * 0.5 * (tv[1:] + tv[:-1]))))
    return p


def q_from_rh(T, p, rh):
    """Mixing ratio from relative humidity w.r.t. liquid (0-1)."""
    e = np.minimum(np.asarray(rh) * esat_liq_a(np.asarray(T, float)), 0.5 * np.asarray(p))
    return EPS * e / (np.asarray(p) - e)

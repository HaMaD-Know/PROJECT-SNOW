"""Simplified radiation.

Longwave: clear-sky + cloud two-stream with four pseudo-bands.  Band weights/absorption are an
*approximation*, checked against the Prata (1996) clear-sky formula (tests/test_physics.py);
weights fitted to Prata downward flux on 40 Dibrugarh soundings; held-out RMSE 6-8 W m-2.  It is
not a validated line-by-line or correlated-k scheme.
Shortwave: solar geometry, bulk clear-sky transmissivity, Kasten & Czeplak (1980) cloud factor.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..constants import S0, SIGMA

_W = np.array([0.198, 0.044, 0.571, 0.187])         # share of black-body emission
_KV = np.array([0.00633, 0.0162, 1.22, 2.65])      # m2/kg of water vapour (at 1000 hPa)
_TC = np.array([0.02, 0.10, 0.30, 1.5])         # optical depth of CO2/O3 for a full atmosphere
_KC = 140.0                                     # m2/kg of cloud condensate


@njit(cache=True, nogil=True)
def longwave(T, qv, qc, p, dm, Ts, eps_s, dT_out):
    """Heating rate (K/s) into dT_out.  Returns (down at surface, up at surface, net at top)."""
    n = T.shape[0]
    dsum = usum = tsum = 0.0
    dT_out[:] = 0.0
    dn = np.empty(n + 1)
    up = np.empty(n + 1)
    tr = np.empty(n)
    ptop = max(p[n - 1] - 0.5 * dm[n - 1] * 9.81, 0.0)
    for b in range(4):
        # Isothermal-equivalent layer above the model top (vapour neglected, CO2 kept)
        t_above = math.exp(-1.66 * _TC[b] * ptop / 101325.0)
        dn[n] = _W[b] * SIGMA * (T[n - 1] - 25.0) ** 4 * (1.0 - t_above)
        for k in range(n):
            tau = dm[k] * (_KV[b] * qv[k] * p[k] / 1e5 + _KC * qc[k] + _TC[b] * 9.81 / 101325.0)
            tr[k] = math.exp(-1.66 * tau)
        for k in range(n - 1, -1, -1):
            dn[k] = dn[k + 1] * tr[k] + _W[b] * SIGMA * T[k] ** 4 * (1.0 - tr[k])
        up[0] = _W[b] * eps_s * SIGMA * Ts ** 4 + (1.0 - eps_s) * dn[0]
        for k in range(n):
            up[k + 1] = up[k] * tr[k] + _W[b] * SIGMA * T[k] ** 4 * (1.0 - tr[k])
            dT_out[k] += ((up[k] - up[k + 1]) - (dn[k] - dn[k + 1])) / (dm[k] * 1005.7)
        dsum += dn[0]
        usum += up[0]
        tsum += up[n] - dn[n]
    return dsum, usum, tsum


@njit(cache=True, nogil=True)
def cos_zenith(lat_deg, doy, solar_hour):
    d = 0.409 * math.sin(2 * math.pi * (doy - 80.0) / 365.25)
    la = math.radians(lat_deg)
    return max(0.0, math.sin(la) * math.sin(d)
               + math.cos(la) * math.cos(d) * math.cos(2 * math.pi * (solar_hour - 12.0) / 24.0))


@njit(cache=True, nogil=True)
def shortwave_down(cosz, cloud_frac):
    if cosz <= 0.0:
        return 0.0
    tau = 0.75 ** (1.0 / max(cosz, 0.05)) ** 0.678 * 1.05
    return S0 * cosz * tau * (1.0 - 0.75 * cloud_frac ** 3.4)


def prata_lw_down(T, e_pa):
    """Prata (1996) clear-sky downward longwave, W m-2: the independent reference."""
    w = 46.5 * (np.asarray(e_pa) / 100.0) / np.asarray(T)
    return (1 - (1 + w) * np.exp(-np.sqrt(1.2 + 3.0 * w))) * SIGMA * np.asarray(T) ** 4

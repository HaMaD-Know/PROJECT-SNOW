"""Level-3 experiment on the shallow route: chill only the lowest metres of air over the field.

This needs far less heat removal than cooling the whole melting layer, because the snow would not fall
from a cloud: it would have to form from ordinary air moisture inside the chilled layer.  Two results
are reported for every run:

  cap_mm_h   everything that condenses over the field below -3 degC is counted as snow at once.  No
             nucleation process of any kind could give more, so this is an upper limit, not a forecast.
  snow_mm_h  the smaller of that limit and what natural ice nuclei allow (``ice_fog_rate``).
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import CPD, G, LF0, P00, RD, RHO_I, T0
from ..thermo import esat_ice, esat_liq, qsat
from .les import Anelastic
from .particles import SNOW, geometry, rates

ICE_ONSET = T0 - 3.0        # warmest temperature at which fog is allowed to turn into ice in the upper limit


def ice_nuclei(T: float) -> float:
    """Active natural ice nuclei per cubic metre at water saturation (Meyers, DeMott and Cotton 1992).
    The fit covers -7 to -20 degC; at warmer temperatures it overestimates, which favours snow."""
    if T >= T0:
        return 0.0
    return 1e3 * math.exp(-0.639 + 12.96 * (esat_liq(T) / esat_ice(T) - 1.0))


def ice_fog_rate(T: float, p: float, depth: float, inp_fac: float = 1.0, t_max: float = 600.0) -> float:
    """Snowfall (mm/h) from crystals that form at the top of a layer at water saturation, grow by vapour
    deposition while falling through it, and are never blown away.  All nuclei act at the most favourable place."""
    n = inp_fac * ice_nuclei(T)
    if n == 0.0 or depth <= 0.0:
        return 0.0
    q = qsat(T, p)
    m, z, t, v, dt = 1e-13, 0.0, 0.0, 0.0, 0.5
    while z < depth and t < t_max:
        m += rates(m, 0.0, SNOW, T, q, p, 1.0, 1.0)[2] * dt
        D, _, v, _ = geometry(m, 0.0, SNOW, 1.0)
        v = min(v, RHO_I * G * D * D / (18.0 * 1.7e-5))       # Stokes limit for very small crystals
        z += v * dt
        t += dt
    return n * m * v * 3600.0


def run(prof: dict, power_w: float, depth: float, inp_fac: float = 1.0, minutes: float = 10.0, field: float = 50.0,
        dx: float = 6.25, dz: float = 5.0, Lx: float = 800.0, top: float = 300.0, seed: int = 0, stop=None) -> dict:
    """Resolved flow with a heat sink of ``power_w`` spread over the field up to ``depth``.  As in the other models the
    extracted heat vanishes, extraction pauses at -10 degC, and air cannot flow around the field (2-D)."""
    z, T, q, p = (np.asarray(prof[k], float) for k in ("z", "T", "q", "p"))
    spd = np.hypot(prof["u"], prof["v"])
    nx, nz = int(round(Lx / dx)), int(round(top / dz))
    m = Anelastic(z, T * (P00 / p) ** (RD / CPD), q, spd, np.zeros_like(spd), p_sfc=float(p[0]), nx=nx, ny=1, nz=nz, dx=dx,
                  dy=field, dz=dz, t_ground=float(T[0]))
    m.th += 0.05 * np.random.default_rng(seed).standard_normal(m.th.shape)
    inx = np.abs((np.arange(nx) + 0.5) * dx - Lx / 2) <= field / 2 + 1e-6
    low = m.zc <= max(depth, dz)
    mask = np.zeros(m.th.shape)
    mask[np.ix_(inx, [0], low)] = 1.0
    cell = m.rho[None, None, :] * m.dx * m.dy * m.dz
    m.sink, m.sink_power = mask / float((cell * mask).sum()), float(power_w)
    over = inx[:, None, None]
    ice = np.zeros(nx)
    t_, ice_, mean_, cold_ = [0.0], [0.0], [], []
    complete = True
    while m.time < minutes * 60 - 1e-6:
        m.step(min(m.max_dt(dt_max=2.0), minutes * 60 - m.time))
        TT = m.th * m.exner
        d = np.where((TT < ICE_ONSET) & over & (m.qc > 0.0), m.qc, 0.0)
        m.qc -= d
        m.th += LF0 * d / (CPD * m.exner)
        ice += (d * cell).sum(axis=(1, 2))
        t_.append(m.time)
        ice_.append(float(ice.sum()))
        lay = TT[inx][:, 0, low]
        mean_.append(float(lay.mean()))
        cold_.append(float(lay.min()))
        if stop is not None and stop():
            complete = False
            break
    area, bins = field * field, np.arange(0.0, minutes * 60 + 1, 30.0)
    rate = np.diff(np.interp(bins, t_, ice_)) / 30.0 * 3600.0 / area           # mm/h in half-minute steps
    win = [float(rate[i:i + 10].min()) for i in range(max(len(rate) - 9, 1))]  # sustained for five minutes
    coldest = min(cold_)
    nuclei = ice_fog_rate(coldest, float(p[0]), depth, inp_fac)
    lim = np.minimum(rate, nuclei)
    col = ice[inx] / (m.dx * m.dy) / max(m.time, 1.0) * 3600.0
    return {"cap_mm_h": max(win), "nuclei_limit_mm_h": nuclei, "snow_mm_h": min(max(win), nuclei),
            "duration_s": float((lim >= 0.1).sum() * 30.0), "cap_duration_s": float((rate >= 0.1).sum() * 30.0),
            "coverage": float((np.minimum(col, nuclei) >= 0.1).mean()),
            "T_layer_C": float(min(mean_) - T0), "T_coldest_C": float(coldest - T0), "T_before_C": float(np.interp(depth / 2, z, T) - T0),
            "div_max": m.divergence_max(), "w_min": float(m.w.min()), "dx": dx, "dz": dz, "complete": complete,
            "finite": bool(np.isfinite(m.th).all() and np.isfinite(m.u).all())}

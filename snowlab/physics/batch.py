"""Vectorised level-1 screening for very large batches, on NumPy or (optionally) CuPy.

Same equations as ``particles.py`` written as array operations, for spherical-equivalent snow only.
Agreement with the Numba kernel is asserted in tests/test_physics.py.  The CuPy path uses the identical
code with ``xp = cupy``; it is selected only when a CUDA device passes a self-test (resources.py).
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import EPS, LF0, LS0, LV0, RD, RHO_I, RHO_W, RV, T0
from .particles import E0_LIQ, spectrum


def backend(use_gpu: bool):
    if use_gpu:
        from ..resources import cupy_usable
        if cupy_usable()[0]:
            import cupy
            return cupy, "gpu"
    return np, "cpu"


def _esl(xp, T):
    lt = xp.log(T)
    return xp.exp(54.842763 - 6763.22 / T - 4.210 * lt + 0.000367 * T
                  + xp.tanh(0.0415 * (T - 218.8)) * (53.878 - 1331.22 / T - 9.44523 * lt + 0.014025 * T))


def _esi(xp, T):
    return xp.exp(9.550426 - 5723.265 / T + 3.53068 * xp.log(T) - 0.00728332 * T)


def frozen_fraction(z, T, q, p, zstart, rate, cap_fac, dens, nbins=16, dz=20.0, use_gpu=False):
    """Snow (never-melted ice) fraction of surface precipitation for N scenarios.

    z (K,), T/q/p (N,K), the rest (N,).  Returns (frozen fraction, snow reaching the ground in mm/h, backend name).
    """
    xp, name = backend(use_gpu)
    N = T.shape[0]
    fr = np.stack([spectrum(float(r), nbins)[1] for r in rate])
    d = spectrum(1.0, nbins)[0]
    m0 = math.pi / 6 * RHO_W * d ** 3
    # common fine grid measured downwards from each scenario's own start height
    nst = int(math.ceil(float(np.max(zstart)) / dz))
    h = xp.asarray(zstart / nst)[:, None]
    zg = xp.asarray(z)
    T, q, p = (xp.asarray(a) for a in (T, q, p))
    cap_fac, dens = xp.asarray(cap_fac)[:, None], xp.asarray(dens)[:, None]
    zs = xp.asarray(zstart)
    mi = xp.broadcast_to(xp.asarray(m0), (N, nbins)).copy()
    ml = xp.zeros_like(mi)
    mc = mi.copy()                                # never-melted ice, see particles.core
    rows = xp.arange(N)
    for s in range(nst):
        zz = zs - (s + 0.5) * h[:, 0]
        i = xp.clip(xp.searchsorted(zg, zz) - 1, 0, len(z) - 2)
        w = xp.clip((zz - zg[i]) / (zg[i + 1] - zg[i]), 0, 1)
        Tz, qz, pz = ((a[rows, i] * (1 - w) + a[rows, i + 1] * w)[:, None] for a in (T, q, p))
        m = mi + ml
        live = m > 1e-13
        m_ = xp.where(live, m, 1e-12)
        f = xp.where(live, ml / m_, 1.0)
        dm_ = (6 * m_ / (math.pi * RHO_W)) ** (1 / 3)
        dd = xp.maximum(xp.sqrt(m_ / (0.069 * dens)), dm_ * (RHO_W / RHO_I) ** (1 / 3))
        rs = xp.minimum(6 * m_ / (math.pi * dd ** 3), RHO_I)
        D = (6 * m_ / (math.pi * (rs + (RHO_W - rs) * f))) ** (1 / 3)
        a = xp.minimum(0.3 + 0.7 * f, 0.999)
        e_ = xp.sqrt(1 - a * a)
        cap = xp.where(f > 0.9985, 0.5 * D, (0.8 + 0.2 * f) * 0.5 * D * e_ / xp.arcsin(e_))
        vr = xp.maximum(9.65 - 10.3 * xp.exp(-600 * dm_), 0.05)
        vs = 0.8 * (dd * 1e3) ** 0.16
        rho = pz / (RD * Tz * (1 + qz / EPS) / (1 + qz))
        v = xp.maximum((vs + (vr - vs) * (0.246 * f + 0.754 * f ** 7)) * (1.225 / rho) ** 0.4, 0.05)
        dt = h / v
        c = Tz - T0
        mu = (1.718 + 0.0049 * c - xp.where(c < 0, 1.2e-5 * c * c, 0.0)) * 1e-5
        dv = 2.11e-5 * (Tz / T0) ** 1.94 * (101325.0 / pz)
        ka = (5.69 + 0.017 * c) * 418.4e-5
        X = (mu / (rho * dv)) ** (1 / 3) * xp.sqrt(rho * v * D / mu)
        ice = mi > 0
        fv = xp.where(ice, xp.where(X < 1, 1 + 0.14 * X * X, 0.86 + 0.28 * X),
                      xp.where(X < 1.4, 1 + 0.108 * X * X, 0.78 + 0.308 * X))
        c4 = 4 * math.pi * cap * cap_fac * fv
        e = qz * pz / (EPS + qz)
        dvap = c4 * dv * (e / (RV * Tz) - E0_LIQ / (RV * T0))
        heat = c4 * ka * c + LV0 * dvap
        wet = ice & ((heat > 0) | (ml > 0))
        esi, esl = _esi(xp, Tz), _esl(xp, Tz)
        ai = (LS0 / (RV * Tz) - 1) * LS0 / (ka * Tz) + RV * Tz / (dv * esi)
        al = (LV0 / (RV * Tz) - 1) * LV0 / (ka * Tz) + RV * Tz / (dv * esl)
        melt = xp.where(wet, heat / LF0, 0.0) * dt
        dl = xp.where(wet, dvap, xp.where(ice, 0.0, c4 * (e / esl - 1) / al)) * dt
        di = xp.where(ice & ~wet, c4 * (e / esi - 1) / ai, 0.0) * dt
        melt = xp.where(live, xp.clip(melt, -ml, mi), 0.0)
        mi, ml = mi - melt, ml + melt
        ml = ml + xp.where(live, xp.maximum(dl, -ml), 0.0)
        di = xp.where(live, xp.maximum(di, -mi), 0.0)
        mi = mi + di
        gone = (mi > 0) & (mi < 1e-3 * ml)
        ml = xp.where(gone, ml + mi, ml)
        mi = xp.where(gone, 0.0, mi)
        mc = xp.minimum(xp.where((mc > 0) & (di > 0), mc * mi / xp.maximum(mi - di, 1e-300), mc), mi)
    num = xp.asarray(fr) / xp.asarray(m0)
    S, tot = (num * mc).sum(1), (num * (mi + ml)).sum(1)
    out = xp.where(tot > 0, S / xp.maximum(tot, 1e-300), 0.0)
    snow = S * 3600.0                             # kg/m2/s -> mm/h of snow reaching the ground
    return (out, snow, name) if xp is np else (xp.asnumpy(out), xp.asnumpy(snow), name)


def screen(n: int, seed: int = 0, use_gpu: bool = False, chunk: int = 2048, dT_max: float = 0.0, stop=None) -> dict:
    """Random screening over real soundings x rate x microphysics uncertainty (+ optional cooling)."""
    from ..research.evaluate import environments
    from .particles import shift_temperature, start_height
    env = environments()
    rng = np.random.default_rng(seed)
    base = [env.by_rank(r) for r in range(1, 401)]
    out = {"n": 0, "snow": 0, "max_frozen": 0.0, "hist": np.zeros(20, int), "by_dT": {}}
    while out["n"] < n and not (stop and stop()):
        m = min(chunk, n - out["n"])
        k = np.minimum((400 ** rng.random(m)).astype(int), 400) - 1
        dT = rng.uniform(0, dT_max, m) if dT_max else np.zeros(m)
        TT, QQ = [], []
        for i, d in zip(k, dT):
            pr = base[i]
            t, qq = (pr["T"], pr["q"]) if d == 0 else shift_temperature(pr["T"], pr["q"], pr["p"], -d)
            TT.append(t)
            QQ.append(qq)
        TT, QQ, PP = np.array(TT), np.array(QQ), np.array([base[i]["p"] for i in k])
        zs = np.array([start_height(base[i]["z"], t, qq, pp) for i, t, qq, pp in zip(k, TT, QQ, PP)])
        ff, snow, name = frozen_fraction(base[0]["z"], TT, QQ, PP, zs, 10 ** rng.uniform(-0.7, 1, m), rng.uniform(0.7, 1.3, m),
                                   rng.uniform(0.5, 1.5, m), use_gpu=use_gpu)
        ff = np.where(snow >= 0.1, ff, 0.0)          # a frozen trace is not snowfall (same limit as MIN_RATE)
        out["n"] += m
        out["snow"] += int((ff >= 0.5).sum())
        out["max_frozen"] = max(out["max_frozen"], float(ff.max()))
        out["hist"] += np.histogram(ff, 20, (0, 1.0000001))[0]
        for b in range(int(dT_max) if dT_max else 0):
            s = (dT >= b) & (dT < b + 1)
            c = out["by_dT"].setdefault(b, [0, 0])
            c[0] += int(s.sum())
            c[1] += int((ff[s] >= 0.5).sum())
        out["backend"] = name
    out["hist"] = out["hist"].tolist()
    return out

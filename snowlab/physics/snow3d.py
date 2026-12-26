"""Level-3 snow experiments: a 50 m target inside a resolved turbulent flow."""
from __future__ import annotations

import math
import time as _time

import numpy as np
from numba import njit

from ..constants import CPD, P00, RD, T0
from ..thermo import qsat_a, wet_bulb_a
from . import particles as pt
from .les import Anelastic
from .particles import SNOW, core, interp1, step


@njit(cache=True, nogil=True)
def _trajectory(z, T, q, p, zstart, m0, dt, nmax, out):
    """Fall history of one flake in still air: rows (z, ice, liquid, never-melted ice)."""
    zz, mi, ml, mc = zstart, m0, 0.0, m0
    n = 0
    while zz > 0 and n < nmax and mi + ml > 1e-13:
        out[n, 0], out[n, 1], out[n, 2], out[n, 3] = zz, mi, ml, mc
        mi, ml, _, _, di, v = step(mi, ml, SNOW, interp1(z, T, zz), interp1(z, q, zz), interp1(z, p, zz), dt, 1.0, 1.0)
        mc = core(mc, mi, di)
        zz -= v * dt
        n += 1
    return n


def goal_profile(prof: dict, allow_depth: float = 300.0) -> tuple[np.ndarray, np.ndarray]:
    """Column cooled so that its wet bulb is 0 degC above ``allow_depth`` (see energy.cooling_demand)."""
    tw = wet_bulb_a(prof["T"], prof["q"], prof["p"])
    goal = T0 + 6.5e-3 * np.maximum(allow_depth - prof["z"], 0.0)
    T2 = np.where(tw > goal, goal, prof["T"])
    q2 = np.where(tw > goal, qsat_a(T2, prof["p"]), prof["q"])
    return T2, q2


def run(prof: dict, rate_mm_h: float = 2.0, minutes: float = 10.0, dx: float = 25.0, dz: float = 25.0, Lx: float = 1600.0,
        ny: int = 1, field: float = 50.0, device_power_w: float = 0.0, device_top_m: float = 100.0, precool: bool = False,
        allow_depth: float = 300.0, nparticles: int = 20000, seed: int = 0, frames: int = 0, wind_scale: float = 1.0,
        spinup_min: float = 0.0, budget_s: float | None = None, nbins: int = 8, stop=None) -> dict:
    """Snowfall over a target at the domain centre.

    2-D runs (ny=1) represent a cross-wind-uniform curtain 50 m deep in y: air cannot flow around the
    treated volume, which favours the device.  The mean wind is aligned with x.
    precool: at t=0 the whole column above the field is *given* the ideal cooled profile, already
    filled with unmelted falling snow, at no energy cost.  Nothing a device could do is better.
    """
    rng = np.random.default_rng(seed)
    z, T, q, p = (np.asarray(prof[k], float) for k in ("z", "T", "q", "p"))
    wbz = pt.wet_bulb_zero(z, T, q, p)
    top = max(1500.0, 100.0 * math.ceil((wbz * 1.35 + 500.0) / 100.0))
    nz, nx = int(round(top / dz)), int(round(Lx / dx))
    spd = np.hypot(prof["u"], prof["v"]) * wind_scale
    th = T * (P00 / p) ** (RD / CPD)
    Ly = field if ny == 1 else ny * dx
    m = Anelastic(z, th, q, spd, np.zeros_like(spd), p_sfc=float(p[0]), nx=nx, ny=ny, nz=nz, dx=dx,
                  dy=Ly / ny, dz=dz, t_ground=float(T[0]))
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * m.dy
    xc, yc = 0.5 * Lx, 0.5 * Ly
    inx = np.abs(x - xc) <= field / 2 + 1e-6
    iny = np.abs(y - yc) <= field / 2 + 1e-6
    m.th += 0.05 * rng.standard_normal(m.th.shape) * (m.zc < 500)          # seeds turbulence
    prec = {"z": z, "T": T, "q": q, "p": p}
    cold = prec
    if precool:
        T2, q2 = goal_profile(prec, allow_depth)
        cold = {**prec, "T": T2, "q": q2}
        t2, qq2 = np.interp(m.zc, z, T2), np.interp(m.zc, z, q2)
        t1 = np.interp(m.zc, z, T)
        ix = np.ix_(inx, iny, np.arange(nz))
        m.th[ix] += ((t2 - t1) / m.exner)[None, None, :]
        m.qv[ix] = np.broadcast_to(qq2, m.qv[ix].shape)
    if device_power_w:
        mask = np.zeros(m.th.shape)
        mask[np.ix_(inx, iny, m.zc <= max(device_top_m, dz))] = 1.0
        m.sink = mask / float((m.rho[None, None, :] * mask).sum() * m.dx * m.dy * m.dz)
        m.sink_power = float(device_power_w)
    # -- particles: steady-state fill plus continuous supply through the top ------------------
    zsrc = top * 0.8 - 1.0
    d, fl = pt.spectrum(rate_mm_h, nbins)
    m0 = math.pi / 6 * 1000.0 * d ** 3
    area = Lx * Ly
    dtt, traj, cnt = 5.0, [], []
    buf = np.empty((4000, 4))
    for b in range(nbins):
        n = _trajectory(z, T, q, p, zsrc, m0[b], dtt, 4000, buf)
        traj.append(buf[:n].copy())
        cnt.append(n * dtt)
    residence = np.array(cnt)
    # super-particle budget: equal number per class
    per = max(20, nparticles // nbins)
    rate_sp = per / residence                    # super-particles per second per class
    weight = fl / m0 * area / rate_sp            # real particles per super-particle
    for b in range(nbins):
        xs, ys = rng.uniform(0, Lx, per), rng.uniform(0, Ly, per)
        t = traj[b][rng.integers(0, len(traj[b]), per)]
        w8 = np.full(per, weight[b])
        if precool:
            # Snow already inside the gifted column has fallen through cold, not warm, air.
            n = _trajectory(z, cold["T"], cold["q"], p, zsrc, m0[b], dtt, 4000, buf)
            inside = (np.abs(xs - xc) <= field / 2) & (np.abs(ys - yc) <= field / 2)
            t[inside] = buf[rng.integers(0, n, int(inside.sum()))]
            w8[inside] *= n * dtt / residence[b]
        m.add_particles(xs, ys, t[:, 0], t[:, 1], t[:, 2], w8, t[:, 3])
    acc = np.zeros(nbins)

    def inject(mod, dt):
        acc[:] += rate_sp * dt
        for b in range(nbins):
            n = int(acc[b])
            if n:
                acc[b] -= n
                mod.add_particles(rng.uniform(0, Lx, n), rng.uniform(0, Ly, n), np.full(n, zsrc) - rng.uniform(0, 2, n),
                                  np.full(n, m0[b]), np.zeros(n), np.full(n, weight[b]))
    m.injector = inject
    t_end = (spinup_min + minutes) * 60.0
    snaps, t0, complete = [], _time.time(), True
    next_frame = 0.0
    wmin = wmax = 0.0
    while m.time < t_end - 1e-6:
        if frames and m.time >= next_frame:
            snaps.append(_snapshot(m))
            next_frame += t_end / frames
        m.step(min(m.max_dt(dt_max=3.0), t_end - m.time))
        wmin, wmax = min(wmin, float(m.w.min())), max(wmax, float(m.w.max()))
        if (budget_s and _time.time() - t0 > budget_s) or (stop is not None and stop()):
            complete = False
            break
    if frames:
        snaps.append(_snapshot(m))
    L, lt = m.land, m.land_time
    use = lt >= spinup_min * 60.0
    L, lt = L[use], lt[use]
    on = (np.abs(L[:, 0] - xc) <= field / 2) & (np.abs(L[:, 1] - yc) <= field / 2)
    off = np.abs(L[:, 0] - xc) > 4 * field
    dur = max(m.time - spinup_min * 60.0, 1.0)

    def stats(sel, a):
        sn, rest = L[sel, 2].sum(), L[sel, 3].sum()
        return float(sn / max(sn + rest, 1e-30)), float(sn / a / dur * 3600)
    afield = field * min(field, Ly)
    ff, snow = stats(on, afield)
    ffo, snowo = stats(off, max(Lx - 8 * field, 1.0) * Ly)
    # minute-by-minute record and coverage on 10 m cells
    nb = max(1, int(round(dur / 60.0)))
    ts = np.zeros((nb, 2))
    k = np.clip(((lt[on] - spinup_min * 60.0) / dur * nb).astype(int), 0, nb - 1)
    np.add.at(ts, k, L[on][:, 2:4])
    good = (ts[:, 0] / afield / (dur / nb) * 3600 >= 0.1) & (ts[:, 0] >= 0.5 * ts.sum(axis=1))
    cells = max(1, int(field // 10))
    hx = np.clip(((L[on, 0] - xc + field / 2) / field * cells).astype(int), 0, cells - 1)
    hy = np.clip(((L[on, 1] - yc + field / 2) / max(field, 1e-9) * cells).astype(int), 0, cells - 1)
    ci, cl = np.zeros((cells, cells)), np.zeros((cells, cells))
    np.add.at(ci, (hx, hy), L[on, 2])
    np.add.at(cl, (hx, hy), L[on, 3])
    cover = float(((ci > cl) & (ci > 0)).mean())
    col = m.th[np.ix_(inx, iny, np.arange(nz))].mean(axis=(0, 1)) * m.exner
    return {"frozen_fraction": ff, "snow_mm_h": snow, "frozen_fraction_outside": ffo, "snow_mm_h_outside": snowo,
            "snow_seconds": float(good.sum() * dur / nb), "coverage": cover, "minutes_simulated": m.time / 60,
            "complete": complete, "w_min": wmin, "w_max": wmax, "field_T": col, "z": m.zc.copy(),
            "field_T_sfc_C": float(col[0] - T0), "env_T_sfc_C": float(T[0] - T0), "div_max": m.divergence_max(),
            "landed": int(on.sum()), "dx": dx, "dz": dz, "nx": nx, "ny": ny, "nz": nz, "sink_energy_J": m.sink_energy,
            "refrozen_fraction": float(L[on, 4].sum() / max(L[on, 2:4].sum(), 1e-30)),
            "finite": bool(np.isfinite(m.th).all() and np.isfinite(m.u).all()), "frames": snaps,
            "minute_snow_kg": ts[:, 0].tolist(), "minute_other_kg": ts[:, 1].tolist(), "Lx": Lx, "top": top}


def _snapshot(m: Anelastic) -> dict:
    j = m.ny // 2
    T = m.th[:, j, :] * m.exner
    n = len(m.parts[0])
    s = slice(None, None, max(1, n // 1500))
    return {"t": m.time, "T": (T - T0).astype("f4"), "dT": (T - m.th0 * m.exner).astype("f4"),
            "w": (0.5 * (m.w[:, j, 1:] + m.w[:, j, :-1])).astype("f4"), "u": m.u[:, j, :].astype("f4"),
            "qv": m.qv[:, j, :].astype("f4"), "qc": m.qc[:, j, :].astype("f4"),
            "px": m.parts[0][s].astype("f4"), "py": m.parts[1][s].astype("f4"), "pz": m.parts[2][s].astype("f4"),
            "pf": (m.parts[6][s] / np.maximum(m.parts[3][s] + m.parts[4][s], 1e-30)).astype("f4")}

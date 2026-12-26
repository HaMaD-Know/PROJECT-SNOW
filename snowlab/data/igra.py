"""NOAA/NCEI Integrated Global Radiosonde Archive v2 (public domain).

Format reference: igra2-data-format.txt (Durre et al. 2006, J. Climate 19, 53).
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import thermo as th
from ..constants import EPS, G, RD, T0
from .net import fetch

URL = "https://www.ncei.noaa.gov/pub/data/igra/data/data-por/{sid}-data.txt.zip"

# Analysis grid, metres above ground: 100 m to 6 km, 500 m to 14 km.
ZGRID = np.concatenate([np.arange(0, 6001, 100.0), np.arange(6500, 14001, 500.0)])


@dataclass
class Raw:
    time: np.datetime64
    p: np.ndarray      # Pa
    gph: np.ndarray    # m
    T: np.ndarray      # K
    dpd: np.ndarray    # K
    wdir: np.ndarray
    wspd: np.ndarray
    sfc: np.ndarray    # bool


def download(sid: str, raw_dir: Path, refresh: bool = False) -> Path:
    return fetch(URL.format(sid=sid), Path(raw_dir) / f"{sid}-data.txt.zip", refresh)


def _num(s: str, scale: float) -> float:
    try:
        v = int(s)
    except ValueError:
        return np.nan
    return np.nan if v in (-9999, -8888) else v * scale


def read(path: Path, months: set[int] | None = None, years: tuple[int, int] | None = None):
    """Yield ``Raw`` soundings."""
    with zipfile.ZipFile(path) as zf:
        with zf.open(zf.namelist()[0]) as fb:
            fh = io.TextIOWrapper(fb, encoding="ascii", errors="replace")
            line = fh.readline()
            while line:
                if not line.startswith("#"):
                    line = fh.readline()
                    continue
                y, m, d, h = int(line[13:17]), int(line[18:20]), int(line[21:23]), int(line[24:26])
                n = int(line[32:36])
                body = [fh.readline() for _ in range(n)]
                line = fh.readline()
                if months and m not in months:
                    continue
                if years and not years[0] <= y <= years[1]:
                    continue
                if h > 23:
                    continue
                rows = []
                for r in body:
                    p = _num(r[9:15], 1.0)
                    if not p > 0:           # height-only wind levels are not used
                        continue
                    T = _num(r[22:27], 0.1)
                    rh = _num(r[28:33], 0.1)
                    dpd = _num(r[34:39], 0.1)
                    if np.isnan(dpd) and rh > 0 and T == T:
                        e = rh / 100.0 * th.esat_liq(T + T0)
                        dpd = T + T0 - th.dewpoint(e)
                    rows.append((p, _num(r[16:21], 1.0), T + T0, dpd, _num(r[40:45], 1.0),
                                 _num(r[46:51], 0.1), r[1] == "1"))
                if rows:
                    a = np.array([x[:6] for x in rows], float)
                    s = np.array([x[6] for x in rows])
                    o = np.argsort(-a[:, 0], kind="stable")
                    a, s = a[o], s[o]
                    yield Raw(np.datetime64(f"{y:04d}-{m:02d}-{d:02d}T{h:02d}"),
                              a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], s)


def to_grid(r: Raw, station_elev: float, zgrid: np.ndarray = ZGRID) -> tuple[dict | None, str]:
    """Interpolate a raw sounding to ``zgrid`` (m AGL); returns (profile, reason-if-rejected)."""
    ok = np.isfinite(r.T) & (r.T > 170) & (r.T < 330)
    if ok.sum() < 5:
        return None, "fewer than 5 temperature levels"
    p, T, gph, dpd, sfc = r.p[ok], r.T[ok], r.gph[ok], r.dpd[ok], r.sfc[ok]
    keep = np.concatenate([[True], np.diff(p) < 0])
    p, T, gph, dpd, sfc = p[keep], T[keep], gph[keep], dpd[keep], sfc[keep]
    if p[-1] > 50000 or len(p) < 5:
        return None, "does not reach 500 hPa"
    has_q = np.isfinite(dpd) & (dpd >= 0) & (dpd < 60)
    if has_q.sum() < 3 or p[has_q][-1] > 70000:
        return None, "humidity missing below 700 hPa"
    lp = np.log(p)
    # Interpolate dew-point depression in ln p; hold the topmost value above it.
    d = np.interp(-lp, -lp[has_q], dpd[has_q])
    e = th.esat_liq_a(T - d)
    q = EPS * e / (p - e)
    tv = T * (1 + q / EPS) / (1 + q)
    dz = -RD * 0.5 * (tv[1:] + tv[:-1]) * np.diff(lp) / G
    z = np.concatenate([[0.0], np.cumsum(dz)])
    # Anchor: the flagged surface level, else the lowest level carrying a reported height.
    if sfc[0]:
        z0 = 0.0
    else:
        g_ok = np.isfinite(gph)
        if not g_ok.any():
            return None, "no surface level and no reported height"
        k = int(np.argmax(g_ok))
        z0 = gph[k] - station_elev - z[k]
        if z0 > 400:
            return None, "lowest level more than 400 m above ground"
        if z0 < -150:
            return None, "surface pressure/height inconsistent"
    z = z + z0
    g_ok = np.isfinite(gph) & (p > 30000)
    if g_ok.any() and np.max(np.abs(z[g_ok] + station_elev - gph[g_ok])) > 120:
        return None, "hydrostatic check failed (>120 m)"
    lapse = np.diff(T) / np.maximum(np.diff(z), 1.0)
    if np.any((lapse < -0.020) & (np.diff(z) > 150)):
        return None, "super-adiabatic layer (>20 K/km)"
    if z[-1] < zgrid[0] + 5000:
        return None, "too shallow"
    out = {"T": np.interp(zgrid, z, T), "p": np.exp(np.interp(zgrid, z, lp)), "dpd": np.interp(zgrid, z, d)}
    top = zgrid > z[-1]
    out["T"][top] = np.nan
    if z[0] > 0:                          # short extrapolation to the ground
        lo = zgrid < z[0]
        g0 = np.clip((T[1] - T[0]) / max(z[1] - z[0], 1.0), -0.0098, 0.0)
        out["T"][lo] = T[0] + g0 * (zgrid[lo] - z[0])
        out["p"][lo] = p[0] * np.exp(G * (z[0] - zgrid[lo]) / (RD * T[0]))
    # Wind: use every level that has it, including those without temperature.
    w = np.isfinite(r.wdir) & np.isfinite(r.wspd) & (r.wspd < 120)
    if w.sum() >= 2:
        zz = np.interp(-np.log(r.p[w]), -lp, z)
        a = np.deg2rad(r.wdir[w])
        o = np.argsort(zz)
        out["u"] = np.interp(zgrid, zz[o], (-r.wspd[w] * np.sin(a))[o])
        out["v"] = np.interp(zgrid, zz[o], (-r.wspd[w] * np.cos(a))[o])
    else:
        out["u"] = np.full_like(zgrid, np.nan)
        out["v"] = np.full_like(zgrid, np.nan)
    return out, ""

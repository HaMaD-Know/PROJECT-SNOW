"""Build the precipitation-phase validation set: radiosondes paired with observed surface weather.

Human- or automatically-reported snow/rain (WMO codes 4677 / 4680) within 75 minutes of a
radiosonde launch at the same airport or observatory gives an independent test of the
melting model: the model sees only the sounding, the observation says what reached the ground.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import PROCESSED
from . import igra, isd

# igra id, isd id, igra station elevation, first year, last year
STATIONS = {
    "Buffalo NY": ("USM00072528", "72528014733", 218.4, 2008, 2024),
    "Albany NY": ("USM00072518", "72518014735", 88.0, 2008, 2024),
    "Sapporo": ("JAM00047412", "47412099999", 17.5, 2000, 2025),
    "Srinagar": ("INM00042027", "42027099999", 1585.0, 1973, 2025),
}


def classify(mw: int, aw: int) -> int:
    """1 snow, 0 rain, -1 mixed / other / none. Showers count with their phase; drizzle is rain."""
    if mw >= 0:
        if 70 <= mw <= 79 and mw != 79 or mw in (85, 86):
            return 1
        if 50 <= mw <= 55 or 60 <= mw <= 65 or mw in (80, 81, 82):
            return 0
        if mw in (56, 57, 66, 67, 68, 69, 79, 83, 84, 87, 88, 89, 90):
            return -1
    if aw >= 0:
        if 70 <= aw <= 73 or 85 <= aw <= 87:
            return 1
        if 50 <= aw <= 53 or 60 <= aw <= 63 or 80 <= aw <= 84:
            return 0
    return -1


def build(raw_dir: Path, max_per_station: int = 400, t_window=(-6.0, 9.0), seed: int = 1) -> dict:
    """Keep the difficult band: surface temperature between -6 and +9 degC."""
    rng = np.random.default_rng(seed)
    zg = igra.ZGRID[igra.ZGRID <= 8000]
    keep = {k: [] for k in ("T", "p", "dpd", "u", "v")}
    meta = []
    for name, (sid, wid, elev, y0, y1) in STATIONS.items():
        s = isd.read(isd.download(wid, range(y0, y1 + 1), raw_dir))
        if not len(s["time"]):
            continue
        cls = np.array([classify(a, b) for a, b in zip(s["mw"], s["aw"])])
        cand = []
        for r in igra.read(igra.download(sid, raw_dir), months={1, 2, 3, 4, 10, 11, 12}, years=(y0, y1)):
            t = r.time.astype("datetime64[m]")
            a, b = np.searchsorted(s["time"], [t - np.timedelta64(75, "m"), t + np.timedelta64(76, "m")])
            near = cls[a:b][cls[a:b] >= 0]
            mixed = any(mw in (68, 69, 83, 84, 66, 67, 56, 57, 79) for mw in s["mw"][a:b])
            if len(near) == 0 or near.min() != near.max() or mixed:
                continue
            g, _ = igra.to_grid(r, elev, zg)
            if g is None or not np.isfinite(g["T"]).all():
                continue
            if not t_window[0] <= g["T"][0] - 273.15 <= t_window[1]:
                continue
            cand.append((str(t), int(near[0]), g))
        if len(cand) > max_per_station:
            idx = np.sort(rng.choice(len(cand), max_per_station, replace=False))
            cand = [cand[i] for i in idx]
        for t, c, g in cand:
            for k in keep:
                keep[k].append(g[k])
            meta.append((name, t, c))
        print(f"  {name}: {len(cand)} paired soundings, {sum(c[1] for c in cand)} with snow", flush=True)
    out = {"z": zg, "station": np.array([m[0] for m in meta]), "time": np.array([m[1] for m in meta]),
           "snow": np.array([m[2] for m in meta], "i1")}
    for k in keep:
        out[k] = np.array(keep[k], "f4")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED / "phase_validation.npz", **out)
    return out

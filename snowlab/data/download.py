"""Historical-weather downloader and dataset builder.

Everything used here is public and needs no account:
  NOAA IGRA v2 radiosondes, NOAA ISD hourly reports, NOAA GHCN-Daily, SRTM terrain, ERA5 (Google ARCO).
Compact processed files ship with the repository, so this is only needed to refresh or extend them.
"""
from __future__ import annotations

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..config import PROCESSED, RAW, SITE
from .igra import ZGRID


def _merge_era5(new: dict[str, tuple[dict, dict]]):
    path = PROCESSED / "era5_cases.npz"
    prof, sfc = ("T", "q", "p", "u", "v"), ("t2m", "d2m", "ps", "zs", "precip", "snow")
    have: dict[str, dict] = {}
    if path.exists():
        with np.load(path) as f:
            for i, t in enumerate(f["time"]):
                have[str(t)] = {k: f[k][i] for k in prof + sfc}
    for t, (g, c) in new.items():
        have[t] = {**{k: np.float32(g[k]) for k in prof}, **{k: np.float32(c[k]) for k in sfc}}
    ts = sorted(have)
    tmp = path.with_name("era5_tmp.npz")
    np.savez_compressed(tmp, time=np.array(ts), z=ZGRID, **{k: np.array([have[t][k] for t in ts], "f4") for k in prof + sfc})
    tmp.replace(path)


def era5_cases(times: list[str], workers: int = 3, log=print) -> int:
    """Fetch ERA5 columns at the site for the given hours (about 70 MB of traffic each)."""
    from . import era5
    path = PROCESSED / "era5_cases.npz"
    have = set()
    if path.exists():
        with np.load(path) as f:
            have = {str(t) for t in f["time"]}
    todo = [t for t in times if t not in have]

    def one(t):
        try:
            c = era5.column(dt.datetime.fromisoformat(t + ":00"), SITE.lat, SITE.lon)
            return t, (era5.to_grid(c, ZGRID), c)
        except Exception as exc:
            log(f"  ERA5 {t}: {type(exc).__name__}: {exc}")
            return t, None
    done = {}
    with ThreadPoolExecutor(workers) as ex:
        for t, r in ex.map(one, todo):
            if r:
                done[t] = r
                log(f"  ERA5 {t} ok ({len(done)}/{len(todo)})")
    if done:
        _merge_era5(done)
    return len(done)


def terrain(log=print):
    from .terrain import patch
    near = patch(SITE.lat, SITE.lon, 1.5, 101, RAW)       # 30 m sampling around the field
    wide = patch(SITE.lat, SITE.lon, 60.0, 161, RAW)      # regional relief: valley, Himalaya, Patkai
    np.savez_compressed(PROCESSED / "terrain.npz", near=near, near_half_km=1.5, wide=wide, wide_half_km=60.0)
    c = near[50, 50]
    rel = {"site_elevation_m": float(c), "min_1500m": float(np.nanmin(near)), "max_1500m": float(np.nanmax(near)),
           "std_1500m": float(np.nanstd(near))}
    log(f"  terrain: {rel}")
    return rel


def build_all(era5_top: int = 30, phase: bool = True, workers: int = 4, log=print) -> dict:
    from .. import climate
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    out = {"built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    log("1/6 surface reports and daily records")
    out["surface"] = climate.build_surface(RAW)
    log("2/6 radiosondes")
    out["soundings"] = climate.build_soundings(RAW, workers)
    snd = climate.Soundings()
    out["crosscheck"] = climate.surface_crosscheck(snd)
    log("3/6 ranking of snow analogues (a minute or two)")
    out["analogues"] = climate.rank_analogues(climate.Soundings(), workers)
    log("4/6 terrain")
    out["terrain"] = terrain(log)
    if phase:
        log("5/6 snow/rain validation stations")
        from .phase import build
        out["phase_cases"] = int(len(build(RAW)["snow"]))
    if era5_top:
        log("6/6 ERA5 columns for the closest analogues")
        out["era5"] = era5_cases(climate.top_times(climate.Soundings(), era5_top), log=log)
    (PROCESSED / "manifest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out

"""NOAA GHCN-Daily station series (public domain)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .net import fetch

URL = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{sid}.csv"


def download(sid: str, raw_dir: Path) -> Path:
    return fetch(URL.format(sid=sid), Path(raw_dir) / f"ghcnd_{sid}.csv")


def read(path: Path) -> dict[str, np.ndarray]:
    """Daily TMIN/TMAX/TAVG (degC) and PRCP (mm); NOAA-flagged values are dropped."""
    d: dict[str, dict[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 6 or row[2] not in ("TMIN", "TMAX", "TAVG", "PRCP") or row[5].strip():
                continue
            d.setdefault(row[1], {})[row[2]] = int(row[3]) * 0.1
    days = sorted(d)
    out = {"date": np.array([f"{x[:4]}-{x[4:6]}-{x[6:]}" for x in days], "datetime64[D]")}
    for k in ("TMIN", "TMAX", "TAVG", "PRCP"):
        out[k] = np.array([d[x].get(k, np.nan) for x in days], "f4")
    return out


def qc_tmin(g: dict[str, np.ndarray], max_drop: float = 11.0) -> np.ndarray:
    """Mask of implausible TMIN values that NOAA's own checks let through.

    TAVG here is the mean of the synoptic reports of the same day, an independent
    value.  A minimum further than ``max_drop`` below it, above TMAX, or an isolated
    dip of > 6 K against both neighbouring days is treated as an entry error.
    """
    t = g["TMIN"].astype(float)
    bad = np.zeros(t.shape, bool)
    with np.errstate(invalid="ignore"):
        bad |= (g["TAVG"] - t) > max_drop
        bad |= t > g["TMAX"]
        prev, nxt = np.roll(t, 1), np.roll(t, -1)
        dd = np.diff(g["date"]).astype(int)
        p_ok = np.concatenate([[False], dd == 1])
        n_ok = np.concatenate([dd == 1, [False]])
        bad |= p_ok & n_ok & (prev - t > 6) & (nxt - t > 6)
        # exact zeros in this subtropical series are a known missing-value artefact
        bad |= (t == 0.0) & (g["TMAX"] > 20)
    return bad & np.isfinite(t)

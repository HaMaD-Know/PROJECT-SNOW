"""SRTM 1-arcsecond terrain (public domain, AWS Terrain Tiles 'skadi' layout)."""
from __future__ import annotations

import gzip
import math
from pathlib import Path

import numpy as np

from .net import fetch

URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{b}/{n}.hgt.gz"


def _tile(lat: float, lon: float) -> str:
    a, o = math.floor(lat), math.floor(lon)
    return f"{'N' if a >= 0 else 'S'}{abs(a):02d}{'E' if o >= 0 else 'W'}{abs(o):03d}"


def load_tile(lat: float, lon: float, raw_dir: Path) -> np.ndarray:
    n = _tile(lat, lon)
    f = fetch(URL.format(b=n[:3], n=n), Path(raw_dir) / f"{n}.hgt.gz")
    a = np.frombuffer(gzip.decompress(f.read_bytes()), ">i2")
    m = int(round(len(a) ** 0.5))
    return a.reshape(m, m).astype("f4")


def patch(lat: float, lon: float, half_km: float, n: int, raw_dir: Path) -> np.ndarray:
    """n x n elevations (row 0 = north) on a square centred on (lat, lon); may span tiles."""
    dlat = half_km / 111.2
    dlon = dlat / math.cos(math.radians(lat))
    la = np.linspace(lat + dlat, lat - dlat, n)
    lo = np.linspace(lon - dlon, lon + dlon, n)
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    out = np.full((n, n), np.nan, "f4")
    for a in np.unique(np.floor(LA)):
        for o in np.unique(np.floor(LO)):
            t = load_tile(a + 0.5, o + 0.5, raw_dir)
            m = (np.floor(LA) == a) & (np.floor(LO) == o)
            r = np.rint((a + 1 - LA[m]) * (t.shape[0] - 1)).astype(int)
            c = np.rint((LO[m] - o) * (t.shape[1] - 1)).astype(int)
            out[m] = t[r, c]
    out[out < -400] = np.nan
    return out

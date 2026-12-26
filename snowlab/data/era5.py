"""ERA5 point columns from Google's public ARCO-ERA5 archive (no account needed).

Every hourly 37-level field is one ~85 MB Blosc chunk.  Blosc compresses in independent
512 KiB blocks, so only the 37 blocks holding the requested grid point are downloaded.

Contains modified Copernicus Climate Change Service information (ERA5, Hersbach et al. 2020).
"""
from __future__ import annotations

import datetime as dt
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..constants import EPS, G
from .net import get

BASE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/"
LEVELS = np.array([1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450,
                   500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]) * 100.0
NY, NX = 721, 1440


def _read(var: str, when: dt.datetime, lat: float, lon: float, nlev: int) -> np.ndarray:
    try:
        from numcodecs import blosc
    except ImportError as exc:
        raise RuntimeError("ERA5 access needs the 'numcodecs' package (pip install numcodecs)") from exc
    t = int((when - dt.datetime(1900, 1, 1)).total_seconds() // 3600)
    url = f"{BASE}{var}/{t}." + ("0.0.0" if nlev > 1 else "0.0")
    head = get(url, (0, 15))
    ver, vlz, flags, ts, nbytes, bsize, cbytes = struct.unpack("<BBBBIII", head)
    if ts != 4 or nbytes != nlev * NY * NX * 4:
        raise ValueError(f"unexpected ERA5 chunk layout for {var}")
    i, j = round((90 - lat) / 0.25), round((lon % 360) / 0.25) % NX
    offs = [4 * (k * NY * NX + i * NX + j) for k in range(nlev)]
    nblk = (nbytes + bsize - 1) // bsize
    if nblk == 1 or flags & 0x2:     # a single block or stored uncompressed: read it all
        raw = np.frombuffer(blosc.decompress(get(url)), "<f4")
        return raw[[o // 4 for o in offs]].astype(float)
    starts = np.frombuffer(get(url, (16, 16 + 4 * nblk - 1)), "<i4")
    order = np.append(np.sort(starts), cbytes)
    need = sorted({o // bsize for o in offs})

    def block(b: int):
        a = int(starts[b])
        end = int(order[np.searchsorted(order, a, side="right")])
        size = min(bsize, nbytes - b * bsize)
        if size != bsize:
            raise ValueError("grid point falls in the trailing partial block")
        d = get(url, (a, end - 1))
        mini = struct.pack("<BBBBIIIi", ver, vlz, flags, ts, size, size, 20 + len(d), 20) + d
        return b, np.frombuffer(blosc.decompress(mini), "<f4")

    with ThreadPoolExecutor(12) as ex:
        blocks = dict(ex.map(block, need))
    return np.array([blocks[o // bsize][(o % bsize) // 4] for o in offs], float)


def column(when: dt.datetime, lat: float, lon: float) -> dict:
    """T, q, u, v, geopotential height on pressure levels plus selected surface fields."""
    out: dict = {"p": LEVELS[::-1].copy()}
    for k, v in (("T", "temperature"), ("sh", "specific_humidity"), ("u", "u_component_of_wind"),
                 ("v", "v_component_of_wind"), ("gz", "geopotential"),
                 ("clwc", "specific_cloud_liquid_water_content"), ("ciwc", "specific_cloud_ice_water_content")):
        out[k] = _read(v, when, lat, lon, 37)[::-1]
    sh = np.maximum(out.pop("sh"), 0)
    out["q"] = sh / (1 - sh)
    out["z"] = out.pop("gz") / G
    for k, v in (("t2m", "2m_temperature"), ("d2m", "2m_dewpoint_temperature"), ("ps", "surface_pressure"),
                 ("zs", "geopotential_at_surface"), ("precip", "mean_total_precipitation_rate"),
                 ("snow", "mean_snowfall_rate")):
        out[k] = float(_read(v, when, lat, lon, 1)[0])
    out["zs"] /= G
    return out


def to_grid(c: dict, zgrid: np.ndarray) -> dict:
    """Interpolate an ERA5 column to metres above the model surface."""
    z = c["z"] - c["zs"]
    m = z > 10
    e2 = None
    from .. import thermo as th
    e2 = th.esat_liq(c["d2m"])
    zz = np.concatenate([[2.0], z[m]])
    T = np.concatenate([[c["t2m"]], c["T"][m]])
    q = np.concatenate([[EPS * e2 / (c["ps"] - e2)], c["q"][m]])
    p = np.concatenate([[c["ps"]], c["p"][m]])
    u = np.concatenate([[c["u"][m][0] * 0.6], c["u"][m]])
    v = np.concatenate([[c["v"][m][0] * 0.6], c["v"][m]])
    o = {"T": np.interp(zgrid, zz, T), "q": np.interp(zgrid, zz, q),
         "p": np.exp(np.interp(zgrid, zz, np.log(p))), "u": np.interp(zgrid, zz, u), "v": np.interp(zgrid, zz, v)}
    return o

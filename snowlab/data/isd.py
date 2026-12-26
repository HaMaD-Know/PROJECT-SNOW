"""NOAA Integrated Surface Database, "global-hourly" CSV (public domain; AWS open-data mirror)."""
from __future__ import annotations

import csv
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .net import fetch

URL = "https://noaa-global-hourly-pds.s3.amazonaws.com/{year}/{sid}.csv"
_BAD = {"2", "3", "6", "7"}   # ISD quality codes: suspect / erroneous


def _val(s: str, missing: str, scale: float) -> float:
    a = s.split(",")
    if len(a) < 2 or a[0].lstrip("+") == missing or a[1] in _BAD:
        return np.nan
    try:
        return int(a[0]) * scale
    except ValueError:
        return np.nan


def download(sid: str, years, raw_dir: Path) -> list[Path]:
    def one(y):
        try:
            return fetch(URL.format(year=y, sid=sid), Path(raw_dir) / f"isd_{sid}_{y}.csv")
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return None
            raise
    with ThreadPoolExecutor(8) as ex:
        return [p for p in ex.map(one, years) if p]


def read(paths, months: set[int] | None = None, hours: set[int] | None = None) -> dict[str, np.ndarray]:
    """Columns: time, T (degC), Td, wspd (m/s), wdir, mw (manual WMO code 4677), aw (automatic 4680), prec."""
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                t = r["DATE"]
                if months and int(t[5:7]) not in months:
                    continue
                if hours is not None and int(t[11:13]) not in hours:
                    continue
                w = (r.get("WND") or "").split(",")
                spd = dr = np.nan
                if len(w) == 5:
                    if w[3] != "9999" and w[4] not in _BAD:
                        spd = int(w[3]) * 0.1
                    if w[0] != "999" and w[1] not in _BAD:
                        dr = float(w[0])
                mw = [int(r[k].split(",")[0]) for k in ("MW1", "MW2", "MW3", "MW4") if r.get(k)]
                aw = [int(r[k].split(",")[0]) for k in ("AW1", "AW2", "AW3", "AW4") if r.get(k)]
                pr = np.nan
                a = (r.get("AA1") or "").split(",")
                if len(a) == 4 and a[1] != "9999" and a[3] not in _BAD:
                    pr = int(a[1]) * 0.1
                rows.append((t[:16], _val(r["TMP"], "9999", 0.1), _val(r["DEW"], "9999", 0.1), spd, dr,
                             max(mw, default=-1), max(aw, default=-1), pr))
    rows.sort(key=lambda x: x[0])
    cols = list(zip(*rows)) if rows else [[]] * 8
    out = {"time": np.array(cols[0], "datetime64[m]")}
    for k, c in zip(("T", "Td", "wspd", "wdir"), cols[1:5]):
        out[k] = np.array(c, "f4")
    out["mw"] = np.array(cols[5], "i2")
    out["aw"] = np.array(cols[6], "i2")
    out["prec"] = np.array(cols[7], "f4")
    return out

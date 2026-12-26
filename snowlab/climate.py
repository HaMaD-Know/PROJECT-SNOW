"""Historical analysis for Dibrugarh: radiosonde summary, surface extremes, snow analogues."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import PROCESSED, SITE
from .constants import EPS, G, T0
from .data import ghcn, igra, isd
from .physics import particles as pt
from .thermo import cape_cin, esat_liq_a, wet_bulb, wet_bulb_a

ZG = igra.ZGRID
COLD_MONTHS = (11, 12, 1, 2, 3)


def _q(T, p, dpd):
    e = np.minimum(esat_liq_a(T - dpd), 0.5 * p)
    return EPS * e / (p - e)


def _summary(prof: dict) -> dict:
    """Scalar diagnostics of one gridded sounding (prof has z, T, q, p, u, v)."""
    z, T, q, p = prof["z"], prof["T"], prof["q"], prof["p"]
    tw = wet_bulb_a(T, q, p)
    fzl = pt.freezing_level(z, T)
    wbz = pt.wet_bulb_zero(z, T, q, p)
    rh = (q * p / (EPS + q)) / esat_liq_a(T)
    lowc = z <= 6000
    pw = float(np.sum(0.5 * (q[1:] + q[:-1]) * -np.diff(p)) / G)
    wspd = np.hypot(prof["u"], prof["v"])
    low3 = z <= max(wbz, 500)
    # Deepest near-saturated layer that is colder than -5 degC: can the column make snow at all?
    moist_cold = (rh > 0.85) & (T < T0 - 5) & (z < 10000)
    dz = np.gradient(z)
    cape, cin = cape_cin(p, T, q, z)
    return {"t_sfc": T[0] - T0, "tw_sfc": tw[0] - T0, "fzl": fzl, "wbz": wbz, "pw": pw,
            "t850": float(np.interp(-85000, -p, T)) - T0, "t700": float(np.interp(-70000, -p, T)) - T0,
            "t500": float(np.interp(-50000, -p, T)) - T0, "rh_low": float(rh[lowc][:31].mean()),
            "wind_low": float(np.nanmean(wspd[low3])) if np.isfinite(wspd[low3]).any() else np.nan,
            "snow_cloud_depth": float(dz[moist_cold].sum()), "cape": cape, "cin": cin,
            "melt_energy": float(np.sum(np.maximum(tw - T0, 0)[:-1] * np.diff(z)))}


def _fill(T, p):
    """Extend a profile whose balloon burst below 14 km (isothermal; far above anything relevant)."""
    bad = ~np.isfinite(T)
    if bad.any():
        k = np.nonzero(~bad)[0][-1]
        T = T.copy()
        T[bad] = np.maximum(T[k] - 0.0065 * (ZG[bad] - ZG[k]), 200.0)
        p = p.copy()
        p[bad] = p[k] * np.exp(-G * (ZG[bad] - ZG[k]) / (287.04 * 0.5 * (T[bad] + T[k])))
    return T, p


def build_soundings(raw_dir: Path, workers: int = 4) -> dict:
    """Parse every Dibrugarh sounding, run QC, compute diagnostics, save compact archives."""
    path = igra.download(SITE.igra_station, raw_dir)
    profs, times, rej = [], [], {}
    for r in igra.read(path):
        g, why = igra.to_grid(r, SITE.station_elev_m)
        if g is None:
            rej[why] = rej.get(why, 0) + 1
            continue
        g["T"], g["p"] = _fill(g["T"], g["p"])
        g["q"] = _q(g["T"], g["p"], g["dpd"])
        g["z"] = ZG
        profs.append(g)
        times.append(r.time)
    _summary(profs[0])
    with ThreadPoolExecutor(workers) as ex:
        summ = list(ex.map(_summary, profs))
    t = np.array(times, "datetime64[h]")
    s = {k: np.array([x[k] for x in summ], "f4") for k in summ[0]}
    mon = t.astype("datetime64[M]").astype(int) % 12 + 1
    # Climatological outlier check (robust z-score by month); flagged, never silently deleted.
    flag = np.zeros(len(t), bool)
    for m in range(1, 13):
        sel = mon == m
        for k in ("t850", "t700", "t500", "t_sfc"):
            x = s[k][sel]
            med = np.median(x)
            mad = 1.4826 * np.median(np.abs(x - med))
            flag[np.nonzero(sel)[0][np.abs(x - med) > 4.5 * mad]] = True
    s["outlier"] = flag
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED / "dibrugarh_summary.npz", time=t, month=mon.astype("i1"), **s)
    cold = np.isin(mon, COLD_MONTHS)
    arr = lambda k, sc: np.round(np.array([profs[i][k] for i in np.nonzero(cold)[0]]) * sc)
    np.savez_compressed(
        PROCESSED / "dibrugarh_cold_profiles.npz", z=ZG, time=t[cold],
        T_cK=arr("T", 100).astype("u2"), dpd_cK=np.minimum(arr("dpd", 100), 9000).astype("u2"),
        p_4Pa=arr("p", 0.25).astype("u2"),
        u_dms=np.nan_to_num(arr("u", 10), nan=-32000).astype("i2"),
        v_dms=np.nan_to_num(arr("v", 10), nan=-32000).astype("i2"))
    return {"accepted": len(t), "rejected": rej, "cold": int(cold.sum()), "outliers": int(flag.sum())}


class Soundings:
    """Cold-season (Nov-Mar) profiles with on-demand decoding."""

    def __init__(self, path: Path | None = None):
        with np.load(path or PROCESSED / "dibrugarh_cold_profiles.npz") as f:
            self.z = f["z"].astype(float)
            self.time = f["time"]
            self._T, self._d, self._p = f["T_cK"], f["dpd_cK"], f["p_4Pa"]
            self._u, self._v = f["u_dms"], f["v_dms"]
        with np.load(PROCESSED / "dibrugarh_summary.npz") as f:
            full = {k: f[k] for k in f.files}
        m = np.isin(full["month"], COLD_MONTHS)
        self.summary = {k: v[m] for k, v in full.items()}
        self.all = full
        assert np.array_equal(self.summary["time"], self.time)
        # Wind QC: a mean over 25 m/s in the lowest kilometres of this sheltered valley is a
        # unit/decoding error (13 soundings).  Missing or rejected winds are replaced by the
        # station median profile, never by calm air, because calm air would flatter the device.
        spd = np.hypot(self._u / 10.0, self._v / 10.0)
        miss = (self._u == -32000).any(axis=1)
        bad = miss | (spd[:, self.z <= 3000].mean(axis=1) > 25.0)
        self.wind_imputed = bad
        self._umed = np.median(self._u[~bad] / 10.0, axis=0)
        self._vmed = np.median(self._v[~bad] / 10.0, axis=0)
        ms = np.median(spd[~bad], axis=0)
        f = ms / np.maximum(np.hypot(self._umed, self._vmed), 0.1)
        self._umed, self._vmed = self._umed * f, self._vmed * f
        self.summary["wind_low"] = np.where(bad, np.nan, self.summary["wind_low"])

    def __len__(self):
        return len(self.time)

    def profile(self, i: int) -> dict:
        T = self._T[i] / 100.0
        p = self._p[i] * 4.0
        q = _q(T, p, self._d[i] / 100.0)
        if self.wind_imputed[i]:
            u, v = self._umed, self._vmed
        else:
            u, v = self._u[i] / 10.0, self._v[i] / 10.0
        return {"z": self.z, "T": T, "q": q, "p": p, "u": u, "v": v, "time": str(self.time[i]),
                "wind_imputed": bool(self.wind_imputed[i])}

    def index_of(self, time: str) -> int:
        k = np.nonzero(self.time == np.datetime64(time, "h"))[0]
        if not len(k):
            raise KeyError(f"no cold-season sounding at {time}")
        return int(k[0])


def rank_analogues(snd: Soundings, workers: int = 4) -> dict:
    """Uniform cooling each cold-season sounding would need for half the snow to land frozen."""
    def one(i):
        pr = snd.profile(i)
        return pt.cooling_needed(pr, 0.5, 2.0, dz=25.0, nbins=10)
    one(0)
    with ThreadPoolExecutor(workers) as ex:
        dT = np.array(list(ex.map(one, range(len(snd)))), "f4")
    np.savez_compressed(PROCESSED / "dibrugarh_analogues.npz", time=snd.time, cooling_needed=dT)
    return {"min": float(dT.min()), "n": len(dT)}


def build_surface(raw_dir: Path) -> dict:
    paths = isd.download("42314099999", range(1942, 2026), raw_dir)
    s = isd.read(paths)
    np.savez_compressed(PROCESSED / "dibrugarh_surface.npz", **s)
    g = ghcn.read(ghcn.download("IN003050500", raw_dir))
    g["tmin_bad"] = ghcn.qc_tmin(g)
    np.savez_compressed(PROCESSED / "dibrugarh_daily.npz", **g)
    return {"hourly": len(s["time"]), "daily": len(g["date"]), "tmin_rejected": int(g["tmin_bad"].sum())}


def snow_report_audit(h: dict, g: dict) -> list[dict]:
    """Every synoptic report carrying a snow code (WMO 4677: 70-79, 85, 86), checked against
    the temperatures of the surrounding day.  Snow reaches the ground only with a wet bulb
    near or below about +1.5 degC, so a same-day maximum far above that refutes the code."""
    code = ((h["mw"] >= 70) & (h["mw"] <= 79)) | (h["mw"] == 85) | (h["mw"] == 86)
    out = []
    for i in np.nonzero(code)[0]:
        t = h["time"][i]
        near = (np.abs((h["time"] - t).astype(int)) <= 12 * 60) & np.isfinite(h["T"])
        tmin = float(h["T"][near].min()) if near.any() else None
        tmax = float(h["T"][near].max()) if near.any() else None
        j = np.nonzero(g["date"] == t.astype("datetime64[D]"))[0]
        tavg = float(g["TAVG"][j[0]]) if len(j) and np.isfinite(g["TAVG"][j[0]]) else None
        nearest = None
        if near.any():
            k = np.nonzero(near)[0]
            nearest = float(h["T"][k[np.argmin(np.abs((h["time"][k] - t).astype(int)))]])
        cred = nearest is not None and nearest < 3.0 and (tmax is None or tmax < 8.0)
        out.append({"time": str(t), "code": int(h["mw"][i]),
                    "temperature_reported": bool(np.isfinite(h["T"][i])),
                    "nearest_T": nearest, "Tmin_24h": tmin, "Tmax_24h": tmax, "daily_mean": tavg,
                    "credible": bool(cred)})
    return out

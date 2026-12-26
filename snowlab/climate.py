"""Historical analysis for Dibrugarh: radiosonde summary, surface extremes, snow analogues."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import PROCESSED, SITE
from .constants import CPD, EPS, G, P00, RD, T0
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
        # Stability QC: air cannot stay more than ~2 K potentially colder than air beneath it; it would
        # overturn within minutes.  Such a profile (e.g. 11.0 degC at the ground, 1.9 degC at 200 m on
        # 2007-12-09) is an instrument fault.  Applied to every sounding, whatever it implies for snow.
        low = self.z <= 3000
        th = (self._T[:, low] / 100.0) * (P00 / (self._p[:, low] * 4.0)) ** (RD / CPD)
        self.instability = (np.maximum.accumulate(th, axis=1) - th).max(axis=1)
        # Record QC: a surface value more than 2.5 K below the lowest credible daily minimum of the station
        # (3.9 degC in 12,939 days) is an instrument fault, e.g. 0.2 degC on 2004-01-12, with 16.2 degC reported 3 h later.
        with np.load(PROCESSED / "dibrugarh_daily.npz") as f:
            self.record_min = float(np.nanmin(f["TMIN"][~f["tmin_bad"]]))
        self.below_record = self.summary["t_sfc"] < self.record_min - 2.5
        x = PROCESSED / "dibrugarh_crosscheck.npz"
        n = len(self.time)
        self.synop_T, self.mismatch = np.full(n, np.nan), np.zeros(n, bool)
        if x.exists():
            with np.load(x) as f:
                if len(f["time"]) == n:
                    self.synop_T, self.mismatch = f["synop_T"], f["mismatch"]

    def credible(self) -> np.ndarray:
        """Soundings usable as evidence: not a climatological outlier, humidity sensor alive, no
        impossible lapse rate, surface not far below the station record, and not contradicted by the synoptic report."""
        s = self.summary
        return ~s["outlier"].astype(bool) & (s["rh_low"] > 0.15) & (self.instability <= 2.0) & ~self.below_record & ~self.mismatch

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
                "wind_imputed": bool(self.wind_imputed[i]), "index": int(i)}

    def index_of(self, time: str) -> int:
        k = np.nonzero(self.time == np.datetime64(time, "h"))[0]
        if not len(k):
            raise KeyError(f"no cold-season sounding at {time}")
        return int(k[0])


def surface_crosscheck(snd: Soundings) -> dict:
    """Compare each sounding's surface temperature with the independent synoptic report at the same
    airfield within 100 minutes.  A difference above 2.5 K means one record is wrong, so the
    sounding is not trusted as evidence of an extreme."""
    with np.load(PROCESSED / "dibrugarh_surface.npz") as f:
        ok = np.isfinite(f["T"])
        ht, T = f["time"][ok], f["T"][ok]
    st = snd.time.astype("datetime64[m]")
    w = np.timedelta64(100, "m")
    a, b = np.searchsorted(ht, st - w), np.searchsorted(ht, st + w)
    obs = np.full(len(st), np.nan, "f4")
    for i in np.nonzero(b > a)[0]:
        k = a[i] + np.argmin(np.abs(ht[a[i]:b[i]] - st[i]))
        obs[i] = T[k]
    d = snd.summary["t_sfc"] - obs
    bad = np.abs(d) > 2.5
    np.savez_compressed(PROCESSED / "dibrugarh_crosscheck.npz", time=snd.time, synop_T=obs, mismatch=bad)
    return {"paired": int(np.isfinite(d).sum()), "median_diff_K": float(np.nanmedian(d)), "mismatched": int(bad.sum())}


def rank_analogues(snd: Soundings, workers: int = 4) -> dict:
    """Uniform cooling each cold-season sounding would need for half the snow to land frozen."""
    def one(i):
        pr = snd.profile(i)
        return pt.cooling_needed(pr, 0.5, 2.0)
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
        near = (np.abs(h["time"] - t) <= np.timedelta64(720, "m")) & np.isfinite(h["T"])
        tmin = float(h["T"][near].min()) if near.any() else None
        tmax = float(h["T"][near].max()) if near.any() else None
        j = np.nonzero(g["date"] == t.astype("datetime64[D]"))[0]
        tavg = float(g["TAVG"][j[0]]) if len(j) and np.isfinite(g["TAVG"][j[0]]) else None
        nearest = None
        if near.any():
            k = np.nonzero(near)[0]
            nearest = float(h["T"][k[np.argmin(np.abs(h["time"][k] - t))]])
        cred = nearest is not None and nearest < 3.0 and (tmax is None or tmax < 8.0)
        out.append({"time": str(t), "code": int(h["mw"][i]),
                    "temperature_reported": bool(np.isfinite(h["T"][i])),
                    "nearest_T": nearest, "Tmin_24h": tmin, "Tmax_24h": tmax, "daily_mean": tavg,
                    "credible": bool(cred)})
    return out


def top_times(snd: Soundings, n: int) -> list[str]:
    """Hours of the ``n`` credible soundings closest to snow."""
    with np.load(PROCESSED / "dibrugarh_analogues.npz") as f:
        d = f["cooling_needed"]
    c = snd.credible()
    return [str(snd.time[i]) for i in np.argsort(d, kind="stable") if c[i]][:n]


def extreme_value(snd: Soundings, nboot: int = 200, seed: int = 0) -> dict:
    """Annual minima of 'cooling needed' and two extreme-value fits of the chance of reaching zero.

    GEV follows the data (here it has a finite end point); Gumbel has an unbounded tail and is the
    more permissive choice.  Both extrapolate from a few dozen winters and assume a stationary climate."""
    from scipy.stats import genextreme, gumbel_r
    with np.load(PROCESSED / "dibrugarh_analogues.npz") as f:
        d = f["cooling_needed"].astype(float)
    ok = snd.credible() & (d < 39)
    yr = snd.time.astype("datetime64[Y]").astype(int) + 1970
    mon = snd.summary["month"]
    winter = np.where(mon >= 11, yr + 1, yr)
    W, best = [], []
    for w in np.unique(winter[ok]):
        m = ok & (winter == w)
        if m.sum() >= 40:
            W.append(int(w))
            best.append(float(d[m].min()))
    x = -np.array(best)
    rng = np.random.default_rng(seed)
    c, loc, sc = genextreme.fit(x)
    boot = [float(gumbel_r.sf(0.0, *gumbel_r.fit(rng.choice(x, len(x))))) for _ in range(nboot)]
    return {"winters": W, "annual_min_K": [round(v, 2) for v in best], "gev_shape": float(c),
            "gev_p": float(genextreme.sf(0.0, c, loc, sc)),
            "gev_closest_possible_K": float(-(loc + sc / c)) if c > 0 else None,
            "gumbel_p": float(gumbel_r.sf(0.0, *gumbel_r.fit(x))), "gumbel_p_upper95": float(np.percentile(boot, 95)),
            "trend_K_per_decade": float(np.polyfit(W, best, 1)[0]) * 10}


def report() -> dict:
    """Everything the dashboard and the documents quote about Dibrugarh's climate."""
    snd = Soundings()
    s, c = snd.summary, snd.credible()
    with np.load(PROCESSED / "dibrugarh_analogues.npz") as f:
        d = f["cooling_needed"].astype(float)
    with np.load(PROCESSED / "dibrugarh_daily.npz") as f:
        g = {k: f[k] for k in f.files}
    with np.load(PROCESSED / "dibrugarh_surface.npz") as f:
        h = {k: f[k] for k in f.files}
    a = snd.all
    monthly = []
    for m in range(1, 13):
        k = (a["month"] == m) & ~a["outlier"].astype(bool)
        gm = g["date"].astype("datetime64[M]").astype(int) % 12 + 1 == m
        tn = np.where(g["tmin_bad"], np.nan, g["TMIN"])[gm]
        monthly.append({"month": m, "n": int(k.sum()), "fzl_median": float(np.median(a["fzl"][k])),
                        "fzl_p01": float(np.percentile(a["fzl"][k], 1)), "wbz_median": float(np.median(a["wbz"][k])),
                        "wbz_p01": float(np.percentile(a["wbz"][k], 1)), "rh_low": float(np.median(a["rh_low"][k])),
                        "pw": float(np.median(a["pw"][k])), "tmin_mean": float(np.nanmean(tn)), "tmin_min": float(np.nanmin(tn))})
    order = [i for i in np.argsort(d, kind="stable") if c[i]][:30]
    era = {}
    p = PROCESSED / "era5_cases.npz"
    if p.exists():
        with np.load(p) as f:
            for i, t in enumerate(f["time"]):
                pr = {"z": f["z"].astype(float), **{k: f[k][i].astype(float) for k in ("T", "q", "p", "u", "v")}}
                era[str(t)] = {"cooling_needed": float(pt.cooling_needed(pr, 0.5, 2.0)),
                               "wbz": pt.wet_bulb_zero(pr["z"], pr["T"], pr["q"], pr["p"]),
                               "t_sfc": float(pr["T"][0] - T0), "precip_mm_h": float(f["precip"][i]) * 3600,
                               "snow_mm_h": max(float(f["snow"][i]) * 3600, 0.0)}
    day = {str(x): float(v) for x, v in zip(g["date"], g["PRCP"]) if np.isfinite(v)}
    analogues = [{"time": str(snd.time[i]), "cooling_needed": float(d[i]), "t_sfc": float(s["t_sfc"][i]),
                  "wbz": float(s["wbz"][i]), "fzl": float(s["fzl"][i]), "snow_cloud_depth": float(s["snow_cloud_depth"][i]),
                  "synop_T": None if not np.isfinite(snd.synop_T[i]) else float(snd.synop_T[i]),
                  "gauge_mm": day.get(str(snd.time[i])[:10]), "era5": era.get(str(snd.time[i]))} for i in order]
    mo = g["date"].astype("datetime64[M]").astype(int) % 12 + 1
    djf = np.isin(mo, (12, 1, 2))
    wet = djf & (g["PRCP"] >= 10) & np.isfinite(g["TAVG"])
    tn = np.where(g["tmin_bad"], np.nan, g["TMIN"])
    cold_days = [{"date": str(g["date"][i]), "tmin": round(float(tn[i]), 1)} for i in np.argsort(np.where(np.isfinite(tn), tn, 99))[:10]]
    aud = snow_report_audit(h, g)
    pairs = [x for x in analogues if x["era5"]]
    return {"soundings_used": int(len(a["time"])), "cold_season": int(len(snd)), "credible": int(c.sum()),
            "first": str(a["time"][0]), "last": str(a["time"][-1]), "monthly": monthly, "analogues": analogues,
            "min_cooling_sonde": float(d[c].min()),
            "min_cooling_era5": min((x["era5"]["cooling_needed"] for x in pairs), default=None),
            "mean_era5_minus_sonde": float(np.mean([x["era5"]["cooling_needed"] - x["cooling_needed"] for x in pairs])) if pairs else None,
            "wbz_min": float(s["wbz"][c].min()), "wbz_p01": float(np.percentile(s["wbz"][c], 1)),
            "fzl_min": float(s["fzl"][c].min()), "coldest_days": cold_days,
            "tmin_rejected": int(g["tmin_bad"].sum()), "max_winter_day_mm": float(np.nanmax(g["PRCP"][djf])),
            "wet_winter_days": int(wet.sum()), "coldest_wet_day_mean_C": float(g["TAVG"][wet].min()),
            "snow_reports": aud, "credible_snow_reports": sum(x["credible"] for x in aud),
            "weather_reports": int((h["mw"] >= 0).sum()), "extreme": extreme_value(snd)}

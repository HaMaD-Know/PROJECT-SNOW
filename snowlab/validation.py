"""Validation of the melting model against observed precipitation phase."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import PROCESSED
from .constants import EPS, T0
from .physics import particles as pt
from .thermo import esat_liq_a, wet_bulb


def load_phase() -> dict:
    with np.load(PROCESSED / "phase_validation.npz") as f:
        d = {k: f[k] for k in f.files}
    e = esat_liq_a((d["T"] - d["dpd"]).astype(float))
    d["q"] = EPS * e / (d["p"] - e)
    return d


def skill(pred: np.ndarray, obs: np.ndarray) -> dict:
    """Contingency scores for 'snow' (Wilks 2011)."""
    pred, obs = np.asarray(pred, bool), np.asarray(obs, bool)
    h, f = int((pred & obs).sum()), int((pred & ~obs).sum())
    m, c = int((~pred & obs).sum()), int((~pred & ~obs).sum())
    n = h + f + m + c
    exp = ((h + m) * (h + f) + (c + m) * (c + f)) / n
    return {"n": n, "hits": h, "false_alarms": f, "misses": m, "correct_rain": c,
            "accuracy": (h + c) / n, "pod": h / max(h + m, 1), "far": f / max(h + f, 1),
            "bias": (h + f) / max(h + m, 1), "hss": (h + c - exp) / max(n - exp, 1e-9)}


def predict_phase(d: dict, idx=None, rate: float = 1.0, cap_fac: float = 1.0, dens: float = 1.0,
                  workers: int = 4) -> np.ndarray:
    """Frozen fraction of surface precipitation predicted by L1 for each sounding."""
    idx = np.arange(len(d["snow"])) if idx is None else idx

    def one(i):
        pr = {"z": d["z"], "T": d["T"][i].astype(float), "q": d["q"][i].astype(float),
              "p": d["p"][i].astype(float)}
        r = pt.run_l1(pr, rate, cap_fac=cap_fac, dens=dens, dz=20.0, nbins=16)
        return r["frozen_fraction"]
    pt.run_l1({"z": d["z"], "T": d["T"][0].astype(float), "q": d["q"][0].astype(float),
               "p": d["p"][0].astype(float)}, rate)          # compile before threading
    with ThreadPoolExecutor(workers) as ex:
        return np.array(list(ex.map(one, idx)))


def phase_validation(workers: int = 4) -> dict:
    d = load_phase()
    ff = predict_phase(d, workers=workers)
    pred, obs = ff > 0.5, d["snow"] == 1
    tw = np.array([wet_bulb(float(d["T"][i, 0]), float(d["q"][i, 0]), float(d["p"][i, 0])) - T0
                   for i in range(len(obs))])
    wbz = np.array([pt.wet_bulb_zero(d["z"], d["T"][i].astype(float), d["q"][i].astype(float),
                                     d["p"][i].astype(float)) for i in range(len(obs))])
    out = {"all": skill(pred, obs), "reference_Tw_1C": skill(tw < 1.0, obs)}
    for s in np.unique(d["station"]):
        m = d["station"] == s
        out[str(s)] = skill(pred[m], obs[m])
    hard = np.abs(d["T"][:, 0] - T0 - 1.5) < 2.0
    out["hard_band_-0.5_to_3.5C"] = skill(pred[hard], obs[hard])
    snow_wbz = wbz[obs]
    out["observed_snow_wetbulb_zero_m"] = {
        "p50": float(np.percentile(snow_wbz, 50)), "p95": float(np.percentile(snow_wbz, 95)),
        "p99": float(np.percentile(snow_wbz, 99)), "max": float(snow_wbz.max())}
    bins = np.arange(0, 1601, 100.0)
    out["snow_fraction_by_wbz"] = [
        {"wbz_from": float(a), "n": int(((wbz >= a) & (wbz < a + 100)).sum()),
         "observed": float(obs[(wbz >= a) & (wbz < a + 100)].mean()) if ((wbz >= a) & (wbz < a + 100)).any() else None,
         "model": float(pred[(wbz >= a) & (wbz < a + 100)].mean()) if ((wbz >= a) & (wbz < a + 100)).any() else None}
        for a in bins[:-1]]
    return out

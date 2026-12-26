"""Attempts to break every apparent success.

A numerical success only says that one model, fed one set of assumptions, met the target.  Each test
below replaces one assumption by independent evidence.  Failing any of them withdraws the result.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..config import PROCESSED
from ..physics import column
from .evaluate import MIN_FROZEN, _l1, _l2, _l2_args, environments
from .hypotheses import FAMILIES


@lru_cache(maxsize=1)
def _era5() -> dict:
    p = PROCESSED / "era5_cases.npz"
    if not p.exists():
        return {}
    with np.load(p) as f:
        return {str(t): {"z": f["z"].astype(float), **{k: f[k][i].astype(float) for k in ("T", "q", "p", "u", "v")}}
                for i, t in enumerate(f["time"])}


@lru_cache(maxsize=1)
def _daily() -> dict:
    with np.load(PROCESSED / "dibrugarh_daily.npz") as f:
        return {str(d): float(p) for d, p in zip(f["date"], f["PRCP"]) if np.isfinite(p)}


def era5_profile(time: str) -> dict | None:
    return _era5().get(time)


def falsify(family: str, x: dict, metrics: dict) -> dict:
    """Returns {tests: {name: {passed, detail}}, verdict}.  ``passed`` None means no evidence available."""
    fam, env = FAMILIES[family], environments()
    i = env.index(x["env_rank"])
    snd, s = env.snd, env.snd.summary
    time = str(snd.time[i])
    prof = snd.profile(i)
    T: dict[str, dict] = {}

    def put(name, passed, detail):
        T[name] = {"passed": None if passed is None else bool(passed), "detail": detail}

    run = (lambda p: _l1(family, x, p)) if fam.level == 1 else (lambda p: _l2(family, x, p))
    e = era5_profile(time)
    if e is None:
        put("independent_profile", None, "no ERA5 profile on disk for this hour (run: python -m snowlab data --era5)")
    else:
        ff = run({**e, "time": time, "wind_imputed": False})["frozen_fraction"]
        put("independent_profile", ff >= MIN_FROZEN,
            f"same assumptions on the ERA5 profile: frozen fraction {ff:.2f} (sounding: {metrics['frozen_fraction']:.2f})")
    put("one_kelvin_margin", metrics["ff_warm"] >= MIN_FROZEN,
        f"air 1 K warmer, about the radiosonde and model uncertainty: frozen fraction {metrics['ff_warm']:.2f}")
    obs = float(snd.synop_T[i])
    put("surface_verified", None if not np.isfinite(obs) else abs(obs - s["t_sfc"][i]) <= 2.5,
        "no simultaneous surface report" if not np.isfinite(obs) else
        f"sounding {s['t_sfc'][i]:.1f} degC, station report {obs:.1f} degC")
    depth = float(s["snow_cloud_depth"][i])
    put("snow_cloud_present", depth >= 1000.0,
        f"{depth:.0f} m of near-saturated air colder than -5 degC in the sounding (1000 m needed)")
    need = x["rate_mm_h"] * x.get("hours", 1 / 6)
    day = _daily().get(time[:10])
    put("precipitation_occurred", None if day is None else day >= 0.5 * need,
        "no daily gauge total" if day is None else f"scenario needs {need:.0f} mm; the gauge recorded {day:.1f} mm that day")
    if fam.level == 2:
        ff = column.run(prof, dz=25.0, **_l2_args(family, x))["max_frozen_fraction"]
        put("grid_refinement", ff >= MIN_FROZEN, f"half the grid spacing: frozen fraction {ff:.2f}")
    failed = [k for k, v in T.items() if v["passed"] is False]
    unknown = [k for k, v in T.items() if v["passed"] is None]
    verdict = ("falsified: " + ", ".join(failed)) if failed else (
        "undecided: " + ", ".join(unknown)) if unknown else "survived"
    return {"tests": T, "verdict": verdict, "time": time}

"""Run one hypothesis, score it, and explain the outcome."""
from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

from ..climate import Soundings
from ..config import PROCESSED, TARGET
from ..constants import CPD, LV0, P00, RD, T0
from ..physics import chilled, column, energy, snow3d
from ..physics import particles as pt
from ..thermo import qsat_a, wet_bulb_a
from .hypotheses import FAMILIES, gate

MIN_RATE = 0.1            # mm/h water equivalent that counts as snowfall
MIN_FROZEN = 0.5          # majority of the precipitation mass still ice
MIN_COVER = 0.5
_lock = threading.Lock()


class Environments:
    """Real cold-season soundings ordered from most to least favourable for snow."""

    def __init__(self):
        self.snd = Soundings()
        with np.load(PROCESSED / "dibrugarh_analogues.npz") as f:
            dT = f["cooling_needed"].astype(float)
        idx = np.nonzero(self.snd.credible())[0]
        self.order = idx[np.argsort(dT[idx], kind="stable")]
        self.dT = dT

    def index(self, rank: float) -> int:
        return int(self.order[int(np.clip(round(rank), 1, len(self.order))) - 1])

    @lru_cache(maxsize=512)
    def by_rank(self, rank: int) -> dict:
        return self.snd.profile(self.index(rank))


_env: Environments | None = None


def environments() -> Environments:
    global _env
    with _lock:
        if _env is None:
            _env = Environments()
    return _env


def _smooth(x):
    return float(np.clip(np.nan_to_num(x), 0.0, 1.0))


def proximity(z10: float, frozen: float) -> float:
    """Search signal in 0..1: how near the snow came to the ground.  It is NOT a success measure."""
    return float(0.5 * np.exp(-max(z10, 0.0) / 500.0) + 0.5 * np.sqrt(np.clip(frozen, 0, 1)))


def _modified_profile(key: str, x: dict, prof: dict) -> dict:
    z, T, q, p = prof["z"], prof["T"], prof["q"], prof["p"]
    if key == "colder_climate":
        T2, q2 = pt.shift_temperature(T, q, p, -x["dT"])
    elif key == "evaporative_limit":
        dT = x["fraction"] * (T - wet_bulb_a(T, q, p))
        T2, q2 = T - dT, q + CPD * dT / LV0
    elif key == "vertical_mixing":
        m = energy.layer_mass(z, p)
        s = z <= x["depth_m"]
        ex = (p / P00) ** (RD / CPD)
        th = T / ex
        f = x["fraction"]
        # mixing conserves enthalpy sum(m cp T): choose the uniform theta that does so
        thm = (m * T)[s].sum() / (m * ex)[s].sum()
        qm = (m * q)[s].sum() / m[s].sum()
        T2 = np.where(s, (1 - f) * T + f * thm * ex, T)
        q2 = np.where(s, (1 - f) * q + f * qm, q)
        for k in np.nonzero(q2 > qsat_a(T2, p))[0]:
            T2[k], q2[k], _, _ = column.saturation_adjust(T2[k], q2[k], 0.0, 0.0, p[k])
    else:
        return prof
    return {**prof, "T": T2, "q": q2}


def _l1(key, x, prof):
    kw = dict(cap_fac=x.get("cap_fac", 1.0), dens=x.get("dens", 1.0), dz=20.0, nbins=16)
    pr = _modified_profile(key, x, prof)
    r = pt.run_l1(pr, x["rate_mm_h"], **kw)
    ctl = r if key == "natural_baseline" else pt.run_l1(prof, x["rate_mm_h"], **kw)

    def shifted(d):
        T2, q2 = pt.shift_temperature(pr["T"], pr["q"], pr["p"], d)
        return pt.run_l1({**pr, "T": T2, "q": q2}, x["rate_mm_h"], **kw)["frozen_fraction"]
    ff = r["frozen_fraction"]
    good = ff >= MIN_FROZEN and r["snow_mm_h"] >= MIN_RATE
    return {"frozen_fraction": ff, "refrozen_fraction": r["refrozen_fraction"], "survival": min(r["survival"], 1.0), "snow_mm_h": r["snow_mm_h"], "z10": r["z10"],
            "z50": r["z50"], "duration_s": 600.0 if good else 0.0, "coverage": 1.0 if good else 0.0,
            "control_frozen": ctl["frozen_fraction"], "ff_warm": shifted(1.0), "ff_cold": shifted(-1.0),
            "fall_time_s": float(np.median(r["bin_time"])), "residual": 0.0, "finite": True,
            **{k: v for k, v in energy.targeting(pr, r).items()}}


def _l2_args(key, x):
    a = dict(rate_mm_h=x["rate_mm_h"], hours=x.get("hours", 1.0), moisten=x.get("moisten", 0.0))
    if key == "melting_feedback":
        a.update(L_meso=x["L_meso_km"] * 1e3, w_max=x["w_max"])
    elif key in ("direct_cooling", "required_power"):
        a.update(device_power_w=x["power_w"], device_top_m=x["device_top_m"])
    elif key == "precip_enhancement":
        a.update(boost=x["boost"])
    elif key == "radiative_cooling":
        a.update(device_power_w=x["flux_w_m2"] * TARGET.length_m * TARGET.width_m, device_top_m=x["device_top_m"],
                 start_hour_local=20.0)
    return a


def _l2(key, x, prof, dz=50.0):
    a = _l2_args(key, x)
    r = column.run(prof, dz=dz, **a)
    cold = r["snow"][:, 1] / np.maximum(r["ice"][:, 1] + r["liq"][:, 1], 1e-12)
    wet = r["ice"][:, 1] + r["liq"][:, 1] > 1e-7
    z10 = float(r["z"][-1])
    for t in range(cold.shape[0]):
        k = np.nonzero((cold[t] >= 0.1) & wet[t])[0]
        if len(k):
            z10 = min(z10, float(r["z"][k[0]]) - 0.5 * dz)
    snow, tot = r["snow_rate"], r["snow_rate"] + r["rain_rate"] + r["refrozen_rate"]
    ffc = float(np.max(np.where(tot[:, 0] >= MIN_RATE, snow[:, 0] / np.maximum(tot[:, 0], 1e-12), 0.0)))
    ff = r["max_frozen_fraction"]
    pellets = float(np.max(np.where(tot[:, 1] >= MIN_RATE, r["refrozen_rate"][:, 1] / np.maximum(tot[:, 1], 1e-12), 0.0)))
    out = {"frozen_fraction": ff, "refrozen_fraction": pellets, "survival": float(min(r["max_snow_mm_h"] / max(x["rate_mm_h"], 1e-9), 1.0)),
           "snow_mm_h": r["max_snow_mm_h"], "z10": max(z10, 0.0), "z50": float("nan"), "duration_s": r["snow_seconds"],
           "coverage": 1.0 if r["snow_seconds"] > 0 else 0.0, "control_frozen": ffc,
           "residual": max(r["heat_residual_rel"], r["water_residual_rel"]), "finite": r["finite"],
           "T_field_end_C": float(r["T_sfc_air"][-1, 1] - T0), "T_control_end_C": float(r["T_sfc_air"][-1, 0] - T0),
           "ff_warm": ff, "ff_cold": ff}
    if ff > 0.02:       # only worth the cost when the outcome is not a flat zero
        for d, k in ((1.0, "ff_warm"), (-1.0, "ff_cold")):
            T2, q2 = pt.shift_temperature(prof["T"], prof["q"], prof["p"], d)
            out[k] = column.run({**prof, "T": T2, "q": q2}, dz=dz, **a)["max_frozen_fraction"]
    return out


def _chilled(x, prof, seed, refine, stop):
    r = chilled.run(prof, x["power_w"], x["depth_m"], x["inp_fac"], dx=6.25 / refine, dz=5.0 / refine, seed=seed, stop=stop)
    ff = 1.0 if r["snow_mm_h"] >= MIN_RATE else 0.0          # nothing else falls, so it is all or nothing
    near = 0.5 * np.exp(-max(r["T_layer_C"] + 3.0, 0.0) / 5.0) + 0.5 * min(r["snow_mm_h"] / MIN_RATE, 1.0) ** 0.25
    keep = ("cap_mm_h", "nuclei_limit_mm_h", "snow_mm_h", "duration_s", "cap_duration_s", "coverage", "T_layer_C", "T_coldest_C",
            "T_before_C", "finite", "w_min", "dx", "dz", "complete")
    return {"frozen_fraction": ff, "refrozen_fraction": 0.0, "survival": ff, "z10": 0.0, "z50": float("nan"), "control_frozen": 0.0,
            "ff_warm": ff, "ff_cold": ff, "residual": r["div_max"], "proximity": float(near), **{k: r[k] for k in keep}}


def _l3(key, x, prof, seed, refine=1.0, stop=None):
    if key in ("chilled_layer", "chilled_layer_power"):
        return _chilled(x, prof, seed, refine, stop)
    W = x.get("width_m", TARGET.width_m)
    dx = max(25.0, W / 20.0) / refine
    r = snow3d.run(prof, rate_mm_h=x["rate_mm_h"], minutes=10.0, field=W, Lx=max(1600.0, 6 * W), dx=dx,
                   dz=25.0 / refine, precool=key == "gifted_column", wind_scale=x.get("wind_scale", 1.0),
                   device_power_w=x.get("power_w", x.get("flux_w_m2", 0.0) * TARGET.length_m * TARGET.width_m),
                   device_top_m=x.get("device_top_m", 100.0), nparticles=20000, seed=seed, stop=stop)
    return {"frozen_fraction": r["frozen_fraction"], "refrozen_fraction": r["refrozen_fraction"], "survival": min(r["snow_mm_h"] / max(x["rate_mm_h"], 1e-9), 1.0),
            "snow_mm_h": r["snow_mm_h"], "z10": 0.0 if r["frozen_fraction"] > 0.1 else pt.wet_bulb_zero(
                prof["z"], prof["T"], prof["q"], prof["p"]) * (1 - r["frozen_fraction"] / 0.1), "z50": float("nan"),
            "duration_s": r["snow_seconds"], "coverage": r["coverage"], "control_frozen": r["frozen_fraction_outside"],
            "ff_warm": r["frozen_fraction"], "ff_cold": r["frozen_fraction"], "residual": r["div_max"],
            "finite": r["finite"], "w_min": r["w_min"], "dx": r["dx"], "dz": r["dz"], "complete": r["complete"],
            "minute_frozen": (np.array(r["minute_snow_kg"]) / np.maximum(
                np.array(r["minute_snow_kg"]) + np.array(r["minute_other_kg"]), 1e-12)).round(3).tolist()}


def met(m: dict) -> bool:
    """All numerical target criteria of the brief."""
    return (m["frozen_fraction"] >= MIN_FROZEN and m["snow_mm_h"] >= MIN_RATE
            and m["duration_s"] >= TARGET.duration_min_s and m["coverage"] >= MIN_COVER)


def score(m: dict, fam, b: dict) -> tuple[float, dict]:
    """0-100.  Snow terms multiply: without snow on the ground the score is zero, whatever else is good.
    Plausibility multiplies too: counterfactual runs always score zero."""
    s = {
        "snow_at_ground": _smooth(m["snow_mm_h"] / 0.5) * _smooth(m["frozen_fraction"] / MIN_FROZEN),
        "survival": _smooth(m["survival"]),
        "coverage": _smooth(m["coverage"]),
        "duration": _smooth(m["duration_s"] / TARGET.duration_min_s),
        "energy": 1.0 if not fam.uses_device else _smooth(1.0 / max(b["shortfall_factor"], 1.0)),
        "moisture": _smooth(m["availability"]),
        "plausibility": 0.0 if fam.counterfactual else 1.0,
        "environmental_impact": _smooth(1.0 - np.log10(max(m.get("device_power_w", 0.0), 1.0)) / 9.0),
        "certainty": _smooth(1.0 - abs(m["ff_cold"] - m["ff_warm"])),
        "reproducibility": 1.0,           # runs are deterministic; audited separately (engine.audit)
    }
    core = (s["snow_at_ground"] * s["survival"] * s["coverage"] * s["duration"]) ** 0.25
    rest = np.mean([s[k] for k in ("energy", "moisture", "environmental_impact", "certainty", "reproducibility")])
    return float(round(100.0 * core * rest * s["plausibility"], 2)), {k: round(float(v), 4) for k, v in s.items()}


def diagnose(fam, x, prof, m, b) -> tuple[str, str]:
    """(code, explanation) of the dominant limiting factor."""
    if m["frozen_fraction"] >= MIN_FROZEN and m["snow_mm_h"] < MIN_RATE:
        return "too_little_snow", f"Only {m['snow_mm_h']:.2f} mm/h of snow is left after sublimation/melting."
    if m["frozen_fraction"] >= MIN_FROZEN and m["duration_s"] < TARGET.duration_min_s:
        return "too_brief", (f"Mostly frozen precipitation lasted {m['duration_s']:.0f} s, less than the "
                             f"{TARGET.duration_min_s:.0f} s target.")
    if m["refrozen_fraction"] >= 0.3:
        return "ice_pellets", (
            f"{m['refrozen_fraction'] * 100:.0f}% of the precipitation is meltwater that refroze in the chilled air near the ground. "
            "That is ice pellets, not snow.")
    if fam.key == "gifted_column":
        return "column_collapses", (
            f"Even a free cold column {x['width_m']:.0f} m wide sank at up to {-m['w_min']:.1f} m/s, spread out and mixed "
            f"with warm air; frozen fraction over the run {m['frozen_fraction']:.2f}.")
    if fam.key in ("chilled_layer", "chilled_layer_power"):
        if m["cap_mm_h"] < MIN_RATE:
            return "chilled_air_drains", (
                f"{x['power_w'] / 1e6:.3g} MW lowered the air over the field from {m['T_before_C']:.1f} to {m['T_layer_C']:.1f} degC at best; "
                "fog needs -3 degC or colder to freeze at all. The chilled air spreads sideways and is replaced.")
        return "too_few_ice_nuclei", (
            f"The layer reached {m['T_coldest_C']:.1f} degC and enough fog formed for {m['cap_mm_h']:.2f} mm/h, but natural ice nuclei allow only "
            f"{m['nuclei_limit_mm_h']:.2g} mm/h; the rest stays liquid.")
    warm = f"wet-bulb zero at {m['wbz']:.0f} m above ground"
    if fam.key == "vertical_mixing" and x["fraction"] > 0.2:
        return "adiabatic_warming", (f"Air brought down warms 9.8 K/km; mixing left the snow line at {m['z10']:.0f} m ({warm}).")
    if fam.key in ("direct_cooling", "radiative_cooling", "required_power"):
        tau = TARGET.length_m / max(b["wind_eff"], 0.1)
        return "energy_and_ventilation", (
            f"{b['power_required_W'] / 1e9:.2g} GW needed for 5 minutes against {m['device_power_w'] / 1e6:.3g} MW applied; "
            f"wind replaces the air over the field every {tau:.0f} s while a flake needs about "
            f"{m['wbz'] / 3.0 / 60:.0f}+ min to cross the warm layer ({warm}).")
    if fam.key == "evaporative_limit":
        return "wet_bulb_above_zero", f"Evaporation stops at the wet bulb, {m['tw_sfc_C']:.1f} degC at the surface; {warm}."
    if fam.key == "melting_feedback":
        return "melting_cooling_insufficient", (
            f"{x['rate_mm_h'] * x['hours']:.0f} mm of melting snow cannot offset the {m['melt_mm_needed']:.0f} mm "
            f"equivalent heat surplus plus inflow of warm air; frozen fraction reached {m['frozen_fraction']:.2f}.")
    return "melted_in_warm_layer", (f"90% of the snow had melted by {m['z10']:.0f} m above ground; {warm}.")


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(f"{float(v):.6g}")
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def evaluate(key: str, x: dict, seed: int = 0, level: int | None = None, refine: float = 1.0, stop=None) -> dict:
    """Full pipeline for one configuration.  Deterministic for given arguments."""
    fam = FAMILIES[key]
    env = environments()
    prof = env.by_rank(int(round(x["env_rank"])))
    level = level or fam.level
    g = gate(fam, x, prof)
    base = {"family": key, "params": x, "seed": seed, "level": level, "env_time": prof["time"],
            "counterfactual": fam.counterfactual}
    if not g.ok:
        return {**base, "status": "rejected", "score": 0.0, "proximity": 0.0, "code": "gate", "reason": "; ".join(g.reasons),
                "metrics": {}}
    power = x.get("power_w", x.get("flux_w_m2", 0.0) * TARGET.length_m * TARGET.width_m)
    b = energy.device_budget(prof, power_w=max(power, 1.0) if fam.uses_device else TARGET.device_power_max_w)
    if level == 1:
        m = _l1(key, x, prof)
    elif level == 2:
        m = _l2(key, x, prof)
    else:
        m = _l3(key, x, _l3_environment(key, x, prof), seed, refine, stop)
    hrs = x.get("hours", 1 / 6)
    mo = energy.moisture(prof, x.get("rate_mm_h", MIN_RATE), hrs * 3600)
    m.update(wbz=pt.wet_bulb_zero(prof["z"], prof["T"], prof["q"], prof["p"]), device_power_w=power,
             tw_sfc_C=float(wet_bulb_a(prof["T"][0], prof["q"][0], prof["p"][0]) - T0), t_sfc_C=float(prof["T"][0] - T0),
             power_required_W=b["power_required_W"], energy_required_J=b["energy_total_J"],
             energy_static_J=b["energy_static_J"], shortfall_factor=b["shortfall_factor"], wind_eff=b["wind_eff"],
             melt_mm_needed=energy.natural_melting_sink(prof)["melt_mm"], availability=mo["availability"],
             precipitable_mm=mo["precipitable_mm"], wind_imputed=prof["wind_imputed"])
    if not m["finite"] or (level == 2 and m["residual"] > 1e-6) or m.get("complete") is False:
        return {**base, "status": "invalid", "score": 0.0, "proximity": 0.0, "code": "numerics",
                "reason": "simulation interrupted, non-finite or violated conservation",
                "metrics": {k: _clean(v) for k, v in m.items()}}
    ok = met(m)
    sc, parts = score(m, fam, b)
    natural = m["control_frozen"] >= MIN_FROZEN
    if ok:
        status = "counterfactual_success" if fam.counterfactual else "numerical_success"
        code = "target_met"
        reason = ("Target met in this model level." + (" The undisturbed control also snows, so nothing is attributable "
                  "to a device." if natural and fam.uses_device else "")
                  + (" Assumptions lie outside device or climate bounds." if fam.counterfactual else ""))
    else:
        status = "failed"
        code, reason = diagnose(fam, x, prof, m, b)
    m["score_parts"] = parts
    m["natural_control_snows"] = bool(natural)
    return {**base, "status": status, "score": sc, "proximity": m.pop("proximity", None) or proximity(m["z10"], m["frozen_fraction"]), "code": code,
            "reason": reason, "metrics": {k: _clean(v) for k, v in m.items()}}


def _l3_environment(key, x, prof):
    """Environment handed to L3 when a lower-level result is verified."""
    if key in ("colder_climate", "evaporative_limit", "vertical_mixing"):
        return _modified_profile(key, x, prof)
    if key in ("melting_feedback", "precip_enhancement"):
        r = column.run(prof, **{**_l2_args(key, x), "boost": 1.0})
        k = int(np.argmax(r["snow_rate"][:, 0]))
        T = np.interp(prof["z"], r["z"], r["T"][k, 0], right=np.nan)
        q = np.interp(prof["z"], r["z"], r["q"][k, 0], right=np.nan)
        up = ~np.isfinite(T)
        off = prof["T"][up][0] - T[~up][-1] if up.any() else 0.0
        T[up] = prof["T"][up] - off * np.exp(-(prof["z"][up] - prof["z"][up][0]) / 500.0) if up.any() else T[up]
        q[up] = prof["q"][up]
        return {**prof, "T": T, "q": np.minimum(q, qsat_a(T, prof["p"]))}
    return prof

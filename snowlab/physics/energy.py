"""Level-0 (L0) analytical screening: energy, moisture and leverage bounds.

These are lower bounds on what any device would have to do.  They need only the first law of
thermodynamics, so no parameterisation can overturn them.
"""
from __future__ import annotations

import numpy as np

from ..config import TARGET
from ..constants import CPD, EPS, G, LF0, LV0, T0
from ..thermo import esat_liq_a, qsat_a, rho_a, wet_bulb_a
from . import particles as pt


def layer_mass(z, p):
    """Air mass per unit area assigned to each level, kg m-2 (trapezoidal in height)."""
    m = -np.diff(p) / G
    w = np.zeros_like(p)
    w[:-1] += 0.5 * m
    w[1:] += 0.5 * m
    return w


def cooling_demand(prof: dict, allow_depth: float = 300.0) -> dict:
    """Minimum heat that must leave each square metre of column so that snow reaches the ground.

    Snow does not melt where the wet-bulb temperature is <= 0 degC, and it survives a shallow
    warm layer.  The most lenient sufficient state is therefore a wet bulb of at most
        Tg(z) = 0 degC + 6.5 K/km * max(allow_depth - z, 0).
    Moist enthalpy cp*T + Lv*q is unchanged by evaporating precipitation, so the heat that has to
    be *exported* is the enthalpy excess  cp (Tw - Tg) + Lv (qs(Tw) - qs(Tg)), independent of the
    path taken.  Evaporative cooling to the wet bulb is thus already granted free of charge.
    """
    z, T, q, p = (np.asarray(prof[k], float) for k in ("z", "T", "q", "p"))
    tw = wet_bulb_a(T, q, p)
    goal = T0 + 6.5e-3 * np.maximum(allow_depth - z, 0.0)
    t2 = np.minimum(tw, goal)
    m = layer_mass(z, p)
    m = np.where(z > 8000, 0.0, m)
    s = m * CPD * (tw - t2)
    lat = m * LV0 * (qsat_a(tw, p) - qsat_a(t2, p))
    w = s + lat
    cooled = tw - t2 > 0.01
    tot = float(w.sum())
    spd = np.hypot(prof["u"], prof["v"])
    return {"sensible_J_m2": float(s.sum()), "latent_J_m2": float(lat.sum()), "total_J_m2": tot,
            "depth_m": float(z[cooled][-1]) if cooled.any() else 0.0,
            "mean_cooling_K": float((m * (tw - t2)).sum() / m[cooled].sum()) if cooled.any() else 0.0,
            "wind_eff": float((w * spd).sum() / tot) if tot > 0 else 0.0}


def device_budget(prof: dict, length=TARGET.length_m, width=TARGET.width_m, duration=TARGET.duration_min_s,
                  power_w=TARGET.device_power_max_w, allow_depth: float = 300.0,
                  wind_scale: float = 1.0) -> dict:
    """Compare the minimum energy with what a ~1 m device can exchange.

    Air moves through the target.  For snow to land on the field for ``duration`` seconds every
    parcel of the passing column must already be cold, so the treated area is
    width x (length + wind x duration).  Wind shear and turbulent mixing only add to this.
    """
    d = cooling_demand(prof, allow_depth)
    area_static = length * width
    area = width * (length + d["wind_eff"] * wind_scale * duration)
    e_static, e_total = d["total_J_m2"] * area_static, d["total_J_m2"] * area
    e_dev = power_w * duration
    return {**d, "energy_static_J": e_static, "energy_total_J": e_total,
            "power_required_W": e_total / duration, "device_energy_J": e_dev,
            "shortfall_factor": e_total / max(e_dev, 1e-9),
            "hours_of_device_power": e_total / max(power_w, 1e-9) / 3600}


def natural_melting_sink(prof: dict, allow_depth: float = 300.0) -> dict:
    """Water-equivalent depth of snow whose melting would absorb the required heat (Wexler 1954).

    The only natural process that can cool a deep warm layer in place.  Quoted without any
    advection, solar input or ground heat, so again a lower bound.
    """
    d = cooling_demand(prof, allow_depth)
    return {"melt_mm": d["total_J_m2"] / LF0, "energy_J_m2": d["total_J_m2"]}


def wet_bulb_potential(prof: dict) -> dict:
    """Cooling available from evaporating water into the sub-cloud layer: it stops at the wet bulb."""
    z, T, q, p = (np.asarray(prof[k], float) for k in ("z", "T", "q", "p"))
    tw = wet_bulb_a(T, q, p)
    m = layer_mass(z, p)
    warm = tw > T0
    return {"wbz": pt.wet_bulb_zero(z, T, q, p), "tw_sfc": float(tw[0] - T0),
            "water_kg_m2": float((m * np.maximum(qsat_a(tw, p) - q, 0))[warm].sum()),
            "residual_cooling_K": float((m * (tw - T0))[warm].sum() / max(m[warm].sum(), 1e-9)) if warm.any() else 0.0}


def adiabatic_descent(prof: dict) -> dict:
    """Temperature that freezing-level (or colder) air would have if forced to the ground.

    Potential temperature rises with height in a stable atmosphere, so mechanically bringing
    cold air down *warms* the surface.  Reported as the lowest surface temperature obtainable
    from any level below 6 km, dry (no condensate available to evaporate)."""
    from ..constants import RD
    z, T, p = prof["z"], prof["T"], prof["p"]
    m = z <= 6000
    t_at_ground = T[m] * (p[0] / p[m]) ** (RD / CPD)
    k = int(np.argmin(t_at_ground))
    kz = int(np.argmin(np.abs(T[m] - T0)))
    return {"coldest_possible_C": float(t_at_ground[k] - T0), "from_height_m": float(z[m][k]),
            "freezing_level_air_C": float(t_at_ground[kz] - T0)}


def targeting(prof: dict, l1: dict, length=TARGET.length_m, width=TARGET.width_m) -> dict:
    """Horizontal drift and dispersion of snow between its source and the ground."""
    ok = l1["bin_ice"] >= 0
    if not ok.any():
        return {"drift_m": float("nan"), "spread_m": float("nan"), "on_target_fraction": 0.0}
    dx, dy = l1["bin_dx"][ok], l1["bin_dy"][ok]
    drift = np.hypot(dx, dy)
    # Size sorting alone spreads flakes along the wind; turbulence adds sigma_h ~ 0.1 * drift.
    along = float(np.percentile(drift, 90) - np.percentile(drift, 10))
    spread = max(along, 0.0) + 0.2 * float(np.median(drift))
    cross = 0.2 * float(np.median(drift))
    frac = min(1.0, length / max(spread, length)) * min(1.0, width / max(cross, width))
    return {"drift_m": float(np.median(drift)), "spread_m": spread, "on_target_fraction": frac}


def moisture(prof: dict, rate_mm_h: float, duration: float, area: float = TARGET.length_m * TARGET.width_m) -> dict:
    z, T, q, p = (np.asarray(prof[k], float) for k in ("z", "T", "q", "p"))
    m = layer_mass(z, p)
    e = q * p / (EPS + q)
    rh = e / esat_liq_a(T)
    cold = T < T0
    pw = float((m * q).sum())
    pw_cold = float((m * q)[cold].sum())
    need = rate_mm_h * duration / 3600.0
    return {"precipitable_mm": pw, "above_freezing_level_mm": pw_cold, "needed_mm": need,
            "water_mass_kg": need * area, "rh_cold_max": float(rh[cold & (z < 9000)].max()) if cold.any() else 0.0,
            "availability": float(min(1.0, 0.1 * pw_cold / max(need, 1e-9)))}


def column_density(prof: dict) -> np.ndarray:
    return rho_a(prof["T"], prof["p"], prof["q"])

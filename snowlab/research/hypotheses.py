"""Hypothesis families: mechanism, physical justification, bounded parameters.

Everything here is an abstract physical quantity (heat removed, rate multiplied, layer mixed).
No agent, dose, release method or device design is represented, by design.

``counterfactual`` families deliberately step outside what a ~1 m device or the observed climate
allows, to measure *how far away* success is.  They can never count as a success.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..config import TARGET


@dataclass(frozen=True)
class Param:
    name: str
    lo: float
    hi: float
    log: bool = False
    why: str = ""

    def decode(self, x: float) -> float:
        x = min(max(float(x), 0.0), 1.0)
        v = self.lo * (self.hi / self.lo) ** x if self.log else self.lo + (self.hi - self.lo) * x
        return float(f"{v:.4g}")

    def encode(self, v: float) -> float:
        if self.log:
            return math.log(max(v, self.lo) / self.lo) / math.log(self.hi / self.lo)
        return (v - self.lo) / (self.hi - self.lo)


# Position in the list of cold-season soundings sorted from most to least favourable for snow.
ENV = Param("env_rank", 1, 3000, True, "rank among 6,411 real cold-season soundings (1 = closest to snow)")
RATE = Param("rate_mm_h", 0.2, 10.0, True, "natural snowfall rate aloft; 10 mm/h is already extreme")
CAP = Param("cap_fac", 0.7, 1.3, False, "uncertainty of flake capacitance (melting speed), about +-30%")
DENS = Param("dens", 0.5, 1.5, False, "uncertainty of aggregate density")


@dataclass(frozen=True)
class Family:
    key: str
    title: str
    hypothesis: str
    basis: str
    level: int
    params: tuple
    counterfactual: bool = False
    uses_device: bool = True
    weight: float = 1.0
    limits: str = ""
    batch: int = 4              # experiments per iteration, level-3 families only

    def decode(self, x) -> dict:
        return {p.name: p.decode(v) for p, v in zip(self.params, x)}

    @property
    def dim(self) -> int:
        return len(self.params)


_P = TARGET.device_power_max_w
FAMILIES: dict[str, Family] = {f.key: f for f in [
    Family("natural_baseline", "Natural snowfall, no device",
           "At least one observed Dibrugarh atmosphere would let natural snow reach the ground unaided.",
           "Melting of falling aggregates (Mitra et al. 1990) through observed radiosonde profiles.",
           1, (ENV, RATE, CAP, DENS), uses_device=False, weight=1.0),
    Family("melting_feedback", "Natural cooling by melting snow",
           "Persistent heavy snowfall aloft chills the warm layer by melting until snow reaches the ground.",
           "Melting-induced isothermal layers (Wexler 1954; Kain et al. 2000); the only natural process that "
           "cools a deep warm layer in place.",
           2, (ENV, RATE, Param("L_meso_km", 20, 500, True, "extent of the precipitation system"),
               Param("hours", 1, 6, False, "duration of steady precipitation"),
               Param("moisten", 0, 1, False, "pre-moistening of the column by earlier precipitation"),
               Param("w_max", 0, 0.15, False, "large-scale ascent, m/s; 0.15 is a vigorous system")),
           uses_device=False, weight=1.5,
           limits="Total water is limited to the wettest December-February day on record (59.2 mm)."),
    Family("direct_cooling", "Direct heat removal by the device",
           "A 1 m device extracting heat from the air over the field lowers the melting layer enough.",
           "First law of thermodynamics; rejected heat is assumed to vanish, which favours the device.",
           2, (ENV, RATE, Param("power_w", 1e3, _P, True, "up to 1 MW, far above any TV-sized appliance"),
               Param("device_top_m", 50, 1500, True, "depth over which the cooling is spread"),
               Param("moisten", 0, 1, False, "")), weight=1.2),
    Family("evaporative_limit", "Evaporative cooling to the wet bulb",
           "Evaporating natural precipitation into dry air cools the sub-cloud layer enough for snow.",
           "Enthalpy-conserving evaporation; cooling stops at the wet-bulb temperature.",
           1, (ENV, RATE, Param("fraction", 0, 1, False, "share of the way to the wet bulb, whole column"), CAP),
           weight=0.8, limits="The full wet-bulb limit is granted at no energy cost."),
    Family("precip_enhancement", "Locally enhanced snowfall aloft",
           "Raising precipitation efficiency above the field delivers enough extra snow to survive melting.",
           "Upper bound for any efficiency mechanism; reviewed field evidence supports about 5-15% at best "
           "(Rauber et al. 2019), here up to a factor of 3.",
           2, (ENV, RATE, Param("boost", 1.0, 3.0, False, "multiplier of natural snowfall over the field"),
               Param("hours", 0.5, 3, False, ""), Param("moisten", 0, 1, False, "")), weight=0.8),
    Family("vertical_mixing", "Bringing cold air down",
           "Mechanical mixing brings cold air from aloft to the surface.",
           "Potential temperature is conserved in adiabatic displacement; mixing conserves enthalpy.",
           1, (ENV, RATE, Param("depth_m", 100, 4000, True, "depth of the mixed layer"),
               Param("fraction", 0, 1, False, "degree of mixing")), weight=0.6),
    Family("radiative_cooling", "Enhanced night-time radiative cooling",
           "Boosting net longwave loss over the field on long winter nights chills the air enough.",
           "Clear-sky net longwave loss is about 60-100 W/m2; clouds that could snow reduce it.",
           2, (ENV, RATE, Param("flux_w_m2", 5, 100, True, "extra net loss over the entire field"),
               Param("hours", 1, 8, False, ""), Param("device_top_m", 50, 300, True, "")), weight=0.6),
    Family("chilled_layer", "Ice fog in a shallow chilled layer",
           "The device chills only the lowest metres over the field until air moisture freezes there and settles.",
           "Resolved flow of the chilled air; ice nuclei after Meyers et al. (1992); growth by vapour deposition. "
           "Borderline by definition: the ice would form in machine-made fog, not in a natural cloud.",
           3, (ENV, Param("power_w", 1e3, _P, True, "up to 1 MW, far above any TV-sized appliance"),
               Param("depth_m", 5, 100, True, "depth of the chilled layer"),
               Param("inp_fac", 0.1, 10, True, "ice nuclei relative to the published mean; they vary about tenfold")),
           weight=0.5, batch=16),
    Family("chilled_layer_power", "Ice fog with unlimited power",
           "Counterfactual: the same shallow layer without the device bound.",
           "Same model as chilled_layer.",
           3, (ENV, Param("power_w", 1e6, 1e9, True, "far beyond any device"), Param("depth_m", 5, 100, True, ""),
               Param("inp_fac", 0.1, 10, True, "")), counterfactual=True, weight=0.4, batch=16),
    Family("colder_climate", "How much colder would Dibrugarh have to be?",
           "Counterfactual: a uniform shift of the whole sounding lets snow reach the ground.",
           "Diagnostic distance-from-snow; not a mechanism.",
           1, (ENV, RATE, Param("dT", 0, 20, False, "uniform cooling of the entire troposphere, K")),
           counterfactual=True, uses_device=False, weight=0.6),
    Family("required_power", "How much power would be needed?",
           "Counterfactual: unlimited heat extraction over the field, ignoring sinking of the cold air.",
           "Same column model as direct_cooling without the device bound.",
           2, (ENV, RATE, Param("power_w", 1e6, 2e10, True, "far beyond any device"),
               Param("device_top_m", 500, 3000, True, "")), counterfactual=True, weight=0.6),
    Family("gifted_column", "A free, perfectly cold column",
           "Counterfactual: if the ideal cold, snow-filled column were given for free, snow would persist 5 minutes.",
           "Resolved buoyancy, mixing and ventilation (L3).",
           3, (ENV, RATE, Param("width_m", 50, 3000, True, "width of the gifted column"),
               Param("wind_scale", 0, 1, False, "fraction of the observed wind retained")),
           counterfactual=True, weight=0.15),
]}

# Ideas that are turned away at the gate, with the reason.  Recorded once per database so the
# refusal is part of the scientific record.
UNSUPPORTED = {
    "electric_or_ion_nucleation": "No reproducible field evidence that ion emission or electric fields produce "
        "precipitation; and nucleation cannot remove the heat of a warm layer more than 1 km deep.",
    "acoustic_or_shock_waves": "No validated mechanism links sound to snowfall; acoustic energy ends up as heat.",
    "refrigerant_or_cryogen_release": "Out of scope: material release is not modelled. Its heat budget is covered "
        "by direct_cooling and required_power.",
    "ground_level_artificial_snow": "Out of scope: the brief excludes artificial snow, so ice made inside a machine "
        "is not studied. Ice forming in open air that a device has chilled is examined as chilled_layer.",
    "weakened_gravity_or_latent_heat": "Would require altering physical constants, which is forbidden.",
    "hail_counted_as_snow": "Hail does reach the ground in Assam (e.g. Moran, 27 Dec 2022) but is not snowfall.",
}


@dataclass
class Gate:
    ok: bool
    reasons: list = field(default_factory=list)


def gate(family: Family, params: dict, prof: dict | None = None) -> Gate:
    """Physical-constraint check run before any simulation."""
    from ..constants import verify
    verify()
    why = []
    names = {p.name for p in family.params}
    if set(params) != names:
        why.append(f"parameters {sorted(set(params) ^ names)} missing or unknown")
    for p in family.params:
        v = params.get(p.name, float("nan"))
        if not (np.isfinite(v) and p.lo * (1 - 1e-3) - 1e-9 <= v <= p.hi * (1 + 1e-3) + 1e-9):
            why.append(f"{p.name}={v} outside justified range [{p.lo}, {p.hi}]")
    if why:
        return Gate(False, why)
    if "hours" in params:
        total = params["rate_mm_h"] * params["hours"] * params.get("boost", 1.0)
        if total > MAX_WINTER_DAY_MM:
            why.append(f"needs {total:.0f} mm of precipitation; the wettest winter day on record gave "
                       f"{MAX_WINTER_DAY_MM} mm")
    if family.uses_device and not family.counterfactual:
        if params.get("power_w", 0.0) > TARGET.device_power_max_w * 1.001:
            why.append("heat extraction exceeds the device power ceiling")
    if prof is not None and "rate_mm_h" in params:
        from ..physics.energy import moisture
        hrs = params.get("hours", 0.17)
        m = moisture(prof, params["rate_mm_h"], hrs * 3600)
        # A precipitating system converges moisture; at most ~4x its own column water per 6 h is generous.
        cap = m["precipitable_mm"] * max(0.5, 4.0 * hrs / 6.0)
        if m["needed_mm"] > cap:
            why.append(f"needs {m['needed_mm']:.1f} mm but only about {cap:.1f} mm of vapour can be supplied")
    return Gate(not why, why)


MAX_WINTER_DAY_MM = 59.2      # GHCN-Daily IN003050500, 25 Feb 2016 (Dec-Feb maximum)

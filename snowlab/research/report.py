"""Writes the research progress report and the feasibility assessment from stored results."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..config import SITE, TARGET
from . import analysis
from .hypotheses import FAMILIES
from .store import Store


def _f(v, spec=".2f", none="not reached"):
    return none if v is None else format(v, spec)


def _mw(v) -> str:
    return "not reached" if v is None else f"{v / 1e6:,.0f} MW" if v >= 1e7 else f"{v / 1e6:.1f} MW"


def _rarity(x: dict) -> str:
    end = x["gev_closest_possible_K"]
    if end is not None and end > 0:
        a = f"A generalized-extreme-value fit to these minima ends {end:.1f} K short of snow, so it rules snow out"
    else:
        a = f"A generalized-extreme-value fit to these minima gives a chance of about {x['gev_p'] * 100:.2g}% per winter"
    return (a + f"; the simpler Gumbel fit gives {x['gumbel_p'] * 100:.2g}% (95% upper limit {x['gumbel_p_upper95'] * 100:.2g}%). The gap between "
            "fits shows how uncertain such a tail is. These are "
            "upper estimates of a cold enough sky, not of snow: they use the radiosonde values, which run colder than ERA5, and they "
            "do not require precipitation at the same moment. They also extrapolate well beyond the data and assume an unchanging climate.")


def _gifted(st: Store) -> str:
    """What the resolved-flow model says about a narrow cold column that costs nothing."""
    import json
    rows = [(json.loads(r["params"])["width_m"], r["frozen"] or 0.0) for r in st.q(
        "SELECT params,frozen FROM live WHERE family='gifted_column' AND level=3 AND status NOT IN ('rejected','invalid')")]
    near = [f for w, f in rows if w <= 100]
    if not near:
        return "No resolved-flow run of a free cold column has been made yet."
    return (f"In {len(near)} resolved-flow runs a column up to 100 m wide was handed a perfectly cold, snow-filled atmosphere for free. "
            f"At best {max(near) * 100:.0f}% of the following 10 minutes' precipitation landed frozen (50% needed): the cold air sinks, "
            "drifts off with the wind and is replaced by warm air.")


def _winter(y: int) -> str:
    return f"{int(y) - 1}/{int(y) % 100:02d}"


def _gain(st: Store, dev: dict) -> float:
    """Largest frozen fraction over the field minus that of the untreated surroundings in the same run."""
    q = ",".join("?" * len(dev))
    r = st.q(f"SELECT MAX(frozen - COALESCE(json_extract(metrics,'$.control_frozen'),0)) g FROM live WHERE family IN ({q}) "
             "AND status NOT IN ('rejected','invalid')", tuple(dev)) if dev else []
    return max(r[0]["g"] or 0.0, 0.0) if r else 0.0


def _natural_path(st: Store, c: dict) -> str:
    """What the natural scenarios that met the target had to assume, and what the record says about it."""
    import json
    rows = st.q("SELECT env_time,params,falsification FROM live WHERE status='numerical_success' AND level=2 AND family='melting_feedback'")
    if not rows:
        return "No scenario of that kind met the target. The coldest soundings are dry; the wet days are mild."
    x = [json.loads(r["params"]) for r in rows]
    mm = [p["rate_mm_h"] * p["hours"] for p in x]
    tests = [json.loads(r["falsification"])["tests"] for r in rows if r["falsification"]]
    n = lambda k, v: sum(t.get(k, {}).get("passed") is v for t in tests)  # noqa: E731
    return (f"In the column model it met the target in {len(rows)} scenarios, all on {len({r['env_time'] for r in rows})} of the coldest soundings, with "
            f"{min(mm):.0f}-{max(mm):.0f} mm of steady snowfall aloft over at least {min(p['hours'] for p in x):.0f} hours (the wettest winter day on record "
            f"gave {c['max_winter_day_mm']:.0f} mm). So the laws of physics do not forbid snow there. The weather record does not support it, though: of {len(tests)} "
            f"scenarios challenged, {n('independent_profile', False)} give no lasting snow with the ERA5 profile of the same hour, {n('snow_cloud_present', False)} "
            f"lack a snow-bearing cloud in the sounding, and of the {n('precipitation_occurred', False) + n('precipitation_occurred', True)} with a gauge reading "
            f"that day, {n('precipitation_occurred', False)} fail because it was too dry. The coldest soundings are dry; the wet days are mild.")


def _chilled(s: dict) -> str:
    """The shallow route: the least power, but the wrong microphysics."""
    pts = s["chill_points"]
    if len(pts) < 20:
        return "Chilling only the lowest metres of air has not been studied enough yet."
    dev = [p for p in pts if not p[3]]
    low, most, cold = s["chill_min_power_cap"], s["chill_max_snow_mm_h"], s["chill_device_coldest_C"]
    a = (f"Chilling only the lowest 5-100 m of air, so that ice forms from ordinary air moisture, needs far less power. It was tested in {len(pts)} "
         "resolved-flow runs. ")
    if cold is not None:
        a += (f"In the {len(dev)} runs with a device of at most 1 MW the coldest air anywhere over the field was {cold:+.1f} degC. "
              + ("Nothing can freeze there: chilled air sinks, spreads sideways and is replaced. " if cold > 0 else ""))
    if low is not None:
        a += (f"Fog that could freeze at all appeared from {low / 1e6:,.1f} MW, in calm air. Even then it hardly does: with published "
              f"concentrations of natural ice nuclei, taken up to ten times higher, at most {most:.2g} mm/h of ice reached the ground (0.1 needed). The model "
              "chills air to -10 degC at most; the same formula gives 0.07 mm/h for a 100 m layer at -20 degC. Only much colder air, at still higher power, "
              "would freeze the fog by itself. ")
    return a + "Such ice would also come from machine-made fog, not from a cloud, so it would hardly be natural snowfall."


def verdict(s: dict, c: dict) -> str:
    """The headline conclusion, derived from the evidence rather than asserted."""
    if s["successes"]["survived"]:
        return "unresolved: a natural scenario survived every internal challenge and needs an external model"
    dev = [f for k, f in s["families"].items() if f["uses_device"] and not f["counterfactual"]]
    if any(f["counts"].get("numerical_success") for f in dev):
        return "unresolved: a device scenario met the numerical target; see the challenge results"
    if sum(f["n"] for f in dev) < 200:
        return "not yet settled: fewer than 200 device experiments have been run"
    return "not feasible"


def feasibility(st: Store) -> str:
    s, c, v = analysis.summary(st, sensitivity=False), analysis.climate_cached(), analysis.validation_cached()
    e, x = s["energy"], c["extreme"]
    a0 = c["analogues"][0]
    dev = {k: f for k, f in s["families"].items() if f["uses_device"] and not f["counterfactual"]}
    ndev = sum(f["n"] for f in dev.values())
    best = max((f["best_frozen"] or 0) for f in dev.values()) if dev else 0
    er = a0["era5"]
    paired = [q for q in c["analogues"] if q["era5"]]
    L = []
    L += [f"# Feasibility assessment\n",
          f"*Generated {time.strftime('%Y-%m-%d')} from {s['counts']['total']:,} stored records. "
          "Computer simulation only; nothing here has been tested outdoors.*\n",
          f"**Conclusion: {verdict(s, c)}.** The question is whether a ~1 m device can trigger natural snowfall over the "
          f"{TARGET.length_m:.0f} x {TARGET.width_m:.0f} m field at {SITE.name.split(',')[0]}, Dibrugarh. The answer holds within the "
          "physics and data examined here.\n",
          "## Why\n",
          f"1. **The warm layer is far too deep.** Snow survives only about 200-600 m of air with a wet bulb above 0 degC. In "
          f"{c['credible']:,} credible cold-season soundings (1945-2026) the wet-bulb zero was never below {c['wbz_min']:.0f} m "
          f"above ground, and was above {c['wbz_p01']:.0f} m 99% of the time.",
          f"2. **Keeping natural snow frozen on its way down takes far too much energy.** Cooling the air that passes over the field for just "
          f"5 minutes needs at least {e['min_W'] / 1e9:.2g} GW in the most favourable of the {e['n']} closest soundings (median {e['median_W'] / 1e9:.2g} GW). "
          f"A deliberately generous 1 MW device falls short by a factor of {e['ratio_min']:,.0f} or more. This is a lower bound for snow falling from a "
          "cloud: it grants free evaporation, no mixing, no sinking and free disposal of the extracted heat.",
          "3. **The cheaper shortcut does not make snow.** " + _chilled(s),
          "4. **Cold air does not stay put.** " + _gifted(st),
          "5. **Triggering does not help, because nothing is waiting to be triggered.** Every mechanism that uses natural energy "
          "(evaporation, mixing, radiation, melting) runs into a limit set by the warm layer itself, not by a missing trigger.\n",
          "## Evidence\n",
          "| Question | Result |", "|---|---|",
          f"| Device experiments run (all mechanisms) | {ndev:,} |",
          f"| Highest frozen fraction at the ground in any device experiment | {best:.2f} (0.50 needed) |",
          f"| Largest gain of any device over its untreated surroundings | {_gain(st, dev):.3f} |",
          f"| Device experiments that met the target | {sum(f['counts'].get('numerical_success', 0) for f in dev.values())} |",
          f"| Natural scenarios that met the target numerically | {sum(s['successes'].values())} |",
          f"| ... of which survived the falsification tests | {s['successes']['survived']} |",
          f"| Cooling of the whole troposphere needed, closest credible sounding ({a0['time']} UTC) | {a0['cooling_needed']:.1f} K |",
          f"| Same date in ERA5 | {_f(er and er['cooling_needed'], '.1f', 'n/a')} K |",
          f"| Smallest cooling needed in ERA5 among the {len(paired)} closest cases | {_f(c['min_cooling_era5'], '.1f', 'n/a')} K |",
          f"| Coldest daily mean on a winter day with at least 10 mm precipitation | {c['coldest_wet_day_mean_C']:.1f} degC |",
          f"| Credible snow reports among {c['weather_reports']:,} present-weather observations | {c['credible_snow_reports']} |",
          f"| Lowest power that worked in the column model (ignores sinking air) | {_mw(s['min_power_success_l2'])} |",
          f"| Same, checked in resolved flow | {_mw(s['min_power_success_l3'])} |",
          f"| Shallow chilled layer: lowest power that gave enough fog below -3 degC | {_mw(s['chill_min_power_cap'])} |",
          f"| Shallow chilled layer: most ice with natural ice nuclei, air down to -10 degC | {_f(s['chill_max_snow_mm_h'], '.2g', 'n/a')} mm/h (0.1 needed) |\n",
          "## Could it ever snow there naturally?\n",
          f"It did not in any winter examined. In the {len(x['winters'])} winters with enough soundings ({_winter(x['winters'][0])} to "
          f"{_winter(x['winters'][-1])}, with gaps) the closest approach ranged from "
          f"{min(x['annual_min_K']):.1f} to {max(x['annual_min_K']):.1f} K of missing cooling. " + _rarity(x),
          "The only natural process able to chill the layer in place is melting of the snow itself. " + _natural_path(st, c) + "\n",
          "## Confidence\n",
          "| Statement | Confidence | Basis |", "|---|---|---|",
          "| A ~1 m device cannot keep snow from a cloud frozen down to the ground | Very high | First-law bound; shortfall of hundreds to thousands of times |",
          "| A ~1 m device cannot make snowfall in chilled surface air | High | Even 1 MW, hundreds of times what a TV-sized appliance handles, did not bring the air "
          "over the field to freezing |",
          "| No natural-energy trigger examined changes this | High | Each limit is set by conservation laws or observed profiles |",
          f"| The melting model predicts rain versus snow | High | {v['all']['accuracy'] * 100:.0f}% correct on {v['all']['n']:,} observed cases; "
          f"{v['Srinagar']['accuracy'] * 100:.0f}% at the only Himalayan station, where it predicts snow too often |",
          f"| Natural snow at this site is absent from the record and very unlikely in any one winter | High | {len(x['winters'])} winters of "
          "soundings; rarer extremes may be unsampled |",
          "| Exact numbers (power, cooling) | Moderate | Sounding error about 1-2 K; simplified radiation and turbulence |\n",
          "## What this does not show\n",
          "- It is not a proof that no unknown mechanism exists. It covers mechanisms with accepted physics.",
          "- WRF or another independent mesoscale model has not been run. `python -m snowlab wrf-export` writes the input sounding for one.",
          "- Hail does reach the ground here (for example Moran, 27 December 2022, widely shared as 'snow'). It is not snowfall and is not counted.\n",
          "## Where the goal would become realistic\n",
          f"The median January wet-bulb zero over Dibrugarh is {c['monthly'][0]['wbz_median']:.0f} m above ground. Ground at about that "
          "height, in the hills to the north, meets the layer where snow survives in an ordinary winter storm. At Dibrugarh the obstacle "
          "is the climate of the site, not the quality of the device."]
    return "\n".join(L) + "\n"


def progress(st: Store) -> str:
    s, c, v = analysis.summary(st), analysis.climate_cached(), analysis.validation_cached()
    L = [f"# Research progress report\n", f"*Generated {time.strftime('%Y-%m-%d %H:%M')} UTC from the experiment database.*\n",
         "## Totals\n", "| Outcome | Records |", "|---|---|"]
    names = {"failed": "Failed", "rejected": "Rejected by the physics gate", "invalid": "Invalid (numerics)",
             "numerical_success": "Numerical success (before challenge)", "counterfactual_success": "Counterfactual success (never counts)"}
    L += [f"| {n} | {s['counts'].get(k, 0):,} |" for k, n in names.items()] + [f"| **All** | **{s['counts']['total']:,}** |\n"]
    if s["older"]:
        L.append(f"A further {s['older']:,} records from earlier physics or data versions are kept in the database but not mixed in.\n")
    L += ["## Results by hypothesis\n",
          "| Hypothesis | Runs | Met target | Best frozen fraction | Best in 3-D flow | Closest sounding |", "|---|---|---|---|---|---|"]
    for k, f in s["families"].items():
        met = f["counts"].get("numerical_success", 0) + f["counts"].get("counterfactual_success", 0)
        L.append(f"| {f['title']}{' *(counterfactual)*' if f['counterfactual'] else ''} | {f['n']:,} | {met} | {_f(f['best_frozen'], '.2f', '-')} | "
                 f"{_f(f['best_frozen_l3'], '.2f', '-')} | {f['best']['env_time'] if f['best'] else '-'} |")
    L += ["\n## Why experiments failed\n", "| Limiting factor | Count |", "|---|---|"]
    L += [f"| {r['code'].replace('_', ' ')} | {r['n']:,} |" for r in s["failure_codes"]]
    L += ["\n## Attempts to break the numerical successes\n",
          f"Natural scenarios that met the target in one model level: {sum(s['successes'].values())} (the totals above also count their repeat "
          f"runs in the resolved-flow model). Falsified: {s['successes']['falsified']}; "
          f"undecided for lack of independent data: {s['successes']['undecided']}; survived: {s['successes']['survived']}; "
          f"pending: {s['successes']['pending']}.\n",
          "| Test | Passed | Failed | No data |", "|---|---|---|---|"]
    L += [f"| {t.replace('_', ' ')} | {a['passed']} | {a['failed']} | {a['unknown']} |" for t, a in s["challenge_tests"].items()]
    L += ["\n## Checks of lower-level results in the resolved-flow model\n", "| Hypothesis | Verdict | Count |", "|---|---|---|"]
    L += [f"| {FAMILIES[r['family']].title} | {r['verdict'].replace('_', ' ')} | {r['n']} |" for r in s["verdicts"]]
    L += ["\n## What controls the outcome (Sobol total indices of a surrogate)\n", "| Hypothesis | Surrogate R2 | Most influential inputs |", "|---|---|---|"]
    for k, q in s["sensitivity"].items():
        if q["ST"]:
            top = sorted(q["ST"].items(), key=lambda t: -t[1])[:3]
            L.append(f"| {FAMILIES[k].title} | {q['r2']:.2f} | "
                     + (", ".join(f"{n} {x:.2f}" for n, x in top) if q["r2"] >= 0.5 else "fit too weak to say") + " |")
    L += ["\n## Validation status\n",
          f"- Rain/snow at the ground, {v['all']['n']:,} observed cases at four stations: accuracy {v['all']['accuracy']:.3f}, Heidke skill "
          f"{v['all']['hss']:.3f}, snow bias {v['all']['bias']:.2f} (above 1 means the model favours snow).",
          f"- Historical data: {c['soundings_used']:,} Dibrugarh soundings from {c['first'][:10]} to {c['last'][:10]}; {c['credible']:,} "
          f"of {c['cold_season']:,} cold-season soundings pass every credibility test.",
          f"- ERA5 puts the closest cases {_f(c['mean_era5_minus_sonde'], '.1f', 'n/a')} K further from snow than the radiosondes on average."]
    a = s["audit"]
    if a:
        L.append(f"- Reproducibility audit: {a['checked']} random experiments re-run, {a['identical']} identical to the last digit, {len(a['mismatched'])} differed.")
    return "\n".join(L) + "\n"


def answer(st: Store) -> str:
    """Short answer for the README, with every number taken from the stored results."""
    s, c, v = analysis.summary(st, sensitivity=False), analysis.climate_cached(), analysis.validation_cached()
    e, a0 = s["energy"], c["analogues"][0]
    dev = [f for f in s["families"].values() if f["uses_device"] and not f["counterfactual"]]
    hits = sum(f["counts"].get("numerical_success", 0) for f in dev)
    low = s["chill_min_power_cap"]
    chill = "" if low is None or s["chill_device_coldest_C"] is None else (
        f" Chilling only the lowest metres of air takes less, but still at least {low / 1e6:,.0f} MW before fog could freeze; with 1 MW the air over the "
        f"field never fell below {s['chill_device_coldest_C']:+.1f} degC. Even at higher power, natural ice nuclei are too few to turn that fog into snow.")
    return "\n".join([
        f"**Answer from this study: {verdict(s, c)}.**\n",
        f"- **The air is too warm through too great a depth.** Snow survives a fall of about 200-600 m through air above melting point. Over "
        f"Dibrugarh that layer has never been thinner than {c['wbz_min']:,.0f} m in {c['credible']:,} credible winter soundings since 1945.",
        f"- **The power is out of reach.** Keeping natural snow frozen down to the field for 5 minutes takes at least {e['min_W'] / 1e9:.1f} GW, about "
        f"{e['ratio_min']:,.0f} times the very generous 1 MW allowed for the device here." + chill,
        f"- **{'No device experiment succeeded' if not hits else 'Some device experiments met the numerical target'}**: {hits} of "
        f"{sum(f['n'] for f in dev):,}. " + (
            f"Natural scenarios that met the target in one model: {sum(s['successes'].values())}. Of these, {s['successes']['survived']} survived the "
            "independent checks." if sum(s["successes"].values()) else "No natural scenario met the target either."),
        f"- **Nature has not managed it either.** None of {c['weather_reports']:,} weather reports is a credible snow report. The closest sounding "
        f"({a0['time'][:10]}) needed the whole sky {a0['cooling_needed']:.1f} K colder, or {a0['era5']['cooling_needed']:.0f} K according to ERA5.\n",
        f"The melting model predicts rain or snow correctly in {v['all']['accuracy'] * 100:.0f}% of {v['all']['n']:,} observed cases at four other stations. "
        "This is a simulation result, not proof that no unknown mechanism exists. See the [feasibility assessment](results/FEASIBILITY.md)."])


def update_readme(st: Store, path: Path) -> bool:
    """Refresh the generated block of the README, if it has one."""
    a, b = "<!-- answer:start -->", "<!-- answer:end -->"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if a not in text or b not in text:
        return False
    path.write_text(text[:text.index(a) + len(a)] + "\n" + answer(st) + "\n" + text[text.index(b):], encoding="utf-8")
    return True


def write_all(st: Store, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, fn in (("FEASIBILITY.md", feasibility), ("RESEARCH_PROGRESS.md", progress)):
        p = folder / name
        p.write_text(fn(st), encoding="utf-8")
        out.append(p)
    return out

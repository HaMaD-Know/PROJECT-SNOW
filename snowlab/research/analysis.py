"""Aggregates the experiment database into findings.  Every number is computed, none is typed in."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from ..config import PROCESSED, TARGET
from ..physics import energy
from .evaluate import environments
from .hypotheses import FAMILIES, UNSUPPORTED
from .optimizers import sobol_indices
from .store import MODEL_VERSION, Store


def climate_cached(refresh: bool = False) -> dict:
    p = PROCESSED / "climate_report.json"
    if p.exists() and not refresh:
        return json.loads(p.read_text(encoding="utf-8"))
    from ..climate import report
    r = report()
    p.write_text(json.dumps(r, indent=1), encoding="utf-8")
    return r


def validation_cached(refresh: bool = False) -> dict:
    p = PROCESSED / "validation_report.json"
    if p.exists() and not refresh:
        return json.loads(p.read_text(encoding="utf-8"))
    from ..validation import phase_validation
    r = phase_validation()
    p.write_text(json.dumps(r, indent=1), encoding="utf-8")
    return r


@lru_cache(maxsize=4)
def energy_table(n: int = 400) -> dict:
    """Minimum power for five minutes of snow over the target in the most favourable soundings."""
    env = environments()
    b = [energy.device_budget(env.by_rank(r)) for r in range(1, n + 1)]
    P = np.array([x["power_required_W"] for x in b])
    i = int(np.argmin(P))
    q = energy.device_budget(env.by_rank(1))
    return {"n": n, "min_W": float(P.min()), "min_time": env.by_rank(i + 1)["time"], "median_W": float(np.median(P)),
            "best_rank_W": q["power_required_W"], "best_rank_time": env.by_rank(1)["time"],
            "best_rank_static_J": q["energy_static_J"], "best_rank_total_J": q["energy_total_J"],
            "static_min_J": float(min(x["energy_static_J"] for x in b)), "device_W": TARGET.device_power_max_w,
            "ratio_min": float(P.min() / TARGET.device_power_max_w), "by_rank_GW": [float(f"{v / 1e9:.4g}") for v in P[:200]]}


def threshold(x: np.ndarray, hit: np.ndarray, rising: bool = True) -> float | None:
    """Smallest parameter value at which a success occurred."""
    x, hit = np.asarray(x, float), np.asarray(hit, bool)
    return float(x[hit].min() if rising else x[hit].max()) if hit.any() else None


def sensitivity_of(st: Store, family: str) -> dict | None:
    """Total Sobol indices of a surrogate fitted to the stored runs of one hypothesis; None with fewer than 40 runs."""
    f = FAMILIES[family]
    P, y = st.history(family, f.level, 400)
    if len(y) < 40:
        return None
    X = np.array([[p.encode(q[p.name]) for p in f.params] for q in P])
    return sobol_indices(X, np.array(y), [p.name for p in f.params], np.random.default_rng(0), 512)


def summary(st: Store, sensitivity: bool = True) -> dict:
    fams = {}
    for k, f in FAMILIES.items():
        rows = st.q("SELECT level,status,COUNT(*) n,MAX(frozen) frozen,MAX(proximity) prox FROM live WHERE family=? "
                    "GROUP BY level,status", (k,))
        best = st.q("SELECT id,params,frozen,proximity,status,reason,verdict,env_time,level FROM live WHERE family=? AND "
                    "level=? ORDER BY proximity DESC, id LIMIT 1", (k, f.level))
        c = {}
        for r in rows:
            c[r["status"]] = c.get(r["status"], 0) + r["n"]
        fams[k] = {"title": f.title, "hypothesis": f.hypothesis, "basis": f.basis, "limits": f.limits,
                   "counterfactual": f.counterfactual, "uses_device": f.uses_device, "level": f.level, "counts": c,
                   "n": sum(c.values()),
                   "best_frozen": max((r["frozen"] or 0 for r in rows if r["level"] == f.level), default=None),
                   "best_frozen_l3": max((r["frozen"] or 0 for r in rows if r["level"] == 3), default=None),
                   "best": {**best[0], "params": json.loads(best[0]["params"])} if best else None}
    succ = st.q("SELECT id,family,env_time,frozen,verdict,falsification FROM live WHERE status='numerical_success' "
                "AND level<3 ORDER BY id")
    fals, reasons = {"falsified": 0, "undecided": 0, "survived": 0, "pending": 0}, {}
    for r in succ:
        f = json.loads(r["falsification"]) if r["falsification"] else None
        key = "pending" if f is None else f["verdict"].split(":")[0]
        fals[key] += 1
        for t, v in (f or {}).get("tests", {}).items():
            a = reasons.setdefault(t, {"passed": 0, "failed": 0, "unknown": 0})
            a["unknown" if v["passed"] is None else "passed" if v["passed"] else "failed"] += 1
    codes = st.q("SELECT code,COUNT(*) n FROM live WHERE status='failed' GROUP BY code ORDER BY n DESC")
    verdicts = st.q("SELECT family,verdict,COUNT(*) n FROM live WHERE verdict IS NOT NULL GROUP BY family,verdict")

    def pts(fam, name, level):
        out = []
        for r in st.q("SELECT id,params,frozen,status FROM live WHERE family=? AND level=? AND status NOT IN "
                      "('rejected','invalid') ORDER BY id DESC LIMIT 1500", (fam, level)):
            out.append([json.loads(r["params"])[name], r["frozen"] or 0.0, r["id"], int(r["status"] == "counterfactual_success")])
        return out
    cool = pts("colder_climate", "dT", 1)
    pw2, pw3 = pts("required_power", "power_w", 2), pts("required_power", "power_w", 3)
    dev = pts("direct_cooling", "power_w", 2)
    gift = pts("gifted_column", "width_m", 3)
    chill, chill_snow, chill_T = [], [], []
    for r in st.q("SELECT id,params,metrics,counterfactual FROM live WHERE family IN ('chilled_layer','chilled_layer_power') AND level=3 "
                  "AND status NOT IN ('rejected','invalid') ORDER BY id DESC LIMIT 3000"):
        x, m = json.loads(r["params"]), json.loads(r["metrics"])
        chill.append([x["power_w"], m["cap_mm_h"], r["id"], int(r["counterfactual"]), int(m["cap_mm_h"] >= 0.1), m["T_layer_C"] - m["T_before_C"]])
        chill_snow.append(m["snow_mm_h"])
        if not r["counterfactual"]:
            chill_T.append(m["T_coldest_C"])
    prog = st.q("SELECT id, created, proximity, counterfactual FROM live WHERE status!='rejected' ORDER BY id")
    step = max(1, len(prog) // 300)
    best = 0.0
    line = []
    for i, r in enumerate(prog):
        if not r["counterfactual"]:
            best = max(best, r["proximity"])
        if i % step == 0 or i == len(prog) - 1:
            line.append([i + 1, best, r["created"]])
    sens = {k: v for k in FAMILIES if (v := sensitivity_of(st, k))} if sensitivity else {}
    return {"counts": st.counts(), "families": fams, "unsupported": UNSUPPORTED, "successes": fals, "challenge_tests": reasons,
            "failure_codes": codes, "verdicts": verdicts, "cooling_points": cool, "power_points": pw2, "power_points_l3": pw3,
            "device_points": dev, "gift_points": gift, "chill_points": chill,
            "chill_max_snow_mm_h": max(chill_snow, default=None), "chill_device_coldest_C": min(chill_T, default=None), "chill_min_power_cap": min((p[0] for p in chill if p[4]), default=None), "progress": line,
            "min_dT_success": threshold([p[0] for p in cool], [p[3] for p in cool]),
            "min_power_success_l2": threshold([p[0] for p in pw2], [p[3] for p in pw2]),
            "min_power_success_l3": threshold([p[0] for p in pw3], [p[3] for p in pw3]),
            "max_device_frozen": max((p[1] for p in dev), default=None), "sensitivity": sens,
            "audit": st.kv_get("audit"), "energy": energy_table(), "model_version": MODEL_VERSION, "older": st.older()}

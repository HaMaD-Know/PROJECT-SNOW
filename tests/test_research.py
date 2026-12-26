"""Gate, scoring, optimisers, storage, determinism, falsification, reports."""
import json

import numpy as np
import pytest

from snowlab.config import Limits, TARGET
from snowlab.research import analysis, evaluate, falsify, hypotheses, optimizers, report
from snowlab.research.engine import Engine
from snowlab.research.store import MODEL_VERSION, Store, config_hash
from snowlab.wrf import write_input_sounding

F = hypotheses.FAMILIES
MID = {k: {p.name: p.decode(0.5) for p in f.params} for k, f in F.items()}


def limits(**k):
    return Limits(**{"cpu_workers": 2, "batch_size": 8, **k})


def test_gate_bounds_and_unknown_parameters():
    x = {**MID["direct_cooling"], "env_rank": 1.0, "rate_mm_h": 1.0}
    assert hypotheses.gate(F["direct_cooling"], x).ok
    assert not hypotheses.gate(F["direct_cooling"], {**x, "power_w": 5e6}).ok
    assert not hypotheses.gate(F["direct_cooling"], {**x, "magic": 1.0}).ok
    assert not hypotheses.gate(F["direct_cooling"], {k: v for k, v in x.items() if k != "power_w"}).ok
    assert not hypotheses.gate(F["melting_feedback"], {**MID["melting_feedback"], "rate_mm_h": 10.0, "hours": 6.0}).ok


@pytest.mark.parametrize("key", list(F))
def test_counterfactuals_never_score(key):
    if F[key].level == 3:
        assert F[key].counterfactual or key == "chilled_layer"
        return
    x = {**MID[key], "env_rank": 1.0, "rate_mm_h": 2.0}
    if key == "colder_climate":
        x["dT"] = 15.0
    r = evaluate.evaluate(key, x)
    if F[key].counterfactual:
        assert r["score"] == 0 and r["status"] != "numerical_success"
        if key == "colder_climate":
            assert r["status"] == "counterfactual_success"         # the model does produce snow when it should
    else:
        assert r["status"] in ("failed", "rejected") and r["score"] == 0


def test_score_requires_snow_on_the_ground():
    r = evaluate.evaluate("natural_baseline", {**MID["natural_baseline"], "env_rank": 1.0})
    assert r["metrics"]["frozen_fraction"] < 0.5 and r["score"] == 0 and r["reason"]


def test_evaluation_is_deterministic():
    x = {**MID["melting_feedback"], "env_rank": 3.0, "rate_mm_h": 3.0, "hours": 1.5}
    a, b = evaluate.evaluate("melting_feedback", x), evaluate.evaluate("melting_feedback", x)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_optimisers():
    rng = np.random.default_rng(1)
    X = optimizers.lhs(40, 2, rng)
    assert X.min() >= 0 and X.max() <= 1 and len(np.unique((X[:, 0] * 40).astype(int))) == 40
    y = np.exp(-20 * ((X - 0.7) ** 2).sum(1))
    for fn in (optimizers.bayes, optimizers.evolve):
        P = fn(X, y, 8, np.random.default_rng(2))
        assert P.shape == (8, 2) and P.min() >= 0 and P.max() <= 1
    s = optimizers.sobol_indices(X, 3 * X[:, 0] + 0.1 * X[:, 1], ["a", "b"], rng, 256)
    assert s["ST"]["a"] > 0.9 > 0.2 > s["ST"]["b"]


def test_hash_identifies_the_computation():
    x = MID["natural_baseline"]
    assert config_hash("a", x, 1) == config_hash("a", dict(reversed(list(x.items()))), 1, seed=9)
    assert len({config_hash("a", x, 3, 1), config_hash("a", x, 3, 2), config_hash("a", x, 3, 1, 2.0), config_hash("b", x, 3, 1)}) == 4


def test_single_experiment_duplicate_is_not_rerun(tmp_path):
    e = Engine(tmp_path / "a.sqlite", limits())
    x = {**MID["natural_baseline"], "env_rank": 1.0}
    a, b = e.single("natural_baseline", x), e.single("natural_baseline", x)
    assert not a["duplicate"] and b["duplicate"] and a["id"] == b["id"] and e.store.counts()["total"] == 1


def test_crashing_experiment_is_recorded(tmp_path, monkeypatch):
    from snowlab.research import engine as eng
    monkeypatch.setattr(eng, "evaluate", lambda *a, **k: 1 / 0)
    e = Engine(tmp_path / "x.sqlite", limits())
    r = e.single("natural_baseline", MID["natural_baseline"])
    assert r["status"] == "invalid" and "ZeroDivisionError" in r["reason"]


def test_falsification_catches_an_unsupported_success():
    """A natural scenario engineered to look successful must fail on independent evidence."""
    x = {**MID["melting_feedback"], "env_rank": 1.0, "rate_mm_h": 6.0, "hours": 6.0}
    f = falsify.falsify("melting_feedback", x, {"frozen_fraction": 0.9, "ff_warm": 0.1})
    assert f["verdict"].startswith("falsified") and f["tests"]["one_kelvin_margin"]["passed"] is False
    assert f["tests"]["independent_profile"]["passed"] is False


def test_versions_do_not_mix_and_reports_follow_the_data(tmp_path):
    e = Engine(tmp_path / "r.sqlite", limits())
    e.start(seed=3, max_experiments=40)
    e.wait()
    st = e.store
    st._c.execute("INSERT INTO experiments(hash,family,level,status,params,metrics,model_version,proximity,score,counterfactual) "
                  "VALUES('old','direct_cooling',2,'numerical_success','{}','{}','0-old',1,99,0)")
    st._c.commit()
    s = analysis.summary(st)
    assert s["older"] == 1 and s["counts"] == st.counts() and st.counts()["total"] == st.one("SELECT COUNT(*) FROM experiments") - 1
    assert not s["families"]["direct_cooling"]["counts"].get("numerical_success")
    fea, pro = (p.read_text(encoding="utf-8") for p in report.write_all(st, tmp_path / "out"))
    assert "fewer than 200" in fea and "earlier physics or data versions" in pro and "None" not in fea and "nan" not in fea.lower().split()
    a = e.audit(4, 1)
    assert a["mismatched"] == [] and a["identical"] == a["checked"] == 4
    assert st.export_csv(tmp_path / "e.csv") == st.one("SELECT COUNT(*) FROM experiments")
    assert MODEL_VERSION.count("-") == 1


def test_target_is_the_requested_field():
    assert (TARGET.length_m, TARGET.width_m, TARGET.duration_min_s, TARGET.duration_max_s) == (50, 50, 300, 600)


def test_wrf_export(tmp_path):
    p = evaluate.environments().by_rank(1)
    L = write_input_sounding(p, tmp_path / "s").read_text().splitlines()
    assert float(L[0].split()[0]) == pytest.approx(p["p"][0] / 100, abs=0.01) and len(L[1].split()) == 5


def test_audit_detects_a_changed_result(tmp_path):
    e = Engine(tmp_path / "a.sqlite", limits())
    r = e.single("natural_baseline", {**MID["natural_baseline"], "env_rank": 2.0})
    m = {**r["metrics"], "z10": r["metrics"]["z10"] + 50.0}
    e.store._c.execute("UPDATE experiments SET metrics=? WHERE id=?", (json.dumps(m), r["id"]))
    assert e.audit(1)["mismatched"] == [r["id"]]


def test_published_database_round_trip(tmp_path):
    from snowlab.research.store import install_bundled, pack
    e = Engine(tmp_path / "a.sqlite", limits())
    e.single("natural_baseline", {**MID["natural_baseline"], "env_rank": 2.0})
    f = pack(tmp_path / "a.sqlite", tmp_path / "out" / "b.gz")
    assert install_bundled(tmp_path / "new" / "n.sqlite", f) and not install_bundled(tmp_path / "new" / "n.sqlite", f)
    assert Store(tmp_path / "new" / "n.sqlite").counts() == e.store.counts()


def test_energy_bound_is_a_lower_bound_in_the_column_model():
    """The time-dependent model must never make snow with less power than the first-law minimum, but must with much more."""
    from snowlab.physics import energy
    pr = evaluate.environments().by_rank(5)
    need = energy.device_budget(pr, power_w=1e6)["power_required_W"]
    x = {"env_rank": 5.0, "rate_mm_h": 2.0, "device_top_m": 1500.0}
    run = lambda f, top: evaluate.evaluate("required_power", {**x, "power_w": f * need, "device_top_m": top})["status"]  # noqa: E731
    assert [run(f, top) for f in (0.3, 0.9) for top in (500.0, 1000.0, 1500.0)] == ["failed"] * 6
    assert run(4.0, 1500.0) == "counterfactual_success"


def test_chilled_layer_reports_the_right_obstacle():
    x = {"env_rank": 10.0, "depth_m": 10.0, "inp_fac": 1.0}
    weak = evaluate.evaluate("chilled_layer", {**x, "power_w": 1e6})
    assert weak["status"] == "failed" and weak["code"] == "chilled_air_drains" and weak["score"] == 0
    strong = evaluate.evaluate("chilled_layer_power", {**x, "power_w": 3e7})
    assert strong["status"] == "failed" and strong["code"] == "too_few_ice_nuclei"
    assert strong["metrics"]["cap_mm_h"] > 0.1 > 10 * strong["metrics"]["snow_mm_h"]
    assert evaluate.evaluate("chilled_layer", {**x, "power_w": 3e7})["status"] == "rejected"      # above the device limit


def test_readme_answer_follows_the_database(tmp_path):
    e = Engine(tmp_path / "r.sqlite", limits())
    e.single("natural_baseline", {**MID["natural_baseline"], "env_rank": 2.0})
    f = tmp_path / "README.md"
    f.write_text("head\n<!-- answer:start -->@@<!-- answer:end -->\ntail", encoding="utf-8")
    assert report.update_readme(e.store, f)
    s = f.read_text(encoding="utf-8")
    assert "@@" not in s and s.startswith("head") and s.endswith("tail") and "not yet settled" in s      # too few experiments to conclude
    assert not report.update_readme(e.store, tmp_path / "missing.md")

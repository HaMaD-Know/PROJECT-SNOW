"""Research loop: crash recovery, pause/resume/stop and limits."""
import os
import signal
import subprocess
import sys
import time

from conftest import ROOT

from snowlab.config import Limits
from snowlab.research.engine import Engine
from snowlab.research.store import Store


def limits(**k):
    return Limits(**{"cpu_workers": 2, "batch_size": 8, **k})


def _rows(db):
    s = Store(db)
    out = {r["hash"]: (r["status"], r["metrics"]) for r in s.q("SELECT hash,status,metrics FROM experiments WHERE level>0 AND level<3")}
    s.close()
    return out


def test_crash_recovery_matches_uninterrupted_run(tmp_path):
    """SIGKILL a research process mid-run, continue it, and compare with a run that never crashed."""
    cmd = [sys.executable, "-m", "snowlab", "research", "--workers", "2", "--batch", "8", "--seed", "7", "--db"]
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    a, b = tmp_path / "crash.sqlite", tmp_path / "clean.sqlite"
    p = subprocess.Popen([*cmd, str(a), "--experiments", "0"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
    t = time.time()
    n = 0
    while n < 20 and time.time() - t < 60:
        time.sleep(0.05)
        if a.exists():
            try:
                s = Store(a)
                n = s.one("SELECT COUNT(*) FROM experiments WHERE level>0") or 0
                s.close()
            except Exception:
                pass
    p.send_signal(signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
    p.wait()
    e = Engine(a, limits())
    last = e.store.last_run()
    assert last["state"] == "interrupted" and last["iteration"] >= 1
    e.start(max_experiments=16)
    e.wait()
    it = e.store.last_run()["iteration"]
    assert it > last["iteration"]
    e.store.close()
    c = Engine(b, limits())
    c.start(seed=7, max_experiments=0)
    while c.running and c.status["iteration"] < it:
        time.sleep(0.02)
    c.stop()
    c.store.close()
    ra, rb = _rows(a), _rows(b)
    assert len(ra) >= 32 and set(ra) <= set(rb) and all(rb[h] == v for h, v in ra.items())


def test_pause_resume_stop_and_no_autostart(tmp_path):
    e = Engine(tmp_path / "p.sqlite", limits())
    assert not e.running and e.store.counts()["total"] == 0
    e.start(max_experiments=0, families=["natural_baseline"])
    e.pause()
    time.sleep(1.5)
    n = e.store.counts()["total"]
    time.sleep(0.7)
    assert e.status["state"] == "paused" and e.store.counts()["total"] == n
    e.resume()
    t = time.time()
    while e.store.counts()["total"] <= n and time.time() - t < 20:
        time.sleep(0.05)
    assert e.store.counts()["total"] > n
    e.stop()
    assert not e.running and e.store.last_run()["state"] == "stopped"


def test_storage_and_count_limits(tmp_path):
    e = Engine(tmp_path / "l.sqlite", limits())
    e.limits.storage_mb = 0
    e.start(max_experiments=0)
    e.wait()
    assert e.store.last_run()["state"] == "storage_limit"
    e.limits.storage_mb = 100
    e.start(max_experiments=10, families=["natural_baseline"])
    e.wait()
    assert e.store.one("SELECT COUNT(*) FROM experiments WHERE level=1") == 10


def test_level3_verdicts(tmp_path):
    e = Engine(tmp_path / "v.sqlite", limits())
    x = {"env_rank": 1.0, "rate_mm_h": 2.0, "cap_fac": 1.0, "dens": 1.0}

    def verdict(parent, children):
        e.store._c.execute("DELETE FROM experiments")
        base = dict(family="natural_baseline", params=x, seed=0, score=0.0, proximity=0.5, code="", reason="", level=1)
        e.store.commit_batch(0, 0, [{**base, "hash": "p", "status": parent, "metrics": {"frozen_fraction": 0.6}}])
        pid = e.store.one("SELECT id FROM experiments")
        e._verify_verdicts([{**base, "status": c, "strategy": "s", "metrics": {}, "parent_id": pid} for c in children])
        return e.store.one("SELECT verdict FROM experiments")
    good = "numerical_success"
    assert verdict(good, [good, good]) == "survived_level3"
    assert verdict(good, ["failed", "failed"]) == "refuted_by_level3"
    assert verdict(good, [good, "failed"]) == "resolution_dependent"
    assert verdict("failed", ["failed", "failed"]) == "confirmed_failure"
    assert verdict(good, ["failed", "invalid"]) == "inconclusive"


def test_only_one_engine_per_database(tmp_path):
    a = Engine(tmp_path / "o.sqlite", limits())
    a.start(max_experiments=0, families=["natural_baseline"])
    b = Engine(tmp_path / "o.sqlite", limits())
    assert not b.start(max_experiments=5) and "another window" in b.status["message"]
    assert b.store.last_run()["state"] == "running"          # not mistaken for a crash
    a.stop()
    assert b.start(max_experiments=4, families=["natural_baseline"])
    b.wait()
    assert b.store.last_run()["state"] == "budget_reached"


def test_stop_is_prompt_and_leaves_no_partial_batch(tmp_path):
    e = Engine(tmp_path / "s.sqlite", limits(batch_size=64))
    x = {"env_rank": 1.0, "rate_mm_h": 2.0, "L_meso_km": 100.0, "hours": 1.0, "moisten": 0.5, "w_max": 0.0}
    e.single("melting_feedback", x)                          # compile first
    before = e.store.counts()["total"]
    e.start(max_experiments=0, families=["melting_feedback"])
    while "melting" not in e.status["current"]:
        time.sleep(0.02)
    t = time.time()
    e.stop()
    assert time.time() - t < 15 and not e.running
    n = e.store.one("SELECT COUNT(*) FROM experiments WHERE iteration>0 AND level>0")
    assert n % 64 == 0 and e.store.last_run()["iteration"] == n // 64 and e.store.counts()["total"] >= before
    r = e.single("natural_baseline", {"env_rank": 1.0, "rate_mm_h": 1.0, "cap_fac": 1.0, "dens": 1.0}, level=3)
    assert r["status"] == "failed" and r["metrics"]["complete"]        # a stop does not leak into manual runs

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

"""Autonomous research loop: propose, gate, simulate, score, explain, record, adapt, verify.

Determinism and crash safety: iteration ``n`` draws its random numbers from (seed, n) and looks
only at committed history.  Results and the iteration counter are committed together, so after a
crash the interrupted batch is regenerated and nothing is lost, duplicated or skipped.
Continuous mode never starts by itself: it runs only between an explicit start and stop.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..config import DEFAULT_DB, Limits, load_limits
from ..constants import verify
from ..resources import process_rss_bytes
from . import optimizers as opt
from .evaluate import environments, evaluate
from .falsify import falsify
from .hypotheses import FAMILIES, UNSUPPORTED
from .store import MODEL_VERSION, RunLock, Store, config_hash

PROMOTE_EVERY = 5            # iterations between level-3 checks of the best new results
ELSEWHERE = "Research on this database is already running in another window or terminal."
WARMUP = 24                  # Latin-hypercube experiments per family before adaptive search


def _close(a, b, rel: float = 1e-6) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_close, a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - b) <= rel * max(abs(a), abs(b)) + 1e-9
    return a == b


class Engine:
    def __init__(self, db: Path = DEFAULT_DB, limits: Limits | None = None):
        self.store = Store(db)
        self.limits = limits or load_limits()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self._guard = threading.Lock()
        self.status = {"state": "idle", "iteration": 0, "current": "", "message": "", "started": None, "session": 0,
                       "rate_per_min": 0.0, "duplicates_avoided": 0}
        self.run_id: int | None = None
        self.lock = RunLock(self.store.path)
        last = self.store.last_run()
        elsewhere = not self.lock.acquire()
        if elsewhere:
            self.status["message"] = ELSEWHERE
        self.lock.release()
        if last and last["state"] == "running" and not elsewhere:      # the previous process died mid-run
            self.store.set_run_state(last["id"], "interrupted")
            self.store.log(f"Run {last['id']} was interrupted at iteration {last['iteration']}; it can be resumed.", "warning")
            self.status["message"] = "The previous run was interrupted. Start continues it from its last checkpoint."

    # -- control --------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, seed: int = 20240, continuous: bool = True, max_experiments: int | None = None, fresh: bool = False,
              families: list[str] | None = None) -> bool:
        with self._guard:
            if self.running:
                self.status["message"] = "Research is already running."
                return False
            verify()                                 # raises if a physical constant was changed
            if not self.lock.acquire():
                self.status["message"] = ELSEWHERE
                return False
            last = self.store.last_run()
            if last and last["model_version"] == MODEL_VERSION and not fresh:
                self.run_id, it, seed = last["id"], last["iteration"], last["seed"]
                self.store.log(f"Continuing run {self.run_id} from iteration {it}.")
            else:
                self.run_id, it = self.store.new_run(seed, "continuous" if continuous else "bounded"), 0
                self.store.log(f"Started run {self.run_id} with seed {seed}.")
            self.store.set_run_state(self.run_id, "running")
            self._stop.clear()
            self._resume.set()
            budget = max_experiments if max_experiments is not None else self.limits.max_experiments
            self.status.update(state="running", iteration=it, started=time.time(), session=0, message="", duplicates_avoided=0)
            self._thread = threading.Thread(target=self._loop, args=(seed, it, budget, families), daemon=True, name="research")
            self._thread.start()
            return True

    def pause(self):
        if self.running:
            self._resume.clear()
            self.status["state"] = "paused"
            self.store.log("Paused by user.")

    def resume(self):
        if self.running:
            self._resume.set()
            self.status["state"] = "running"
            self.store.log("Resumed by user.")

    def stop(self, wait: float | None = 60.0):
        self._stop.set()
        self._resume.set()
        if self.running:
            self.status["state"] = "stopping"
            if wait:
                self._thread.join(wait)

    def wait(self):
        if self._thread:
            self._thread.join()

    # -- single experiment ----------------------------------------------------
    def single(self, family: str, params: dict, level: int | None = None, seed: int = 0) -> dict:
        """Run one user-specified experiment (or return the stored one if it is identical)."""
        fam = FAMILIES[family]
        x = {p.name: float(f"{float(params[p.name]):.4g}") for p in fam.params if p.name in params}
        level = level or fam.level
        h = config_hash(family, x, level, seed)
        old = self.store.q("SELECT * FROM experiments WHERE hash=?", (h,))
        if old:
            return {**self.row(old[0]), "duplicate": True}
        self._run([dict(family=family, params=x, level=level, seed=seed, strategy="manual", hash=h)], None, 0)
        return {**self.row(self.store.q("SELECT * FROM experiments WHERE hash=?", (h,))[0]), "duplicate": False}

    @staticmethod
    def row(r: dict) -> dict:
        r = dict(r)
        r["params"], r["metrics"] = json.loads(r["params"]), json.loads(r["metrics"] or "{}")
        r["falsification"] = json.loads(r["falsification"]) if r.get("falsification") else None
        return r

    # -- proposing ------------------------------------------------------------
    def propose(self, seed: int, iteration: int, n: int, families: list[str] | None = None) -> list[dict]:
        rng = np.random.default_rng([seed, iteration])
        keys = families or list(FAMILIES)
        counts = {r["family"]: r["n"] for r in self.store.q("SELECT family, COUNT(*) n FROM live GROUP BY family")}
        young = [k for k in keys if counts.get(k, 0) < WARMUP and FAMILIES[k].level < 3]
        if young:
            key = young[0]
        else:
            # weight x (exploration bonus): families studied less than their share come first
            tot = sum(counts.get(k, 0) for k in keys) + 1
            w = np.array([FAMILIES[k].weight for k in keys])
            lag = w / w.sum() - np.array([counts.get(k, 0) for k in keys]) / tot
            p = np.maximum(lag, 0) + 0.1 * w / w.sum()
            key = keys[int(rng.choice(len(keys), p=p / p.sum()))]
        fam = FAMILIES[key]
        n = min(n, fam.batch) if fam.level == 3 else n
        P, y = self.store.history(key, fam.level)
        if len(y) < WARMUP or np.std(y) < 1e-9:
            strat, X = "latin_hypercube", opt.lhs(n, fam.dim, rng)
        else:
            H = np.array([[p.encode(q[p.name]) for p in fam.params] for q in P])
            strat = ("bayesian", "evolutionary", "latin_hypercube")[int(rng.choice(3, p=(0.45, 0.35, 0.2)))]
            if strat == "bayesian":
                X = opt.bayes(H, np.array(y), n, rng) if n <= 64 else np.vstack(
                    [opt.bayes(H, np.array(y), 64, rng), opt.lhs(n - 64, fam.dim, rng)])
            elif strat == "evolutionary":
                X = opt.evolve(H, np.array(y), n, rng)
            else:
                X = opt.lhs(n, fam.dim, rng)
        jobs, seen = [], set()
        for x in X:
            for attempt in range(25):
                c = fam.decode(x)
                c["env_rank"] = float(round(c["env_rank"]))
                h = config_hash(key, c, fam.level, iteration if fam.level == 3 else 0)
                if h not in seen and not self.store.exists(h):
                    seen.add(h)
                    jobs.append(dict(family=key, params=c, level=fam.level, strategy=strat, hash=h,
                                     seed=iteration if fam.level == 3 else 0))
                    break
                self.status["duplicates_avoided"] += 1
                x = np.clip(x + rng.normal(0, 0.05 * (1 + attempt), fam.dim), 0, 1)
        return jobs

    def _promote(self) -> list[dict]:
        """Queue level-3 verification of the best unverified lower-level results, one per family."""
        jobs = []
        for r in self.store.q(
                "SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY family ORDER BY "
                "CASE WHEN status IN ('numerical_success','counterfactual_success') THEN 1 ELSE 0 END DESC, "
                "proximity DESC, id) rn FROM live WHERE level<3 AND verdict IS NULL AND status NOT IN "
                "('rejected','invalid') AND proximity>0.3) WHERE rn=1"):
            p = json.loads(r["params"])
            for refine in (1.0, 2.0):
                h = config_hash(r["family"], p, 3, 0, refine)
                jobs.append(dict(family=r["family"], params=p, level=3, strategy=f"verify_x{refine:g}", hash=h, seed=0,
                                 refine=refine, parent_id=r["id"]))
        return jobs

    # -- running --------------------------------------------------------------
    def _run(self, jobs: list[dict], pool: ThreadPoolExecutor | None, iteration: int) -> list[dict] | None:
        """Evaluate and commit a batch.  Returns None, with nothing stored, if a stop cut it short: the
        same batch is regenerated on resume, so a stopped run stays identical to an uninterrupted one."""
        stop = self._stop.is_set if pool else None       # a manual experiment is not part of the loop

        def one(j):
            if stop and stop():
                return None
            t = time.perf_counter()
            try:
                r = evaluate(j["family"], j["params"], j.get("seed", 0), j["level"], j.get("refine", 1.0), stop=stop)
            except Exception as exc:       # a crash of one experiment is a recorded result, not the end of the run
                r = {"family": j["family"], "params": j["params"], "level": j["level"], "seed": j.get("seed", 0),
                     "status": "invalid", "score": 0.0, "proximity": 0.0, "code": "exception",
                     "reason": f"{type(exc).__name__}: {exc}", "metrics": {}, "counterfactual": FAMILIES[j["family"]].counterfactual}
                self.store.log("Experiment crashed: " + traceback.format_exc(limit=4), "error")
            return {**r, "hash": j["hash"], "strategy": j["strategy"], "parent_id": j.get("parent_id"),
                    "wall_s": time.perf_counter() - t}
        rows = list(pool.map(one, jobs)) if pool else [one(j) for j in jobs]
        if stop and stop() and any(r is None or (r["code"] == "numerics" and r["metrics"].get("complete") is False) for r in rows):
            return None
        self.store.commit_batch(self.run_id if pool else None, iteration, rows)
        return rows

    def _verify_verdicts(self, rows: list[dict]):
        by: dict[int, list] = {}
        for r in rows:
            if r.get("parent_id"):
                by.setdefault(r["parent_id"], []).append(r)
        for pid, rs in by.items():
            if len(rs) < 2:
                continue
            par = self.store.q("SELECT status,family,frozen FROM experiments WHERE id=?", (pid,))[0]
            hit = [r["status"] in ("numerical_success", "counterfactual_success") for r in rs]
            was = par["status"] in ("numerical_success", "counterfactual_success")
            # A run the airflow model could not complete is no evidence either way.
            v = ("inconclusive" if any(r["status"] == "invalid" for r in rs)
                 else "confirmed_failure" if not was and not any(hit) else "survived_level3" if was and all(hit)
                 else "refuted_by_level3" if was and not any(hit) else "resolution_dependent")
            self.store.set_verdict(pid, v)
            if was or any(hit):
                f = ", ".join(f"{r['strategy']}: {r['metrics'].get('frozen_fraction') or 0:.2f}" for r in rs)
                self.store.log(f"Level-3 check of #{pid} ({par['family']}): {v} (frozen fraction {par['frozen']:.2f} -> {f}).")

    def _falsify_new(self, pool, limit: int = 8):
        """Try to break every apparent success that has not been challenged yet."""
        rows = [self.row(r) for r in self.store.q(
            "SELECT * FROM live WHERE status='numerical_success' AND falsification IS NULL AND level<3 "
            "ORDER BY id LIMIT ?", (limit,))]
        for r, f in zip(rows, pool.map(
                lambda r: None if self._stop.is_set() else falsify(r["family"], r["params"], r["metrics"]), rows)):
            if f is None:                  # stopped; it is challenged when research resumes
                continue
            self.store.set_falsification(r["id"], f)
            self.store.log(f"Challenge of #{r['id']} ({r['family']}, sounding {r['env_time']}): {f['verdict']}.", "notice")

    def _loop(self, seed, it, budget, families):
        lim = self.limits
        t0, done = time.time(), 0
        note = "stopped"
        try:
            environments()
            self._record_unsupported()
            with ThreadPoolExecutor(lim.cpu_workers, thread_name_prefix="sim") as pool:
                while not self._stop.is_set():
                    self._resume.wait()
                    if self._stop.is_set():
                        break
                    if budget and done >= budget:
                        note = "budget_reached"
                        self.status["message"] = f"Budget of {budget} experiments reached."
                        break
                    if lim.max_hours and time.time() - t0 > lim.max_hours * 3600:
                        note = "budget_reached"
                        self.status["message"] = f"Time budget of {lim.max_hours} h reached."
                        break
                    if self.store.size_mb() > lim.storage_mb:
                        note = "storage_limit"
                        self.status["message"] = f"Storage limit of {lim.storage_mb} MB reached."
                        break
                    if process_rss_bytes() > lim.memory_mb * 2 ** 20:
                        note = "memory_limit"
                        self.status["message"] = f"Memory limit of {lim.memory_mb} MB reached."
                        break
                    t = time.time()
                    it += 1
                    n = min(lim.batch_size, budget - done) if budget else lim.batch_size
                    jobs = self._promote() if it % PROMOTE_EVERY == 0 else []
                    verifying = bool(jobs)
                    # Propose a full batch, then cut: a budget must not change what is sampled, only how much.
                    jobs = jobs or self.propose(seed, it, lim.batch_size, families)[:n]
                    self.status["current"] = (f"verifying {len(jobs) // 2} best results in 3-D flow" if verifying else
                                              f"{FAMILIES[jobs[0]['family']].title} ({jobs[0]['strategy']})" if jobs else "")
                    rows = self._run(jobs, pool, it)
                    if rows is None:
                        it -= 1
                        break
                    if verifying:
                        self._verify_verdicts(rows)
                    self._falsify_new(pool)
                    done += len(rows)
                    self.status.update(iteration=it, session=done, rate_per_min=60 * done / max(time.time() - t0, 1e-6))
                    if lim.throttle > 0:
                        self._stop.wait((time.time() - t) * lim.throttle / (1 - lim.throttle))
        except Exception as exc:
            note = "error"
            self.status["message"] = f"{type(exc).__name__}: {exc}"
            self.store.log("Research loop stopped by an error: " + traceback.format_exc(limit=6), "error")
        self.store.set_run_state(self.run_id, note)
        self.store.log(f"Run {self.run_id} {note.replace('_', ' ')} at iteration {it} after {done} experiments this session.")
        self.lock.release()
        self.status.update(state="idle", current="", iteration=it)

    def _record_unsupported(self):
        rows = [{"family": k, "params": {}, "level": 0, "status": "rejected", "score": 0.0, "proximity": 0.0,
                 "code": "unsupported_mechanism", "reason": why, "metrics": {}, "hash": config_hash(k, {}, 0), "strategy": "gate"}
                for k, why in UNSUPPORTED.items()]
        self.store.commit_batch(0, 0, rows)

    # -- audit ----------------------------------------------------------------
    def audit(self, n: int = 12, seed: int = 0) -> dict:
        """Re-run randomly chosen stored experiments and compare every metric.  On the computer that made them
        they are bit-identical; another processor or operating system may differ in the last digits, so
        differences below one part in a million are counted separately and are not a mismatch."""
        rng = np.random.default_rng(seed)
        ids = [r["id"] for r in self.store.q("SELECT id FROM live WHERE level IN (1,2) AND status NOT IN ('rejected','invalid')")]
        bad, exact = [], 0
        pick = rng.choice(ids, min(n, len(ids)), replace=False) if ids else []
        for i in pick:
            r = self.row(self.store.q("SELECT * FROM experiments WHERE id=?", (int(i),))[0])
            again = evaluate(r["family"], r["params"], r["seed"], r["level"])
            now = json.loads(json.dumps(again["metrics"]))
            if now == r["metrics"]:
                exact += 1
            elif again["status"] != r["status"] or not _close(now, r["metrics"]):
                bad.append(int(i))
        res = {"checked": len(pick), "identical": exact, "mismatched": bad, "time": time.time()}
        self.store.kv_set("audit", res)
        return res

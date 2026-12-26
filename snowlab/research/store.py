"""Persistent experiment history (SQLite, WAL).  Failed experiments are kept like any other."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path

from .. import __version__
from ..config import PROCESSED
from ..constants import fingerprint

PHYSICS_VERSION = "2"     # bump when the physics or the quality control changes


RANKING_DATA = ("dibrugarh_cold_profiles", "dibrugarh_summary", "dibrugarh_analogues", "dibrugarh_crosscheck")


def _data_fingerprint() -> str:
    """Experiments refer to soundings by rank, so the ranked data are part of an experiment's identity."""
    h = hashlib.sha256()
    for n in RANKING_DATA:
        h.update((PROCESSED / f"{n}.npz").read_bytes())
    return h.hexdigest()[:8]


# Results from different physics or data are all kept, but never mixed: queries use the ``live`` view.
MODEL_VERSION = f"{PHYSICS_VERSION}-{_data_fingerprint()}"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, started REAL, seed INTEGER, mode TEXT, code_version TEXT, model_version TEXT,
  constants TEXT, iteration INTEGER DEFAULT 0, state TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS experiments(
  id INTEGER PRIMARY KEY, hash TEXT NOT NULL UNIQUE, run_id INTEGER, iteration INTEGER, created REAL,
  family TEXT, level INTEGER, strategy TEXT, params TEXT, env_time TEXT, seed INTEGER, status TEXT,
  counterfactual INTEGER, score REAL, proximity REAL, frozen REAL, code TEXT, reason TEXT, metrics TEXT,
  wall_s REAL, parent_id INTEGER, verdict TEXT, falsification TEXT, model_version TEXT, constants TEXT);
CREATE INDEX IF NOT EXISTS ix_family ON experiments(family, level, id);
CREATE INDEX IF NOT EXISTS ix_status ON experiments(status);
CREATE INDEX IF NOT EXISTS ix_prox ON experiments(proximity);
CREATE TABLE IF NOT EXISTS log(id INTEGER PRIMARY KEY, ts REAL, level TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
"""


def config_hash(family: str, params: dict, level: int, seed: int = 0, refine: float = 1.0) -> str:
    """Identity of a computation.  Parameters are already rounded to 4 significant digits.
    The seed only matters for the turbulent level-3 model."""
    key = json.dumps([MODEL_VERSION, fingerprint(), family, level, dict(sorted(params.items())),
                      seed if level == 3 else 0, refine], separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def pack(db: Path, dest: Path) -> Path:
    """Compressed, consistent copy of a database (safe while it is in use)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(dest) + ".tmp")
    src, dst = sqlite3.connect(db), sqlite3.connect(tmp)
    src.backup(dst)
    dst.execute("UPDATE runs SET state='stopped' WHERE state='running'")
    dst.commit()
    dst.execute("PRAGMA journal_mode=DELETE")
    dst.execute("VACUUM")
    dst.close()
    src.close()
    with open(tmp, "rb") as a, gzip.GzipFile(dest, "wb", 9, mtime=0) as b:
        shutil.copyfileobj(a, b)
    tmp.unlink()
    return dest


def install_bundled(db: Path, bundle: Path) -> bool:
    """First start: unpack the published campaign so that its results can be browsed and continued."""
    if db.exists() or not bundle.exists():
        return False
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(db) + ".tmp")
    with gzip.open(bundle, "rb") as a, open(tmp, "wb") as b:
        shutil.copyfileobj(a, b)
    os.replace(tmp, db)
    return True


class RunLock:
    """One research loop per database, across processes.  The operating system frees it if the process dies."""

    def __init__(self, db: Path):
        self.path = Path(str(db) + ".lock")
        self._f = None

    def acquire(self) -> bool:
        if self._f:
            return False
        f = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self._f = f
        return True

    def release(self):
        if self._f:
            if os.name == "nt":
                import msvcrt
                self._f.seek(0)
                msvcrt.locking(self._f.fileno(), msvcrt.LK_UNLCK, 1)
            self._f.close()
            self._f = None


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._c = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._c.row_factory = sqlite3.Row
        self._c.execute("PRAGMA journal_mode=WAL")
        self._c.execute("PRAGMA synchronous=NORMAL")
        self._c.executescript(SCHEMA)
        self._c.execute(f"CREATE TEMP VIEW live AS SELECT * FROM experiments WHERE model_version='{MODEL_VERSION}'")
        self._c.commit()

    def close(self):
        with self._lock:
            self._c.close()

    def q(self, sql: str, args=()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._c.execute(sql, args).fetchall()]

    def one(self, sql: str, args=()):
        with self._lock:
            r = self._c.execute(sql, args).fetchone()
            return r[0] if r else None

    # -- runs / checkpoints ---------------------------------------------------
    def new_run(self, seed: int, mode: str, note: str = "") -> int:
        with self._lock, self._c:
            return self._c.execute(
                "INSERT INTO runs(started,seed,mode,code_version,model_version,constants,state,note) VALUES(?,?,?,?,?,?,?,?)",
                (time.time(), seed, mode, __version__, MODEL_VERSION, fingerprint(), "running", note)).lastrowid

    def last_run(self) -> dict | None:
        r = self.q("SELECT * FROM runs ORDER BY id DESC LIMIT 1")
        return r[0] if r else None

    def set_run_state(self, run_id: int, state: str):
        with self._lock, self._c:
            self._c.execute("UPDATE runs SET state=? WHERE id=?", (state, run_id))

    def exists(self, h: str) -> bool:
        return self.one("SELECT 1 FROM experiments WHERE hash=?", (h,)) is not None

    def commit_batch(self, run_id: int, iteration: int, rows: list[dict]) -> int:
        """Write a finished batch and advance the checkpoint in ONE transaction, so a crash
        leaves either both or neither."""
        n = 0
        with self._lock, self._c:
            for r in rows:
                m = r.get("metrics") or {}
                cur = self._c.execute(
                    "INSERT OR IGNORE INTO experiments(hash,run_id,iteration,created,family,level,strategy,params,env_time,"
                    "seed,status,counterfactual,score,proximity,frozen,code,reason,metrics,wall_s,parent_id,verdict,"
                    "model_version,constants) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (r["hash"], run_id, iteration, time.time(), r["family"], r["level"], r.get("strategy", ""),
                     json.dumps(r["params"], sort_keys=True), r.get("env_time"), r.get("seed", 0), r["status"],
                     int(r.get("counterfactual", False)), r["score"], r["proximity"], m.get("frozen_fraction"), r["code"],
                     r["reason"], json.dumps(m), r.get("wall_s"), r.get("parent_id"), r.get("verdict"),
                     MODEL_VERSION, fingerprint()))
                n += cur.rowcount
            if run_id:
                self._c.execute("UPDATE runs SET iteration=? WHERE id=?", (iteration, run_id))
        return n

    def set_verdict(self, exp_id: int, verdict: str):
        with self._lock, self._c:
            self._c.execute("UPDATE experiments SET verdict=? WHERE id=?", (verdict, exp_id))

    def set_falsification(self, exp_id: int, result: dict):
        with self._lock, self._c:
            self._c.execute("UPDATE experiments SET falsification=? WHERE id=?", (json.dumps(result), exp_id))

    def log(self, message: str, level: str = "info"):
        with self._lock, self._c:
            self._c.execute("INSERT INTO log(ts,level,message) VALUES(?,?,?)", (time.time(), level, message))

    def kv_get(self, key: str, default=None):
        v = self.one("SELECT value FROM kv WHERE key=?", (key,))
        return default if v is None else json.loads(v)

    def kv_set(self, key: str, value):
        with self._lock, self._c:
            self._c.execute("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                            (key, json.dumps(value)))

    # -- queries --------------------------------------------------------------
    def history(self, family: str, level: int, limit: int = 600):
        """(params, proximity) used by the optimisers: the most recent plus the best results."""
        rows = self.q("SELECT id,params,proximity FROM experiments WHERE family=? AND level=? AND status NOT IN "
                      "('rejected','invalid') AND model_version=? ORDER BY id DESC LIMIT ?", (family, level, MODEL_VERSION, limit))
        ids = {r["id"] for r in rows}
        rows += [r for r in self.q("SELECT id,params,proximity FROM experiments WHERE family=? AND level=? AND status NOT "
                                   "IN ('rejected','invalid') AND model_version=? ORDER BY proximity DESC, id LIMIT 60",
                                   (family, level, MODEL_VERSION)) if r["id"] not in ids]
        rows.sort(key=lambda r: r["id"])
        return [json.loads(r["params"]) for r in rows], [r["proximity"] for r in rows]

    def counts(self) -> dict:
        out = {r["status"]: r["n"] for r in self.q("SELECT status, COUNT(*) n FROM live GROUP BY status")}
        out["total"] = sum(out.values())
        return out

    def older(self) -> int:
        """Records made with other physics or data versions."""
        return self.one("SELECT COUNT(*) FROM experiments WHERE model_version!=?", (MODEL_VERSION,))

    def size_mb(self) -> float:
        return sum(p.stat().st_size for p in self.path.parent.glob(self.path.name + "*")) / 2 ** 20

    def export_csv(self, dest: Path) -> int:
        cols = ["id", "created", "family", "level", "strategy", "status", "counterfactual", "score", "proximity",
                "frozen", "code", "reason", "env_time", "seed", "params", "metrics", "parent_id", "verdict", "falsification", "hash",
                "model_version", "constants"]
        n = 0
        with open(dest, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            last = 0
            while True:
                rows = self.q(f"SELECT {','.join(cols)} FROM experiments WHERE id>? ORDER BY id LIMIT 5000", (last,))
                if not rows:
                    return n
                for r in rows:
                    w.writerow([r[c] for c in cols])
                n += len(rows)
                last = rows[-1]["id"]

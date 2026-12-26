"""Local dashboard server: standard library only, bound to 127.0.0.1.

Requests must carry a loopback Host header, and state-changing requests must be same-origin JSON, so a
web page opened in the same browser cannot drive the simulator.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import threading
import time
import traceback
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .. import __version__
from ..config import DEFAULT_DB, PROCESSED, ROOT, SITE, TARGET, Limits, save_limits
from ..constants import T0
from ..physics import energy, snow3d
from ..physics import particles as pt
from ..research import analysis, report
from ..research.engine import Engine
from ..research.evaluate import environments
from ..research.falsify import era5_profile, falsify
from ..research.hypotheses import FAMILIES
from ..research.store import MODEL_VERSION
from ..resources import detect
from ..thermo import esat_liq_a, wet_bulb_a

WEB = Path(__file__).parent / "web"
EXPORTS = ROOT / "exports"
MAX_BODY = 1 << 20


def _json_default(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def _nan(o):
    """JSON has no NaN."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_nan(v) for v in o]
    return o


def pack(a: np.ndarray, lo: float, hi: float) -> dict:
    """Quantise a field to 8 bits for the browser."""
    b = np.clip(np.nan_to_num((np.asarray(a, float) - lo) / (hi - lo)) * 255, 0, 255).astype("u1")
    return {"lo": lo, "hi": hi, "shape": list(b.shape), "data": base64.b64encode(b.tobytes()).decode("ascii")}


class App:
    def __init__(self, db: Path = DEFAULT_DB):
        self.engine = Engine(db)
        self.jobs: dict[str, dict] = {}
        self._jl = threading.Lock()
        self._hw = detect()
        self._summary: tuple[float, int, dict] | None = None
        self._sl = threading.Lock()

    # -- background jobs ------------------------------------------------------
    def job(self, name: str, fn) -> dict:
        with self._jl:
            running = [j for j in self.jobs.values() if j["state"] == "running"]
            if len(running) >= 3:
                raise ValueError("Three tasks are already running. Wait for one to finish.")
            for k in [k for k, j in self.jobs.items() if j["state"] != "running" and time.time() - j["t"] > 600]:
                del self.jobs[k]
            jid = uuid.uuid4().hex[:12]
            j = self.jobs[jid] = {"id": jid, "name": name, "state": "running", "t": time.time(), "result": None, "error": None}

        def go():
            try:
                j["result"] = fn()
                j["state"] = "done"
            except Exception as exc:
                j["error"], j["state"] = f"{type(exc).__name__}: {exc}", "failed"
                self.engine.store.log("Task failed: " + traceback.format_exc(limit=4), "error")
            j["t"] = time.time()
        threading.Thread(target=go, daemon=True, name=f"job-{name}").start()
        return {"job": jid}

    # -- GET ------------------------------------------------------------------
    def status(self) -> dict:
        e = self.engine
        return {"engine": {**e.status, "running": e.running}, "counts": e.store.counts(), "limits": asdict(e.limits),
                "db_mb": round(e.store.size_mb(), 2), "older": e.store.older(), "run": e.store.last_run(), "version": __version__}

    def meta(self) -> dict:
        return {"site": asdict(SITE), "target": asdict(TARGET), "hardware": self._hw, "version": __version__,
                "families": [{"key": f.key, "title": f.title, "hypothesis": f.hypothesis, "basis": f.basis, "level": f.level,
                              "limits": f.limits, "counterfactual": f.counterfactual, "uses_device": f.uses_device,
                              "params": [asdict(p) for p in f.params]} for f in FAMILIES.values()]}

    def summary(self) -> dict:
        n = self.engine.store.one("SELECT MAX(id) FROM live") or 0
        with self._sl:
            c = self._summary
            if c and (c[1] == n or time.time() - c[0] < 15):
                return c[2]
            s = analysis.summary(self.engine.store, sensitivity=False)
            self._summary = (time.time(), n, s)
            return s

    def soundings(self, q) -> dict:
        env = environments()
        snd, s = env.snd, env.snd.summary
        rows = []
        for r in range(1, min(int(q.get("n", 150)), 1000) + 1):
            i = env.index(r)
            rows.append({"rank": r, "time": str(snd.time[i]), "cooling_needed": float(env.dT[i]), "t_sfc": float(s["t_sfc"][i]),
                         "wbz": float(s["wbz"][i]), "fzl": float(s["fzl"][i]), "wind_low": float(s["wind_low"][i]),
                         "rh_low": float(s["rh_low"][i]), "snow_cloud_depth": float(s["snow_cloud_depth"][i]),
                         "era5": era5_profile(str(snd.time[i])) is not None})
        return {"rows": rows, "credible": int(len(env.order))}

    def profile(self, q) -> dict:
        env = environments()
        if "time" in q:
            pr = env.snd.profile(env.snd.index_of(q["time"]))
        else:
            pr = env.by_rank(int(q.get("rank", 1)))
        out = self._profile_view(pr)
        e = era5_profile(pr["time"])
        out["era5"] = self._profile_view(e) if e else None
        return out

    @staticmethod
    def _profile_view(pr) -> dict:
        z, T, qv, p = pr["z"], pr["T"], pr["q"], pr["p"]
        m = z <= 8000
        e = qv * p / (0.622 + qv)
        rh = e / esat_liq_a(T)
        return {"time": pr.get("time"), "z": z[m], "T": (T - T0)[m], "Tw": (wet_bulb_a(T, qv, p) - T0)[m],
                "rh": rh[m], "u": pr["u"][m], "v": pr["v"][m], "p": p[m] / 100,
                "fzl": pt.freezing_level(z, T), "wbz": pt.wet_bulb_zero(z, T, qv, p), "wind_imputed": pr.get("wind_imputed", False),
                "bl_top": _mixed_layer(z, T, p, qv)}

    def experiments(self, q) -> dict:
        # Records of earlier model versions are kept and can be read, but never mixed in silently.
        w, a = ["1=1" if q.get("older") == "1" else f"model_version='{MODEL_VERSION}'"], []
        for k in ("family", "status"):
            if q.get(k):
                w.append(f"{k}=?")
                a.append(q[k])
        if q.get("level"):
            w.append("level=?")
            a.append(int(q["level"]))
        order = {"recent": "id DESC", "closest": "proximity DESC, id DESC", "score": "score DESC, id DESC"}.get(q.get("sort", "recent"), "id DESC")
        lim, off = min(int(q.get("limit", 50)), 500), max(int(q.get("offset", 0)), 0)
        where = " AND ".join(w)
        st = self.engine.store
        rows = st.q(f"SELECT id,family,level,strategy,status,counterfactual,score,proximity,frozen,code,reason,env_time,params,verdict,"
                    f"falsification IS NOT NULL challenged, model_version!='{MODEL_VERSION}' older FROM experiments WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?", (*a, lim, off))
        for r in rows:
            r["params"] = json.loads(r["params"])
        return {"rows": rows, "total": st.one(f"SELECT COUNT(*) FROM experiments WHERE {where}", tuple(a))}

    def experiment(self, i: int) -> dict:
        r = self.engine.store.q("SELECT * FROM experiments WHERE id=?", (i,))
        if not r:
            raise KeyError("no such experiment")
        out = Engine.row(r[0])
        out["children"] = self.engine.store.q("SELECT id,level,strategy,status,frozen,reason FROM experiments WHERE parent_id=?", (i,))
        return out

    # -- tasks ----------------------------------------------------------------
    def scene(self, b: dict) -> dict:
        """Run the resolved-flow model and package its frames for the 3-D view."""
        env = environments()
        pr = env.snd.profile(env.snd.index_of(b["time"])) if b.get("time") else env.by_rank(int(b.get("rank", 1)))
        if b.get("source") == "era5":
            e = era5_profile(pr["time"])
            if e is None:
                raise ValueError("No ERA5 profile is stored for this sounding.")
            pr = {**e, "time": pr["time"], "wind_imputed": False}
        cool = float(np.clip(float(b.get("cooling", 0)), 0, 25))
        if cool:
            T2, q2 = pt.shift_temperature(pr["T"], pr["q"], pr["p"], -cool)
            pr = {**pr, "T": T2, "q": q2}
        width = float(np.clip(float(b.get("width", 50)), 20, 1000))
        power = float(np.clip(float(b.get("power_w", 0)), 0, 2e10))
        rate = float(np.clip(float(b.get("rate", 2)), 0.1, 10))
        gift = bool(b.get("precool"))
        r = snow3d.run(pr, rate_mm_h=rate, minutes=10.0, field=width, Lx=max(1600.0, 6 * width), dx=max(25.0, width / 20),
                       device_power_w=power, device_top_m=float(np.clip(float(b.get("device_top", 100)), 25, 3000)),
                       precool=gift, frames=40, nparticles=16000, seed=int(b.get("seed", 0)) % (2 ** 31), budget_s=240)
        F = r["frames"]
        zc = r["z"]
        p = np.exp(np.interp(zc, pr["z"], np.log(pr["p"])))
        T = np.stack([f["T"] for f in F])
        qv = np.stack([f["qv"] for f in F])
        rh = np.clip(qv * p / (0.622 + qv) / esat_liq_a((T + T0).astype(float)), 0, 1.2)
        bud = energy.device_budget(pr, length=width, width=width, power_w=max(power, 1.0))
        view = self._profile_view(pr)
        control = float(np.max(np.abs(np.stack([f["dT"] for f in F]))))
        return {"time": pr["time"], "source": b.get("source", "sonde"), "cooling": cool, "rate": rate, "power_w": power, "precool": gift,
                "Lx": r["Lx"], "top": r["top"], "field": width, "nx": r["nx"], "nz": r["nz"], "dz": r["dz"],
                "t": [f["t"] for f in F], "profile": view, "max_dT": control,
                "T": pack(T, -30, 30), "dT": pack(np.stack([f["dT"] for f in F]), -12, 12), "rh": pack(rh * 100, 0, 110),
                "w": pack(np.stack([f["w"] for f in F]), -12, 12), "qc": pack(np.stack([f["qc"] for f in F]) * 1000, 0, 1.0),
                "particles": [{"n": len(f["px"]), "x": pack(f["px"], 0, r["Lx"])["data"], "y": pack(f["py"], 0, width)["data"],
                               "z": base64.b64encode(np.clip(f["pz"] / r["top"] * 65535, 0, 65535).astype("<u2").tobytes()).decode(),
                               "x16": base64.b64encode(np.clip(f["px"] / r["Lx"] * 65535, 0, 65535).astype("<u2").tobytes()).decode(),
                               "f": pack(f["pf"], 0, 1)["data"]} for f in F],
                "result": {k: r[k] for k in ("frozen_fraction", "snow_mm_h", "snow_seconds", "coverage", "w_min", "w_max",
                                             "minutes_simulated", "complete", "frozen_fraction_outside", "minute_snow_kg", "minute_other_kg", "refrozen_fraction")},
                "budget": bud, "wind_speed": np.hypot(pr["u"], pr["v"])[pr["z"] <= 8000]}

    # -- POST -----------------------------------------------------------------
    def post(self, path: str, b: dict) -> dict:
        e = self.engine
        if path == "/api/research":
            act = b.get("action")
            if act == "start":
                n = b.get("max_experiments")
                ok = e.start(seed=int(b.get("seed", 20240)), max_experiments=None if n is None else max(0, int(n)), fresh=bool(b.get("fresh")))
                return {"ok": ok, "message": "" if ok else e.status["message"]}
            if act in ("pause", "resume"):
                getattr(e, act)()
                return {"ok": True}
            if act == "stop":
                e.stop(wait=None)
                return {"ok": True}
            raise ValueError("unknown action")
        if path == "/api/limits":
            cur = asdict(e.limits)
            for k, v in b.items():
                if k in cur:
                    setattr(e.limits, k, type(cur[k])(v))
            e.limits.clamp()
            save_limits(e.limits)
            return {"limits": asdict(e.limits), "note": "CPU worker changes apply the next time research starts." if e.running else ""}
        if path == "/api/experiment":
            fam = str(b["family"])
            if fam not in FAMILIES:
                raise ValueError("unknown hypothesis")
            lv = int(b["level"]) if b.get("level") else None
            if lv not in (None, 3, FAMILIES[fam].level):
                raise ValueError("this hypothesis cannot be evaluated at that level")
            par = {k: float(v) for k, v in dict(b["params"]).items()}
            missing = [q.name for q in FAMILIES[fam].params if q.name not in par]
            if missing:
                raise ValueError("missing parameters: " + ", ".join(missing))
            return self.job("experiment", lambda: e.single(fam, par, lv))
        if path == "/api/scene":
            return self.job("scene", lambda: self.scene(b))
        if path == "/api/challenge":
            r = self.experiment(int(b["id"]))
            if r["level"] not in (1, 2) or not r["metrics"]:
                raise ValueError("only level-1 and level-2 results can be challenged")

            def go():
                f = falsify(r["family"], r["params"], r["metrics"])
                e.store.set_falsification(r["id"], f)
                return f
            return self.job("challenge", go)
        if path == "/api/audit":
            return self.job("audit", lambda: e.audit(int(b.get("n", 12)), int(time.time())))
        if path == "/api/export":
            EXPORTS.mkdir(exist_ok=True)

            def go():
                stamp = time.strftime("%Y%m%d-%H%M%S")
                f = EXPORTS / f"experiments-{stamp}.csv"
                n = e.store.export_csv(f)
                reps = report.write_all(e.store, EXPORTS / f"report-{stamp}")
                return {"csv": f.name, "rows": n, "folder": str(EXPORTS), "reports": [str(x.relative_to(EXPORTS)) for x in reps]}
            return self.job("export", go)
        raise KeyError(path)

    def get(self, path: str, q: dict):
        if path == "/api/status":
            return self.status()
        if path == "/api/meta":
            return self.meta()
        if path == "/api/summary":
            return self.summary()
        if path == "/api/sensitivity":
            if q.get("family") not in FAMILIES:
                raise ValueError("unknown hypothesis")
            return {"family": q["family"], "result": analysis.sensitivity_of(self.engine.store, q["family"])}
        if path == "/api/climate":
            return analysis.climate_cached()
        if path == "/api/validation":
            return analysis.validation_cached()
        if path == "/api/soundings":
            return self.soundings(q)
        if path == "/api/profile":
            return self.profile(q)
        if path == "/api/experiments":
            return self.experiments(q)
        if path.startswith("/api/experiment/"):
            return self.experiment(int(path.rsplit("/", 1)[1]))
        if path.startswith("/api/job/"):
            return self.jobs[path.rsplit("/", 1)[1]]
        if path == "/api/log":
            return self.engine.store.q("SELECT ts,level,message FROM log ORDER BY id DESC LIMIT 200")
        if path == "/api/report":
            fn = report.feasibility if q.get("which") != "progress" else report.progress
            return {"markdown": fn(self.engine.store)}
        if path == "/api/terrain":
            with np.load(PROCESSED / "terrain.npz") as f:
                return {"near": f["near"], "near_half_km": float(f["near_half_km"]), "wide": f["wide"], "wide_half_km": float(f["wide_half_km"])}
        raise KeyError(path)


def _mixed_layer(z, T, p, q) -> float:
    """Boundary-layer top: first height where virtual potential temperature exceeds the surface value by 1 K."""
    thv = T * (1e5 / p) ** 0.2854 * (1 + 0.608 * q)
    k = np.nonzero(thv > thv[0] + 1.0)[0]
    return float(z[k[0]]) if len(k) else float(z[-1])


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "snowlab"

        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                             "frame-ancestors 'none'")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(_nan(json.loads(json.dumps(obj, default=_json_default))), allow_nan=False).encode(), "application/json")

        def _local(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            return host in ("127.0.0.1", "localhost", "::1")

        def _guard(self, fn):
            try:
                if not self._local():
                    return self._json({"error": "local access only"}, 403)
                fn()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except KeyError as exc:
                self._json({"error": f"not found: {exc}"}, 404)
            except (ValueError, TypeError) as exc:
                self._json({"error": str(exc)}, 400)
            except Exception as exc:
                app.engine.store.log("Server error: " + traceback.format_exc(limit=4), "error")
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def do_GET(self):
            self._guard(self._get)

        def _get(self):
            u = urlparse(self.path)
            if u.path.startswith("/api/"):
                return self._json(app.get(u.path, {k: v[0] for k, v in parse_qs(u.query).items()}))
            if u.path.startswith("/exports/"):
                base, rel = EXPORTS, u.path[len("/exports/"):]
            else:
                base, rel = WEB, u.path.lstrip("/") or "index.html"
            f = (base / rel).resolve()
            if not f.is_relative_to(base.resolve()) or not f.is_file():
                return self._json({"error": "not found"}, 404)
            ctype = {".js": "text/javascript", ".css": "text/css", ".html": "text/html; charset=utf-8", ".md": "text/markdown; charset=utf-8"}.get(
                f.suffix) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            extra = {"Content-Disposition": f'attachment; filename="{f.name}"'} if base is EXPORTS else None
            self._send(200, f.read_bytes(), ctype, extra)

        def do_POST(self):
            self._guard(self._post)

        def _post(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                self.close_connection = True
                return self._json({"error": "request too large"}, 413)
            raw = self.rfile.read(n)
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return self._json({"error": "cross-origin request refused"}, 403)
            if (self.headers.get("Content-Type") or "").split(";")[0] != "application/json":
                return self._json({"error": "JSON required"}, 415)
            body = json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise ValueError("JSON object required")
            self._json(app.post(urlparse(self.path).path, body))
    return H


class LocalServer(ThreadingHTTPServer):
    # On Windows "reuse address" would let two dashboards share one port without an error.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def serve(port: int = 8642, db: Path = DEFAULT_DB, open_browser: bool = True):
    app = App(db)
    for p in range(port, port + 20):
        try:
            srv = LocalServer(("127.0.0.1", p), make_handler(app))
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"No free port between {port} and {port + 19}.")
    url = f"http://127.0.0.1:{p}/"
    print(f"PROJECT SNOW dashboard: {url}\nPress Ctrl+C to stop. Research runs only while you start it.", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping: finishing the current batch...", flush=True)
        app.engine.stop(120)
        srv.server_close()
        app.engine.store.close()


__all__ = ["App", "make_handler", "serve", "Limits"]

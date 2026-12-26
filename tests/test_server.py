"""Dashboard server: endpoints, long tasks, local-only access."""
import http.client
import json
import shutil
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from snowlab.server import app as srv


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    a = srv.App(tmp_path_factory.mktemp("db") / "s.sqlite")
    s = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(a))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s.server_address[1]
    a.engine.stop()
    s.shutdown()


def call(port, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    h = {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}}
    c.request(method, path, None if body is None else json.dumps(body), h)
    r = c.getresponse()
    raw = r.read()
    return r.status, (json.loads(raw) if "json" in (r.getheader("Content-Type") or "") else raw), r


def job(port, path, body):
    s, j, _ = call(port, "POST", path, body)
    assert s == 200, j
    while True:
        q = call(port, "GET", "/api/job/" + j["job"])[1]
        if q["state"] != "running":
            assert q["state"] == "done", q["error"]
            return q["result"]
        time.sleep(0.05)


@pytest.mark.parametrize("path", ["status", "meta", "summary", "sensitivity?family=direct_cooling", "climate", "validation", "soundings?n=3", "profile?rank=1", "experiments",
                                  "log", "report", "report?which=progress", "terrain"])
def test_get(server, path):
    s, body, _ = call(server, "GET", "/api/" + path)
    assert s == 200 and body is not None


def test_page_and_scripts_have_no_external_sources(server):
    s, page, r = call(server, "GET", "/")
    assert s == 200 and b"Project Snow" in page and "default-src 'self'" in r.getheader("Content-Security-Policy")
    for f in ("app.js", "scene3d.js", "charts.js", "style.css", "vendor/three.module.min.js", "vendor/OrbitControls.js"):
        s, b, _ = call(server, "GET", "/" + f)
        assert s == 200 and (f.startswith("vendor") or b"https://" not in b)


def test_only_local_same_origin_json(server):
    assert call(server, "GET", "/api/status", Host="evil.example")[0] == 403
    assert call(server, "POST", "/api/research", {"action": "start"}, Origin="http://evil.example")[0] == 403
    assert call(server, "POST", "/api/research", {"action": "start"}, Content_Type="text/plain")[0] == 415
    assert call(server, "GET", "/api/status")[1]["engine"]["running"] is False
    for p in ("/../app.py", "/%2e%2e/app.py", "/exports/../README.md", "/vendor/../../app.py"):
        assert call(server, "GET", p)[0] == 404


def test_bad_requests(server):
    assert call(server, "POST", "/api/experiment", {"family": "direct_cooling", "params": {}})[0] == 400
    assert call(server, "POST", "/api/experiment", {"family": "nope", "params": {}})[0] == 400
    assert call(server, "POST", "/api/research", {"action": "explode"})[0] == 400
    assert call(server, "GET", "/api/experiment/999999")[0] == 404


def test_single_experiment_and_scene(server):
    fam = next(f for f in call(server, "GET", "/api/meta")[1]["families"] if f["key"] == "direct_cooling")
    r = job(server, "/api/experiment", {"family": "direct_cooling", "params": {p["name"]: p["hi"] if p["name"] == "power_w" else p["lo"] for p in fam["params"]}})
    assert r["status"] == "failed" and r["reason"]
    s = job(server, "/api/scene", {"rank": 1, "rate": 1.0})
    assert len(s["particles"]) == len(s["t"]) == s["T"]["shape"][0] and s["result"]["frozen_fraction"] < 0.5


def test_research_controls(server):
    assert call(server, "POST", "/api/research", {"action": "start", "max_experiments": 0})[1]["ok"]
    assert call(server, "POST", "/api/research", {"action": "start"})[1]["ok"] is False
    call(server, "POST", "/api/research", {"action": "pause"})
    assert call(server, "GET", "/api/status")[1]["engine"]["state"] == "paused"
    call(server, "POST", "/api/research", {"action": "stop"})
    t = time.time()
    while call(server, "GET", "/api/status")[1]["engine"]["running"] and time.time() - t < 30:
        time.sleep(0.1)
    assert call(server, "GET", "/api/status")[1]["engine"]["running"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed; only needed for this check")
@pytest.mark.parametrize("name", ["app.js", "charts.js", "scene3d.js"])
def test_page_scripts_parse(name, tmp_path):
    from snowlab.server import app
    f = tmp_path / (name[:-3] + ".mjs")
    f.write_text((Path(app.__file__).parent / "web" / name).read_text(encoding="utf-8"), encoding="utf-8")
    r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


def test_history_marks_records_of_earlier_model_versions(tmp_path):
    a = srv.App(tmp_path / "h.sqlite")
    x = {"env_rank": 3.0, "rate_mm_h": 1.0, "cap_fac": 1.0, "dens": 1.0}
    old, new = (a.engine.single("natural_baseline", {**x, "env_rank": r})["id"] for r in (3.0, 4.0))
    a.engine.store._c.execute("UPDATE experiments SET model_version='0-old' WHERE id=?", (old,))
    assert [r["id"] for r in a.experiments({})["rows"]] == [new] and a.experiments({})["total"] == 1
    both = a.experiments({"older": "1"})["rows"]
    assert {r["id"]: r["older"] for r in both} == {old: 1, new: 0}

"""Command line: python -m snowlab <command>."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def _stop_signal(*_):
    raise KeyboardInterrupt


def main(argv=None):
    ap = argparse.ArgumentParser(prog="snowlab", description="PROJECT SNOW - computational research on natural snowfall at "
                                 "Dibrugarh. Simulation only.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dashboard", help="start the local dashboard")
    p.add_argument("--port", type=int, default=8642)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--db", type=Path)
    p = sub.add_parser("research", help="run the research engine in the terminal (Ctrl+C stops safely)")
    p.add_argument("--experiments", type=int, default=500, help="0 = until stopped")
    p.add_argument("--hours", type=float, default=0)
    p.add_argument("--workers", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--seed", type=int, default=20240)
    p.add_argument("--fresh", action="store_true", help="new run instead of continuing the last one")
    p.add_argument("--family", action="append", help="restrict to a hypothesis (repeatable)")
    p.add_argument("--db", type=Path)
    p = sub.add_parser("data", help="download and rebuild the historical datasets")
    p.add_argument("--era5", type=int, nargs="?", const=30, default=0, metavar="N", help="also fetch ERA5 for the N closest cases")
    p.add_argument("--era5-only", action="store_true")
    p.add_argument("--no-phase", action="store_true", help="skip the snow/rain validation stations (saves about 600 MB)")
    p = sub.add_parser("report", help="write FEASIBILITY.md and RESEARCH_PROGRESS.md")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--db", type=Path)
    p.add_argument("--readme", action="store_true", help="also refresh the short answer in README.md")
    p = sub.add_parser("screen", help="mass level-1 screening (thousands to millions of scenarios)")
    p.add_argument("n", type=int)
    p.add_argument("--cooling", type=float, default=0.0, help="also draw a uniform cooling of 0..X K (counterfactual)")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    sub.add_parser("validate", help="re-run the comparison with observed snow and rain")
    p = sub.add_parser("audit", help="re-run random stored experiments and compare them")
    p.add_argument("-n", type=int, default=20)
    p = sub.add_parser("wrf-export", help="write a sounding as WRF input_sounding")
    p.add_argument("time", help="for example 2008-02-02T00")
    p.add_argument("--out", type=Path, default=Path("input_sounding"))
    p = sub.add_parser("pack", help="save a compressed copy of the experiment database")
    p.add_argument("--out", type=Path, default=Path("results") / "experiments.sqlite.gz")
    sub.add_parser("info", help="show detected hardware")
    a = ap.parse_args(argv)

    import signal
    if a.cmd in ("dashboard", "research"):          # a termination request stops as safely as Ctrl+C
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), _stop_signal)
    from .config import BUNDLED_DB, DEFAULT_DB, load_limits
    if a.cmd in ("dashboard", "research", "report", "audit") and not getattr(a, "db", None):
        from .research.store import install_bundled
        if install_bundled(DEFAULT_DB, BUNDLED_DB):
            print("Unpacked the published experiment database.", flush=True)
    if a.cmd == "dashboard":
        from .server.app import serve
        serve(a.port, a.db or DEFAULT_DB, open_browser=not a.no_browser)
    elif a.cmd == "research":
        from .research.engine import Engine
        lim = load_limits()
        if a.workers:
            lim.cpu_workers = a.workers
        if a.batch:
            lim.batch_size = a.batch
        lim.max_hours = a.hours
        e = Engine(a.db or DEFAULT_DB, lim.clamp())
        if not e.start(a.seed, max_experiments=a.experiments, fresh=a.fresh, families=a.family):
            raise SystemExit(e.status["message"])
        try:
            last = 0.0
            while e.running:
                time.sleep(0.5)
                if time.time() - last > 10:
                    last = time.time()
                    s = e.status
                    print(f"iteration {s['iteration']:>6}  this session {s['session']:>7}  {s['rate_per_min']:7.0f}/min  {s['current']}", flush=True)
        except KeyboardInterrupt:
            print("Stopping safely...", flush=True)
            e.stop(300)
        print(e.status["message"] or "Stopped.", json.dumps(e.store.counts()))
        e.store.close()
    elif a.cmd == "data":
        from .data import download
        if a.era5_only:
            from . import climate
            print(download.era5_cases(climate.top_times(climate.Soundings(), a.era5 or 30)), "new ERA5 profiles")
        else:
            print(json.dumps(download.build_all(a.era5, not a.no_phase), indent=2))
        from .research import analysis
        analysis.climate_cached(True)
        analysis.validation_cached(True)
    elif a.cmd == "report":
        from .research import report
        from .research.store import Store
        st = Store(a.db or DEFAULT_DB)
        for f in report.write_all(st, a.out):
            print("wrote", f)
        if a.readme and report.update_readme(st, Path("README.md")):
            print("updated README.md")
    elif a.cmd == "screen":
        from .physics.batch import screen
        t = time.time()
        r = screen(a.n, seed=a.seed, use_gpu=a.gpu, dT_max=a.cooling)
        print(json.dumps({**r, "seconds": round(time.time() - t, 1)}, indent=2))
    elif a.cmd == "validate":
        from .research import analysis
        print(json.dumps(analysis.validation_cached(True), indent=2))
    elif a.cmd == "audit":
        from .research.engine import Engine
        print(json.dumps(Engine(DEFAULT_DB).audit(a.n, int(time.time())), indent=2))
    elif a.cmd == "wrf-export":
        from .climate import Soundings
        from .wrf import write_input_sounding
        s = Soundings()
        print("wrote", write_input_sounding(s.profile(s.index_of(a.time)), a.out))
    elif a.cmd == "pack":
        from .research.store import pack
        print("wrote", pack(DEFAULT_DB, a.out))
    elif a.cmd == "info":
        from .resources import detect
        print(json.dumps(detect(), indent=2))


if __name__ == "__main__":
    main()

"""Site definition, paths and user-adjustable resource limits."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
RAW = Path(os.environ.get("SNOWLAB_RAW", DATA / "raw"))
RESULTS = ROOT / "results"
BUNDLED_DB = ROOT / "results" / "experiments.sqlite.gz"      # the published campaign
DEFAULT_DB = Path(os.environ.get("SNOWLAB_DB", DATA / "experiments.sqlite"))
SETTINGS = DATA / "settings.json"


@dataclass(frozen=True)
class Site:
    name: str = "BCPL Township, Dibrugarh, Assam, India"
    # Centre of the BCPL (Lepetkata) land-use polygon in OpenStreetMap (way 664483508).
    lat: float = 27.3725
    lon: float = 94.8765
    # SRTM 1-arcsecond value at that point; see snowlab/data/terrain.py
    elevation_m: float = 101.0
    # Nearest upper-air station: WMO 42314 Dibrugarh/Mohanbari, 18 km ENE.
    igra_station: str = "INM00042314"
    station_lat: float = 27.4833
    station_lon: float = 95.0167
    station_elev_m: float = 111.0
    utc_offset_h: float = 5.5


SITE = Site()


@dataclass(frozen=True)
class Target:
    """What the project brief asks for."""
    length_m: float = 50.0
    width_m: float = 50.0
    duration_min_s: float = 300.0
    duration_max_s: float = 600.0
    device_width_m: float = 1.0
    # Generous ceiling on continuous power for a ~1 m wide device.  A household
    # socket gives ~3 kW; a 1 m^3 diesel generator set ~0.1-0.2 MW.  1 MW is
    # deliberately optimistic so that a negative result does not hinge on it.
    device_power_max_w: float = 1.0e6
    device_airflow_max_m3s: float = 50.0


TARGET = Target()


@dataclass
class Limits:
    """Resource limits; persisted in data/settings.json and editable in the dashboard."""
    cpu_workers: int = max(1, (os.cpu_count() or 2) - 1)
    memory_mb: int = 4096
    storage_mb: int = 2048
    use_gpu: bool = False
    batch_size: int = 32
    max_experiments: int = 0      # 0 = unlimited (continuous mode)
    max_hours: float = 0.0        # 0 = unlimited
    throttle: float = 0.0         # 0..0.95 fraction of time to idle

    def clamp(self) -> "Limits":
        self.cpu_workers = int(min(max(1, self.cpu_workers), os.cpu_count() or 1))
        self.memory_mb = int(min(max(256, self.memory_mb), 1 << 20))
        self.storage_mb = int(min(max(10, self.storage_mb), 1 << 24))
        self.batch_size = int(min(max(1, self.batch_size), 4096))
        self.max_experiments = int(max(0, self.max_experiments))
        self.max_hours = float(max(0.0, self.max_hours))
        self.throttle = float(min(max(0.0, self.throttle), 0.95))
        self.use_gpu = bool(self.use_gpu)
        return self


def load_limits() -> Limits:
    lim = Limits()
    try:
        stored = json.loads(SETTINGS.read_text(encoding="utf-8"))
        for k, v in stored.items():
            if hasattr(lim, k):
                setattr(lim, k, type(getattr(lim, k))(v))
    except (OSError, ValueError, TypeError):
        pass
    return lim.clamp()


def save_limits(lim: Limits) -> None:
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(lim.clamp()), indent=2), encoding="utf-8")
    os.replace(tmp, SETTINGS)

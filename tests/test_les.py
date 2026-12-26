"""Resolved-flow model: standard benchmark, conservation and positive/negative controls."""
import numpy as np
from test_physics import atmosphere

from snowlab.physics import les, snow3d


def test_straka_density_current_coarse():
    """Straka et al. (1993).  Results at 100 and 50 m (front 14.95, 15.08 km) are recorded in docs/ASSUMPTIONS.md."""
    r = les.straka(200.0)
    assert 14000 < r["front_m"] < 16000 and -12 < r["theta_min"] < -6
    assert r["mass_drift"] < 1e-9 and r["div_max"] < 1e-10


def test_positive_control_snow_reaches_ground():
    r = snow3d.run(atmosphere(-1.0), 2.0, 5.0, dx=50.0, dz=50.0, Lx=800.0, nparticles=6000)
    assert r["complete"] and r["frozen_fraction"] > 0.99 and r["snow_mm_h"] > 0.5


def test_negative_control_warm_air_gives_rain():
    r = snow3d.run(atmosphere(12.0), 2.0, 5.0, dx=50.0, dz=50.0, Lx=800.0, nparticles=6000)
    assert r["complete"] and r["frozen_fraction"] < 0.02 and r["snow_seconds"] == 0


def test_cold_column_sinks():
    r = snow3d.run(atmosphere(9.0, wind=1.0), 2.0, 5.0, field=100.0, precool=True, Lx=1600.0, nparticles=6000)
    assert r["w_min"] < -2.0 and r["div_max"] < 1e-8


def test_same_seed_same_answer():
    k = dict(rate_mm_h=2.0, minutes=2.0, dx=50.0, dz=50.0, Lx=800.0, nparticles=4000)
    a, b, c = (snow3d.run(atmosphere(3.0), seed=s, **k) for s in (5, 5, 6))
    assert a["minute_ice_kg"] == b["minute_ice_kg"] and np.any(np.array(a["minute_ice_kg"]) != np.array(c["minute_ice_kg"]))

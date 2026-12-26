"""Parsers, quality control and consistency of the bundled observational data."""
import zipfile

import numpy as np
import pytest

from snowlab import validation
from snowlab.climate import Soundings, snow_report_audit
from snowlab.config import PROCESSED, SITE
from snowlab.data import ghcn, igra, isd
from snowlab.physics import particles as pt
from snowlab.research import analysis

HEAD = "#INM00042314 1990 01 05 00 2315 {n:4d} ncdc-gts          274833   950167"


def _level(sfc, p, z, T, dpd, wd=270, ws=50):
    return f"{'2' if not sfc else '2'}{'1' if sfc else '0'}{'':5s}  {p:6d} {z:5d} {round(T * 10):5d} {-9999:5d} {round(dpd * 10):5d} {wd:5d} {ws:5d}"


def _write(tmp_path, levels):
    f = tmp_path / "x.txt.zip"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("x.txt", "\n".join([HEAD.format(n=len(levels)), *levels]) + "\n")
    return f


def _sounding():
    out, z, T = [], 111.0, 283.15
    p = 100500.0
    for k in range(14):
        out.append(_level(k == 0, round(p), round(z), T - 273.15, 2.0))
        dz, T2 = 600.0, T - 0.006 * 600
        p, z, T = p * np.exp(-9.80665 * dz / (287.05 * 1.003 * 0.5 * (T + T2))), z + dz, T2
    return out


def test_igra_parser_and_grid(tmp_path):
    r = list(igra.read(_write(tmp_path, _sounding())))
    assert len(r) == 1 and str(r[0].time) == "1990-01-05T00" and r[0].T[0] == pytest.approx(283.15)
    g, why = igra.to_grid(r[0], 111.0)
    assert g is not None, why
    assert g["T"][0] == pytest.approx(283.15, abs=0.1)
    assert pt.freezing_level(igra.ZGRID, g["T"]) == pytest.approx(1667, abs=40)


def test_igra_qc_rejects_bad_soundings(tmp_path):
    lv = _sounding()
    assert igra.to_grid(next(iter(igra.read(_write(tmp_path, lv[:4])))), 111.0)[0] is None
    bad = lv[:5] + [_level(False, 60000, 9500, -30.0, 2.0)] + lv[8:]       # height contradicts the hydrostatic equation
    assert igra.to_grid(next(iter(igra.read(_write(tmp_path, bad)))), 111.0)[0] is None


def test_isd_missing_codes():
    assert np.isnan(isd._val("+9999,9", "9999", 0.1)) and isd._val("+0123,1", "9999", 0.1) == pytest.approx(12.3)


def test_bundled_data_match_the_site():
    c = analysis.climate_cached()
    assert c["soundings_used"] > 15000 and c["credible"] > 5000 and c["weather_reports"] > 150000
    assert 8 < c["monthly"][0]["tmin_mean"] < 12          # published January mean minimum is near 9-10 degC
    assert c["credible_snow_reports"] == 0 and len(c["snow_reports"]) > 0      # suspicious reports are listed, not hidden
    with np.load(PROCESSED / "terrain.npz") as t:
        assert t["near"][50, 50] == pytest.approx(SITE.elevation_m, abs=6)


def test_closest_soundings_are_real_records():
    s = Soundings()
    c = analysis.climate_cached()
    for a in c["analogues"][:5]:
        p = s.profile(s.index_of(a["time"]))
        assert p["time"] == a["time"] and pt.cooling_needed(p) == pytest.approx(a["cooling_needed"], abs=0.05)


def test_impossible_lapse_rates_are_rejected():
    """2007-12-09: 11.0 degC at the ground, 1.9 degC at 200 m; ERA5 has 17 degC there."""
    s = Soundings()
    i = s.index_of("2007-12-09T00")
    assert s.instability[i] > 8 and not s.credible()[i]
    assert s.instability[s.credible()].max() <= 2.0 and (s.instability > 2.0).mean() < 0.03


def test_ranking_is_converged_in_resolution():
    s, c = Soundings(), analysis.climate_cached()
    for a in c["analogues"][:3]:
        fine = pt.cooling_needed(s.profile(s.index_of(a["time"])), dz=5.0, nbins=96)
        assert fine == pytest.approx(a["cooling_needed"], abs=0.25)


def test_no_credible_sounding_supports_snow():
    s = Soundings()
    with np.load(PROCESSED / "dibrugarh_analogues.npz") as f:
        assert f["cooling_needed"][s.credible()].min() > 0


def test_phase_skill_on_observed_snow_and_rain():
    d = validation.load_phase()
    i = np.arange(0, len(d["snow"]), 4)
    k = validation.skill(validation.predict_phase(d, i) > 0.5, d["snow"][i] == 1)
    assert k["accuracy"] > 0.90 and k["hss"] > 0.80 and 0.85 < k["bias"] < 1.25


def test_ghcn_minimum_qc_and_audit_exist():
    assert callable(ghcn.qc_tmin) and callable(snow_report_audit)
    assert analysis.climate_cached()["tmin_rejected"] > 0

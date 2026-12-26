"""Constants, thermodynamics, particles, energy budget, column model, radiation."""
import math

import numpy as np
import pytest

from snowlab import constants as C
from snowlab import thermo as th
from snowlab.climate import Soundings
from snowlab.physics import batch, column, energy, radiation
from snowlab.physics import particles as pt
from snowlab.research.evaluate import environments

Z = np.arange(0.0, 9001.0, 100.0)


def atmosphere(t_sfc=2.0, lapse=6.5e-3, rh=0.95, wind=5.0):
    T = C.T0 + t_sfc - lapse * Z
    p = 1e5 * (T / T[0]) ** (C.G / (C.RD * lapse))
    return {"z": Z, "T": T, "p": p, "q": rh * th.qsat_a(T, p), "u": np.full_like(Z, wind), "v": np.zeros_like(Z), "time": "test",
            "wind_imputed": False}


def test_constants_cannot_be_changed(monkeypatch):
    C.verify()
    monkeypatch.setattr(C, "LF0", C.LF0 * 0.5)
    with pytest.raises(RuntimeError, match="modified"):
        C.verify()


def test_gate_refuses_modified_constants(monkeypatch):
    from snowlab.research.hypotheses import FAMILIES, gate
    monkeypatch.setattr(C, "CPD", 500.0)
    with pytest.raises(RuntimeError):
        gate(FAMILIES["natural_baseline"], {})


@pytest.mark.parametrize("T,ref,ice", [(273.16, 611.657, False), (293.15, 2339.4, False), (253.15, 103.25, True)])
def test_saturation_pressure(T, ref, ice):
    assert (th.esat_ice if ice else th.esat_liq)(T) == pytest.approx(ref, rel=2e-3)


def test_wet_bulb():
    p = 101325.0
    q = 0.5 * th.esat_liq(293.15) * C.EPS / (p - 0.5 * th.esat_liq(293.15))
    assert th.wet_bulb(293.15, q, p) - C.T0 == pytest.approx(13.75, abs=0.15)
    assert th.wet_bulb(280.0, th.qsat(280.0, p), p) == pytest.approx(280.0, abs=0.02)


def test_melting_depends_on_warm_layer_depth():
    """Published range: snow survives a few hundred metres of above-zero wet bulb, never 1.5 km."""
    ff = {}
    for t in (-2.0, 1.0, 2.5, 5.0, 10.0):
        a = atmosphere(t)
        ff[t] = pt.run_l1(a, 2.0)["frozen_fraction"]
    v = list(ff.values())
    assert v == sorted(v, reverse=True)
    assert ff[-2.0] == pytest.approx(1.0) and ff[1.0] > 0.5 and ff[5.0] < 0.1 and ff[10.0] == 0.0


def test_particle_mass_never_created():
    r = pt.run_l1(atmosphere(4.0, rh=0.7), 3.0)
    tot = r["ice_flux"] + r["liq_flux"]
    below = Z <= r["zstart"]
    assert np.all(tot[below] <= 3.0 / 3600 * 1.02)
    assert tot[0] < 3.0 / 3600                      # evaporation in dry air


def test_batch_matches_reference_kernel():
    env = environments()
    pr = [env.by_rank(r) for r in (1, 5, 40)]
    z = pr[0]["z"]
    cold = [pt.shift_temperature(p["T"], p["q"], p["p"], -d) for p, d in zip(pr, (4.0, 7.0, 9.0))]
    TT, QQ, PP = np.array([c[0] for c in cold]), np.array([c[1] for c in cold]), np.array([p["p"] for p in pr])
    zs = np.array([pt.start_height(z, t, q, p) for t, q, p in zip(TT, QQ, PP)])
    ff, snow, name = batch.frozen_fraction(z, TT, QQ, PP, zs, np.full(3, 2.0), np.ones(3), np.ones(3))
    ref = [pt.run_l1({"z": z, "T": t, "q": q, "p": p}, 2.0, dz=20.0, nbins=16)["frozen_fraction"] for t, q, p in zip(TT, QQ, PP)]
    assert np.allclose(ff, ref, atol=0.04) and name == "cpu" and np.all(snow > 0.1)


def test_energy_budget_first_law():
    a = atmosphere(10.0)
    b1, b2 = energy.device_budget(a), energy.device_budget(a, length=100.0, width=100.0)
    assert b2["energy_static_J"] == pytest.approx(4 * b1["energy_static_J"], rel=1e-6)
    still = energy.device_budget(atmosphere(10.0, wind=0.0))
    assert still["power_required_W"] < b1["power_required_W"]
    # Independent estimate: column mass x cp x mean cooling is a floor for the total.
    d = energy.cooling_demand(a)
    assert d["total_J_m2"] >= d["sensible_J_m2"] > 0
    assert energy.cooling_demand(atmosphere(-5.0))["total_J_m2"] == pytest.approx(0.0, abs=1.0)


def test_column_conserves_heat_and_water():
    pr = environments().by_rank(1)
    r = column.run(pr, 4.0, 1.0, dz=100.0, device_power_w=1e6, device_top_m=200.0)
    assert r["finite"] and r["heat_residual_rel"] < 1e-9 and r["water_residual_rel"] < 1e-9


def test_column_grid_convergence():
    a = atmosphere(3.0, rh=0.9)
    f = [column.run(a, 2.0, 2.0, dz=d)["max_frozen_fraction"] for d in (100.0, 50.0, 25.0)]
    assert abs(f[2] - f[1]) <= abs(f[1] - f[0]) + 0.02 and abs(f[2] - f[1]) < 0.06


def test_column_melting_cools_towards_freezing():
    a = atmosphere(4.0)
    r = column.run(a, 6.0, 2.0, dz=50.0, L_meso=5e5, radiation=False)
    k = int(np.argmin(abs(r["z"] - 300)))
    assert r["T"][-1, 0, k] < r["T"][0, 0, k] - 0.3 and r["T"][-1, 0, k] > C.T0 - 1.5


def test_radiation_bounds():
    assert radiation.cos_zenith(27.37, 15, 0.0) <= 0
    assert 0.6 < radiation.cos_zenith(27.37, 15, 12.0) < 0.75       # sin(90-27.4-21.3 deg)
    assert radiation.shortwave_down(0.7, 0.0) > radiation.shortwave_down(0.7, 1.0) > 0
    assert 200 < radiation.prata_lw_down(283.15, 1000.0) < C.SIGMA * 283.15 ** 4


def test_longwave_against_prata():
    """Clear-sky downward flux on real soundings against an independent published formula."""
    env, err = environments(), []
    for r in range(3, 900, 45):
        a = env.by_rank(r)
        z = np.arange(100.0, 14001.0, 200.0)
        m = np.isfinite(a["T"])
        T, q = np.interp(z, a["z"][m], a["T"][m]), np.interp(z, a["z"][m], a["q"][m])
        p = np.exp(np.interp(z, a["z"][m], np.log(a["p"][m])))
        dm = p / (C.RD * T) * 200.0
        out = np.zeros_like(T)
        down, up, top = radiation.longwave(T, q, np.zeros_like(T), p, dm, float(a["T"][0]), 0.97, out)
        assert out.mean() < 0 and 180 < top < 320 and up > down
        err.append(down - radiation.prata_lw_down(a["T"][0], a["q"][0] * a["p"][0] / (C.EPS + a["q"][0])))
    assert np.sqrt(np.mean(np.square(err))) < 15.0


def test_wet_bulb_zero_and_freezing_level():
    a = atmosphere(6.5, rh=0.6)
    fz, wb = pt.freezing_level(a["z"], a["T"]), pt.wet_bulb_zero(a["z"], a["T"], a["q"], a["p"])
    assert fz == pytest.approx(1000.0, abs=2.0) and 0 < wb < fz
    assert math.isclose(pt.freezing_level(Z, atmosphere(-1.0)["T"]), 0.0, abs_tol=1e-9)


def test_every_credible_sounding_is_physical():
    s = Soundings()
    ok = np.nonzero(s.credible())[0]
    for i in ok[:: max(1, len(ok) // 60)]:
        p = s.profile(int(i))
        assert np.all(np.diff(p["p"]) < 0) and np.all((p["T"] > 180) & (p["T"] < 325)) and np.all(p["q"] >= 0)
        assert np.all(p["q"] <= th.qsat_a(p["T"], p["p"]) * 1.02) and np.isfinite(p["u"]).all()


def refreezing(warm_depth):
    """Freezing air below 800 m, a warm layer of the given depth on top of it, cold above."""
    from snowlab.thermo import qsat_a
    a = atmosphere(9.0, rh=0.95)
    T = np.where(a["z"] < 800.0, 264.15, np.where(a["z"] < 800.0 + warm_depth, 276.15, 268.15))
    return {**a, "T": T, "q": 0.95 * qsat_a(T, a["p"])}


def test_refrozen_rain_is_not_snow():
    c = refreezing(300.0)
    r = pt.run_l1(c, 1.0, dz=20.0, nbins=16)
    ice = r["ice_flux"][0] / (r["ice_flux"][0] + r["liq_flux"][0])
    assert r["refrozen_fraction"] > 0.25 and r["frozen_fraction"] < 0.2
    assert ice == pytest.approx(r["frozen_fraction"] + r["refrozen_fraction"], rel=1e-9)     # no ice is lost from the books
    assert np.all(np.diff(r["snow_flux"][(c["z"] > 780) & (c["z"] < 1150)]) >= 0)            # melted snow never comes back
    ff, snow, _ = batch.frozen_fraction(c["z"], *(c[k][None] for k in ("T", "q", "p")), np.array([r["zstart"]]), np.ones(1),
                                        np.ones(1), np.ones(1))
    assert ff[0] == pytest.approx(r["frozen_fraction"], abs=0.03) and snow[0] == pytest.approx(r["snow_mm_h"], abs=0.03)
    s = pt.run_l1(atmosphere(-3.0), 1.0)                                                     # no warm layer: all ice is snow
    assert s["frozen_fraction"] > 0.999 and s["refrozen_fraction"] < 1e-9


def test_column_model_separates_ice_pellets():
    c = refreezing(900.0)
    assert pt.run_l1(c, 1.0)["frozen_fraction"] < 0.02
    r = column.run(c, 1.0, 1.0, dz=50.0, L_meso=1e3, radiation=False)
    assert r["refrozen_rate"][-1].min() > 0.2 and r["max_frozen_fraction"] < 0.1       # coarse sizes and levels smear a little
    assert r["water_residual_rel"] < 1e-9 and r["heat_residual_rel"] < 1e-9
    fog = column.run(c, 0.0, 1.0, dz=50.0, L_meso=1e3, radiation=False)      # supercooled fog, no falling ice
    assert fog["cloud"].max() > 1e-5 and fog["snow_rate"].max() == 0.0


def test_ice_fog_is_limited_by_nuclei():
    from snowlab.physics.chilled import ice_fog_rate, ice_nuclei
    assert ice_nuclei(263.15) == pytest.approx(2000.0, rel=0.05)             # Meyers et al. (1992): about 2 per litre at -10 degC
    assert ice_nuclei(273.2) == 0.0 and ice_fog_rate(274.0, 1e5, 50.0) == 0.0
    assert ice_fog_rate(263.15, 1e5, 10.0) < ice_fog_rate(263.15, 1e5, 100.0) < 0.01        # mm/h, 0.1 needed
    assert ice_fog_rate(263.15, 1e5, 100.0, 10.0) == pytest.approx(10 * ice_fog_rate(263.15, 1e5, 100.0))

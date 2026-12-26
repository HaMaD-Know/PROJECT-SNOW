"""Level-2 (L2) time-dependent, conservative column model.

Two coupled columns are integrated side by side:
  column 0  the surrounding mesoscale air mass, ventilated by the historical sounding on the
            time scale L_meso / U(z)
  column 1  the target field, ventilated by column 0 on the time scale L_field / U(z)
Any device acts on column 1 only.  This is how "exchange with surrounding regions" enters.

Processes: size-resolved falling snow/rain with melting, refreezing, sublimation and evaporation
(shared kernel), saturation adjustment, conversion of cloud to precipitation, prescribed large-scale
ascent, Richardson-number-dependent turbulent mixing, longwave and shortwave radiation, surface energy
balance.  Pressure is held at its hydrostatic initial value.

Every source term is accumulated as applied, so heat and water budgets close to rounding error.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..constants import CPD, EPS, G, KARMAN, LF0, LS0, LV0, RD, RV, SIGMA, T0
from ..thermo import moist_lapse, qsat, qsat_ice, rho_air
from . import particles as pt
from .particles import SNOW, core, step
from .radiation import cos_zenith, longwave, shortwave_down

_o = dict(cache=True, nogil=True)


@njit(**_o)
def ice_fraction(T):
    """Share of new cloud condensate that is ice: 0 at 0 degC, 1 at -20 degC."""
    return min(1.0, max(0.0, (T0 - T) / 20.0))


@njit(**_o)
def saturation_adjust(T, qv, qc, qi, p):
    """Conserves cp*T + Lv*qv - Lf*qi and total water.  Returns (T, qv, qc, qi)."""
    # melt cloud ice above freezing
    if T > T0 and qi > 0:
        d = min(qi, (T - T0) * CPD / LF0)
        qi -= d
        qc += d
        T -= LF0 * d / CPD
    for _ in range(4):
        fi = ice_fraction(T)
        qs = (1 - fi) * qsat(T, p) + fi * qsat_ice(T, p)
        L = LV0 + fi * LF0
        dq = (qv - qs) / (1.0 + L * L * qs / (CPD * RV * T * T))
        if dq < 0:
            avail = qc + qi
            dq = max(dq, -avail)
            if dq == 0.0:
                break
            fr = qi / avail
            di = dq * fr
        else:
            di = dq * fi
        dl = dq - di
        qv -= dq
        qc += dl
        qi += di
        T += (LV0 * dq + LF0 * di) / CPD
    return T, qv, max(qc, 0.0), max(qi, 0.0)


@njit(**_o)
def _tridiag(a, b, c, d):
    n = d.shape[0]
    for k in range(1, n):
        w = a[k] / b[k - 1]
        b[k] -= w * c[k - 1]
        d[k] -= w * d[k - 1]
    d[n - 1] /= b[n - 1]
    for k in range(n - 2, -1, -1):
        d[k] = (d[k] - c[k] * d[k + 1]) / b[k]


@njit(**_o)
def integrate(z, dz, p, T0_env, q0_env, u, v, w_asc, nt, dt, d_cls, flux_top, t_on, t_off,
              L_meso, L_field, dev_heat, boost, conv_tau, lat, doy, hour0, Tdeep, radiation_on,
              cap_fac, dens, nout, out_T, out_q, out_ice, out_liq, out_snow, out_cld, ser):
    """See ``run`` for the argument meanings.  ``ser`` rows: per output time and column."""
    nz, nb = z.shape[0], d_cls.shape[0]
    nc = 2
    T = np.empty((nc, nz))
    qv = np.empty((nc, nz))
    qc = np.zeros((nc, nz))
    qi = np.zeros((nc, nz))
    N = np.zeros((nc, nb, nz))
    Mi = np.zeros((nc, nb, nz))
    Ml = np.zeros((nc, nb, nz))
    Mc = np.zeros((nc, nb, nz))           # part of Mi that has never melted (snow)
    rho = np.empty(nz)
    for k in range(nz):
        rho[k] = rho_air(T0_env[k], p[k], q0_env[k])
        for c in range(nc):
            T[c, k] = T0_env[k]
            qv[c, k] = q0_env[k]
    dm = rho * dz
    spd = np.sqrt(u * u + v * v)
    m0 = math.pi / 6.0 * 1000.0 * d_cls ** 3
    Ts = np.full(nc, T0_env[0])
    bud = np.zeros((nc, 12))
    # budget columns: 0 radiation, 1 surface sensible, 2 surface evaporation (kg), 3 exchange heat,
    # 4 exchange water, 5 ascent heat, 6 ascent water, 7 device heat, 8 precip water out,
    # 9 precip ice out, 10 top water in, 11 exchange+ascent of ice (kg)
    h0 = np.zeros(nc)
    w0 = np.zeros(nc)
    for c in range(nc):
        for k in range(nz):
            h0[c] += dm[k] * (CPD * T[c, k] + LV0 * qv[c, k])
            w0[c] += dm[k] * qv[c, k]
    radT = np.zeros((nc, nz))
    lwd = np.zeros(nc)
    ice_acc = np.zeros(nc)
    liq_acc = np.zeros(nc)
    ice_prev = np.zeros(nc)
    snow_acc = np.zeros(nc)
    snow_prev = np.zeros(nc)
    liq_prev = np.zeros(nc)
    a = np.empty(nz)
    b = np.empty(nz)
    cc = np.empty(nz)
    d = np.empty(nz)
    K = np.zeros(nz + 1)
    adj = G * z / CPD                     # T + g z / cp : dry static energy / cp
    every = max(1, nt // nout)
    nrad = max(1, int(300.0 / dt))
    io = 0
    for it in range(nt):
        time = it * dt
        solar = (hour0 + time / 3600.0) % 24.0
        sw_clear = cos_zenith(lat, doy, solar)
        for c in range(nc):
            # 1. exchange with surroundings
            L = L_meso if c == 0 else L_field
            for k in range(nz):
                r = 1.0 - math.exp(-dt * max(spd[k], 0.1) / L)
                rT = T0_env[k] if c == 0 else T[0, k]
                rq = q0_env[k] if c == 0 else qv[0, k]
                rc = 0.0 if c == 0 else qc[0, k]
                ri = 0.0 if c == 0 else qi[0, k]
                dTx, dqx = r * (rT - T[c, k]), r * (rq - qv[c, k])
                dqcx, dqix = r * (rc - qc[c, k]), r * (ri - qi[c, k])
                if c == 0:
                    dqcx = dqix = 0.0      # cloud belongs to the air mass
                T[c, k] += dTx
                qv[c, k] += dqx
                qc[c, k] += dqcx
                qi[c, k] += dqix
                bud[c, 3] += dm[k] * (CPD * dTx + LV0 * dqx - LF0 * dqix)
                bud[c, 4] += dm[k] * (dqx + dqcx + dqix)
                if c == 1:
                    for j in range(nb):
                        dn = r * (N[0, j, k] - N[1, j, k])
                        di = r * (Mi[0, j, k] - Mi[1, j, k])
                        dl = r * (Ml[0, j, k] - Ml[1, j, k])
                        N[1, j, k] += dn
                        Mi[1, j, k] += di
                        Ml[1, j, k] += dl
                        Mc[1, j, k] += r * (Mc[0, j, k] - Mc[1, j, k])
                        bud[c, 3] -= LF0 * di * dz
                        bud[c, 4] += (di + dl) * dz
            # 2. large-scale ascent (upstream differences)
            if w_asc.max() > 0.0:
                for k in range(nz - 1, 0, -1):
                    wk = w_asc[k]
                    dTx = -wk * dt * ((T[c, k] - T[c, k - 1]) / dz + G / CPD)
                    dqx = -wk * dt * (qv[c, k] - qv[c, k - 1]) / dz
                    T[c, k] += dTx
                    qv[c, k] += dqx
                    bud[c, 5] += dm[k] * (CPD * dTx + LV0 * dqx)
                    bud[c, 6] += dm[k] * dqx
            # 3. radiation
            cwp = 0.0
            for k in range(nz):
                cwp += dm[k] * (qc[c, k] + 0.5 * qi[c, k])
            cf = 1.0 - math.exp(-cwp / 0.015)
            if flux_top.sum() > 0 and t_on <= time <= t_off:
                cf = 1.0                   # precipitating cloud deck above
            if radiation_on:
                if it % nrad == 0:
                    lwd[c], _, _ = longwave(T[c], qv[c], qc[c] + 0.5 * qi[c], p, dm, Ts[c], 0.97, radT[c])
                    if cf == 1.0:          # overcast: cloud base emits as a black body downwards
                        lwd[c] = max(lwd[c], 0.96 * SIGMA * T[c, min(nz - 1, 10)] ** 4)
                for k in range(nz):
                    T[c, k] += dt * radT[c, k]
                    bud[c, 0] += dm[k] * CPD * dt * radT[c, k]
            # 4. surface fluxes and skin temperature
            U1 = max(math.sqrt(spd[0] ** 2 + 0.25), 0.5)
            th1 = T[c, 0] + G * z[0] / CPD
            Rib = G / th1 * (th1 - Ts[c]) * z[0] / (U1 * U1)
            cn = (KARMAN / math.log(z[0] / 0.1)) ** 2
            f = 1.0 / (1.0 + 10.0 * Rib) ** 2 if Rib > 0 else math.sqrt(1.0 - 16.0 * Rib)
            ch = cn * min(f, 5.0)
            Hs = rho[0] * CPD * ch * U1 * (Ts[c] - th1)
            Ev = 0.4 * rho[0] * ch * U1 * (qsat(Ts[c], p[0]) - qv[c, 0])
            Ev = max(Ev, -0.2 * qv[c, 0] * dm[0] / dt)
            if radiation_on:
                sw = shortwave_down(sw_clear, cf) * 0.8
                Rn = sw + 0.97 * lwd[c] - 0.97 * SIGMA * Ts[c] ** 4
                Ts[c] += dt / 1.2e5 * (Rn - Hs - LV0 * Ev - 6.0 * (Ts[c] - Tdeep))
            else:
                Hs = 0.0
                Ev = 0.0
            T[c, 0] += Hs * dt / (dm[0] * CPD)
            qv[c, 0] += Ev * dt / dm[0]
            bud[c, 1] += Hs * dt
            bud[c, 2] += Ev * dt
            # 5. device heat extraction (field only), W m-2 per layer
            if c == 1 and t_on <= time <= t_off:
                for k in range(nz):
                    if dev_heat[k] != 0.0 and T[c, k] > 263.15:
                        # thermostat: an ideal device stops at -10 degC instead of wasting effort
                        h = min(dev_heat[k] * dt, (T[c, k] - 263.15) * dm[k] * CPD)
                        T[c, k] -= h / (dm[k] * CPD)
                        bud[c, 7] -= h
            # 6. turbulent mixing, implicit, on static energy and water
            for k in range(1, nz):
                zi = 0.5 * (z[k] + z[k - 1])
                dU2 = ((u[k] - u[k - 1]) ** 2 + (v[k] - v[k - 1]) ** 2) / (dz * dz) + 1e-6
                Tm = 0.5 * (T[c, k] + T[c, k - 1])
                dTdz = (T[c, k] - T[c, k - 1]) / dz
                if qc[c, k] + qi[c, k] > 1e-6 and qc[c, k - 1] + qi[c, k - 1] > 1e-6:
                    pm = 0.5 * (p[k] + p[k - 1])
                    N2 = G / Tm * (dTdz + moist_lapse(Tm, pm) * pm * G / (RD * Tm))
                else:
                    N2 = G / Tm * (dTdz + G / CPD + 0.61 * Tm * (qv[c, k] - qv[c, k - 1]) / dz)
                Ri = N2 / dU2
                l = KARMAN * zi / (1.0 + KARMAN * zi / 100.0)
                if Ri > 0:
                    kk = l * l * math.sqrt(dU2) / (1.0 + 10.0 * Ri) ** 2
                else:
                    kk = l * l * math.sqrt(dU2 - 16.0 * N2)
                K[k] = min(kk + 0.05, 500.0)
            for field in range(4):
                X = T[c] if field == 0 else (qv[c] if field == 1 else (qc[c] if field == 2 else qi[c]))
                for k in range(nz):
                    lo = dt * K[k] * 0.5 * (rho[k] + rho[k - 1]) / (dz * dm[k]) if k > 0 else 0.0
                    hi = dt * K[k + 1] * 0.5 * (rho[k] + rho[k + 1]) / (dz * dm[k]) if k < nz - 1 else 0.0
                    a[k], cc[k], b[k] = -lo, -hi, 1.0 + lo + hi
                    d[k] = X[k] + (adj[k] if field == 0 else 0.0)
                _tridiag(a, b, cc, d)
                for k in range(nz):
                    X[k] = d[k] - (adj[k] if field == 0 else 0.0)
            # 7. cloud adjustment and conversion to precipitation
            for k in range(nz):
                T[c, k], qv[c, k], qc[c, k], qi[c, k] = saturation_adjust(T[c, k], qv[c, k], qc[c, k], qi[c, k], p[k])
                tot = qc[c, k] + qi[c, k]
                if tot > 1e-4:
                    conv = (tot - 1e-4) * (1.0 - math.exp(-dt / conv_tau))
                    have = Mi[c, :, k].sum()
                    if T[c, k] < T0 - 3.0 and have > 1e-7:
                        # falling ice collects the condensate, freezing any liquid.  It counts as snow in proportion to
                        # the snow in that ice.  Fog without falling ice stays liquid: natural ice nuclei are far
                        # too few to turn it into snow (see chilled.ice_fog_rate).
                        share = Mc[c, :, k].sum() / have
                        fl = qc[c, k] / tot
                        T[c, k] += LF0 * conv * fl / CPD
                        ism = 1.0
                    else:
                        fl = qc[c, k] / tot
                        ism = 0.0
                        T[c, k] -= LF0 * conv * (1 - fl) / CPD
                    qc[c, k] -= conv * fl
                    qi[c, k] -= conv * (1 - fl)
                    mass = conv * rho[k]
                    j = nb // 2
                    N[c, j, k] += mass / m0[j]
                    if ism > 0:
                        Mi[c, j, k] += mass
                        Mc[c, j, k] += mass * share
                    else:
                        Ml[c, j, k] += mass
            # 8. falling precipitation: phase change then upstream sedimentation, class by class
            fac = 1.0
            if c == 1:
                fac = boost
            for j in range(nb):
                inN = inI = inL = inC = 0.0
                if t_on <= time <= t_off:
                    inI = flux_top[j] * fac * dt
                    inN = inI / m0[j]
                    inC = inI
                    bud[c, 10] += inI
                for k in range(nz - 1, -1, -1):
                    n_ = N[c, j, k]
                    lossN = lossI = lossL = lossC = 0.0
                    if n_ > 1e-9:
                        mi, ml = Mi[c, j, k] / n_, Ml[c, j, k] / n_
                        if mi + ml > 1e-13:
                            mi, ml, dmelt, dvl, dvi, vf = step(mi, ml, SNOW, T[c, k], qv[c, k], p[k], dt, cap_fac, dens)
                            s = n_ / rho[k]
                            T[c, k] -= s * (LF0 * dmelt - LV0 * dvl - LS0 * dvi) / CPD
                            qv[c, k] -= s * (dvl + dvi)
                            Mi[c, j, k] = n_ * mi
                            Ml[c, j, k] = n_ * ml
                            Mc[c, j, k] = n_ * core(Mc[c, j, k] / n_, mi, dvi)
                            cfl = min(vf * dt / dz, 1.0)
                            lossN, lossI, lossL = cfl * n_, cfl * Mi[c, j, k], cfl * Ml[c, j, k]
                            lossC = cfl * Mc[c, j, k]
                        else:              # residue returns to vapour
                            qv[c, k] += (Mi[c, j, k] + Ml[c, j, k]) / rho[k]
                            T[c, k] -= (LV0 * Ml[c, j, k] + LS0 * Mi[c, j, k]) / rho[k] / CPD
                            N[c, j, k] = Mi[c, j, k] = Ml[c, j, k] = Mc[c, j, k] = 0.0
                    N[c, j, k] += inN / dz - lossN
                    Mi[c, j, k] += inI / dz - lossI
                    Ml[c, j, k] += inL / dz - lossL
                    Mc[c, j, k] += inC / dz - lossC
                    inN, inI, inL, inC = lossN * dz, lossI * dz, lossL * dz, lossC * dz
                ice_acc[c] += inI
                liq_acc[c] += inL
                snow_acc[c] += inC
                bud[c, 8] += inI + inL
                bud[c, 9] += inI
        if (it + 1) % every == 0 and io < nout:
            for c in range(nc):
                el = every * dt
                ser[io, c, 0] = time + dt
                ser[io, c, 1] = (snow_acc[c] - snow_prev[c]) / el * 3600.0  # snow, mm/h
                ser[io, c, 5] = (ice_acc[c] - ice_prev[c]) / el * 3600.0 - ser[io, c, 1]     # refrozen rain, mm/h
                ser[io, c, 2] = (liq_acc[c] - liq_prev[c]) / el * 3600.0    # rain, mm/h
                ser[io, c, 3] = T[c, 0]
                ser[io, c, 4] = Ts[c]
                ice_prev[c], liq_prev[c], snow_prev[c] = ice_acc[c], liq_acc[c], snow_acc[c]
                for k in range(nz):
                    out_T[io, c, k] = T[c, k]
                    out_q[io, c, k] = qv[c, k]
                    out_ice[io, c, k] = Mi[c, :, k].sum()
                    out_liq[io, c, k] = Ml[c, :, k].sum()
                    out_snow[io, c, k] = Mc[c, :, k].sum()
                    out_cld[io, c, k] = qc[c, k] + qi[c, k]
            io += 1
    # closing the budgets
    res = np.zeros((nc, 4))
    for c in range(nc):
        h1 = w1 = 0.0
        for k in range(nz):
            ice = Mi[c, :, k].sum() * dz
            liq = Ml[c, :, k].sum() * dz
            h1 += dm[k] * (CPD * T[c, k] + LV0 * qv[c, k] - LF0 * qi[c, k]) - LF0 * ice
            w1 += dm[k] * (qv[c, k] + qc[c, k] + qi[c, k]) + ice + liq
        src_h = (bud[c, 0] + bud[c, 1] + LV0 * bud[c, 2] + bud[c, 3] + bud[c, 5] + bud[c, 7]
                 - LF0 * bud[c, 10] + LF0 * bud[c, 9])
        src_w = bud[c, 2] + bud[c, 4] + bud[c, 6] + bud[c, 10] - bud[c, 8]
        res[c, 0] = h1 - h0[c] - src_h
        res[c, 1] = w1 - w0[c] - src_w
        res[c, 2] = abs(bud[c, 0]) + abs(bud[c, 1]) + abs(bud[c, 3]) + abs(bud[c, 5]) + LF0 * bud[c, 10] + 1.0
        res[c, 3] = abs(bud[c, 2]) + abs(bud[c, 4]) + bud[c, 10] + 1e-6
    return bud, res


def run(prof: dict, rate_mm_h: float = 2.0, hours: float = 3.0, dz: float = 50.0, top: float | None = None,
        w_max: float = 0.0, L_meso: float = 200e3, L_field: float = 50.0, device_power_w: float = 0.0,
        device_top_m: float = 100.0, field_area: float = 2500.0, boost: float = 1.0, conv_tau: float = 900.0,
        radiation: bool = True, moisten: float = 0.0, start_hour_local: float = 2.0, doy: int = 15, lat: float = 27.37,
        cap_fac: float = 1.0, dens: float = 1.0, nbins: int = 8, nout: int = 60, dt: float | None = None,
        spinup_h: float = 0.0, wind_scale: float = 1.0) -> dict:
    """Integrate the column pair.

    rate_mm_h      natural snowfall rate entering the top (the precipitating cloud above)
    L_meso         horizontal extent of the natural precipitation system, m
    device_power_w heat removed from the field column (net; exporting that heat is not modelled);
                   extraction pauses wherever the air has reached -10 degC
    boost          multiplies natural snowfall over the field only (upper bound for any
                   precipitation-efficiency mechanism); water is budgeted as extra inflow
    moisten        0..1 raises initial RH towards saturation (precipitating environment)
    """
    zin, Tin, qin, pin = (np.asarray(prof[k], float) for k in ("z", "T", "q", "p"))
    if top is None:
        top = max(pt.wet_bulb_zero(zin, Tin, qin, pin) + 1000.0, 3000.0)
    nz = int(round(top / dz))
    z = (np.arange(nz) + 0.5) * dz
    T = np.interp(z, zin, Tin)
    p = np.exp(np.interp(z, zin, np.log(pin)))
    q = np.interp(z, zin, qin)
    if moisten > 0:
        from ..thermo import qsat_a
        q = q + moisten * np.maximum(0.98 * qsat_a(T, p) - q, 0.0)
    u = np.interp(z, zin, prof["u"]) * wind_scale
    v = np.interp(z, zin, prof["v"]) * wind_scale
    w = w_max * np.sin(np.pi * np.minimum(z / max(top, 1.0), 1.0))
    if dt is None:
        dt = min(0.9 * dz / 10.5, 10.0)
    nt = int(math.ceil(hours * 3600 / dt))
    nout = min(nout, nt)
    d_cls, fl = pt.spectrum(rate_mm_h, nbins)
    if rate_mm_h <= 0:
        fl = np.zeros_like(fl)
    dev = np.zeros(nz)
    if device_power_w:
        m = z <= max(device_top_m, dz)
        dev[m] = device_power_w / field_area / m.sum()
    oT, oq, oi, ol, os_, oc = (np.zeros((nout, 2, nz)) for _ in range(6))
    ser = np.zeros((nout, 2, 6))
    bud, res = integrate(z, dz, p, T, q, u, v, w, nt, dt, d_cls, fl, spinup_h * 3600, hours * 3600, L_meso, L_field,
                         dev, boost, conv_tau, lat, float(doy), start_hour_local, float(np.interp(0, zin, Tin)) + 5.0,
                         radiation, cap_fac, dens, nout, oT, oq, oi, ol, os_, oc, ser)
    snow, tot = ser[:, 1, 1], ser[:, 1, 1] + ser[:, 1, 2] + ser[:, 1, 5]
    ff = np.where(tot >= 0.1, snow / np.maximum(tot, 1e-12), 0.0)
    step_s = ser[0, 0, 0]
    good = (snow >= 0.1) & (ff >= 0.5)
    return {"z": z, "p": p, "time": ser[:, 0, 0], "T": oT, "q": oq, "ice": oi, "liq": ol, "snow": os_, "cloud": oc,
            "snow_rate": ser[:, :, 1], "rain_rate": ser[:, :, 2], "refrozen_rate": ser[:, :, 5], "T_sfc_air": ser[:, :, 3], "T_skin": ser[:, :, 4],
            "frozen_fraction": ff, "max_frozen_fraction": float(ff.max()), "max_snow_mm_h": float(snow.max()),
            "snow_seconds": float(good.sum() * step_s), "dt": dt, "dz": dz,
            "budget": bud, "heat_residual_rel": float(np.max(np.abs(res[:, 0]) / res[:, 2])),
            "water_residual_rel": float(np.max(np.abs(res[:, 1]) / res[:, 3])),
            "finite": bool(np.isfinite(oT).all() and np.isfinite(oq).all())}

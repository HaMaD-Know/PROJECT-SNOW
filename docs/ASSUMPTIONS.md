# Scientific assumptions, approximations and validation

This document separates what is established physics, what has been checked against observations, and what is
only an approximation. Where a simplification had to be made, it was made in favour of snow wherever possible,
so that a negative result is not an artefact. Exceptions are marked **against**.

## 1. Model levels

| Level | What it is | Used for | Main omission |
|---|---|---|---|
| L0 | Energy and moisture bounds from the first law | Minimum heat to remove, power, vapour supply | Everything that makes the task harder |
| L1 | Steady fall of a snowflake size spectrum through a sounding | Screening; comparison with observed rain and snow | Air does not react to the snow |
| L2 | Two coupled air columns (surroundings and field) in time | Melting feedback, device heat removal, radiation | Cold air cannot sink; that favours the device |
| L3 | Resolved airflow in 2-D or 3-D with falling particles; a finer version for a shallow chilled layer | Verification of the best L1 and L2 results; ice fog near the ground | Small domain, flat ground, no full cloud life cycle |

All levels use the same particle physics, so a difference between levels comes from the airflow, not from tuning.

## 2. Established physics (not adjustable)

- Physical constants are fixed. A fingerprint is checked before every run and every experiment; a changed constant stops the research.
- Saturation vapour pressure: Murphy and Koop (2005). Wet bulb: enthalpy conservation.
- Conservation of energy, mass and water. L2 closes its heat and water budgets to about 1e-12 of the throughput;
  an experiment whose residual exceeds 1e-6 is marked invalid. L3 airflow is divergence-free to about 1e-16.
- Hydrostatic heights of the soundings are recomputed from pressure, temperature and humidity.

## 3. Approximations

| Topic | Treatment | Effect on the answer |
|---|---|---|
| Snowflakes | Mass-size: Wilson and Ballard (1999); fall speed of unrimed aggregates: Locatelli and Hobbs (1974); melting: Mitra et al. (1990) | A 10 mm flake is 90% melted about 600 m below 0 degC, slightly slower than observed: favours snow |
| Size spectrum | Gunn and Marshall (1958) | Varied through the density and heat-exchange factors |
| Collisions and break-up in the melting layer | Ignored | Large flakes survive longer: favours snow |
| What counts as snow | Only ice that has never been liquid. Rain that refreezes near a chilled surface is ice pellets and is reported separately | Meltwater is assumed to refreeze on the outside and melt first: favours snow |
| Fog in chilled air (L2) | Collected by falling ice where there is any, otherwise it stays liquid | Counts as snow only in proportion to the snow in that ice |
| Fog in chilled air (L3, shallow layer) | Ice nuclei after Meyers et al. (1992), varied from 0.1 to 10 times; crystals grow by vapour deposition and are never blown away | Overestimates nuclei above -7 degC: favours ice. A second figure assumes every droplet below -3 degC freezes at once; it is an upper limit, not a forecast. Air is chilled to -10 degC at most; colder air would hold more active nuclei and need more power |
| Heat carried by the particles themselves | Ignored | About 12-15% of the melting cooling: **against**, small |
| Longwave radiation | Four pseudo-bands fitted to the Prata (1996) formula on 40 Dibrugarh soundings; error 6-8 W/m2 on others | Small against the melting heat; not a validated radiation code |
| Shortwave radiation | Solar geometry, bulk transmissivity, Kasten and Czeplak (1980) cloud factor | Runs start at 02 local time, the best case |
| Turbulence | L2: Richardson-number mixing. L3: Smagorinsky | L3 results are repeated at double resolution |
| Large-scale lift | Prescribed, at most 0.15 m/s | A vigorous system |
| Surroundings | L2: air is replaced on the time scale field width / wind speed. L3: outer 12% of the domain is held at the sounding | The field is never treated as isolated |
| L3 in two dimensions | Air cannot flow around the treated column | Favours the device; checked in 3-D |
| Cloud above the field | **Assumed.** Snow is supplied at the chosen rate even when the sounding shows no snow cloud | Strongly favours snow |
| Device | A heat sink of at most 1 MW spread evenly over the air above the field; the extracted heat vanishes | Strongly favours the device |
| Missing wind | Filled with the median wind profile, flagged in each result | Calm air would have flattered the device |
| Terrain | Flat in L3 | The real field area varies by about 20 m within 1.5 km |

"Success" means at least 0.1 mm/h of water-equivalent snow, at least half of the precipitation frozen, over at least half of
the field, for at least 5 minutes, at the ground. Ice inside a cloud does not count. Runs outside the climate or device limits are
called counterfactual and always score zero.

## 4. Data

| Data | Use | Caution |
|---|---|---|
| NOAA IGRA v2 radiosondes, Dibrugarh/Mohanbari (42314), 18 km from the site | Atmospheric profiles, 1945-2026 with gaps | Older Indian sondes have errors of 1-2 K or more. In 24 random cases they read 0.7-1.2 K colder than ERA5 between 850 and 500 hPa |
| NOAA ISD hourly reports | Weather codes, surface temperature | Ten snow codes exist; all conflict with same-day temperatures and are listed in the climate report |
| NOAA GHCN-Daily | Rain gauge, daily minimum | 169 implausible minima were removed by a documented rule |
| ERA5 (Copernicus) | Independent check of the closest cases | 0.25 degree grid; assimilates some of the same soundings |
| SRTM | Terrain | 30 m grid |

A cold-season sounding counts as credible only if it passes hydrostatic, lapse-rate and coverage checks, does not differ from
the simultaneous surface report by more than 2.5 K, and is nowhere in its lowest 3 km more than 2 K colder (in potential
temperature) than air beneath it, because such air would overturn within minutes, and its surface value is not more than 2.5 K below the
lowest credible daily minimum of the station (3.9 degC in 12,939 days). The rules are applied to every sounding,
whatever it implies for snow. 5,839 of 6,411 pass. The BCPL Township position is taken from the mapped industrial area
(27.3725 N, 94.8765 E, 101 m by SRTM); the exact field was not surveyed.

## 5. Validation

| Test | Result |
|---|---|
| Saturation pressure at three reference points | Within 0.2% |
| Rain or snow at the ground, 1,600 observed cases (Albany, Buffalo, Sapporo, Srinagar), no tuning | 94.3% correct, Heidke skill 0.88. The model predicts snow 5% too often |
| ... Srinagar alone, the only Himalayan station | 86.5% correct, skill 0.62; snow predicted 19% too often |
| ... only cases near the rain/snow boundary | 85.9% correct |
| ... simple rule "wet bulb below 1 degC", for comparison | 93.8% correct. The detailed model is only slightly better on phase alone |
| Straka et al. (1993) density current, front position after 900 s (reference about 15.5 km) | 14.70, 14.95 and 15.08 km at 200, 100 and 50 m grid spacing: converging, about 3% short |
| L2 with halved grid spacing (3 degC at the ground, 2 mm/h, 2 h) | Frozen fraction 0.671, 0.675, 0.679 at 100, 50, 25 m |
| Energy minimum (L0) against L2 | L2 never made snow with less power than the first-law minimum (270 runs up to 100% of it); it did from about three times the minimum |
| L3 when the air is cold enough | It snows, as it should; four observed Buffalo cases correct |
| L3 with warm air | Rain |
| Fast screening code against the reference code | Mean difference 0.002, largest 0.026 in frozen fraction |

## 6. Known limitations

- **WRF has not been run.** The resolved-flow model here is an independent, simplified code checked on one standard benchmark and
  control cases. `python -m snowlab wrf-export` writes a sounding WRF can read.
- **The GPU path has never been run on a GPU.** None was available. It uses the same equations as the tested CPU path and is
  only used for mass screening.
- L3 checks of the melting-feedback hypothesis start from the profile that L2 produced, so they test the airflow, not the
  hours of cooling before it.
- The search explores the stated parameter ranges. Many runs do not prove that nothing exists outside them.
- Extreme-value estimates assume an unchanging climate and extrapolate beyond the record.

## 7. References

Atlas et al. 1973, Rev. Geophys. 11, 1. Beard and Pruppacher 1971, J. Atmos. Sci. 28, 1455. Durre et al. 2006, J. Climate 19, 53.
Gunn and Marshall 1958, J. Meteor. 15, 452. Hall and Pruppacher 1976, J. Atmos. Sci. 33, 1995. Hersbach et al. 2020, QJRMS 146, 1999.
Kain et al. 2000, Wea. Forecasting 15, 700. Kasten and Czeplak 1980, Solar Energy 24, 177. Lipps and Hemler 1982, J. Atmos. Sci. 39,
2192. Locatelli and Hobbs 1974, J. Geophys. Res. 79, 2185. Meyers et al. 1992, J. Appl. Meteor. 31, 708. Mitra et al. 1990, J. Atmos. Sci. 47, 584. Murphy and Koop 2005, QJRMS
131, 1539. Prata 1996, QJRMS 122, 1127. Rauber et al. 2019, J. Appl. Meteor. Climatol. 58, 2117 (wintertime orographic cloud seeding
review). Straka et al. 1993, Int. J. Numer. Methods Fluids 17, 1. Wexler et al. 1954, Bull. Amer. Meteor. Soc. 35, 48. Wilson and
Ballard 1999, QJRMS 125, 1607.

The volume and page numbers were not re-checked against the journals; verify them before quoting them elsewhere.

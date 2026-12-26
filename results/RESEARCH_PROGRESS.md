# Research progress report

*Generated 2026-12-26 14:27 UTC from the experiment database.*

## Totals

| Outcome | Records |
|---|---|
| Failed | 2,536 |
| Rejected by the physics gate | 150 |
| Invalid (numerics) | 0 |
| Numerical success (before challenge) | 82 |
| Counterfactual success (never counts) | 304 |
| **All** | **3,072** |

A further 1,988 records from earlier physics or data versions are kept in the database but not mixed in.

## Results by hypothesis

| Hypothesis | Runs | Met target | Best frozen fraction | Best in 3-D flow | Closest sounding |
|---|---|---|---|---|---|
| Natural snowfall, no device | 322 | 0 | 0.06 | 0.02 | 1983-01-06T00 |
| Natural cooling by melting snow | 540 | 82 | 0.80 | 0.83 | 2011-01-18T00 |
| Direct heat removal by the device | 342 | 0 | 0.07 | 0.02 | 1983-01-06T00 |
| Evaporative cooling to the wet bulb | 256 | 0 | 0.01 | - | 1992-01-07T00 |
| Locally enhanced snowfall aloft | 260 | 0 | 0.02 | 0.03 | 1983-01-06T00 |
| Bringing cold air down | 192 | 0 | 0.00 | - | 1983-01-06T00 |
| Enhanced night-time radiative cooling | 218 | 0 | 0.35 | 0.01 | 1992-01-05T00 |
| Ice fog in a shallow chilled layer | 136 | 0 | 0.00 | 0.00 | 2004-01-07T00 |
| Ice fog with unlimited power *(counterfactual)* | 146 | 0 | 0.00 | 0.00 | 2009-01-10T00 |
| How much colder would Dibrugarh have to be? *(counterfactual)* | 346 | 279 | 1.00 | 1.00 | 1983-02-04T00 |
| How much power would be needed? *(counterfactual)* | 280 | 25 | 1.00 | 0.87 | 1982-01-16T00 |
| A free, perfectly cold column *(counterfactual)* | 28 | 0 | 0.32 | 0.32 | 2011-12-25T00 |

## Why experiments failed

| Limiting factor | Count |
|---|---|
| energy and ventilation | 739 |
| melted in warm layer | 617 |
| melting cooling insufficient | 342 |
| wet bulb above zero | 256 |
| chilled air drains | 190 |
| adiabatic warming | 165 |
| too few ice nuclei | 92 |
| ice pellets | 69 |
| too little snow | 37 |
| column collapses | 28 |
| too brief | 1 |

## Attempts to break the numerical successes

Natural scenarios that met the target in one model level: 68 (the totals above also count their repeat runs in the resolved-flow model). Falsified: 68; undecided for lack of independent data: 0; survived: 0; pending: 0.

| Test | Passed | Failed | No data |
|---|---|---|---|
| independent profile | 0 | 68 | 0 |
| one kelvin margin | 4 | 64 | 0 |
| surface verified | 26 | 0 | 42 |
| snow cloud present | 0 | 68 | 0 |
| precipitation occurred | 0 | 25 | 43 |
| grid refinement | 68 | 0 | 0 |

## Checks of lower-level results in the resolved-flow model

| Hypothesis | Verdict | Count |
|---|---|---|
| How much colder would Dibrugarh have to be? | refuted by level3 | 1 |
| How much colder would Dibrugarh have to be? | survived level3 | 12 |
| Direct heat removal by the device | confirmed failure | 11 |
| Natural cooling by melting snow | confirmed failure | 7 |
| Natural cooling by melting snow | survived level3 | 7 |
| Natural snowfall, no device | confirmed failure | 1 |
| Locally enhanced snowfall aloft | confirmed failure | 2 |
| Enhanced night-time radiative cooling | confirmed failure | 13 |
| How much power would be needed? | confirmed failure | 7 |
| How much power would be needed? | refuted by level3 | 5 |

## What controls the outcome (Sobol total indices of a surrogate)

| Hypothesis | Surrogate R2 | Most influential inputs |
|---|---|---|
| Natural snowfall, no device | 0.74 | env_rank 0.76, rate_mm_h 0.29, cap_fac 0.19 |
| Natural cooling by melting snow | 0.97 | env_rank 0.62, rate_mm_h 0.46, hours 0.16 |
| Direct heat removal by the device | 0.98 | env_rank 0.78, rate_mm_h 0.52, moisten 0.39 |
| Evaporative cooling to the wet bulb | 0.79 | env_rank 0.80, rate_mm_h 0.31, cap_fac 0.15 |
| Locally enhanced snowfall aloft | 0.49 | fit too weak to say |
| Bringing cold air down | 0.07 | fit too weak to say |
| Enhanced night-time radiative cooling | 0.85 | rate_mm_h 0.63, env_rank 0.48, hours 0.19 |
| Ice fog in a shallow chilled layer | 0.48 | fit too weak to say |
| Ice fog with unlimited power | 0.56 | power_w 0.90, depth_m 0.19, env_rank 0.00 |
| How much colder would Dibrugarh have to be? | 0.75 | dT 0.71, env_rank 0.54, rate_mm_h 0.00 |
| How much power would be needed? | 0.47 | fit too weak to say |

## Validation status

- Rain/snow at the ground, 1,600 observed cases at four stations: accuracy 0.943, Heidke skill 0.885, snow bias 1.05 (above 1 means the model favours snow).
- Historical data: 15,981 Dibrugarh soundings from 1945-06-01 to 2026-12-24; 5,839 of 6,411 cold-season soundings pass every credibility test.
- ERA5 puts the closest cases 4.9 K further from snow than the radiosondes on average.
- Reproducibility audit: 40 random experiments re-run, 40 identical to the last digit, 0 differed.

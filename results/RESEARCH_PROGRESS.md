# Research progress report

*Generated 2026-12-26 13:59 UTC from the experiment database.*

## Totals

| Outcome | Records |
|---|---|
| Failed | 1,387 |
| Rejected by the physics gate | 33 |
| Invalid (numerics) | 0 |
| Numerical success (before challenge) | 3 |
| Counterfactual success (never counts) | 107 |
| **All** | **1,530** |

A further 1,988 records from earlier physics or data versions are kept in the database but not mixed in.

## Results by hypothesis

| Hypothesis | Runs | Met target | Best frozen fraction | Best in 3-D flow | Closest sounding |
|---|---|---|---|---|---|
| Natural snowfall, no device | 128 | 0 | 0.01 | - | 1992-01-07T00 |
| Natural cooling by melting snow | 206 | 3 | 0.62 | 0.63 | 1983-01-06T00 |
| Direct heat removal by the device | 136 | 0 | 0.03 | 0.01 | 1983-01-06T00 |
| Evaporative cooling to the wet bulb | 192 | 0 | 0.00 | - | 1992-01-07T00 |
| Locally enhanced snowfall aloft | 130 | 0 | 0.02 | 0.03 | 1983-01-06T00 |
| Bringing cold air down | 128 | 0 | 0.00 | - | 1983-01-06T00 |
| Enhanced night-time radiative cooling | 140 | 0 | 0.35 | 0.01 | 1992-01-05T00 |
| Ice fog in a shallow chilled layer | 88 | 0 | 0.00 | 0.00 | 2004-01-07T00 |
| Ice fog with unlimited power *(counterfactual)* | 82 | 0 | 0.00 | 0.00 | 1988-01-11T00 |
| How much colder would Dibrugarh have to be? *(counterfactual)* | 140 | 106 | 1.00 | 1.00 | 1983-02-04T00 |
| How much power would be needed? *(counterfactual)* | 138 | 1 | 0.93 | 0.42 | 1990-01-02T00 |
| A free, perfectly cold column *(counterfactual)* | 16 | 0 | 0.32 | 0.32 | 2011-12-25T00 |

## Why experiments failed

| Limiting factor | Count |
|---|---|
| energy and ventilation | 388 |
| melted in warm layer | 279 |
| melting cooling insufficient | 200 |
| wet bulb above zero | 192 |
| chilled air drains | 131 |
| adiabatic warming | 114 |
| too few ice nuclei | 39 |
| ice pellets | 22 |
| column collapses | 16 |
| too little snow | 6 |

## Attempts to break the numerical successes

Natural scenarios that met the target in one model level: 1 (the totals above also count their repeat runs in the resolved-flow model). Falsified: 1; undecided for lack of independent data: 0; survived: 0; pending: 0.

| Test | Passed | Failed | No data |
|---|---|---|---|
| independent profile | 0 | 1 | 0 |
| one kelvin margin | 0 | 1 | 0 |
| surface verified | 0 | 0 | 1 |
| snow cloud present | 0 | 1 | 0 |
| precipitation occurred | 0 | 0 | 1 |
| grid refinement | 1 | 0 | 0 |

## Checks of lower-level results in the resolved-flow model

| Hypothesis | Verdict | Count |
|---|---|---|
| How much colder would Dibrugarh have to be? | survived level3 | 6 |
| Direct heat removal by the device | confirmed failure | 4 |
| Natural cooling by melting snow | confirmed failure | 6 |
| Natural cooling by melting snow | survived level3 | 1 |
| Locally enhanced snowfall aloft | confirmed failure | 1 |
| Enhanced night-time radiative cooling | confirmed failure | 6 |
| How much power would be needed? | confirmed failure | 4 |
| How much power would be needed? | refuted by level3 | 1 |

## What controls the outcome (Sobol total indices of a surrogate)

| Hypothesis | Surrogate R2 | Most influential inputs |
|---|---|---|
| Natural snowfall, no device | 0.08 | fit too weak to say |
| Natural cooling by melting snow | 0.72 | env_rank 0.61, rate_mm_h 0.37, hours 0.21 |
| Direct heat removal by the device | 0.94 | env_rank 0.69, moisten 0.46, rate_mm_h 0.32 |
| Evaporative cooling to the wet bulb | 0.57 | env_rank 0.83, rate_mm_h 0.32, cap_fac 0.05 |
| Locally enhanced snowfall aloft | 0.44 | fit too weak to say |
| Bringing cold air down | 0.04 | fit too weak to say |
| Enhanced night-time radiative cooling | 0.85 | rate_mm_h 0.65, env_rank 0.44, hours 0.19 |
| Ice fog in a shallow chilled layer | 0.86 | env_rank 0.73, depth_m 0.23, inp_fac 0.23 |
| Ice fog with unlimited power | 0.36 | fit too weak to say |
| How much colder would Dibrugarh have to be? | 0.94 | dT 0.84, env_rank 0.29, rate_mm_h 0.03 |
| How much power would be needed? | 0.20 | fit too weak to say |

## Validation status

- Rain/snow at the ground, 1,600 observed cases at four stations: accuracy 0.943, Heidke skill 0.885, snow bias 1.05 (above 1 means the model favours snow).
- Historical data: 15,981 Dibrugarh soundings from 1945-06-01 to 2026-12-24; 5,839 of 6,411 cold-season soundings pass every credibility test.
- ERA5 puts the closest cases 4.9 K further from snow than the radiosondes on average.

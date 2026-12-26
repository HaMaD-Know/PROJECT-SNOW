# Research log

Persistent record of what was done, what broke and what was learned. The experiment database keeps its own timestamped log,
shown on the System page of the dashboard. Numbers from the campaign are in `results/`.

## 1. Data and climatology

- Read 27,907 radiosonde ascents from Dibrugarh; 15,981 pass quality control, 6,411 of them in the cold season and 5,903 credible.
- Cross-checked 5,504 ascents against simultaneous surface reports: median difference 0.0 K, 500 differ by more than 2.5 K and are excluded.
- Listed every snow code among 198,402 weather observations. There are ten, and all contradict the temperatures of that day.
- Moran, 27 December 2022: photographs of white ground near Dibrugarh show **hail**
  ([Down To Earth](https://www.downtoearth.org.in/natural-disasters/unexpected-snow-covering-assam-town-hail-deposits-experts-86827)).
- Downloaded ERA5 columns for the closest cases. On average they are about 5 K further from snow than the radiosondes, so part of each
  radiosonde extreme is instrument error.

## 2. Bugs found and fixed

| Problem | Direction of the error | Fix |
|---|---|---|
| Energy bound cooled the entire atmosphere to 14 km | Against the project, about 100 times | Count only the heat above a 0 degC wet bulb |
| Missing winds were treated as calm air | In favour of the device | Median wind profile, flagged |
| Free-cold-column test began with snow that had already melted | Against | Column starts filled with snow that fell through cold air |
| Longwave cooling 40 W/m2 too weak | Mixed | Bands refitted; checked on other soundings |
| Counterfactual runs could score points | In favour | Always score zero |
| Device model unstable at extreme power | Invalid output | Heat extraction pauses at -10 degC |
| "Cooling needed" was confused by snow evaporating in dry air | Mixed | Now also requires 10% of the mass to reach the ground |
| Ranking used too coarse a size spectrum, 1.1 K off in the worst case | Mixed | Finer steps, tested for convergence |
| A stored experiment pointed to a sounding by rank only | Not reproducible after a data update | Data fingerprint in every experiment's identity |
| A budget that cut a batch short changed how it was sampled | Not reproducible | Full batch is drawn, then cut |
| Maths library started threads on all cores | CPU limit not respected, surrogate fits 50 times slower | One thread per worker |
| A resolved-flow run that could not finish counted as a refutation | Overstated the negative result | Such checks are now "inconclusive" |
| Two programs could run research on one database | Duplicate work, false "interrupted" state | Operating-system lock |
| Report said an extreme-value fit "has a finite end point" although that end lay beyond snow | Overstated the negative result | Text follows the fitted numbers |

## 3. An apparent success, and why it did not hold

The trial campaign found one natural scenario that met the target: the sounding of 11 January 1983 with 46 mm of steady snowfall aloft
in 5.4 hours. It also passed the resolved-flow check at two resolutions. It then failed every independent test:

- With the ERA5 profile of the same hour, none of the precipitation arrives frozen.
- The surface thermometer read 6.8 degC where the radiosonde read 1.8 degC.
- The sounding shows no snow-bearing cloud.
- It fails if the air is 1 K warmer, which is within the measurement error.

Those tests are now automatic. Every numerical success is challenged before it can be reported.

## 4. Known limitations

See section 6 of `ASSUMPTIONS.md`. The main ones: no WRF run, no GPU test, not tried on a Windows computer yet.

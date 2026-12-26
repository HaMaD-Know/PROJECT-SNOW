# Feasibility assessment

*Generated 2026-12-26 from 3,072 stored records. Computer simulation only; nothing here has been tested outdoors.*

**Conclusion: not feasible.** The question is whether a ~1 m device can trigger natural snowfall over the 50 x 50 m field at BCPL Township, Dibrugarh. The answer holds within the physics and data examined here.

## Why

1. **The warm layer is far too deep.** Snow survives only about 200-600 m of air with a wet bulb above 0 degC. In 5,839 credible cold-season soundings (1945-2026) the wet-bulb zero was never below 1161 m above ground, and was above 1670 m 99% of the time.
2. **Keeping natural snow frozen on its way down takes far too much energy.** Cooling the air that passes over the field for just 5 minutes needs at least 0.42 GW in the most favourable of the 400 closest soundings (median 3 GW). A deliberately generous 1 MW device falls short by a factor of 424 or more. This is a lower bound for snow falling from a cloud: it grants free evaporation, no mixing, no sinking and free disposal of the extracted heat.
3. **The cheaper shortcut does not make snow.** Chilling only the lowest 5-100 m of air, so that ice forms from ordinary air moisture, needs far less power. It was tested in 282 resolved-flow runs. In the 136 runs with a device of at most 1 MW the coldest air anywhere over the field was +2.1 degC. Nothing can freeze there: chilled air sinks, spreads sideways and is replaced. Fog that could freeze at all appeared from 4.0 MW, in calm air. Even then it hardly does: with published concentrations of natural ice nuclei, taken up to ten times higher, at most 0.015 mm/h of ice reached the ground (0.1 needed). The model chills air to -10 degC at most; the same formula gives 0.07 mm/h for a 100 m layer at -20 degC. Only much colder air, at still higher power, would freeze the fog by itself. Such ice would also come from machine-made fog, not from a cloud, so it would hardly be natural snowfall.
4. **Cold air does not stay put.** In 5 resolved-flow runs a column up to 100 m wide was handed a perfectly cold, snow-filled atmosphere for free. At best 25% of the following 10 minutes' precipitation landed frozen (50% needed): the cold air sinks, drifts off with the wind and is replaced by warm air.
5. **Triggering does not help, because nothing is waiting to be triggered.** Every mechanism that uses natural energy (evaporation, mixing, radiation, melting) runs into a limit set by the warm layer itself, not by a missing trigger.

## Evidence

| Question | Result |
|---|---|
| Device experiments run (all mechanisms) | 1,404 |
| Highest frozen fraction at the ground in any device experiment | 0.35 (0.50 needed) |
| Largest gain of any device over its untreated surroundings | 0.003 |
| Device experiments that met the target | 0 |
| Natural scenarios that met the target numerically | 68 |
| ... of which survived the falsification tests | 0 |
| Cooling of the whole troposphere needed, closest credible sounding (1983-01-06T00 UTC) | 3.1 K |
| Same date in ERA5 | 10.1 K |
| Smallest cooling needed in ERA5 among the 30 closest cases | 8.6 K |
| Coldest daily mean on a winter day with at least 10 mm precipitation | 11.7 degC |
| Credible snow reports among 198,402 present-weather observations | 0 |
| Lowest power that worked in the column model (ignores sinking air) | 2,617 MW |
| Same, checked in resolved flow | not reached |
| Shallow chilled layer: lowest power that gave enough fog below -3 degC | 4.0 MW |
| Shallow chilled layer: most ice with natural ice nuclei, air down to -10 degC | 0.015 mm/h (0.1 needed) |

## Could it ever snow there naturally?

It did not in any winter examined. In the 43 winters with enough soundings (1945/46 to 2026/27, with gaps) the closest approach ranged from 3.1 to 12.0 K of missing cooling. A generalized-extreme-value fit to these minima gives a chance of about 0.00069% per winter; the simpler Gumbel fit gives 0.29% (95% upper limit 0.69%). The gap between fits shows how uncertain such a tail is. These are upper estimates of a cold enough sky, not of snow: they use the radiosonde values, which run colder than ERA5, and they do not require precipitation at the same moment. They also extrapolate well beyond the data and assume an unchanging climate.
The only natural process able to chill the layer in place is melting of the snow itself. In the column model it met the target in 68 scenarios, all on 7 of the coldest soundings, with 23-56 mm of steady snowfall aloft over at least 4 hours (the wettest winter day on record gave 59 mm). So the laws of physics do not forbid snow there. The weather record does not support it, though: of 68 scenarios challenged, 68 give no lasting snow with the ERA5 profile of the same hour, 68 lack a snow-bearing cloud in the sounding, and of the 25 with a gauge reading that day, 25 fail because it was too dry. The coldest soundings are dry; the wet days are mild.

## Confidence

| Statement | Confidence | Basis |
|---|---|---|
| A ~1 m device cannot keep snow from a cloud frozen down to the ground | Very high | First-law bound; shortfall of hundreds to thousands of times |
| A ~1 m device cannot make snowfall in chilled surface air | High | Even 1 MW, hundreds of times what a TV-sized appliance handles, did not bring the air over the field to freezing |
| No natural-energy trigger examined changes this | High | Each limit is set by conservation laws or observed profiles |
| The melting model predicts rain versus snow | High | 94% correct on 1,600 observed cases; 86% at the only Himalayan station, where it predicts snow too often |
| Natural snow at this site is absent from the record and very unlikely in any one winter | High | 43 winters of soundings; rarer extremes may be unsampled |
| Exact numbers (power, cooling) | Moderate | Sounding error about 1-2 K; simplified radiation and turbulence |

## What this does not show

- It is not a proof that no unknown mechanism exists. It covers mechanisms with accepted physics.
- WRF or another independent mesoscale model has not been run. `python -m snowlab wrf-export` writes the input sounding for one.
- Hail does reach the ground here (for example Moran, 27 December 2022, widely shared as 'snow'). It is not snowfall and is not counted.

## Where the goal would become realistic

The median January wet-bulb zero over Dibrugarh is 2336 m above ground. Ground at about that height, in the hills to the north, meets the layer where snow survives in an ordinary winter storm. At Dibrugarh the obstacle is the climate of the site, not the quality of the device.

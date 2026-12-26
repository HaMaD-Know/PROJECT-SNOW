# Project Snow

A local research simulator that asks one question: **can a device about 1 m wide trigger natural snowfall over a 50 x 50 m field at
BCPL Township, Dibrugarh, Assam, for 5 to 10 minutes?**

<!-- answer:start -->
**Answer from this study: not feasible.**

- **The air is too warm through too great a depth.** Snow survives a fall of about 200-600 m through air above melting point. Over Dibrugarh that layer has never been thinner than 1,161 m in 5,839 credible winter soundings since 1945.
- **The power is out of reach.** Keeping natural snow frozen down to the field for 5 minutes takes at least 0.4 GW, about 424 times the very generous 1 MW allowed for the device here. Chilling only the lowest metres of air takes less, but still at least 4 MW before fog could freeze; with 1 MW the air over the field never fell below +2.1 degC. Even at higher power, natural ice nuclei are too few to turn that fog into snow.
- **No device experiment succeeded**: 0 of 1,404. Natural scenarios that met the target in one model: 68. Of these, 0 survived the independent checks.
- **Nature has not managed it either.** None of 198,402 weather reports is a credible snow report. The closest sounding (1983-01-06) needed the whole sky 3.1 K colder, or 10 K according to ERA5.

The melting model predicts rain or snow correctly in 94% of 1,600 observed cases at four other stations. This is a simulation result, not proof that no unknown mechanism exists. See the [feasibility assessment](results/FEASIBILITY.md).
<!-- answer:end -->

This is a computer study only. It contains no weather-modification procedure, controls no equipment, and does not count hail or
artificial snow as snowfall.

![Dashboard](docs/dashboard.png)

## Install on Windows

You need Windows 10 or 11, about 1.5 GB of free disk and 64-bit Python 3.11, 3.12 or 3.13 from
[python.org](https://www.python.org/downloads/windows/).

1. Download this repository (green **Code** button, **Download ZIP**) and unpack it, or clone it with Git.
2. Double-click `install.bat`. It makes a private Python environment in the folder, installs the packages and runs the tests.
3. Double-click `start.bat`. The dashboard opens at `http://127.0.0.1:8642/`.

After installation no internet is needed: the processed weather data and all experiments of the published campaign are included. The first simulation takes about a minute longer
while the code is compiled. To remove everything, delete the folder.

With an NVIDIA GPU and CUDA 12, `install.bat -Gpu` adds CuPy for mass screening. On Linux or macOS run `./start.sh`.

## The dashboard

- **Simulation**: pick a real sounding, change snowfall, target size and device power, and watch 10 minutes in 3-D with a cross-section
  and heat maps. "What if" settings step outside reality and are labelled.
- **Research**: progress, success and failure counts, power needed, what drives the results, single experiments, history and comparison.
- **Climate record**: how close each winter came to snow, the closest cases, and how well the melting model predicts real rain and snow.
- **Findings**: the feasibility assessment and progress report, rebuilt from the database each time.
- **System**: CPU, memory, storage and GPU limits, export, reproducibility audit, log.

Research runs only after you press **Start research**. Choose *Continuous* or a fixed number. Pause finishes the current batch. Stop ends
within seconds; finished batches are saved and an unfinished one is repeated when you resume. If the computer crashes, Start continues from the last checkpoint.

## Command line

Run these in the project folder with `.venv\Scripts\python.exe` in place of `python`.

| Command | Purpose |
|---|---|
| `python -m snowlab dashboard` | Dashboard |
| `python -m snowlab research --experiments 1000 --workers 4` | Research without the browser; 0 runs until Ctrl+C |
| `python -m snowlab screen 1000000` | Mass screening with the fast model |
| `python -m snowlab report` | Write the two reports to `results/` |
| `python -m snowlab pack` | Save a compressed copy of the experiment database |
| `python -m snowlab data --era5` | Download the original data again and rebuild everything (about 1 GB) |
| `python -m snowlab validate` | Repeat the comparison with observed rain and snow |
| `python -m snowlab audit -n 20` | Re-run stored experiments and compare every number |
| `python -m snowlab wrf-export 2008-02-02T00` | Write a sounding for WRF |
| `python -m pytest` | Automated tests |

## How it works

1. A **physics gate** rejects ideas that break conservation laws, exceed device or rainfall limits, or rest on unsupported mechanisms.
2. A **hierarchy of models** tests the rest: energy bounds, a falling-snow model, a two-column model, and resolved airflow.
   Better results move up to the more realistic model, at two resolutions.
3. The search mixes random sampling, Bayesian optimisation and evolutionary search, and never repeats an identical experiment.
4. Every numerical success is **challenged** with an independent weather analysis, surface reports, rain gauges, 1 K of error and a finer grid.
5. All experiments, failures included, are stored with the seed and settings needed to repeat them.

| Document | Content |
|---|---|
| [results/FEASIBILITY.md](results/FEASIBILITY.md) | The answer, evidence and confidence |
| [results/RESEARCH_PROGRESS.md](results/RESEARCH_PROGRESS.md) | Experiments by hypothesis, failures, challenges |
| [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) | Physics, approximations, validation, limits |
| [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) | Work done, bugs found, what was learned |

## What has not been tested

- **Windows itself.** The scripts were checked with PowerShell on Linux, and all tests pass on Linux. No Windows computer was available.
- **A GPU.** The GPU option uses the tested equations but has never run on one.
- **WRF.** It is not included. It is the best next check by an independent model.

## Data and licences

- Radiosondes (IGRA v2), hourly reports (ISD) and daily records (GHCN-Daily): NOAA National Centers for Environmental Information.
- ERA5: contains modified Copernicus Climate Change Service information, read from Google's public ARCO-ERA5 copy. Neither the European
  Commission nor ECMWF is responsible for any use of it.
- Terrain: SRTM (NASA/USGS), from the AWS Terrain Tiles.
- [Three.js](https://threejs.org/) 0.170: MIT licence, see `snowlab/server/web/vendor/THREE-LICENSE.txt`.

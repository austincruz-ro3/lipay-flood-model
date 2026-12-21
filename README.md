# Lipay flood model: dual-force inundation at a coastal campus

Open code and data for the research paper *Dual-Force Inundation at a Coastal Campus: Calibrating a Vectorized Cellular-Automaton and Scaled Flume Assessment of Compound Flood Dynamics* (Lipay National High School, Sta. Cruz, Zambales, Philippines).

Authors: Austin John E. Cruz, Edwina Mae N. Garcia, Prince Rexie B. Manglicmot. Research adviser: Erlyn Marave V. Arizo.

The model is a vectorized two-dimensional cellular automaton with a local-inertial (Bates et al., 2010) flux update on a 60 × 100 grid of 1.09 m cells. It is calibrated on a 1:95 Froude-scaled flume of the campus and driven by the PAGASA Iba rainfall intensity–duration–frequency table and a harmonic fit of the Subic Bay tide with a storm-surge pulse. An independent full shallow-water finite-volume solver (`fv.py`) is included for code-to-code comparison.

## Requirements

Python 3.10 or newer with NumPy, SciPy, pandas, Matplotlib and openpyxl (`pip install -r requirements.txt`). The study ran on Google Colab and was re-run with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0 and Matplotlib 3.11. Runs are deterministic: the same inputs give the same numbers.

## Files

| File | What it is |
|---|---|
| `lipay_v3.py` | The flood model (Blocks 1–5): constants and Froude scaling, campus loader, cellular-automaton engine, calibration, scenarios, sea boundary, design storm, self-tests |
| `lipay_landuse_60x100.csv` | Land-use grid of the campus (codes 0–12, see Table 3 of the paper) |
| `rainonly.xlsx` | Three rain-only replicate flume runs (Datasets 1–3), model scale |
| `rig_bench_v2.csv` | The flume calibration record (the ten-sample series of Section 3.3, model scale), read by `lipay_v3.py` and `calib_stats.py` for the calibration of Tables 8–11 and Figures 4–5 |
| `subic.csv` | UHSLC station 382 (Subic Bay) hourly sea level, August 2026 (University of Hawaii Sea Level Center, fast-delivery data) |
| `lib.py`, `lib2.py` | Shared set-up: surveyed geometry (with the measured canteen cross-section, `measured_canteen()`), fitted tide, design storm, sea options, refit parameters |
| `fv.py` | Independent full shallow-water solver (HLL fluxes, hydrostatic reconstruction) |
| other `*.py` | One script per analysis (table below); outputs go to `out/` and figures to `fig/` |

## Reproducing the results

Run each script with `python <script>.py` (they change to this folder themselves). Results go to `out/` and figures to `fig/`, which start empty. Run `jobs.py A` and `jobs.py R` first: they write `out/geom.pkl` (first survey's canteen strip, used by the sea-side maps) and `out/geom_m.pkl` (measured canteen section, used by the rain-only maps).

**Canteen geometry.** `surveyed_campus(g, canteen='measured')` (the default) applies the canteen cross-section measured by the team: strip floor 8 in below the ledge lip, canteen floor 7.8 in above the strip along its west half. Every rain-only result uses it. The sea-side scripts pass `canteen='two_step'` (the first survey's reading, applied as two 8-in steps); `seacheck.py` shows that the measured section changes the 2.5 m surge results by less than 1%. Scripts that mix both take a first argument: `jobs.py R` (rain) and `A`/`B` (sea), `extra.py rain|sea`, `jobA.py rp|all`, `jobB.py rain|all`, `glue.py campus|all`, `probe_rain.py rain|all`, `fvrun.py rain|s2.5 ca|fv`, `lfsetup.py rain|s2.5`. The order below respects the other dependencies. The long runs (`jobA.py`, `jobB.py`) take about an hour each on one core.

| Result in the paper | Script(s) |
|---|---|
| Self-tests, calibration and scenario driver | `lipay_v3.py` (run panel at the end of the file) |
| Calibration fit and its checks (Tables 8–11) | `calib_stats.py all`; `calib_stats.py refit` repeats the fit itself (about 6 min) |
| Blind test on the replicate runs (Table 11b, Figure 6) | `rep_blind.py`, `blindfig.py` |
| Rain-only scenarios (Table 12) and scenario runs for maps, weir coefficient, timing (Tables 18, 20; Figures 7–8) | `jobs.py R`, `jobs.py A`, `jobs.py B`, `h8.py -180 0 180`, `h8res.py`, `results.py`, `figs.py` |
| Threshold uncertainty (Table 17, Figure 9) | `thr.py`, `graphs.py` |
| Algebraic balance H7 (Table 19) | `h7.py` |
| Frozen flume predictions (Table 21) | `flume_pred.py` |
| Exact-solution tests and grid convergence (Table 22, Figure 10) | `verify.py`, `vfast.py`, `fvritter.py`, `fvlake.py` (lake at rest on the campus), `vfig.py` |
| Code-to-code comparison (Table 23, Figure 11) | `fvrun.py` (cases `rain`/`s2.5` × `fv`/`ca`), `fvfine.py`, `finejson.py`, `cmpfig.py` |
| Overtopping volume law (Table 24) | `law.py` |
| Waves and Morris screening (Figure 12) | `wavesmorris.py` |
| Parameter ensemble and probability maps (Figure 13) | `glue.py`, `gluefig.py` |
| Sea-level rise and return periods (Tables 25–26, Figure 14) | `jobA.py`, `slrlaw.py`, `slrfig.py` |
| Cellular automaton on the 0.54 m grid (Table 27, Figure 15) | `jobB.py`, `finecmp.py` |
| Time of arrival and its two-solver check (Figure 16) | `jobA.py`, `arrfig.py`, `fvarr.py`, `arrcmp.py` |
| LISFLOOD-FP 8.1 benchmark (Table 28, Figure 17) | `lfsetup.py rain` and `lfsetup.py s2.5`, then LISFLOOD-FP (below), `lfca.py`, `lfcmp.py`, `lfarr.py`, `lffig.py` |
| Sea-level frequency, COAST-RP and PAGASA warnings (Figure 18, Table 29) | `subic_long.py`, `coastrp.py`, `pagasa_parse.py`, `sealevfig.py` |
| UP NOAH hazard maps around the campus (Figure 19) | `noahfig.py` (needs the team's NOAH screenshots in `noah/`, not redistributed) |
| Rain, storm tide and waves together; wave run-up at the fence (Tables 30–32, Figures 20–21) | `fetch.py`, `joint_data.py`, `twl.py`, `joint_stats.py`, `storms.py`, `jointfig.py` |
| Fence design values, critical slopes, Sobol indices (Table 34, Figure 22); named-storm slopes and the Subic residual of the reading day (Section 3.14) | `risk_design.py`, `twl_extra.py`, `jointfig.py` |
| Canteen reservoir law, Proposition 6 (Tables 33–34, Figure 23) | `probe_rain.py rain`, `canteen_law.py`, `canteen_design.py`, `jobC.py`, `canteenfig.py`; `levelpool.py` (the level-pool twin of the sea flood, after `jobA.py` and `arrfig.py`) |
| Field check against photographs of 6 Nov 2025 (Table 35, Figure 24) | `field_hindcast.py`, `field_sens.py`, `cg2c.py` (canteen depth from the reanalysis rain alone, Section 3.16) (rain in `field/`); the figure: `field_fig.py` (needs the four photographs in `field/photos/`, not included) |
| Measured canteen cross-section (Tables 35–36) and its effect on the sea runs and the flume scores | `canteen_geom2.py a` (design storms), `canteen_geom2.py b` (downpours, outlet), `seacheck.py`, `flumecheck.py` |
| Overview of the study (Figure 1) | `fig_overview.py` |
| Evidence ladder (Figure 25) | `ladder.py 1` |
| Evacuation numbers of Section 4.4 | `extra.py`, `evac.py` |

Reference values to check a new installation: rain-only peak depth 0.213 m and flooded area 2,225 m² (measured canteen section); sea inflow 137,919 m³ at a 2.5 m surge with G = 0.76 m, the solid 2.08 m fence and the first survey's canteen strip; blind-test NSE 0.979–0.989.

## Reproduction check

On 20–21 December 2026 this repository was unpacked into an empty folder and every script was run in the order above (Python 3.13; the external downloads and LISFLOOD-FP 8.1 added as described below; 77 runs, about 8 hours of processor time). Each result file was compared with the file behind the paper. Of 139 files, 128 were byte-identical and 7 equal to 1 part in 10⁹; the other 3 differ only in a time stamp or in a statistic the paper does not use. All 23 figures drawn from the model were pixel-identical.

The check found five scripts that did not yet give what the paper reports; all are fixed in this version: `verify.py` (the exact wave-front solution, Table 22), `finejson.py` (the wording of one sentence of Section 3.10), `subic_long.py` (the Paeng 2022 window of Table 29), and two calculations that had been run by hand and are now `twl_extra.py` (Section 3.14) and `levelpool.py` (Section 3.15; its RMSE is 11.06 min against 11.09 min in the working file, and the paper uses only r = −0.61).

With the flume record `rig_bench_v2.csv` added on 21 December 2026, `calib_stats.py` repeats Section 3.3: the refit returns the frozen parameters exactly; Tables 8 and 10 match to the last printed digit; the jackknife of Table 9 matches (one value 0.989 against 0.990) and its bootstrap intervals agree within the Monte Carlo error of a different random seed (within 0.01); the flume rows of Table 11 match (one value 0.0819 against 0.0820), and its campus rows, rerun on the pre-survey campus, agree to three significant figures (largest difference: peak hazard at α = 0.2, 0.1917 against 0.1922 m²/s).

Not rerun in this check: Figure 4, the calibration plot that `lipay_v3.py` draws during its run (Figure 5 is drawn by `graphs.py` from the values of Table 9). Not reproducible from this folder alone: Figure 19 (screenshots of UP NOAH maps) and the photographs of Figure 24.

## External data and code used in Section 3.13

- `h382_fast.csv`: UHSLC station 382 (Subic Bay), full hourly fast-delivery record (https://uhslc.soest.hawaii.edu/data/csv/fast/hourly/h382.csv). Cite Caldwell et al. (2015).
- COAST-RP (Dullaart et al., 2021): download `COAST-RP.nc` and `COAST-RP_TC.nc` from https://doi.org/10.4121/13392314 into `coastrp/` before running `coastrp.py`.
- PAGASA storm surge warnings: `pagasa_parse.py` downloads the public archive into `pagasa_pdf/` on its first run.
- LISFLOOD-FP 8.1 (GPL-2.0, https://doi.org/10.5281/zenodo.6912932) is not included. Build it with CMake (NetCDF optional), then in `lf/rain` and in `lf/s2.5` run `mkdir out && lisflood campus.par`. Note that its weir reader puts a `W` linkage on the face east of the named cell and an `N` linkage on the face south of it; `lfsetup.py` writes the weirs accordingly.

## External data used in Section 3.14

`fetch.py` downloads everything into `hazard/`; the rain and wave files are already included.

- `hazard/power_YYYY.json`: NASA POWER hourly PRECTOTCORR (MERRA-2 bias-corrected precipitation) at 15.77° N, 119.91° E, 2007–2025.
- `hazard/era5w_16.0_119.5.json`, `hazard/era5w_15.5_119.5.json`: ERA5 waves (significant height, mean and peak period, direction) from the Open-Meteo marine archive with `models=era5_ocean`. The default Open-Meteo marine model has no waves before 2021; `era5_ocean` covers the whole period on a 0.5° grid.
- `hazard/ibtracs/wp.csv`: IBTrACS v04r01, western North Pacific (115 MB, not included; `fetch.py` downloads it).
- `hazard/ne_coast10.geojson`: Natural Earth 1:10m coastline, used only to measure the shore-normal (273°).

Run order: `fetch.py`, `joint_data.py` (needs `out/subic_long.pkl` from `subic_long.py`), `twl.py`, `joint_stats.py`, `storms.py`, `risk_design.py`, `twl_extra.py` (needs `out/subic_long.pkl`), `jointfig.py`. For Proposition 6: `probe_rain.py`, `canteen_law.py`, `jobC.py`, `canteenfig.py`. Extra Python packages: `pyvinecopulib` (copulas) and `SALib` (Sobol indices).

## Status of the results

Rain-only flow is validated against the flume. The sea side is verified (exact solutions, algebraic balance, an independent solver) and consistent with official PAGASA surge warnings, but it has not been checked against measured sea levels at the campus. Surge thresholds and hazard maps are planning estimates, not triggers for safety decisions.

## Licence and citation

Code under the MIT licence (see `LICENSE`). Data files keep the terms of their sources (UHSLC data: cite the University of Hawaii Sea Level Center). Please cite the archived release, https://doi.org/10.5281/zenodo.25483148 (see CITATION.cff).

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code (Jupyter notebooks + helper `.py` modules) for the FutureFlood project: linking UKCP18 convection-permitting
(5 km, hourly, RCP8.5, 12 ensemble members, 1990–2080) rainfall events to LISFLOOD-FP pluvial flood-model outputs across
GB catchments, adding soil, topography and land-cover descriptors, then analysing how flood response and its drivers
change between 1990–2020 and 2050–2080 (descriptive stats, regressions, random forests with SHAP).

There is no build, lint or test suite. Work is done by running notebooks on the HPC (conda env from `env.yml`:
`conda env create -f env.yml`). `.ipynb_checkpoints/` and `__pycache__/` are gitignored. Superseded notebooks are
archived under `Old/`, mirroring their original folder.

## Data flow (big picture)

Inputs live outside this repo, mostly owned by other users — treat them as read-only:
- Rainfall event CSVs: `/scratch/hydro4/users/la17355/FUTURE-FLOOD/UKCP_rainfall_events/fixed_threshold_30mm_with_volume/`
- Bias-corrected hourly rainfall cubes: `/scratch/hydro5/users/ld14116/SDM_bias_correction/Hourly/{ens}/`
- Soil moisture (mrso): `/scratch/hydro4/shared_data/climate_projections/UKCP18/UKCP_local/Soil_moisture/5km_regridded/`
- DEMs, soil texture, 30 m flood tifs: `/scratch/hydro4/users/la17355/FUTURE-FLOOD/Data/Model_builds/Pluvial/v4/` and `.../Results/Pluvial/v4/`

Outputs go to `../Data/` (i.e. `/scratch/hydro4/users/kv25483/FutureFlood/Data/`), not into this repo.

Stages:
1. **Prepare inputs**
   - `AggregatePluvialFloodResults/` — 30 m flood depth tifs → flooded area/volume on the 5 km UKCP grid
     (`Data/PluvialResults/5km_total/Catchment_X/`).
   - `ProcessSoilData/CreateStaticSoilParameters` — soil texture → Ks, porosity, Lu, FUmax (mirrors LISFLOOD-FP
     Green-Ampt initialisation) → `Data/SoilStaticVariables/`.
2. **Build event dataset** — `ProcessEvents/` numbered notebooks, run per catchment then joined. Shared settings in
   `ProcessEvents/config.py`; logic in `HelperFunctions.py` and `ProcessingFunctions.py`. All write under
   `Data/EventDetails_v4/`:
   1. `1.ProcessingCatchments` → `Catchment_X/{name}.pkl` (peak rain/flood cells, flood metrics, antecedent SM)
   2. `2.CreateDynamicSoilTings` → `Catchment_X/DynamicSoilTings.csv`
   3. `3.RecalculateTemporalLoading` → `Catchment_X/TemporalProfiles.csv` (metrics on dry-trimmed rainfall series)
   4. `4.JoinAllCatchmentResults` → `all_catchments.pkl`
   5. `5.AddTopography+LandCoverStats` → `all_catchments_with_topo.pkl`
   6. `6.ClusterAnalysis` → 5 km landscape clusters (`5km_cluster.pkl`; save line is commented out, reloads if present)
   7. `7.AddClusters` → add-on table `event_clusters.pkl`
   8. `8.BuildFinalTable` → **`all_catchments_final.pkl`** (the table analysis should read)
   - Add-on pattern: steps after 5 save only `['catchment_num', 'ens', 'event_num']` + their new columns; step 8 merges
     every file in its `ADD_ONS` list onto `all_catchments_with_topo.pkl` (one-to-one, asserts no rows gained/lost).
     New derived variables should follow this pattern rather than writing another full copy of the table.
   - `process.py` / `createdynamic.py` are script versions of steps 1 / 2 for batch runs.
   - Full step table: `ProcessEvents/readme.md`.
3. **Analyse** — `AnalyseResults/` notebooks. Many still read older tables (`all_catchments_with_topo_andclusters.pkl`,
   or `all_catchments_with_topo_and_temporal.pkl`, which no longer exists and used old column names `d50_n`,
   `mean_sm_2_before_event` — superseded by `d50` from step 3 and `rainpeak_sm_day_before_onset` from step 1, which are
   not necessarily numerically identical). `RandomForest/` is a numbered
   workflow (fit all vars → feature selection → tuning/evaluation with SHAP & permutation importance → final model saved
   to `Data/Models/`), with helpers in `PrepDataFunctions.py`, `ModellingFunctions.py`, `ModelEvaluationFunctions.py`.

`Old/`, `CompareV4_V5/`, `CheckingStrangeResults/`, `ZeroFloodPixelInvestigations/`, `ProcessEvents/HighValuesCheck/`,
`X.*` notebooks and `*-Copy1` notebooks are exploratory, superseded or diagnostic.

## Conventions and gotchas

- Notebooks import sibling modules by plain name (`from HelperFunctions import ...`, `from config import ...`), so they
  must be run with the notebook's own folder as the working directory. Relative paths like `../../Data/` depend on it too.
- Version switches are string variables near the top of notebooks: `event_details_fp = 'EventDetails_v4'` (v5 exists)
  and `flood_5km_results_fp = "5km_total"`. Keep them consistent across steps.
- UKCP data uses a 360-day calendar (`cftime`) and hydrological years running 1 Dec–30 Nov; files are named
  `..._{yr-1}1201-{yr}1130_...`. Events in early December may need the previous year's file.
- Grids are OSGB (EPSG:27700). Rainfall/flood/soil 5 km arrays must align; code subsets to catchment bbox and keeps
  offsets so local indices map back to the full grid (`*_global` vs local columns).
- Catchments are CEH hydrometric areas (`HA_NUM`), looked up via `CATCHMENT_LOOKUP_DICT` in `config.py`.
- Flood thresholds are 10 cm and 30 cm; the common response variable is `10cm_area` or the derived
  `prop_floodable_area_flooded`.
- Processing loops skip catchments/ensemble members whose output file already exists (resumable); delete partial output
  to force a rerun.
- Style: notebooks with banner-comment sections, functions pulled into sibling `.py` modules. Match that style when
  editing; don't convert notebooks into packages unless asked.
- Write compact code that uses as few lines as is reasonable, rather than the usual vertically spread-out style:
  - keep function calls, arguments, lists and dicts on one line where they fit, instead of one item per line;
  - put short related statements on one line (e.g. `a, b = x[0], x[1]`; `if cond: continue`);
  - avoid blank lines inside functions and multi-line docstrings for simple helpers;
  - prefer a one-line comprehension over a short loop that just builds a list.
  Readability still comes first: don't cram long logic onto one line just to save lines.

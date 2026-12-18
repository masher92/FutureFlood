# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code (Jupyter notebooks + helper `.py` modules) for the FutureFlood project: linking UKCP18 convection-permitting
(5 km, hourly, RCP8.5, 12 ensemble members, 1990–2080) rainfall events to LISFLOOD-FP pluvial flood-model outputs across
GB catchments, adding soil, topography and land-cover descriptors, then analysing how flood response and its drivers
change between 1990–2020 and 2050–2080 (descriptive stats, regressions, random forests with SHAP).

There is no build or lint step. `python check_notebooks.py [folders or notebooks]` (in the conda env, from `Scripts/`) runs the
analysis notebooks in memory with quick settings and lists any that fail; run it after changing shared code. Work is done by running notebooks on the HPC (conda env from `env.yml`:
`conda env create -f env.yml`). `.ipynb_checkpoints/` and `__pycache__/` are gitignored. Superseded notebooks are
archived under `Old/`, mirroring their original folder.

## Data flow (big picture)

**All paths and settings live in `2_ProcessEvents/config.py`** — never hard-code a path in a notebook; import it from
config instead (add a new name there if needed). Inputs (`RAINFALL_CSV_DIR`, `RAIN_CUBE_ROOT`, `SM_ROOT`, `DEM_DIR`,
`SOIL_TEXTURE_DIR`, `FLOOD_TIFS_DIR`, `REGIONS_SHP`, …) live outside this repo, mostly owned by other users — treat them
as read-only. Outputs go under `DATA_DIR` (`/scratch/hydro4/users/kv25483/FutureFlood/Data/`), not into this repo.

Stages:
1. **Prepare inputs**
   - `1a_AggregateFloodResults/` — 30 m flood depth tifs → flooded area/volume on the 5 km UKCP grid
     (`Data/PluvialResults/5km_total/Catchment_X/`).
   - `1b_ProcessSoilData/CreateStaticSoilParameters` — soil texture → Ks, porosity, Lu, FUmax (mirrors LISFLOOD-FP
     Green-Ampt initialisation) → `Data/SoilStaticVariables/`.
2. **Build event dataset** — `2_ProcessEvents/` numbered notebooks, run per catchment then joined. Shared settings in
   `2_ProcessEvents/config.py`; logic in `HelperFunctions.py` and `ProcessingFunctions.py`. All write under
   `Data/EventDetails_v4/`:
   1. `1.ProcessingCatchments` → `Catchment_X/{name}.pkl` (peak rain/flood cells, flood metrics, antecedent SM)
   2. `2.CreateDynamicSoilTings` → `Catchment_X/DynamicSoilTings.csv`
   3. `3.RecalculateTemporalLoading` → `Catchment_X/TemporalProfiles.csv` (metrics on dry-trimmed rainfall series)
   4. `4.JoinAllCatchmentResults` → `all_catchments.pkl`
   5. `5.AddTopography+LandCoverStats` → `all_catchments_with_topo.pkl`
   6. `6.ClusterAnalysis` → 5 km landscape clusters from mean slope and FUmax (`5km_cluster.pkl`, saved only when `SAVE_CLUSTERS = True`; the clusters before Dec 2026 used four variables and are kept as `*_4var.pkl`, so old cluster numbers don't match)
   7. `7.AddClusters` → add-on table `event_clusters.pkl` with every clustering (`cluster_4` … `cluster_7`); the analysis uses the one named by
      `CLUSTER_COL` in `config.py` (default `cluster_5` since 18 Dec 2026, before that `cluster_7`; `FF_CLUSTER_COL=cluster_7` for one run), so never write a cluster column name in a notebook
   7b. `7b.FlagBiasCorrectionArtefacts` → add-on table `event_bc_artefacts.pkl` (`bc_artefact`, `bc_max_ratio`): events with a bad day in the
       bias-corrected daily rainfall at their peak cell (logic in `BiasCorrectionFunctions.py`; the daily scan is saved in `BC_CHECK_DIR`;
       see `Diagnostics/BiasCorrectionArtefacts`). `load_events()` drops them when `DROP_BC_ARTEFACTS = True` in `shared/load.py` (the default since Dec 2026; saved model results then end in `DATA_TAG` = `_noBC`; `Diagnostics/EffectOfBCArtefacts` compares the results with and without them; `FF_DROP_BC_ARTEFACTS=0` keeps them for one run, and `run_all_results.py [--with-bc-artefacts]` runs every analysis notebook without or with them and saves the executed notebooks and figures in `BC_RESULTS_DIR`, to compare the two sets; it skips the tuning, so both sets use the same tuned parameters)
   8. `8.BuildFinalTable` → **`all_catchments_final.pkl`** (the table analysis should read)
   - Add-on pattern: steps after 5 save only `['catchment_num', 'ens', 'event_num']` + their new columns; step 8 merges
     every file in its `ADD_ONS` list onto `all_catchments_with_topo.pkl` (one-to-one, asserts no rows gained/lost).
     New derived variables should follow this pattern rather than writing another full copy of the table.
   - The logic of step 1 is in `ProcessingFunctions.process_catchment`, of step 2 in `SoilStateFunctions.process_catchment_soil`, of step 5 in `TopographyFunctions.catchment_cell_stats`, and of
     the flood aggregation in `1a_AggregateFloodResults/AggregationFunctions.aggregate_catchment`. The notebooks and the batch
     scripts (`process.py`, `createdynamic.py`, `Aggregate_pluvial_results_to_5km.py`, which take catchment numbers as arguments) only
     call these functions: change the logic there, never in a notebook or script copy.
   - Full step table: `2_ProcessEvents/readme.md`.
3. **Analyse** — `3_AnalyseResults/` is grouped by research question (`3_AnalyseResults/README.md` lists each notebook, its question and
   main settings): `0_Methods/` (`MethodsFigure`: Figure 1 of the paper; the driver-group colours are `DRIVER_COLOURS` in `shared/plotting.py`, use them in every paper figure), `1_DriverChanges/` (`DriverTrends`: trends of any `VARIABLES` over GB, per `BY` group and on maps; `SoilMoistureAllDays`: soil moisture
   on every day by Ks class, from the daily grids, cached in `Data/SoilInfo/`; seasonality), `2_FloodResponse/` (`FloodResponseCurves`: flooding per intensity
   bin for any grouping, set by `LINES` / `PANELS` from `GROUPS` in `shared/load.py`, and trends across the periods;
   `StormTimingEffect`: the timing question without the model, for all events or for each group of `BY` (e.g. cluster); `RainfallFloodCoupling`: rainfall–flood correlation per place,
   at the `SCALE` set, its change between the epochs, and the critical rainfall duration), `3_FutureRisk/` (`FutureFloodRiskSpatialVariation`: change maps;
   `FutureRiskByGroup`: frequency, intensity, exceedance and flood burden per cluster, region, city or ITL2 region, set by `BY`), `4_RandomForest/` and `Diagnostics/` (checks and one-off investigations). Notebooks read
   `FINAL_TABLE` from config. Old column names `d50_n` etc. and
   `mean_sm_2_before_event` were replaced by `d50` etc. (step 3) and `rainpeak_sm_day_before_onset` (step 1); these are
   not necessarily numerically identical. Likewise `max_precip`, `x_coord`/`y_coord` and `10cm_area` are now
   `rainpeak_peak_value`, `rainpeak_x_coord`/`rainpeak_y_coord` and `rainpeak_10cm_area` (identical values). The old
   names survive only in archived notebooks that read the old tables. `4_RandomForest/` is a numbered
   workflow: 1 random forest or linear regression (a legacy early check) → 2 select predictors (by cross-validated R², not SHAP) → 3 tune → 4 evaluate and
   explain (score, SHAP, permutation importance; report the cross-validated section 5) → 4b does the response to rainfall differ
   between clusters (response curves of the fold models, a test of equal slopes; not SHAP importance per cluster, which the cluster
   definition biases) → 5 final model: train on
   1991–2020, save in `Data/Models/`, predict 2051–2080. `load_evaluation_data(fp, subset, epoch)` loads either epoch. Helpers: `ModelData.py` (loading, `SUBSETS`, `PREDICTOR_SETS`),
   `ModelSetup.py` (model settings, folds, saving slow results) and `ModelEvaluationFunctions.py` (SHAP, importance, predictor groups, plots) (notebooks elsewhere that use them add
   `sys.path.insert(1, '../4_RandomForest')`). Every modelling notebook loads through `load_evaluation_data` and has
   settings at the top: `SUBSET` and `PREDICTORS` (options in `SUBSETS` and `PREDICTOR_SETS`: add a new subset or
   predictor set there rather than copying a notebook), `MODEL_SETTINGS` and `CV`. Make models with
   `make_rf(MODEL_SETTINGS, PREDICTORS)` / `rf_params(...)`: "tuned" reads the parameters notebook 3 saves for that predictor set (`TUNED_PARAMS_FP`, one file per set: the deep trees tuned for `full` overfit with the two `rainfall` predictors, so always pass the set),
   "fast" uses `FAST_RF_PARAMS`. Make folds with `cv_folds(df, CV)` → `(cv, groups)` and pass both (`groups=groups`);
   hold-out splits use `holdout_split(df, CV)`. `CV = "block"` (50 km squares) is the default, because nearby events
   are similar and random folds overstate R² for new places. Notebook 3 tunes on training events only and scores on a
   held-out test set. The model output paths (`MODEL_DIR`, `TUNED_PARAMS_FP`, `EVAL_DIR`, `EVAL_CACHE_DIR`) are in `config.py`, like every other path.
   Shared analysis code lives in `3_AnalyseResults/shared/` (reach it with `sys.path.insert(1, '../shared')`):
   `load.py` (`load_events()` plus the standard epochs, periods, bins and their `*_LABELS`, and seasons: define these
   there, not per notebook; `bin_labels(edges)` labels any custom bins the same way), `spatial.py` (`add_geometries`,
   `REGION_ORDER`, `add_places` for cities / ITL2 regions, `group_area_km2`), `plotting.py` and `stats.py`. Maps of change between the epochs use `spatial.area_stats` (one `scale`: `"block"`,
   `"region"` or `"catchment"`; `per="member"` or `"total"` events/yr) with `plotting.change_maps`/`section_figure`
   (`grid=spatial.block_grid(...)` for blocks, `shapes=spatial.area_shapes(scale)` for polygons). Offer a new
   variant as a setting or option, not as a copy of a notebook: `FutureFloodRiskSpatialVariation` switches scale with
   `SCALE`. `3_AnalyseResults/FIGURES.md` records which notebook, section and settings make each figure used in a
   presentation or paper: add a line when a figure is used. Paper figures: a notebook with `SAVE_PAPER_FIGS = True` saves them with `save_paper_figure(name)` into the Overleaf
   clone (`PAPER_FIG_DIR`); `Scripts/push_paper_figures.sh` sends them to Overleaf (the table is in `FIGURES.md`).
   `prep_for_modelling` (in `ModelData.py`) wraps `load_events`. Every analysis notebook loads through these; some deliberately use their own coarser bins or periods.

`Old/` holds superseded and one-off notebooks, mirroring their original folders; `3_AnalyseResults/Diagnostics/` holds checks.
`1b_ProcessSoilData/` has the soil-parameter notebook and its module `SoilFunctions.py`. The Ks maps (`PlotHCSpatially`) and the
saturation check (`CheckSaturationAboveOne`) need the final table, so they are in `3_AnalyseResults/Diagnostics/`. Presentations are in `Presentations/`.
The top folders are numbered in the order they run (1a and 1b are independent); keep new pipeline work in the folder of its stage.

## Communication

- Write every answer to the user in ASD-STE100 Simplified Technical English: short sentences (procedures 20 words
  maximum, descriptions 25), active voice, one instruction per sentence, imperative verbs for procedures, simple
  approved words with one meaning each, and one topic per paragraph. Technical names (functions, files, variables)
  stay as they are.

## Conventions and gotchas

- Notebooks import sibling modules by plain name and reach config with `sys.path.insert(1, '../2_ProcessEvents')` (or
  `'../../2_ProcessEvents'` one folder deeper), so run them with the notebook's own folder as the working directory.
  Shared `.py` helpers that need config locate it from `__file__` instead, because they're imported from several folders.
- Version switches are `EVENT_DETAILS_VERSION` and `FLOOD_RESULTS_VERSION` at the top of `config.py`;
  `OUT_DIR`, `FLOOD_ROOT` and `FINAL_TABLE` follow from them. V5 (flood model rerun with the soil-moisture fix) exists only for
  catchments 23, 40 and 105, ensemble member 01; its step 1 output is in `V5_STEP1_DIR`, compared in `Diagnostics/CompareModelVersions`.
- UKCP data uses a 360-day calendar (`cftime`) and hydrological years running 1 Dec–30 Nov; files are named
  `..._{yr-1}1201-{yr}1130_...`. Events in early December may need the previous year's file.
- Grids are OSGB (EPSG:27700). Rainfall/flood/soil 5 km arrays must align; code subsets to catchment bbox and keeps
  offsets so local indices map back to the full grid (`*_global` vs local columns).
- Catchments are CEH hydrometric areas (`HA_NUM`), looked up via `CATCHMENT_LOOKUP_DICT` in `config.py`.
- Step 2 calculates soil saturation and Fu with two formulas, named by suffix: `_v4` (soil water / 1000 / porosity, the uncorrected
  formula of the V4 flood model inputs) and `_v5` (also divided by the 0.225 m layer depth, the corrected formula of the V5 reruns; often
  above 1, clipped). Old step 2 files call them `_old` / `_new`; `SOIL_FORMULA_RENAMES` in `config.py` renames them in step 8 and
  `load_events()`. To explain V4 floods, use `_v4` columns or the raw `rainpeak_sm_day_before_onset`; never mix the two formulas. The paper uses the V4
  flood results (decided Dec 2026); V5 is only a sensitivity test.
- Flood thresholds are 10 cm and 30 cm; the common response variable is `rainpeak_10cm_area` or the derived
  `prop_floodable_area_flooded`. `rainpeak_*` columns describe the cell with the event's peak rainfall; `floodpeak_*`
  columns describe the cell with the most flooding — an alternative framing not used at present, kept in case.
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
- Loops are the exception to one-line statements: always put the body of a `for` or `while` loop on its own indented
  line(s) below the loop header, even when it is one short statement (write `for x in xs:` then the body indented on
  the next line, never `for x in xs: body`). A comprehension is still fine where it replaces a loop that only builds a list.
- Comments are the exception to compactness: write them for readability, spaced out and formatted.
  - Put a comment on its own line(s) above the code it explains, not at the end of a code line (short end-of-line notes on
    settings, such as units or allowed options, are fine).
  - Leave a blank line before each comment block, so that the code divides into readable steps.
  - Write full sentences. Explain why, and what the step does, not only what one line does.
  - Mark sections with banner comments, e.g.
    ```python
    # ----------------------------------------------------------------
    # Fit the final model on all baseline events
    # ----------------------------------------------------------------
    ```
  - Docstrings of non-trivial functions can use several lines: what the function does, its arguments and what it returns.
  - In notebooks, use markdown cells (headings, bullet lists) for longer explanations.

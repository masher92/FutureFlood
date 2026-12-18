# 3_AnalyseResults: which notebook answers which question

All notebooks read the final event table (`FINAL_TABLE` in `2_ProcessEvents/config.py`) through `load_events()` in `shared/load.py`.
Each notebook has a **Settings** cell at the top: change a setting there, not a copy of the notebook.
`FIGURES.md` lists the figures used in presentations and papers, with the notebook, section and settings of each.

## 0_Methods: figures that explain the method

| Notebook | Question | Main settings |
|---|---|---|
| `MethodsFigure` | Figure 1 of the paper: the workflow from the event drivers to the research questions, one example event (rainfall with D50, 30 m flood map) and the landscape clusters | `EVENT`, `WINDOW` |

## 1_DriverChanges: how do the rainfall events and their conditions change?

| Notebook | Question | Main settings |
|---|---|---|
| `DriverTrends` | How do rainfall, temporal loading, soil and flooding variables change from 1991 to 2080: over GB, per group, and on maps? | `VARIABLES`, `BY`, `MIN_LENGTH` / `MAX_LENGTH`, `MAP_SCALE`, `MAP_VARS` |
| `SoilMoistureAllDays` | How does the soil moisture change on all days (not only before events), for each Ks class: seasonal cycle, trends and change between the epochs? | `CLASS_EDGES`, `RECOMPUTE` |
| `ChangesInSeasonality` | In which months do the events occur, and does this change? | — |

## 2_FloodResponse: how does flooding respond to the rainfall?

| Notebook | Question | Main settings |
|---|---|---|
| `FloodResponseCurves` | How does flooding increase with rainfall intensity, for each group (period, cluster, region, season, …), and does this change over time? Section 1b: how much more intense storms flood than less intense storms with the same total rain and duration (Q3; the same method as the timing effect in `StormTimingEffect`). | `OUTCOME`, `LINES`, `PANELS`, `X` (`"loading_bin"`: D50 on the x-axis), `TIMING_EVENTS` |
| `RainfallFloodCoupling` | How closely does flooding follow the rainfall in each place, does this change (section 2b: with the same rainfall distribution in both epochs), and which rainfall duration does it follow most closely? | `SCALE`, `RAIN`, `METRIC`, `FLOODED_ONLY`, `COMPARE_EPOCHS`, `MATCH_BIN` |
| `StormTimingEffect` | Do storms that peak late flood more than storms with the same rainfall that peak early, and does this differ between landscapes? Section 1: the paper figure (early, middle and late storms per intensity bin, a pre-wetted example pair) and the split of the late storms by the rain before their peak; section 2: the same test within short, middle and long storms. Section 3f: which landscape properties change the timing effect | `TIMING`, `TIMING_CLASSES` (early/middle/late by equal width or equal count), `FIG_BINS` (other classes in Fig. 7b, e.g. D50 0–20, 20–40 … %), `CURVE_MIN_N` (events per point of Fig. 7b), `BY`, `UNIMODAL_ONLY`, `MIN_LENGTH`, `STEP`, `MODIFIERS` |

## 3_FutureRisk: where and how much does flood risk change?

| Notebook | Question | Main settings |
|---|---|---|
| `FutureFloodRiskSpatialVariation` | Maps of the change in extreme-rainfall and severe-flood frequency, and where rainfall and flooding increase together or separately | `SCALE`, `PER`, `PER_AREA`, `SHOW_PCT`, `SHORT_EVENTS_ONLY` |
| `FutureRiskByGroup` | For each cluster, region, city or ITL2 region: how do event frequency, intensity distribution, exceedance and flood burden change, and what share of the total increase in events and in severe flood events falls in each group (4b)? | `BY`, `RAIN`, `OUTCOME`, `SEVERE`, `EXCEED_VARS`, `SPLIT_BY_LENGTH` |

## 4_RandomForest: what drives the flooding? (run in order)

| Notebook | Step |
|---|---|
| `1. CompareModels` | Legacy early check: random forest or linear regression? (`PRESENTATION = True` gives the slide 16–18 figure) |
| `2. SelectPredictors` | Which groups of predictors matter? Add groups in stages, and remove one group at a time (cross-validated R², random forest and linear regression) |
| `3. TuneModel` | Tune the random forest on training events; saves the tuned settings |
| `4. EvaluateAndExplain` | Score, compare predictor sets (3b), SHAP and permutation importance. **Report section 5** (cross-validated) |
| `4b. EvaluateAndExplainByCluster` | Does flooding respond differently to rainfall in different clusters? R² per cluster, model response curves per cluster (main result), a test of equal intensity slopes, which properties change the slope (3b), and storm timing with the model (section 4) |
| `5. FinalModel_PredictFuture` | Train on 1991–2020, save the model, predict 2051–2080; where the model misses the future flooding (5, `SCALE`: blocks or catchments); which driver groups make the flooding per event change (6, SHAP; `SHAP_SAMPLE`, `SHAP_JOBS`, `DRIVER_GROUPS`) |

Settings in every modelling notebook: `SUBSET`, `PREDICTORS`, `MODEL_SETTINGS` (`"tuned"` / `"fast"`), `CV` (`"block"` by default).

## Diagnostics: checks and one-off investigations

Each Diagnostics notebook starts with a **Findings** box: the main results of its last run, and where they are used.

| Notebook | What it checks |
|---|---|
| `ZeroFloodCells` | Cells where heavy rain often gives no flooding |
| `BiasCorrectionArtefacts` | Where the unrealistic hourly rainfall peaks come from: the bias correction of the daily rainfall, not the split into hours (for the people who made the data) |
| `EffectOfBCArtefacts` | How much do the main results change without the events that step 7b marks (`DROP_BC_ARTEFACTS`)? Frequency, intensity, flooding, per cluster and region, response curves, random forest R² |
| `CheckModalityClassification` | The classification of storms into one, two or more peaks (by eye, on example events) |
| `CompareTemporalLoadingMetrics` | How D50, peak position and % of rain before the peak relate |
| `TestSpatialExtentVariables` | Whether storm-footprint predictors improve the random forest |
| `TestingDifferentKindsofEvents` | Gaps between events, event classes and their trends |
| `CompareModelVersions` | Flood model V4 against V5 (soil-moisture fix) for the 3 rerun catchments: change in flooding, its relation to soil wetness, and the rainfall–flood relationship in each version |
| `PlotHCSpatially` | Maps of Ks: the 5 km means, classes (`CLASS_EDGES`) and the mean for each region |
| `CheckSaturationAboveOne` | Open question: why the corrected (`_v5`) soil saturation is often above 1, and the layer depth that would avoid it (see `2_ProcessEvents/readme.md`) |

## shared/

| Module | Contents |
|---|---|
| `load.py` | `load_events()`, the epochs, periods, bins, seasons and `GROUPS` |
| `spatial.py` | Regions, catchments, blocks, cities and ITL2 regions; `area_stats`, `add_unit`, `add_places`, `group_area_km2` |
| `stats.py` | Trends, flood curves, coupling, cross-validated R², `group_slopes` (one slope per group, test of equal slopes), `slope_modifiers` (properties that change a slope) |
| `plotting.py` | Maps (`area_map`, `change_maps`, `class_map`), flood curves, exceedance curves, `CLUSTER_COLOURS` |

Superseded notebooks are in `Old/3_AnalyseResults/`, in the same folder structure.
The maps of hydraulic conductivity and its classes are in `Diagnostics/PlotHCSpatially`. Soil moisture before events, by conductivity
class: `DriverTrends` with `BY = "hc"`; on all days: `SoilMoistureAllDays`.

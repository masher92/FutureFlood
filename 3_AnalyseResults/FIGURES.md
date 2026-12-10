# Figure index

Where each important figure comes from. Find the figure here, open the notebook at the section given, and set the settings.
Add a line when a figure goes into a paper or a presentation.

## Presentation: `S05_05_Asher_DecouplingRainfall.pptx` (in `Scripts/Presentations/`)

| Slides | Figure | Notebook → section | Settings / notes |
|---|---|---|---|
| 2, 24 | Change in extreme-rainfall frequency and severe-flood frequency, catchment maps (change panels) | `3_FutureRisk/FutureFloodRiskSpatialVariation` → "Change maps" | `SCALE = "catchment"`, `PER = "total"`, `MEAN_SEVERE_ONLY = True`. The slides add the 12 members together: one member is 1/12 of these values. The slides used the old epochs (start years), so the values now differ by a few percent. Original: `Old/3_AnalyseResults/3_FutureRisk/FutureFloodRiskSpatialVariation-Copy1` |
| 16–18 | Predicted vs observed flooding: rainfall only (R² 0.16) and all variables (R² 0.79) | `4_RandomForest/1. CompareModels` → "Observed against predicted flooding" | `PRESENTATION = True`; `PREDICTORS = "rainfall"`, then `"core"`; `MODEL_SETTINGS = "fast"`, `CV = "random"` (the slides used random folds). `4. EvaluateAndExplain` → "3b. Compare predictor sets" gives all scores in one run. Original: `Old/3_AnalyseResults/4_RandomForest/1. Fit_RF_AllVars-Copy1` |
| 19–20 | Mean SHAP bars, coloured as landscape / rainfall magnitude / other rainfall | `4_RandomForest/4. EvaluateAndExplain` → "4.d" (one split, as on the slides). Report section 5 (cross-validated) instead | The slides used a predictor list with `rainfall_before_peak_pct` (R² 0.79). The `"full"` set in `PREDICTOR_SETS` differs (R² 0.82) |
| 22–23 | Map of the 7 landscape clusters | `2_ProcessEvents/6.ClusterAnalysis` → "Run the analysis with the optimal number of clusters" → "Plot" | `cluster_7`. The slides show the old four-variable clusters (`5km_cluster_4var.pkl`); the notebook now makes the slope and FUmax clusters |
| 23 | Mean flooded area against peak intensity, one line per cluster | `2_FloodResponse/FloodResponseCurves` | `LINES = "cluster"`, `PANELS = None`. The slide was drawn by `AnalyseResultsByCluster` (now in `Old/3_AnalyseResults/3_FutureRisk/`). The slide labels the top bin "100+"; the correct label is "70+" |
| 25 | Future work: effect of storm timing in each landscape | `2_FloodResponse/StormTimingEffect` → "3b. The timing effect in each group" and "4b. Matched pairs in each group"; `4_RandomForest/4b. EvaluateAndExplainByCluster` → "4. Does storm timing matter…" | `BY = "cluster"`, `TIMING = "d50"`, `MIN_LENGTH = 6`, `UNIMODAL_ONLY = True` (the defaults). Candidate paper figure: "3d. Do the groups respond differently to timing?" (absolute and relative slope per cluster); "3c. Flooding left after the rainfall" shows the shape (supplement). Short events only: `MAX_LENGTH = 20`. Work in progress |

## Spatial change maps: one notebook, three scales

`3_FutureRisk/FutureFloodRiskSpatialVariation` draws the epoch-change maps at every scale. Change `SCALE` in its Settings cell:

| `SCALE` | Spatial unit | Earlier versions (in git history) |
|---|---|---|
| `"block"` | Squares of `BLOCK` m (25 km and 30 km were used) | the main notebook before December 2026 |
| `"region"` | Met Office regions | the regional cells of the same notebook (`PER_AREA = True`; short events: `SHORT_EVENTS_ONLY = True`) |
| `"catchment"` | CEH catchments (`HA_NUM`) | `FutureFloodRiskSpatialVariation-Copy1` (now in `Old/`) |

`PER` sets the events-per-year unit: `"member"` (one ensemble member, the default) or `"total"` (all 12 members added together).
`PER_AREA = True` gives events per year per 1000 km², for units of different sizes. `SHOW_PCT = True` adds the % change column.
The same notebook also draws the relationship map (where rainfall and flooding increase together or separately) at the chosen scale.

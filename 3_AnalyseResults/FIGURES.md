# Figure index

Where each important figure comes from. Find the figure here, open the notebook at the section given, and set the settings.
Add a line when a figure goes into a paper or a presentation.

## Paper (Overleaf)

The paper is on Overleaf. Its git clone is `PAPER_DIR` in `config.py` (`FutureFlood/Paper/overleaf/`), and the figures are in its `figures/` folder.
To update a figure:
1. Set the settings below and `SAVE_PAPER_FIGS = True` in the notebook, then run it. `save_paper_figure` (`shared/plotting.py`) writes the file.
2. From `Scripts/`, run `./push_paper_figures.sh`. It gets the latest text from Overleaf, then commits and pushes the changed figures.

The file name includes the settings that change the figure, so a run with other settings makes a new file and does not replace the paper figure.
`main.tex` includes a figure with `\includegraphics{figures/<name>}` (no extension).

| Paper figure (`\fig` box in `main.tex`) | File in `figures/` | Notebook → section | Settings |
|---|---|---|---|
| Figure 1: methods overview (workflow, example event, landscape clusters; design of Jiang et al. 2024, Fig. 1) | `methods_overview.pdf` | `0_Methods/MethodsFigure` | `EVENT` (example event), `WINDOW`. Driver colours: `DRIVER_COLOURS` in `shared/plotting.py` |
| Q1: change of the rainfall (a, b) and of the flooding (c, d), 2 × 2 (main text) | `change_maps_paper_catchment.png` | `3_FutureRisk/FutureFloodRiskSpatialVariation` → "Paper figure" | `SCALE = "catchment"` |
| Q1 option: absolute change of the extreme-rainfall events (a) and of the severe flood events (b), the slide 2 layout | `change_rain_flood_catchment_member_per_area.png` | `3_FutureRisk/FutureFloodRiskSpatialVariation` → "Presentation figure (slide 2)" | `SCALE = "catchment"`, `PER = "member"`, `PER_AREA = True`, `SAVE_PAPER_FIGS = True` |
| Q1: all change maps, both epochs and the change (supplement) | `change_maps_catchment_member_per_area.png` | `3_FutureRisk/FutureFloodRiskSpatialVariation` → "Change maps" | `SCALE = "catchment"`, `PER = "member"`, `PER_AREA = True`, `PAGE_SIZE = True` (drawn at the size of a page) |
| Q1 check: the same maps on equal 30 km blocks (supplement) | `change_maps_paper_block.png`, `change_maps_block_member.png` | `3_FutureRisk/FutureFloodRiskSpatialVariation` | `SCALE = "block"`, `BLOCK = 30_000`, `PER = "member"` |
| Q2: observed against predicted flooding, random forest with the rainfall magnitude only (a) and all predictors (b) | `observed_predicted_rainfall_full.png` | `4_RandomForest/1. CompareModels` → "Observed against predicted flooding" | `COMPARE = "predictors"`, `PREDICTORS = "full"`, `MODEL_SETTINGS = "tuned"` |
| Q2: cross-validated grouped SHAP and permutation importance | `importance_groups_cv_full.pdf` | `4_RandomForest/4. EvaluateAndExplain` → section 5 (the grouped plot) | `PREDICTORS = "full"`, `MODEL_SETTINGS = "tuned"` |
| Q3: map of the 7 landscape clusters | `cluster_map.pdf` | `2_ProcessEvents/6.ClusterAnalysis` → "Plot" | — |
| Q3: mean flooding per intensity bin for each cluster | `flood_response_cluster.pdf` | `2_FloodResponse/FloodResponseCurves` → "1. Flood response curves" | `LINES = "cluster"`, `PANELS = None`, `PANEL_HEIGHT = 3.7`, `FIG_WIDTH = 3.6`, `LEGEND_LOC = "upper left"`, `SHOW_TITLE = False` (the printed size) |
| Q3: model response curves per cluster: peak intensity, total rainfall, soil moisture and D50 | `model_response_by_cluster_full.pdf` | `4_RandomForest/4b. EvaluateAndExplainByCluster` → section 2 | `PREDICTORS = "full"`, `MODEL_SETTINGS = "tuned"`, `MOVE_TOGETHER_RHO = 0.6`, `CURVE_FIGURES` |
| Q3 supplement: high- against low-intensity storms with the same total rain and duration, per cluster | `intensity_effect_cluster.pdf` | `2_FloodResponse/FloodResponseCurves` → "1b" | `LINES = "cluster"`, `SAVE_PAPER_FIGS = True` |
| Q3 supplement: intensity slope per cluster (the regression test) | `intensity_slopes_full.pdf` | `4_RandomForest/4b. EvaluateAndExplainByCluster` → section 3 | `PREDICTORS = "full"`, `SAVE_PAPER_FIGS = True` |
| Q4: early, middle and late storms per peak-intensity bin, per cluster, with a pre-wetted example pair (cluster 1) | `timing_early_late_cluster_d50.pdf` | `2_FloodResponse/StormTimingEffect` → "1" | `BY = "cluster"`, `TIMING = "d50"`, `EXAMPLE_GROUP = 1`, `PREWET_SHARE = (10, 25)`, `SAVE_PAPER_FIGS = True` |
| Q4 supplement: timing effect within short, middle and long storms | `timing_by_duration_cluster_d50.pdf` | `2_FloodResponse/StormTimingEffect` → "2" | `BY = "cluster"`, `TIMING = "d50"`, `DURATION_CLASSES = 3`, `SAVE_PAPER_FIGS = True` |
| Q4 supplement: timing slope per cluster (the regression test) | `timing_slopes_cluster_d50.pdf` | `2_FloodResponse/StormTimingEffect` → "3d" | `BY = "cluster"`, `TIMING = "d50"` (the defaults) |
| Q4 supplement: flooding left after the rainfall against D50 | `timing_residuals_cluster_d50.pdf` | `2_FloodResponse/StormTimingEffect` → "3c" | as above |
| Q4 supplement: comparison of the timing metrics | `timing_metrics_cluster.pdf` | `2_FloodResponse/StormTimingEffect` → "3e" | as above |
| Q5: share of the events and change in the flooding per event in each cluster, and over GB split into the change within the clusters and the shift of the events | `flooding_per_event_by_cluster.pdf` | `4_RandomForest/5. FinalModel_PredictFuture` → "6b" | `PREDICTORS = "full"`, `MODEL_SETTINGS = "tuned"`, `SAVE_PAPER_FIGS = True` |
| Q5: share of each driver group in the change of the mean flooding per event (main text) | `shap_change_full.pdf` | `4_RandomForest/5. FinalModel_PredictFuture` → section 6 | `PREDICTORS = "full"`, `MODEL_SETTINGS = "tuned"`, `SHAP_SAMPLE = 10000` |
| Q5 check: observed − predicted future flooding per catchment, baseline model (supplement) | `future_residual_catchment.pdf` | `4_RandomForest/5. FinalModel_PredictFuture` → section 5 | `SCALE = "catchment"` |

## Presentation: `S05_05_Asher_DecouplingRainfall.pptx` (in `Scripts/Presentations/`)

| Slides | Figure | Notebook → section | Settings / notes |
|---|---|---|---|
| 2, 24 | Change in extreme-rainfall frequency and severe-flood frequency, catchment maps (change panels) | `3_FutureRisk/FutureFloodRiskSpatialVariation` → "Presentation figure (slide 2)" | `SCALE = "catchment"`, `PER = "total"` (as on the slides) or `"member"`, `SAVE_SLIDE_FIGS = True`: saves `slide2_change_rain_flood_{SCALE}_{PER}.png` into `SLIDE_FIG_DIR` (`Data/SlideFigures/`). The current slides still include the events of the bias-correction errors (false increase in the Western Isles and the NW Highlands); the new figure does not. Original: `Old/3_AnalyseResults/3_FutureRisk/FutureFloodRiskSpatialVariation-Copy1` |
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

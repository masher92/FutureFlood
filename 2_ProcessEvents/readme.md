# 2_ProcessEvents

Builds the main event dataset: one row per rainfall event (catchment × ensemble member × event), describing the
rainfall, the resulting pluvial flooding, and the soil / topographic / land-cover state of the peak cell.

Run the numbered notebooks in order, from inside this folder (they import `config.py`, `HelperFunctions.py`,
`ProcessingFunctions.py` and `ClusterFunctions.py` by plain name).

---

## Inputs

| Input | Location |
|---|---|
| Rainfall event CSVs (events over 30 mm threshold) | `/scratch/hydro4/users/la17355/FUTURE-FLOOD/UKCP_rainfall_events/fixed_threshold_30mm_with_volume/` |
| Bias-corrected hourly rainfall cubes | `/scratch/hydro5/users/ld14116/SDM_bias_correction/Hourly/{ens}/` |
| UKCP18 soil moisture (mrso, 5 km) | `/scratch/hydro4/shared_data/climate_projections/UKCP18/UKCP_local/Soil_moisture/5km_regridded/` |
| DEMs and soil texture (30 m) | `/scratch/hydro4/users/la17355/FUTURE-FLOOD/Data/Model_builds/Pluvial/v4/` |
| Flood results on 5 km grid | `Data/PluvialResults/5km_total/` (from `1a_AggregateFloodResults/`) |
| Static soil parameters | `Data/SoilStaticVariables/` (from `1b_ProcessSoilData/CreateStaticSoilParameters`) |
| Catchment polygons / lookup | set in `config.py` |

All paths and settings are in `config.py`, which every notebook in the repo imports. To switch the whole pipeline to
another version (e.g. v5), change `EVENT_DETAILS_VERSION` and `FLOOD_RESULTS_VERSION` at the top of it.

---

## Pipeline

All outputs are written under `Data/EventDetails_v4/`.

| Step | Notebook | What it does | Output |
|---|---|---|---|
| 1 | `1.ProcessingCatchments` | Per catchment/ensemble/event: peak rainfall cell and peak flood cell, distance between them, rainfall timing, flooded area/volume (10 cm, 30 cm), soil moisture the day before rain onset (`rainpeak_sm_day_before_onset`). Logic in `ProcessingFunctions.py`; batch script `process.py`. | `Catchment_X/{name}.pkl` |
| 2 | `2.CreateDynamicSoilTings` | Soil saturation and remaining infiltration capacity (Fu) at the peak cell, plus Ks, Lu, FUmax. Logic in `SoilStateFunctions.py`; batch script `createdynamic.py`. | `Catchment_X/DynamicSoilTings.csv` |
| 3 | `3.RecalculateTemporalLoading` | Temporal-profile metrics of the rainfall at the peak cell, after trimming dry hours from the start and end (D50, Gini, peak position, modality, max n-hour totals, peak share, loading index…). | `Catchment_X/TemporalProfiles.csv` |
| 4 | `4.JoinAllCatchmentResults` | Joins steps 1–3 for all catchments; adds `peak_cell_id`. | `all_catchments.pkl` |
| 5 | `5.AddTopography+LandCoverStats` | Slope, elevation, sinks, flow direction, urban/water fraction, proportion inside catchment, per peak cell. Logic in `TopographyFunctions.py`; the cell statistics are saved and loaded on later runs. | `all_catchments_with_topo.pkl`, `topo_and_landcover_stats_for_unique_cells.pkl` |
| 6 | `6.ClusterAnalysis` | k-means landscape clusters of 5 km cells (mean slope and FUmax, k = 7). Saves `5km_cluster.pkl` only when `SAVE_CLUSTERS = True`; then rerun steps 7 and 8. The old four-variable clusters are in `5km_cluster_4var.pkl`. | `5km_cluster.pkl` |
| 7 | `7.AddClusters` | Cluster label of each event's peak rainfall cell. Saves an add-on table only. | `event_clusters.pkl` |
| 7b | `7b.FlagBiasCorrectionArtefacts` | Marks events with a bad day in the bias-corrected daily rainfall at the peak cell (see `Diagnostics/BiasCorrectionArtefacts`). Logic in `BiasCorrectionFunctions.py`; the scan of each member is saved in `BC_CHECK_DIR` (batch: `scanbiascorrection.py`). Saves an add-on table only. | `event_bc_artefacts.pkl` |
| 8 | `8.BuildFinalTable` | Joins every add-on table onto `all_catchments_with_topo.pkl`, checking that no events are added or dropped. | **`all_catchments_final.pkl`** |

### Open question: soil saturation above 1 (step 2)

Step 2 calculates saturation = soil water / 1000 / 0.225 m / effective porosity. In 86% of events some 30 m pixels are above 1
(median 5% of a catchment's pixels). Step 2 clips these to 1, so `sat_at_peak_v5` and `fu_at_peak_v5` contain clipped values
(10.5% of events have `sat_at_peak_v5` = 1). It saves the size of the problem before clipping: `pct_over1_v5`, `sat_max_v5`, `sat_min_v5`.

The check is in `3_AnalyseResults/Diagnostics/CheckSaturationAboveOne`. First result: the values are already above 1 at 5 km, so the resampling
to 30 m is not the main cause. A deeper layer removes most of it (cells above 1 on an average day: 30% at 0.225 m, 3.5% at 0.3 m,
0.3% at 0.4 m). Either the UKCP layer is deeper than 0.225 m, or our porosity is lower than the UKCP model's soil properties in places.
Next: check the layer depth in the UKCP documentation. The V5 flood runs (catchments 23, 40, 105) use the same capped saturation. Not yet decided.

**`all_catchments_final.pkl` is the table the analysis notebooks should read.**

### Add-on tables

Steps after 5 save only the event identifiers (`catchment_num`, `ens`, `event_num`) plus their new columns, rather than
a full copy of the event table. Step 8 joins them. If one step changes, rerun just that step and step 8.

To add new variables: write a notebook that saves `['catchment_num', 'ens', 'event_num'] + new columns` to
`Data/EventDetails_v4/`, then add the file name to `ADD_ONS` in `8.BuildFinalTable`.

---

## Resuming

Steps 1 and 2 skip any catchment / ensemble member whose output file already exists, so they can be re-run after an
interruption. If a run stops part-way through a catchment, delete that catchment's partial output before re-running.

---

## Archived notebooks

One-off checks and trial versions of the steps are in `Old/2_ProcessEvents/`: `X.ProcessingCatchments-v5` (replaced by the version
switches in `config.py`), `X-ProcessingCatchents-FlippedOrder` (do the max-area and max-volume flood cells coincide?),
`X.CheckPlottingSoilVars` (plots of soil saturation), `FixingMessUp` (repair of the retired `_new_Nov.pkl` files) and
`HighValuesCheck/` (very high rainfall values; its 130 mm/hr limit is now `MAX_PLAUSIBLE_INTENSITY` in `load_events()`).

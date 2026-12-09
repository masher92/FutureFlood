# 1b_ProcessSoilData

| File | What it does |
|---|---|
| `CreateStaticSoilParameters` | Soil texture → Ks, porosity, effective depth (Lu) and FUmax at 30 m, then the 5 km means in `Data/SoilStaticVariables/` (mirrors the LISFLOOD-FP Green-Ampt set-up). Pipeline stage 1. |
| `SoilFunctions.py` | Helpers for it: `soil_parameters_30m` (the parameters of one catchment) and `aggregate_to_5km` |

The step 2 soil variables at each event (saturation, Fu) are calculated in `2_ProcessEvents/2.CreateDynamicSoilTings`.
The Ks maps (`PlotHCSpatially`) and the saturation check (`CheckSaturationAboveOne`) need the final event table, so they are in
`3_AnalyseResults/Diagnostics/`.
Soil moisture on all days, by Ks class: `3_AnalyseResults/1_DriverChanges/SoilMoistureAllDays`.
Archived soil notebooks (old Ks class plots, soil moisture by class over time, the 30 m soil-wetness pipeline): `Old/1b_ProcessSoilData/`.

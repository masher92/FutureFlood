# ProcessSoilData

| File | What it does |
|---|---|
| `CreateStaticSoilParameters` | Soil texture → Ks, porosity, effective depth (Lu) and FUmax at 30 m, then the 5 km means in `Data/SoilStaticVariables/` (mirrors the LISFLOOD-FP Green-Ampt set-up). Pipeline stage 1. |
| `SoilFunctions.py` | Helpers for it: `aggregate_to_5km`, `convert_to_netcdf` |
| `PlotHCSpatially` | Maps of Ks: the 5 km means, classes (`CLASS_EDGES`) and the mean for each region |
| `CheckSaturationAboveOne` | Open question: why the corrected (`_v5`) soil saturation is often above 1, and the layer depth that would avoid it. See `ProcessEvents/readme.md`. |

The step 2 soil variables at each event (saturation, Fu) are calculated in `ProcessEvents/2.CreateDynamicSoilTings`.
Soil moisture on all days, by Ks class: `AnalyseResults/1_DriverChanges/SoilMoistureAllDays`.
Archived soil notebooks (old Ks class plots, soil moisture by class over time, the 30 m soil-wetness pipeline): `Old/ProcessSoilData/`.

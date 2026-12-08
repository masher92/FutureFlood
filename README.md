# FutureFlood

Code for linking UKCP18 convection-permitting rainfall events (5 km, hourly, RCP8.5, 12 members, 1990–2080) to LISFLOOD-FP pluvial
flood-model results across GB catchments, and for analysing how flooding and its drivers change between 1991–2020 and 2051–2080.
Paths and settings are in `2_ProcessEvents/config.py`; data are written outside this repository, under `FutureFlood/Data/`.
Create the environment with `conda env create -f env.yml`.

## Stages, in order

| Folder | What it does | Details |
|---|---|---|
| `1a_AggregateFloodResults/` | 30 m flood depths → flooded area and volume on the 5 km grid | |
| `1b_ProcessSoilData/` | Soil texture → static soil parameters (Ks, porosity, Lu, FUmax) | `1b_ProcessSoilData/README.md` |
| `2_ProcessEvents/` | Numbered steps 1–8 that build the event table `all_catchments_final.pkl` | `2_ProcessEvents/readme.md` |
| `3_AnalyseResults/` | Analysis by research question: driver changes, flood response, future risk, random forest, diagnostics | `3_AnalyseResults/README.md`, `3_AnalyseResults/FIGURES.md` |

To check that the analysis notebooks still run (quick settings, nothing overwritten): `python check_notebooks.py`.

Other folders: `Presentations/` (slides), `Old/` (superseded and one-off notebooks, in the same folder structure).

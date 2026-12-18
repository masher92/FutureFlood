# ----------------------------------------------------------------
# Make the paper figures: run each notebook that draws one, with the paper settings and SAVE_PAPER_FIGS = True.
#
# Each notebook is run in memory from its own folder (the notebook file is not changed). The settings below replace the
# values in its Settings cell for this run only. The figures are saved by save_paper_figure (3_AnalyseResults/shared/plotting.py)
# into the figures/ folder of the Overleaf clone (PAPER_FIG_DIR in config.py). Send them to Overleaf with ./push_paper_figures.sh.
# Keep this list the same as the "Paper" table in 3_AnalyseResults/FIGURES.md.
#
# Usage, from Scripts/ in the conda environment (conda activate geo_env2):
#   python make_paper_figures.py                 every figure
#   python make_paper_figures.py maps clusters   only these runs (the names in RUNS)
#   python make_paper_figures.py --no-model      only the runs that do not need the tuned random forest
#
# The same figures with the events of the bias-correction errors kept: run_all_results.py --with-bc-artefacts.
# ----------------------------------------------------------------
import argparse, os, re, sys, time
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
A = "3_AnalyseResults/"

# Name of the run: (notebook, settings for the run, True if it needs the tuned random forest of 3. TuneModel)
RUNS = {
    "methods":        (A + "0_Methods/MethodsFigure.ipynb", {}, False),
    "maps":           (A + "3_FutureRisk/FutureFloodRiskSpatialVariation.ipynb", {"SCALE": '"catchment"', "PER": '"member"', "PER_AREA": "True", "PAGE_SIZE": "True"}, False),
    "maps_block":     (A + "3_FutureRisk/FutureFloodRiskSpatialVariation.ipynb", {"SCALE": '"block"', "BLOCK": "30_000", "PER": '"member"'}, False),
    "clusters":       ("2_ProcessEvents/6.ClusterAnalysis.ipynb", {"SAVE_CLUSTERS": "False"}, False),
    "response":       (A + "2_FloodResponse/FloodResponseCurves.ipynb", {"LINES": '"cluster"', "PANELS": "None", "PANEL_HEIGHT": "3.7", "FIG_WIDTH": "3.6", "LEGEND_LOC": '"upper left"', "SHOW_TITLE": "False"}, False),
    "response_d50":   (A + "2_FloodResponse/FloodResponseCurves.ipynb", {"LINES": '"cluster"', "PANELS": "None", "X": '"loading_bin"', "TIMING_EVENTS": "True", "PANEL_HEIGHT": "3.7",
                                                                        "FIG_WIDTH": "3.6", "LEGEND_LOC": '"upper left"', "SHOW_TITLE": "False"}, False),
    "timing":         (A + "2_FloodResponse/StormTimingEffect.ipynb", {"BY": '"cluster"', "TIMING": '"d50"', "TIMING_CLASSES": "[(0, 33.3), (33.3, 66.7), (66.7, 100)]", "FIG_BINS": "None"}, False),
    "observed":       (A + "4_RandomForest/1. CompareModels.ipynb", {"COMPARE": '"predictors"', "PREDICTORS": '"full"', "MODEL_SETTINGS": '"tuned"'}, True),
    "importance":     (A + "4_RandomForest/4. EvaluateAndExplain.ipynb", {"PREDICTORS": '"full"', "MODEL_SETTINGS": '"tuned"'}, True),
    "model_response": (A + "4_RandomForest/4b. EvaluateAndExplainByCluster.ipynb", {"PREDICTORS": '"full"', "MODEL_SETTINGS": '"tuned"'}, True),
    "future_change":  (A + "4_RandomForest/5. FinalModel_PredictFuture.ipynb", {"PREDICTORS": '"full"', "MODEL_SETTINGS": '"tuned"', "SHAP_SAMPLE": "10000",
                                                                               "SCALE": '"catchment"', "SAVE": "False"}, True)}


def run_notebook(path, settings, optional=(), timeout=None):
    """Run the notebook at path (relative to Scripts/) in memory, from its own folder, and return the executed notebook.

    settings: {name: value as code} that replace the values in the notebook for this run (the file is not changed); an
    end-of-line comment is kept. A setting in settings must be in the notebook; a setting in optional is replaced only if it is.
    No time limit by default: the cross-validated importance of notebook 4 takes more than 2 hours in one cell."""
    fp = os.path.join(HERE, path)
    nb = nbformat.read(fp, as_version=4)
    for setting, value in settings.items():
        pattern = re.compile(rf"^(\s*{setting}\s*=\s*)([^#\n]*?)(\s*#.*)?$", re.M)
        hits = [c for c in nb.cells if c.cell_type == "code" and pattern.search(c.source)]
        if not hits and setting not in optional: raise ValueError(f"no setting {setting} in {path}")
        for c in hits:
            c.source = pattern.sub(lambda m: m.group(1) + value + (m.group(3) or ""), c.source)
    NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(fp)}}).execute()
    return nb


def saved_figures(nb):
    """The paper figures that an executed notebook saved, from the message that save_paper_figure prints."""
    return [l.split(": ", 1)[1] for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])
            if o.output_type == "stream" for l in o.text.splitlines() if l.startswith("Saved paper figure: ")]


def run(name):
    """Run one notebook with its paper settings. Returns the paper figures it saved, or raises an error."""
    path, settings, _ = RUNS[name]
    return saved_figures(run_notebook(path, {**settings, "SAVE_PAPER_FIGS": "True"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="*", help=f"runs to do (default: all): {', '.join(RUNS)}")
    ap.add_argument("--no-model", action="store_true", help="only the runs that do not need the tuned random forest")
    a = ap.parse_args()
    names = [n for n in (a.names or RUNS) if not (a.no_model and RUNS[n][2])]
    failed = []
    for name in names:
        start = time.time()
        try:
            saved = run(name)
            print(f"OK   {name:15s} {time.time() - start:6.0f} s  " + ", ".join(os.path.basename(f) for f in saved), flush=True)
        except Exception as e:
            print(f"FAIL {name:15s} {time.time() - start:6.0f} s  {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
            failed.append(name)
    print("\nAll figures made. Send them with ./push_paper_figures.sh" if not failed else f"\nFailed: {', '.join(failed)}")
    sys.exit(1 if failed else 0)

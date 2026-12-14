# ----------------------------------------------------------------
# Run every analysis notebook and keep the complete results: the executed notebook (.ipynb and .html, with all its
# tables and figures) and the paper figures. Use it to compare the results without and with the events of the
# bias-correction errors (step 7b): run it once without and once with --with-bc-artefacts.
#
# The results go into BC_RESULTS_DIR (config.py), in noBC/ or withBC/:
#   notebooks/<folder>/<notebook>[ <run>].html and .ipynb     paper_figures/     slide_figures/
# The notebooks of the paper figures (RUNS in make_paper_figures.py) run with the paper settings; the others with the
# settings saved in the notebook. The notebook files and the Overleaf clone are never changed.
#
# Not run: 3. TuneModel (slow; both sets use the same tuned parameters, so that only the events differ), and the
# diagnostics of the bias-correction errors themselves (BiasCorrectionArtefacts, EffectOfBCArtefacts), which do not
# depend on the switch.
#
# The importance of notebook 4 explains a sample of SHAP_SAMPLE test events (the same in both sets), not all of them:
# this takes an hour or two instead of about a day. The paper figure of the importance uses all of them
# (make_paper_figures.py), so the importance figure here differs a little from the one in the paper.
#
# With --with-bc-artefacts the slow model results are computed again (RECOMPUTE = True; they are saved without the
# _noBC tag, so the two sets stay apart), and notebook 5 does not save its model (SAVE = False), so the final model in
# MODEL_DIR stays the one without the bad events.
#
# Usage, from Scripts/ in the conda environment (conda activate geo_env2):
#   python run_all_results.py                                  every notebook, without the bad events
#   python run_all_results.py --with-bc-artefacts              every notebook, with the bad events
#   python run_all_results.py --with-bc-artefacts importance   only these runs (names from --list)
#   python run_all_results.py --list                           the names of the runs
# ----------------------------------------------------------------
import argparse, glob, os, sys, time
import nbformat
from nbconvert import HTMLExporter
from make_paper_figures import HERE, RUNS, run_notebook, saved_figures

sys.path.insert(1, os.path.join(HERE, "2_ProcessEvents"))
from config import BC_RESULTS_DIR

SKIP = ["3. TuneModel", "BiasCorrectionArtefacts", "EffectOfBCArtefacts"]
SHAP_SAMPLE = 2000   # test events explained by the importance of notebook 4 in each test set (None: all, about a day)


def all_runs():
    """{name: (notebook path, settings)}: the paper runs, then every other analysis notebook with its own settings."""
    runs = {name: (path, settings) for name, (path, settings, _) in RUNS.items()}
    paper_notebooks = {path for path, _ in runs.values()}
    for path in sorted(glob.glob("3_AnalyseResults/*/*.ipynb", root_dir=HERE)):
        name = os.path.basename(path)[:-6]
        if path not in paper_notebooks and name not in SKIP: runs[name] = (path, {})
    return runs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="*", help="runs to do (default: all)")
    ap.add_argument("--with-bc-artefacts", action="store_true", help="keep the events of the bias-correction errors")
    ap.add_argument("--list", action="store_true", help="list the runs and stop")
    a = ap.parse_args()
    runs = all_runs()
    if a.list:
        for name, (path, settings) in runs.items():
            print(f"{name:40s} {path}  {settings or ''}")
        sys.exit(0)

    # ----------------------------------------------------------------
    # The kernels read these environment variables: shared/load.py keeps or drops the marked events, and config.py
    # saves the paper and slide figures into this set's folders instead of the Overleaf clone
    # ----------------------------------------------------------------
    out = BC_RESULTS_DIR + ("withBC/" if a.with_bc_artefacts else "noBC/")
    os.environ.update(FF_DROP_BC_ARTEFACTS="0" if a.with_bc_artefacts else "1", FF_PAPER_FIG_DIR=out + "paper_figures/", FF_SLIDE_FIG_DIR=out + "slide_figures/")
    for d in ["notebooks", "paper_figures", "slide_figures"]:
        os.makedirs(out + d, exist_ok=True)

    # Save every figure the notebook can save; with the bad events, compute the slow results again and keep the final model
    extra = {"SAVE_PAPER_FIGS": "True", "SAVE_SLIDE_FIGS": "True", "SHAP_SAMPLE": str(SHAP_SAMPLE)}
    if a.with_bc_artefacts: extra.update(RECOMPUTE="True", SAVE="False")

    # ----------------------------------------------------------------
    # Run each notebook and save it as .ipynb and .html
    # ----------------------------------------------------------------
    failed = []
    for name in a.names or runs:
        path, settings = runs[name]
        stem = os.path.join(out, "notebooks", os.path.dirname(path).split("/")[-1], os.path.basename(path)[:-6] + ("" if name == os.path.basename(path)[:-6] else f" ({name})"))
        os.makedirs(os.path.dirname(stem), exist_ok=True)
        start = time.time()
        try:
            nb = run_notebook(path, {**extra, **settings}, optional=extra)
            nbformat.write(nb, stem + ".ipynb")
            open(stem + ".html", "w").write(HTMLExporter().from_notebook_node(nb)[0])
            print(f"OK   {name:35s} {time.time() - start:7.0f} s  " + ", ".join(os.path.basename(f) for f in saved_figures(nb)), flush=True)
        except Exception as e:
            print(f"FAIL {name:35s} {time.time() - start:7.0f} s  {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
            failed.append(name)
    print(f"\nDone: {out}" if not failed else f"\nFailed: {', '.join(failed)}")
    sys.exit(1 if failed else 0)

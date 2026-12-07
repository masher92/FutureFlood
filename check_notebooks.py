# ----------------------------------------------------------------
# Check that the analysis notebooks still run from top to bottom.
#
# Each notebook is run in memory (the file is not changed) from its own folder, with quick settings: MODEL_SETTINGS = "fast",
# fewer tuning combinations, and no saving of models. Saved models and evaluation results go to a temporary folder (FF_MODEL_DIR),
# so the files in Data/Models/ are never overwritten. The pipeline notebooks (ProcessEvents, aggregation, soil parameters) are not
# run, because they write the data.
#
# Usage, from Scripts/ in the conda environment (conda activate geo_env2):
#   python check_notebooks.py                                    every analysis notebook
#   python check_notebooks.py AnalyseResults/2_FloodResponse     only the notebooks in these folders, or these files
#   python check_notebooks.py --timeout 900                      seconds allowed per notebook (default 1800)
# Exit code 1 if any notebook fails.
# ----------------------------------------------------------------
import argparse, glob, os, sys, tempfile, time
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = ["AnalyseResults/*/*.ipynb", "ProcessSoilData/*.ipynb"]
SKIP = {"CreateStaticSoilParameters.ipynb"}

# Quick settings: each (old, new) is replaced wherever it occurs in a notebook's code
QUICK = [('MODEL_SETTINGS = "tuned"', 'MODEL_SETTINGS = "fast"'), ("N_ITER = 40", "N_ITER = 3"), ("SAVE = True", "SAVE = False"),
         ('DATA_DIR + "Models/evaluation/"', 'MODEL_DIR + "evaluation/"')]


def notebooks(args):
    """The notebooks to check: the files or folders given, or every analysis notebook."""
    pats = [os.path.join(a, "*.ipynb") if os.path.isdir(os.path.join(HERE, a)) else a for a in args] or DEFAULT
    found = sorted({f for p in pats for f in glob.glob(os.path.join(HERE, p))})
    return [f for f in found if os.path.basename(f) not in SKIP and not os.path.basename(f).startswith("_")]


def check(fp, timeout):
    """Run one notebook with the quick settings. Returns (seconds, None) or (seconds, description of the first error)."""
    nb = nbformat.read(fp, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code":
            for old, new in QUICK: c.source = c.source.replace(old, new)
    start = time.time()
    try:
        NotebookClient(nb, timeout=timeout, kernel_name="python3", allow_errors=True, resources={"metadata": {"path": os.path.dirname(fp)}}).execute()
    except Exception as e:
        return time.time() - start, f"stopped: {type(e).__name__}: {str(e).splitlines()[0][:150]}"

    # The first cell with an error, and the first line of its code
    for k, c in enumerate(nb.cells):
        for o in c.get("outputs", []) if c.cell_type == "code" else []:
            if o.output_type == "error":
                first = c.source.strip().splitlines()[0][:80] if c.source.strip() else ""
                return time.time() - start, f"cell {k}: {o.ename}: {o.evalue.splitlines()[0][:150] if o.evalue else ''}  [{first}]"
    return time.time() - start, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", help="notebooks or folders, relative to Scripts/ (default: all analysis notebooks)")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds allowed per cell")
    a = ap.parse_args()
    os.environ["FF_MODEL_DIR"] = tempfile.mkdtemp(prefix="ff_check_models_") + "/"
    failed = []
    for fp in notebooks(a.paths):
        secs, err = check(fp, a.timeout)
        print(f"{'OK  ' if err is None else 'FAIL'} {os.path.relpath(fp, HERE):70s} {secs:6.0f} s" + ("" if err is None else f"\n     {err}"), flush=True)
        if err: failed.append(fp)
    print(f"\n{len(failed)} notebook(s) failed." if failed else "\nAll notebooks ran.")
    sys.exit(1 if failed else 0)

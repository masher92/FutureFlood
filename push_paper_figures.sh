#!/bin/bash
# ----------------------------------------------------------------
# Send the paper figures to Overleaf.
#
# The notebooks save the paper figures (save_paper_figure in 3_AnalyseResults/shared/plotting.py, with SAVE_PAPER_FIGS = True)
# into the figures/ folder of the clone of the Overleaf project (PAPER_DIR in 2_ProcessEvents/config.py). This script gets the
# latest text from Overleaf, then commits and pushes the changed figures. Only figures/ is sent: edits to the text stay on Overleaf.
#
# Usage (from Scripts/):  ./push_paper_figures.sh                 commit message names the Scripts commit
#                         ./push_paper_figures.sh "my message"    your own commit message
# ----------------------------------------------------------------
set -e
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
PAPER=/scratch/hydro4/users/kv25483/FutureFlood/Paper/overleaf
cd "$PAPER"

# Get the edits made on Overleaf first, so the push is not refused
git pull --rebase --autostash --quiet

# Commit only the figures folder, and only if a figure changed
mkdir -p figures
git add -A -- figures
if git diff --cached --quiet; then
    echo "No figure changed: nothing to push."
    exit 0
fi
git diff --cached --name-status
MESSAGE=${1:-"Figures from Scripts $(git -C "$SCRIPTS" rev-parse --short HEAD)$(git -C "$SCRIPTS" diff --quiet || echo ' (with uncommitted changes)')"}
git commit --quiet -m "$MESSAGE"
# If someone edited the paper on Overleaf since the pull, get the edit and try again
git push --quiet || { git pull --rebase --quiet && git push --quiet; }
echo "Pushed to Overleaf: $MESSAGE"

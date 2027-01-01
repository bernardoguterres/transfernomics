#!/usr/bin/env bash
# Convert notebook sources (notebooks/*.py, jupytext percent format) to .ipynb and execute them.
# Usage: ./run_notebooks.sh [notebook-stem ...]   (default: all, in order)
set -euo pipefail
cd "$(dirname "$0")/notebooks"
stems=("$@"); [ ${#stems[@]} -eq 0 ] && stems=($(ls [0-9][0-9]_*.py | sed 's/\.py$//'))
# The season x metric panels that notebooks 04, 05, 11 and 14 share (about 10 minutes on 6 cores).
if [ $# -eq 0 ]; then echo "== panel"; python ../src/panel.py; fi
for s in "${stems[@]}"; do
  echo "== $s"
  jupytext --quiet --to ipynb "$s.py"
  log=$(mktemp)
  if ! jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 "$s.ipynb" > "$log" 2>&1; then
    cat "$log"; rm -f "$log"; echo "ERROR: notebook $s failed" >&2; exit 1
  fi
  grep -v "^\[NbConvertApp\]" "$log" || true; rm -f "$log"
  python ../src/normalise_notebook.py "$s.ipynb"
done
# Structural constraints of the Table 1 networks (assortativity range, Erdos-Renyi small-world
# baseline): a standalone script, re-run with the full pipeline or whenever notebook 01 is run.
if [[ " ${stems[*]} " == *" 01_basic_properties "* ]]; then
  echo "== structural_constraints"
  python ../src/structural_constraints.py
fi
# Which leagues' clubs produce the 2022/23 change (report, Section 4.3).
if [ $# -eq 0 ]; then echo "== break_attribution"; python ../src/break_attribution.py; fi
# The step test at an equal number of links per season, and how often the rule passes for random orders of the seasons.
if [ $# -eq 0 ]; then echo "== equal_links, rule_rate"; python ../src/equal_links.py; python ../src/rule_rate.py; fi
# The structural measures against an undirected null and clustering by degree class; whether communities persist; and the
# money measures with undisclosed fees filled in.
if [ $# -eq 0 ]; then
  echo "== undirected_null, communities, missing_fees"
  python ../src/undirected_null.py; python ../src/communities.py; python ../src/missing_fees.py
fi
# Loans still running when the data end, and league betweenness with leagues as the only nodes.
if [ $# -eq 0 ]; then echo "== unfinished_loans"; python ../src/unfinished_loans.py; fi
# How many clubs outside its league each league trades with (report, Section 4.2).
if [ $# -eq 0 ]; then echo "== saudi_partners"; python ../src/saudi_partners.py; fi
# What Saudi clubs paid relative to market value, against other buyers (report, Section 4.2).
if [ $# -eq 0 ]; then echo "== saudi_prices"; python ../src/saudi_prices.py; fi
# The main results on other versions of the data and on a longer history.
if [ $# -eq 0 ]; then echo "== history"; python ../src/history.py; fi

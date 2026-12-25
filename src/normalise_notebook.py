"""Make an executed notebook deterministic: number cell ids by position and drop execution timestamps.

Usage:  python src/normalise_notebook.py notebooks/00_data_audit.ipynb [...]
"""
import sys

import nbformat

for path in sys.argv[1:]:
    nb = nbformat.read(path, as_version=4)
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{i:03d}"
        cell.get("metadata", {}).pop("execution", None)
    nbformat.write(nb, path)

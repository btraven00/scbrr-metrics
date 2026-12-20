"""Balanced ARI by the balanced-clustering package (Maan et al. 2024), at a pinned commit.
The package is cloned into .cache/, not installed: its metadata asks for Python <= 3.10.0."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
COMMIT = "e703e6560e19f9375effe824e0a827b2123cb79c"
SRC = HERE / ".cache" / "balanced-clustering"
if not SRC.exists():
    subprocess.run(["git", "clone", "-q", "https://github.com/hsmaan/balanced-clustering", str(SRC)], check=True)
subprocess.run(["git", "-C", str(SRC), "checkout", "-q", COMMIT], check=True)
sys.path.insert(0, str(SRC))
from balanced_clustering import balanced_adjusted_rand_index  # ty: ignore[import-not-found]  (cloned above)

with open(HERE / "fixtures" / "partitions.csv") as f:
    rows = list(csv.DictReader(f))
cases = []
for n in (300, 299):  # 299 cells: n / K is not a whole number, so the package rounds the row target
    ref = np.array([r["ref"] for r in rows[:n]])
    for name in [c for c in rows[0] if c != "ref"]:
        clu = np.array([r[name] for r in rows[:n]])
        cases.append({
            "cells": n,
            "clusters": name,
            "bari": float(balanced_adjusted_rand_index(ref, clu)),
            "ari": float(balanced_adjusted_rand_index(ref, clu, reweigh=False)),
        })
out = {"source": "hsmaan/balanced-clustering", "commit": COMMIT, "input": "fixtures/partitions.csv",
       "python": sys.version.split()[0], "numpy": np.__version__, "cases": cases}
(HERE / "results" / "bari.json").write_text(json.dumps(out, indent=2) + "\n")

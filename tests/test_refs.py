"""Comparison with the original implementations. They are run by `cd refs && pixi run all`,
which writes refs/results/*.json; the tests read those files and need no R."""

import csv
import json
from pathlib import Path

import pytest

from scbrr_metrics import metrics as M
from scbrr_metrics.types import PValues

REFS = Path(__file__).parent.parent / "refs"


def _pvalues(name: str) -> PValues:
    with open(REFS / "fixtures" / name) as f:
        rows = list(csv.DictReader(f))
    return PValues([r["gene"] for r in rows], [float(r["p_val"]) for r in rows], [float(r["test_statistic"]) for r in rows])


def test_aucc_equals_the_authors_code():
    ref = json.loads((REFS / "results" / "aucc.json").read_text())
    a, b = (_pvalues(Path(name).name) for name in ref["inputs"])
    assert len(set(a.values)) < len(a.values)  # the fixture has tied P values
    for k, value in zip(ref["k"], ref["aucc"], strict=True):
        assert M.aucc(a, b, k) == pytest.approx(value, abs=1e-12)

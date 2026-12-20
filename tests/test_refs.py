"""Comparison with the original implementations. They are run by `cd refs && pixi run all`,
which writes refs/results/*.json; the tests read those files and need no R."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scbrr_metrics import metrics as M
from scbrr_metrics.types import Labels, PValues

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


def _column(name: str, column: str) -> list[str]:
    with open(REFS / "fixtures" / name) as f:
        return [r[column] for r in csv.DictReader(f)]


def test_nvi_and_ami_equal_aricode():
    ref = json.loads((REFS / "results" / "partitions.json").read_text())
    truth = _column(ref["input"].split("/")[-1], "ref")
    ids = [f"c{i}" for i in range(len(truth))]
    for name, nvi, ami in zip(ref["clusters"], ref["nvi"], ref["ami"], strict=True):
        clusters = Labels(ids, _column("partitions.csv", name))
        assert M.nvi(Labels(ids, truth), clusters).nvi == pytest.approx(nvi, abs=1e-12)
        assert M.adjusted_mutual_information(Labels(ids, truth), clusters).max == pytest.approx(ami, abs=1e-12)


def test_bh_equals_r_p_adjust_counting_the_failed_genes():
    ref = json.loads((REFS / "results" / "bh.json").read_text())
    p = np.array([float("nan" if v == "NA" else v) for v in _column("pvalues.csv", "p")])
    ours = M.bh_adjust(p)
    assert np.isnan(ours).sum() == sum(v is None for v in ref["counting_na"]) > 0
    for mine, theirs, default in zip(ours, ref["counting_na"], ref["default"], strict=True):
        if theirs is not None:
            assert mine == pytest.approx(theirs, abs=1e-15)
            assert default <= theirs  # R's default drops the failed genes from m

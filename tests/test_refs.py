"""Comparison with the original implementations. They are run by `cd refs && pixi run all`,
which writes refs/results/*.json; the tests read those files and need no R."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scbrr_metrics import metrics as M
from scbrr_metrics.types import Batches, Embedding, Labels, PValues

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


def _package_bari(ref: list[str], clu: list[str]) -> float:
    # The arithmetic of balanced-clustering (utils/contingency.py, ari.py), written out:
    # rows scaled to round(n / K), cells truncated to integers, pair counts with the original n.
    n = len(ref)
    table = np.zeros((len(set(ref)), len(set(clu))))
    np.add.at(table, (np.unique(ref, return_inverse=True)[1], np.unique(clu, return_inverse=True)[1]), 1)
    sums = table.sum(axis=1)
    t = (table * (1 / (sums / round(np.mean(sums))))[:, None]).astype(np.int64)
    ss = int((t**2).sum())
    fp = int((t @ t.sum(axis=0)).sum()) - ss
    fn = int((t.T @ t.sum(axis=1)).sum()) - ss
    tp, tn = ss - n, n**2 - fp - fn - ss
    return 2.0 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))


def test_balanced_ari_differs_from_the_package_only_by_its_rounding():
    ref = json.loads((REFS / "results" / "bari.json").read_text())
    gaps = {}
    for case in ref["cases"]:
        n = case["cells"]
        truth, clu = _column("partitions.csv", "ref")[:n], _column("partitions.csv", case["clusters"])[:n]
        ids = [f"c{i}" for i in range(n)]
        ours = M.balanced_ari(Labels(ids, truth), Labels(ids, clu))
        # The package's number is reproduced by its rounding rules, so nothing else differs.
        assert _package_bari(truth, clu) == pytest.approx(case["bari"], abs=1e-12)
        gaps[n, case["clusters"]] = case["bari"] - ours
    # Where the rescaled table is whole numbers there is nothing to round: equal.
    assert gaps[300, "exact"] == pytest.approx(0, abs=1e-12)
    # Elsewhere the package is off by up to 0.013 on these 300 cells, in both directions,
    # and is not 0 for a single cluster.
    assert 0.011 < gaps[300, "mixed"] < 0.013 and -0.003 < gaps[299, "exact"] < -0.002
    assert gaps[299, "one"] == pytest.approx(-0.0033164434877818428, abs=1e-12)
    assert max(abs(g) for g in gaps.values()) < 0.013


def test_lisi_differs_from_the_reference_package_only_by_kernel_and_neighbour_count():
    import pandas as pd
    from harmonypy.lisi import compute_lisi, compute_simpson

    ref = json.loads((REFS / "results" / "lisi.json").read_text())
    x = np.array([[float(v) for v in _column("embedding.csv", f"x{j}")] for j in range(5)]).T
    n = len(x)
    ids = [f"c{i}" for i in range(n)]
    meta = pd.DataFrame({"batch": _column("embedding.csv", "batch"), "label": _column("embedding.csv", "label")})
    port = compute_lisi(x, meta, ["batch", "label"])  # harmonypy 0.0.10, numpy port of the package
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1)[:, :90]
    nn_d2 = np.take_along_axis(d2, nn, axis=1)
    ours_all = {
        "ilisi": M.ilisi(Embedding(ids, x), Batches(ids, meta["batch"]), np.arange(n)),
        "clisi": M.clisi(Embedding(ids, x), Labels(ids, meta["label"]), np.arange(n)),
    }
    for col, (name, column) in enumerate([("ilisi", "batch"), ("clisi", "label")]):
        package, ours = np.array(ref[name]), ours_all[name]
        # 1. The port equals the package (exp(-beta d), 89 neighbours).
        assert np.abs(port[:, col] - package).max() < 1e-4
        # 2. The port's search, given d^2 of 90 neighbours, equals ours.
        labels = pd.Categorical(meta[column])
        assert np.abs(1 / compute_simpson(nn_d2.T, nn.T, labels, 3, 30) - ours).max() < 1e-4
        # 3. So the gap to the package is the kernel and the neighbour count. Its size here:
        gap = ours - package
        assert np.abs(gap).max() < (0.18 if name == "ilisi" else 0.04)
    assert 0.03 < (ours_all["ilisi"] - np.array(ref["ilisi"])).mean() < 0.04

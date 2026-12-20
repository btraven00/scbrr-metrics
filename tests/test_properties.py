"""Properties that hold for every input, and agreement with other implementations."""

import itertools
import math

import numpy as np
import pytest
import scipy.sparse as sp
from hypothesis import given, settings
from hypothesis import strategies as st

from scbrr_metrics import metrics as M
from scbrr_metrics.types import Batches, Embedding, KnnLists, Labels, PValues, SimilarityGraph


def L(values, cls=Labels):
    return cls(np.arange(len(values)), np.asarray(values))


def set_partitions(n):
    """Every partition of n cells, as restricted growth strings."""

    def grow(prefix, largest):
        if len(prefix) == n:
            yield tuple(prefix)
            return
        for v in range(largest + 2):
            yield from grow(prefix + [v], max(largest, v))

    return list(grow([0], 0))


# --- every pair of partitions of up to 5 cells --------------------------------


def test_partition_metrics_on_every_pair_of_small_partitions():
    from scipy.stats import entropy
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, mutual_info_score

    for n in range(1, 6):
        parts = set_partitions(n)
        assert len(parts) == [1, 2, 5, 15, 52][n - 1]  # Bell numbers
        for a, b in itertools.product(parts, repeat=2):
            r = M.nvi(L(a), L(b))
            assert 0.0 <= r.nvi <= 1.0 and 0.0 <= r.split <= 1.0 and 0.0 <= r.merge <= 1.0
            assert (r.nvi == 0.0) == (a == b)  # restricted growth strings: equal partition iff equal string
            back = M.nvi(L(b), L(a))
            assert (back.nvi, back.split, back.merge) == (r.nvi, r.merge, r.split)
            # split = 0 iff b never divides a cluster of a
            refines = len(set(zip(a, b))) == len(set(a))
            assert (r.split == 0.0) == refines
            # against scikit-learn and scipy, away from the 0/0 corner
            h_joint = entropy(np.bincount(a) / n) + entropy(np.bincount(b) / n) - mutual_info_score(a, b)
            if h_joint > 1e-12:
                assert r.nvi == pytest.approx(1 - mutual_info_score(a, b) / h_joint, abs=1e-12)
            else:
                assert r == (0.0, 0.0, 0.0)
            # balanced ARI = ARI when the reference clusters have one size
            if len(set(np.bincount(a).tolist())) == 1:
                assert M.balanced_ari(L(a), L(b)) == pytest.approx(adjusted_rand_score(a, b), abs=1e-12)
            assert M.balanced_ari(L(a), L(b)) <= 1.0 + 1e-12
            singletons = len(set(a)) == n or len(set(b)) == n
            if not singletons:  # scikit-learn's value there differs by release (audit SK-A6)
                got = M.adjusted_mutual_information(L(a), L(b))
                assert got.arithmetic == pytest.approx(adjusted_mutual_info_score(a, b), abs=1e-9)
                assert got.max == pytest.approx(adjusted_mutual_info_score(a, b, average_method="max"), abs=1e-9)


def test_nvi_is_a_metric_on_every_triple_of_partitions_of_4_cells():
    parts = [L(p) for p in set_partitions(4)]
    d = np.array([[M.nvi(a, b).nvi for b in parts] for a in parts])
    # axes (a, b, c): d(a, c) <= d(a, b) + d(b, c)
    assert (d[:, None, :] <= d[:, :, None] + d[None, :, :] + 1e-12).all()
    assert (d[:, None, :] < d[:, :, None] + d[None, :, :] - 0.1).any()  # and the test can fail: some are strict


labels_pair = st.integers(1, 40).flatmap(
    lambda n: st.tuples(st.lists(st.integers(0, 6), min_size=n, max_size=n), st.lists(st.integers(0, 6), min_size=n, max_size=n))
)


@given(labels_pair, st.randoms(use_true_random=False))
@settings(max_examples=150, deadline=None)
def test_partition_metrics_ignore_cell_order_and_label_names(pair, rnd):
    a, b = (np.array(v) for v in pair)
    perm = list(range(len(a)))
    rnd.shuffle(perm)
    names = np.array(rnd.sample(["x", "q", "a", "zz", "b", "m", "k"], 7))
    for f, tol in ((M.nvi, 0.0), (M.balanced_ari, 1e-9), (M.adjusted_mutual_information, 1e-9)):
        base = np.array(f(L(a), L(b)))
        assert np.allclose(np.array(f(L(a[perm]), L(b[perm]))), base, atol=tol, rtol=0)
        assert np.allclose(np.array(f(L(names[a]), L(names[b]))), base, atol=tol, rtol=0)
    assert M.n_clusters(L(a)) == len(set(a.tolist())) == M.n_clusters(L(names[a]))


# --- percentile, BH, rankings ----------------------------------------------

finite = st.floats(allow_nan=False, allow_infinity=False, width=32)


@given(st.lists(finite, min_size=1, max_size=60), st.floats(0.01, 1.0))
def test_percentile_definition(values, p):
    v = np.array(values)
    got = M.percentile(v, p)
    assert got in v  # an observed value
    assert (v <= got).mean() >= p - 1e-12  # at least a share p at or below it
    below = v[v < got]
    if below.size:
        assert (v <= below.max()).mean() < p + 1e-12  # and no smaller value would do


@given(st.lists(st.floats(0, 1), min_size=1, max_size=80))
def test_bh_adjust_properties(values):
    from scipy.stats import false_discovery_control

    p = np.array(values)
    adj = M.bh_adjust(p)
    assert np.allclose(adj, false_discovery_control(p), atol=1e-15)
    assert ((adj >= p - 1e-15) & (adj <= 1)).all()
    order = np.argsort(p, kind="stable")
    assert (np.diff(adj[order]) >= -1e-15).all()  # keeps the order of the P values


@given(st.integers(2, 40).flatmap(lambda n: st.tuples(st.permutations(range(n)), st.permutations(range(n)), st.integers(1, n))))
def test_aucc_properties(case):
    ra, rb, k = case
    n = len(ra)
    a, b = PValues(np.arange(n), np.array(ra) / n), PValues(np.arange(n), np.array(rb) / n)
    v = M.aucc(a, b, k)
    assert 0.0 <= v <= 1.0 and v == M.aucc(b, a, k) and M.aucc(a, a, k) == 1.0
    j = M.top_k_jaccard(a, b, k)
    assert 0.0 <= j <= 1.0 and (j == 1.0) == (set(a.order()[:k]) == set(b.order()[:k]))
    if k == n:
        assert j == 1.0


# --- cell order must not matter --------------------------------------------


def test_embedding_and_graph_metrics_ignore_cell_order():
    rng = np.random.default_rng(0)
    n = 150
    x, ref = rng.normal(size=(n, 6)), rng.normal(size=(n, 4))
    lab, bat = rng.integers(0, 4, n), rng.integers(0, 3, n)
    a = np.triu(rng.random((n, n)) * (rng.random((n, n)) < 0.05), 1)
    a, a2 = a + a.T, np.triu(rng.random((n, n)) * (rng.random((n, n)) < 0.05), 1)
    a2 = a2 + a2.T
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)) + np.diag(np.full(n, np.inf))
    lists = np.argsort(d, axis=1)[:, :10]
    lists[:, 3] = rng.integers(0, n, n)  # some wrong neighbours
    q = np.arange(0, n, 5)

    def scores(order):
        """All metrics with the cells in the given order; per-cell results mapped back."""
        inv = np.argsort(order)  # old row -> new row
        ids = order  # the id of a cell is its old row
        e, r = Embedding(ids, x[order]), Embedding(ids, ref[order])
        g = SimilarityGraph(ids, sp.csr_array(a[order][:, order]))
        g2 = SimilarityGraph(ids, sp.csr_array(a2[order][:, order]))
        lb, bt = Labels(ids, lab[order]), Batches(ids, bat[order])
        qq = inv[q]
        return dict(
            recall=M.recall_at_k(e, KnnLists(qq, inv[lists[q]]), 10),
            ilisi=M.ilisi(e, bt, qq),
            clisi=M.clisi(e, lb, qq),
            agree=M.neighbourhood_agreement(e, r, qq, k=10),
            pcr=M.pcr_batch(e, bt),
            conn=M.graph_connectivity(g, lb).per_label,
            q=M.modularity(g, lb, 1.3),
            disc=np.array(M.disconnected_communities(g, lb)),
            wj=M.weighted_jaccard(g, g2),
        )

    base = scores(np.arange(n))
    assert 0 < base["recall"].mean() < 1 and base["wj"] > 0  # the inputs exercise the metrics
    for _ in range(3):
        other = scores(rng.permutation(n))
        for name in base:
            assert np.allclose(other[name], base[name], atol=1e-10, rtol=0), name


# --- other implementations -------------------------------------------------


def test_modularity_against_igraph():
    import igraph

    rng = np.random.default_rng(1)
    for _ in range(10):
        n = 40
        a = np.triu(rng.random((n, n)) * (rng.random((n, n)) < 0.2), 1)
        r, c = np.nonzero(a)
        g = igraph.Graph(n=n, edges=list(zip(r.tolist(), c.tolist())))
        clusters = rng.integers(0, 5, n)
        ours = SimilarityGraph(np.arange(n), sp.csr_array(a + a.T))
        for gamma in (0.3, 1.0, 2.5):
            want = g.modularity(clusters.tolist(), weights=a[r, c].tolist(), resolution=gamma)
            assert M.modularity(ours, L(clusters), gamma) == pytest.approx(want, abs=1e-12)


def test_graph_connectivity_against_one_search_per_label():
    from scipy.sparse.csgraph import connected_components

    rng = np.random.default_rng(2)
    for _ in range(20):
        n = 60
        a = np.triu(rng.random((n, n)) < 0.04, 1).astype(float)
        a = sp.csr_array(a + a.T)
        lab = rng.integers(0, 4, n)
        got = M.graph_connectivity(SimilarityGraph(np.arange(n), a), L(lab))
        disc = M.disconnected_communities(SimilarityGraph(np.arange(n), a), L(lab))
        want, n_bad, cells_bad = [], 0, 0
        for c in np.unique(lab):
            rows = np.flatnonzero(lab == c)
            k, comp = connected_components(a[rows][:, rows], directed=False)
            want.append(np.max(np.bincount(comp)) / len(rows))
            n_bad += k > 1
            cells_bad += len(rows) * (k > 1)
        assert np.allclose(got.per_label, want) and got.mean == pytest.approx(np.mean(want))
        assert disc == pytest.approx((n_bad / len(np.unique(lab)), cells_bad / n))


def test_recall_and_agreement_against_sklearn_search():
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(3)
    n, k = 300, 15
    x, y = rng.normal(size=(n, 10)), rng.normal(size=(n, 3))
    ids = np.arange(n)
    nn_x = NearestNeighbors(n_neighbors=k + 1, algorithm="kd_tree").fit(x).kneighbors(x, return_distance=False)[:, 1:]
    nn_y = NearestNeighbors(n_neighbors=k + 1, algorithm="kd_tree").fit(y).kneighbors(y, return_distance=False)[:, 1:]
    assert (M.recall_at_k(Embedding(ids, x), KnnLists(ids, nn_x), k) == 1.0).all()
    # lists of another embedding: with eps = 0 and no ties, recall is the set overlap
    overlap = np.array([len(set(nn_x[i]) & set(nn_y[i])) / k for i in range(n)])
    assert np.allclose(M.recall_at_k(Embedding(ids, x), KnnLists(ids, nn_y), k, eps=0.0), overlap)
    assert np.allclose(M.neighbourhood_agreement(Embedding(ids, y), Embedding(ids, x), ids, k), overlap)
    # a larger eps can only add hits
    assert (M.recall_at_k(Embedding(ids, x), KnnLists(ids, nn_y), k, eps=0.5) >= overlap).all()


def test_lisi_long_search_for_beta():
    # one neighbour much nearer than the rest: beta has to grow far beyond its starting bracket
    x = np.r_[0.0, 1e-3 * np.arange(1, 31), 1.0 + np.arange(60) * 1e-3][:, None]
    v = M.ilisi(Embedding(np.arange(91), x), Batches(np.arange(91), np.arange(91) % 2), [0])[0]
    assert 1.0 <= v <= 2.0


def test_pvalues_order_without_statistic_and_stochastic_rule_single_reference():
    assert list(PValues(np.arange(4), [0.5, np.nan, 0.1, 0.5]).order()) == [2, 0, 3, 1]
    with pytest.raises(ValueError):
        M.agrees_with_stochastic_reference([], [0.1])
    assert math.isinf(M.genomic_inflation(PValues(np.arange(3), [0.0, 0.0, 0.0])))


def test_pcr_equals_the_scib_formula_when_all_components_are_kept():
    # scib pc_regression: PCA, R^2 of each component on the batch, weighted by variance share.
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(0)
    batch = rng.integers(0, 3, 60)
    x = rng.normal(size=(60, 5)) * [5, 3, 2, 1, 0.5] + batch[:, None] * [1, 0, 2, 0, 0.3]
    xc = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(xc, full_matrices=False)
    pcs, var = u * s, s**2
    onehot = np.eye(3)[batch]
    r2 = [LinearRegression().fit(onehot, pc).score(onehot, pc) for pc in pcs.T]
    ids = [f"c{i}" for i in range(60)]
    assert M.pcr_batch(Embedding(ids, x), Batches(ids, batch)) == pytest.approx(float(np.dot(r2, var / var.sum())))


def test_lisi_equals_harmonypy_search_when_given_squared_distances():
    # harmonypy 0.0.10 `compute_simpson` is the numpy port of the reference code. It applies
    # exp(-beta * d) to whatever distances it is given; given d^2 of our 90 neighbours it
    # must agree with ours up to its tolerance (1e-5 on the entropy).
    import pandas as pd
    from harmonypy.lisi import compute_simpson

    rng = np.random.default_rng(1)
    n = 300
    batch = rng.integers(0, 3, n)
    x = rng.normal(size=(n, 5)) + batch[:, None] * 0.7
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1)[:, :90]
    theirs = 1 / compute_simpson(np.take_along_axis(d2, nn, axis=1).T, nn.T, pd.Categorical(batch), 3, 30)
    ids = [f"c{i}" for i in range(n)]
    ours = M.ilisi(Embedding(ids, x), Batches(ids, batch), np.arange(n))
    assert np.abs(ours - theirs).max() < 1e-4
    assert ours.std() > 0.1  # the cells do differ, so the agreement is not trivial

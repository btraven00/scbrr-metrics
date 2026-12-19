import inspect
import math

import numpy as np
import pytest
import scipy.sparse as sp

from scbrr_metrics import metrics as M
from scbrr_metrics.types import Batches, DistanceGraph, Embedding, KnnLists, Labels, SimilarityGraph


def L(values, cls=Labels):
    return cls(np.arange(len(values)), values)


def test_every_metric_names_its_paper_and_reference():
    fns = [f for name, f in inspect.getmembers(M, inspect.isfunction) if f.__module__ == M.__name__ and not name.startswith("_")]
    assert fns
    for f in fns:
        for field in M.DOC_FIELDS:
            assert field in (f.__doc__ or ""), f"{f.__name__}: docstring lacks '{field}'"


# --- types -----------------------------------------------------------------


def test_types_reject_bad_input():
    with pytest.raises(ValueError):
        L([0, 1, -1])  # unassigned cell
    with pytest.raises(ValueError):
        L(np.array(["a", None, "b"], dtype=object))
    with pytest.raises(ValueError):
        L([0.0, np.nan])
    with pytest.raises(ValueError):
        Labels(["a", "a"], [0, 1])  # duplicate ids
    with pytest.raises(ValueError):
        Embedding([0, 1], [[0.0], [np.inf]])
    with pytest.raises(ValueError):
        SimilarityGraph([0, 1], sp.csr_array([[0, 1.0], [0, 0]]))  # not symmetric
    with pytest.raises(ValueError):
        SimilarityGraph([0, 1], sp.csr_array([[1.0, 1.0], [1.0, 0]]))  # self-loop


def test_wrong_kind_is_a_type_error():
    g = sp.csr_array([[0, 1.0], [1.0, 0]])
    with pytest.raises(TypeError):
        M.graph_connectivity(DistanceGraph([0, 1], g), L([0, 0]))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        M.graph_connectivity(SimilarityGraph([0, 1], g), L([0, 0], Batches))
    with pytest.raises(TypeError):
        M.nvi(L([0, 0]), [0, 0])  # ty: ignore[invalid-argument-type]


def test_cells_must_match():
    with pytest.raises(ValueError):
        M.nvi(Labels(["a", "b"], [0, 1]), Labels(["b", "a"], [0, 1]))


# --- NVI -------------------------------------------------------------------


def test_nvi_hand_case():
    # T = {0,1},{2,3}; C = {0},{1},{2,3}. H(C,T) = H(C) = 1.5 ln 2, H(C|T) = 0.5 ln 2, H(T|C) = 0.
    r = M.nvi(L([0, 0, 1, 1]), L([0, 1, 2, 2]))
    assert r.split == pytest.approx(1 / 3) and r.merge == 0.0 and r.nvi == pytest.approx(1 / 3)
    # swapped arguments: split and merge swap
    s = M.nvi(L([0, 1, 2, 2]), L([0, 0, 1, 1]))
    assert (s.split, s.merge) == (r.merge, r.split)


def test_nvi_degenerate_and_extremes():
    assert M.nvi(L([7, 7, 7]), L(["x", "x", "x"])) == (0.0, 0.0, 0.0)  # 0/0
    assert M.nvi(L([0]), L([0])).nvi == 0.0
    # independent partitions: I = 0, so NVI = 1
    assert M.nvi(L([0, 0, 1, 1]), L([0, 1, 0, 1])).nvi == pytest.approx(1.0)


def test_nvi_properties_on_random_partitions():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 60))
        a, b = rng.integers(0, 6, n), rng.integers(0, 6, n)
        r = M.nvi(L(a), L(b))
        assert 0.0 <= r.nvi <= 1.0 and r.split >= 0 and r.merge >= 0
        assert r.nvi == M.nvi(L(b), L(a)).nvi  # symmetric
        # same partition under other label names, other cell order: exactly 0 and exactly invariant
        names = rng.permutation(100)[:6]
        assert M.nvi(L(a), L(names[a])).nvi == 0.0
        p = rng.permutation(n)
        assert M.nvi(L(a[p]), L(b[p])).nvi == r.nvi
        # against the textbook formula from probabilities
        pj = np.zeros((6, 6))
        np.add.at(pj, (a, b), 1 / n)
        h = lambda q: -sum(x * math.log(x) for x in q.ravel() if x > 0)
        hj = h(pj)
        want = 0.0 if hj < 1e-12 else (2 * hj - h(pj.sum(0)) - h(pj.sum(1))) / hj
        assert r.nvi == pytest.approx(want, abs=1e-12)


# --- recall ----------------------------------------------------------------


def line(n=6):
    return Embedding(np.arange(n), np.arange(n, dtype=float)[:, None])  # cells at 0, 1, 2, ...


def test_recall_hand_cases():
    e = line()
    # cell 0: nearest others are 1, 2 (k = 2), d_k = 2
    rec = lambda lists, k=2: M.recall_at_k(e, KnnLists([0], lists), k)[0]
    assert rec([[1, 2]]) == 1.0
    assert rec([[2, 1]]) == 1.0  # order within the list does not matter
    assert rec([[0, 1]]) == 0.5  # self is not a neighbour
    assert rec([[1, 1]]) == 0.5  # a repeated row counts once
    assert rec([[1, -1]]) == 0.5  # padding
    assert rec([[1, 99]]) == 0.5  # out of range
    assert rec([[1, 5]]) == 0.5  # too far
    assert rec([[5, 4, 1, 2]]) == 0.0  # only the first k entries are read
    assert rec([[1]]) == 0.5  # short list


def test_recall_ties_and_duplicates():
    # cell 2 on the line: 1 and 3 are both at distance 1. Either is the 1st neighbour.
    e = line()
    assert M.recall_at_k(e, KnnLists([2], [[1]]), 1)[0] == 1.0
    assert M.recall_at_k(e, KnnLists([2], [[3]]), 1)[0] == 1.0
    # duplicate points: cell 0 and 1 coincide, so position 0 of a list need not be the query
    d = Embedding(np.arange(3), [[0.0], [0.0], [5.0]])
    assert M.recall_at_k(d, KnnLists([0], [[1]]), 1)[0] == 1.0  # d_k = 0
    assert M.recall_at_k(d, KnnLists([0], [[2]]), 1)[0] == 0.0


def test_recall_exact_search_scores_one():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 5)) + 1e6  # far from the origin: direct differences stay exact
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    exact = np.argsort(d, axis=1)[:, :15]
    q = np.arange(0, 200, 7)
    assert (M.recall_at_k(Embedding(np.arange(200), x), KnnLists(q, exact[q]), 15) == 1.0).all()
    # one neighbour replaced by the farthest cell: 14/15
    worse = exact[q].copy()
    worse[:, 0] = np.argsort(d, axis=1)[q, -2]
    assert np.allclose(M.recall_at_k(Embedding(np.arange(200), x), KnnLists(q, worse), 15), 14 / 15)


# --- graph connectivity ----------------------------------------------------


def test_graph_connectivity():
    # path 0-1-2 and isolated 3, plus edge 3-4. Label a = {0,1,2,3}: LCC 3 of 4. Label b = {4}: singleton, 1.
    rows, cols = [0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]
    g = SimilarityGraph(np.arange(5), sp.csr_array((np.ones(6), (rows, cols)), shape=(5, 5)))
    r = M.graph_connectivity(g, L(["a", "a", "a", "a", "b"]))
    assert list(r.names) == ["a", "b"] and list(r.per_label) == [0.75, 1.0] and r.mean == 0.875
    # an edge through another label does not connect: 0-1 joined only via cell 2 of label b
    rows, cols = [0, 2, 1, 2], [2, 0, 2, 1]
    g = SimilarityGraph(np.arange(3), sp.csr_array((np.ones(4), (rows, cols)), shape=(3, 3)))
    assert list(M.graph_connectivity(g, L(["a", "a", "b"])).per_label) == [0.5, 1.0]


# --- agreement rule --------------------------------------------------------


def test_agreement_rule():
    assert M.agrees_with_stochastic_reference([0.1, 0.2, 0.9], [0.05, 0.2])  # median 0.2 <= max 0.2
    assert not M.agrees_with_stochastic_reference([0.3, 0.3, 0.1], [0.05, 0.2])
    with pytest.raises(ValueError):
        M.agrees_with_stochastic_reference([0.1], [])


# --- percentile ------------------------------------------------------------


def test_percentile_is_an_observed_value():
    v = np.arange(1, 21.0)
    assert M.percentile(v, 0.95) == 19.0 and M.percentile(v, 0.05) == 1.0 and M.percentile(v, 1.0) == 20.0
    assert M.percentile([0.0, 1.0], 0.5) == 0.0  # not 0.5
    assert M.percentile([1.0, np.inf], 1.0) == np.inf
    with pytest.raises(ValueError):
        M.percentile([1.0, np.nan], 0.5)


# --- per-vector error ------------------------------------------------------

from scbrr_metrics.types import GeneCovariance, Loadings, Log2FoldChange

G = np.arange(4)
C = GeneCovariance(G, np.diag([5.0, 3.0, 1.0, 0.5]))
E = np.eye(4)


def test_per_vector_error_hand_cases():
    assert M.per_vector_error(Loadings(G, E[:, :2]), C).error == 0.0
    assert M.per_vector_error(Loadings(G, -E[:, :2]), C).error == 0.0  # sign is free
    # rotation by 45 degrees inside the top-2 plane: both directions have variance 4; l_3 = 1
    r = np.stack([E[:, 0] + E[:, 1], E[:, 0] - E[:, 1]], axis=1) / np.sqrt(2)
    assert np.allclose(M.per_vector_error(Loadings(G, r), C).per_component, [1.0, 1.0])
    # second vector is the third eigenvector: |3 - 1| / 1
    assert np.allclose(M.per_vector_error(Loadings(G, E[:, [0, 2]]), C).per_component, [0.0, 2.0])
    # components in the wrong order are an error: |5 - 3| / 1 for both
    assert M.per_vector_error(Loadings(G, E[:, [1, 0]]), C).error == 2.0
    # length of the vectors does not matter (32-bit normalisation), within the orthonormality bound
    assert M.per_vector_error(Loadings(G, E[:, :2] * (1 + 1e-5)), C).error == pytest.approx(0.0, abs=1e-12)


def test_per_vector_error_rejects():
    with pytest.raises(ValueError):
        M.per_vector_error(Loadings(G, np.stack([E[:, 0], E[:, 0]], axis=1)), C)  # same vector twice
    with pytest.raises(ValueError):
        M.per_vector_error(Loadings(G, E), C)  # k = g
    with pytest.raises(ValueError):
        M.per_vector_error(Loadings(G, E[:, :2]), GeneCovariance(G, np.diag([5.0, 3.0, 0.0, 0.0])))
    with pytest.raises(ValueError):
        M.per_vector_error(Loadings(G[::-1], E[:, :2]), C)  # other gene order


def test_per_vector_error_on_exact_pca():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(500, 30)) * np.linspace(3, 0.5, 30) + 50
    c = GeneCovariance.of(np.arange(30), x)
    _, vec = np.linalg.eigh(c.c)
    z = vec[:, ::-1][:, :10]
    assert M.per_vector_error(Loadings(np.arange(30), z), c).error < 1e-12
    assert M.per_vector_error(Loadings(np.arange(30), z.astype(np.float32)), c).error < 1e-5
    # and the same from the SVD of the centred data, an independent route
    _, _, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
    assert M.per_vector_error(Loadings(np.arange(30), vt[:10].T), c).error < 1e-10


# --- LISI ------------------------------------------------------------------


def ring(n_neigh=90, extra=10):
    """Cell 0 at the origin, n_neigh cells at distance exactly 1 (half at +1, half at -1),
    `extra` cells far away. Coordinates on a circle would be equal only up to rounding, and
    then no kernel is uniform: beta grows until it separates the rounding errors."""
    x = np.r_[0.0, np.where(np.arange(n_neigh) < n_neigh // 2, 1.0, -1.0), 50.0 + np.arange(extra)]
    return Embedding(np.arange(len(x)), x[:, None])


def test_lisi_hand_cases():
    e = ring()
    n = len(e)
    one = np.zeros(n, int)
    assert M.ilisi(e, L(one, Batches), [0])[0] == 1.0
    # all 90 neighbours at the same distance: weights uniform whatever beta is. Half and half: 2.
    half = np.r_[0, np.arange(90) % 2, np.zeros(10, int)]
    assert M.ilisi(e, L(half, Batches), [0])[0] == pytest.approx(2.0, abs=1e-12)
    # 60 / 30: 1 / ((2/3)^2 + (1/3)^2) = 1.8
    third = np.r_[0, (np.arange(90) % 3 == 0).astype(int), np.zeros(10, int)]
    assert M.clisi(e, L(third), [0])[0] == pytest.approx(1.8, abs=1e-12)
    # the query's own value is not counted: cell 0 alone in batch 9
    own = np.r_[9, np.zeros(100, int)]
    assert M.ilisi(e, L(own, Batches), [0])[0] == 1.0


def test_lisi_matches_an_independent_solve_of_the_gaussian_kernel():
    from scipy.optimize import brentq

    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 8))
    b = rng.integers(0, 4, 300)
    got = M.ilisi(Embedding(np.arange(300), x), L(b, Batches), np.arange(20))
    gaussian, laplace = [], []
    for q in range(20):
        d = np.sqrt(((x - x[q]) ** 2).sum(1))
        nn = np.argsort(d)[1:91]
        for power, out in ((2, gaussian), (1, laplace)):
            a = d[nn] ** power

            def p_of(beta):
                w = np.exp(-beta * (a - a.min()))
                return w / w.sum()

            beta = brentq(lambda t: -(p_of(t) * np.log(p_of(t) + 1e-300)).sum() - np.log(30), 1e-9, 1e6, xtol=1e-15)
            out.append(1 / (np.bincount(b[nn], weights=p_of(beta), minlength=4) ** 2).sum())
    assert np.allclose(got, gaussian, atol=1e-9)
    assert np.abs(got - laplace).max() > 1e-3  # and it is not the kernel of the lisi package
    assert ((got >= 1) & (got <= 4)).all()


def test_lisi_does_not_depend_on_scale_or_origin():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(200, 5))
    b = L(rng.integers(0, 3, 200), Batches)
    ids, q = np.arange(200), np.arange(0, 200, 9)
    base = M.ilisi(Embedding(ids, x), b, q)
    assert np.allclose(M.ilisi(Embedding(ids, x * 1e4), b, q), base, atol=1e-9)  # single precision fails here
    assert np.allclose(M.ilisi(Embedding(ids, x * 1e-4), b, q), base, atol=1e-9)
    assert np.allclose(M.ilisi(Embedding(ids, x + 1e6), b, q), base, atol=1e-6)


def test_lisi_rejects():
    e = ring()
    lab = L(np.zeros(len(e), int))
    with pytest.raises(TypeError):
        M.ilisi(e, lab, [0])  # labels are not batches
    with pytest.raises(TypeError):
        M.clisi(e, L(np.zeros(len(e), int), Batches), [0])
    with pytest.raises(ValueError):
        M.clisi(ring(50, 0), L(np.zeros(51, int)), [0])  # fewer than 90 other cells
    with pytest.raises(ValueError):
        M.clisi(e, lab, [len(e)])


# --- log fold change error -------------------------------------------------


def test_log2fc_error():
    g = np.arange(20)
    ref = Log2FoldChange(g, np.zeros(20))
    assert M.log2fc_error(Log2FoldChange(g, np.arange(1, 21.0)), ref) == 19.0
    one_failed = np.arange(1, 21.0)
    one_failed[0] = np.nan  # 5% failed: the 19th smallest of 20 is the largest finite error
    assert M.log2fc_error(Log2FoldChange(g, one_failed), ref) == 20.0
    two_failed = one_failed.copy()
    two_failed[1] = -np.inf  # 10% failed: more than 1 - p
    assert M.log2fc_error(Log2FoldChange(g, two_failed), ref) == np.inf
    with pytest.raises(ValueError):
        M.log2fc_error(ref, Log2FoldChange(g, one_failed))  # reference must be finite
    with pytest.raises(ValueError):
        M.log2fc_error(Log2FoldChange(g[::-1], np.zeros(20)), ref)  # other gene order


def test_lisi_neighbours_equidistant_up_to_rounding():
    # 90 cells on the unit circle: distances equal only up to rounding. Still uniform weights.
    t = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    x = np.vstack([[0, 0], np.c_[np.cos(t), np.sin(t)], [[50, 50]]])
    b = np.r_[0, np.arange(90) % 2, 0]
    for scale in (1.0, 1e-6, 1e6):
        assert M.ilisi(Embedding(np.arange(92), x * scale), L(b, Batches), [0])[0] == pytest.approx(2.0, abs=1e-12)


# --- PCA secondaries -------------------------------------------------------


def test_subspace_distance():
    from scipy.linalg import subspace_angles

    assert M.subspace_distance(Loadings(G, E[:, :2]), Loadings(G, E[:, :2])) == 0.0
    assert M.subspace_distance(Loadings(G, E[:, :2]), Loadings(G, E[:, 2:])) == 1.0
    assert M.subspace_distance(Loadings(G, E[:, [0, 2]]), Loadings(G, E[:, :2])) == pytest.approx(math.sqrt(0.5))
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(40, 6)), rng.normal(size=(40, 6))
    g = np.arange(40)
    d = M.subspace_distance(Loadings(g, a), Loadings(g, b))
    assert d == pytest.approx(math.sqrt((np.sin(subspace_angles(a, b)) ** 2).mean()), abs=1e-12)
    assert d == pytest.approx(M.subspace_distance(Loadings(g, b), Loadings(g, a)), abs=1e-12)
    # the projector form of the manuscript
    proj = lambda m: m @ np.linalg.pinv(m)
    assert d == pytest.approx(np.linalg.norm(proj(a) - proj(b)) / math.sqrt(12), abs=1e-12)
    # blind to rotation and rescaling inside the span
    assert M.subspace_distance(Loadings(g, a @ rng.normal(size=(6, 6))), Loadings(g, a)) < 1e-12
    # a small angle is kept: tilt one basis vector by 1e-10
    tilt = E[:, :2].copy()
    tilt[2, 0] = 1e-10
    assert M.subspace_distance(Loadings(G, tilt), Loadings(G, E[:, :2])) == pytest.approx(1e-10 / math.sqrt(2), rel=1e-6)
    with pytest.raises(ValueError):
        M.subspace_distance(Loadings(G, E[:, :1]), Loadings(G, E[:, :2]))


def test_explained_variance_loss():
    assert M.explained_variance_loss(Loadings(G, E[:, :2]), C) == 0.0
    # span(e1, e3) captures 6 of the best 8
    assert M.explained_variance_loss(Loadings(G, E[:, [0, 2]]), C) == pytest.approx(0.25)
    # rotation inside the top-2 plane loses nothing, though its per-vector error is 1
    r = np.stack([E[:, 0] + E[:, 1], E[:, 0] - E[:, 1]], axis=1)
    assert M.explained_variance_loss(Loadings(G, r), C) == pytest.approx(0.0, abs=1e-15)
    rng = np.random.default_rng(6)
    for _ in range(50):
        v = M.explained_variance_loss(Loadings(G, rng.normal(size=(4, 2))), C)
        assert -1e-12 <= v <= 1


# --- PCR -------------------------------------------------------------------


def test_pcr_batch():
    ids = np.arange(4)
    b = L([0, 0, 1, 1], Batches)
    assert M.pcr_batch(Embedding(ids, [[0.0], [0.0], [1.0], [1.0]]), b) == 1.0  # batch explains all
    assert M.pcr_batch(Embedding(ids, [[0.0], [1.0], [0.0], [1.0]]), b) == 0.0
    # dimension 1 all batch (SS 1), dimension 2 none (SS 4): 1 / 5
    assert M.pcr_batch(Embedding(ids, [[0.0, 0], [0, 2], [1, 0], [1, 2]]), b) == pytest.approx(0.2)
    rng = np.random.default_rng(7)
    x = rng.normal(size=(300, 6)) + 5
    bb = rng.integers(0, 5, 300)
    got = M.pcr_batch(Embedding(np.arange(300), x), L(bb, Batches))
    # against a least-squares regression on one-hot batches
    d = np.eye(5)[bb]
    fit = d @ np.linalg.lstsq(d, x, rcond=None)[0]
    want = ((fit - x.mean(0)) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    assert got == pytest.approx(want, abs=1e-12)
    rot = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    assert M.pcr_batch(Embedding(np.arange(300), x @ rot), L(bb, Batches)) == pytest.approx(got, abs=1e-12)
    with pytest.raises(ValueError):
        M.pcr_batch(Embedding(ids, np.ones((4, 2))), b)


# --- modularity and disconnected communities -------------------------------


def graph_of(edges, n, weights=None):
    r, c = np.array(edges).T
    w = np.ones(len(edges)) if weights is None else np.asarray(weights, float)
    return SimilarityGraph(np.arange(n), sp.csr_array((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)))


def test_modularity():
    # two triangles joined by one edge: m = 7. Q = 2 * (6/14 - (7/14)^2) = 5/14
    g = graph_of([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)], 6)
    two = L([0, 0, 0, 1, 1, 1])
    assert M.modularity(g, two) == pytest.approx(5 / 14)
    assert M.modularity(g, two, resolution=2.0) == pytest.approx(6 / 7 - 1.0)
    assert M.modularity(g, L([0] * 6)) == pytest.approx(0.0)  # one cluster
    # brute force over all pairs, with weights
    rng = np.random.default_rng(8)
    n = 30
    a = np.triu(rng.random((n, n)) * (rng.random((n, n)) < 0.3), 1)
    a = a + a.T
    c = rng.integers(0, 4, n)
    k, m2 = a.sum(1), a.sum()
    for gamma in (0.5, 1.0, 1.7):
        want = sum((a[i, j] - gamma * k[i] * k[j] / m2) for i in range(n) for j in range(n) if c[i] == c[j]) / m2
        assert M.modularity(SimilarityGraph(np.arange(n), sp.csr_array(a)), L(c), gamma) == pytest.approx(want, abs=1e-12)
    with pytest.raises(ValueError):
        M.modularity(SimilarityGraph(np.arange(2), sp.csr_array((2, 2))), L([0, 1]))


def test_disconnected_communities():
    # cluster a = {0,1,2}: 0-1 joined, 2 reachable only through cell 3 of b. b = {3,4}: joined. c = {5}.
    g = graph_of([(0, 1), (2, 3), (3, 4), (1, 3)], 6)
    r = M.disconnected_communities(g, L(["a", "a", "a", "b", "b", "c"]))
    assert r.communities == pytest.approx(1 / 3) and r.cells == 0.5
    assert M.disconnected_communities(g, L(["a", "a", "b", "b", "b", "c"])) == (0.0, 0.0)
    # graph connectivity of the same input shares the kernel: a has its largest piece 2 of 3
    assert list(M.graph_connectivity(g, L(["a", "a", "a", "b", "b", "c"])).per_label) == [2 / 3, 1.0, 1.0]


# --- loadings against loadings, neighbourhoods, graphs ----------------------


def test_loading_correlation_and_top_genes():
    z = np.array([[1.0, 0], [0, 1], [0, 0], [0, 0]])
    u = np.array([[-2.0, 1], [0, 1], [0, 0], [0, 0]])  # other sign and length; second at 45 degrees
    assert np.allclose(M.loading_correlation(Loadings(G, z), Loadings(G, u)), [1.0, math.sqrt(0.5)])
    with pytest.raises(ValueError):
        M.loading_correlation(Loadings(G, z), Loadings(G, np.zeros((4, 2))))
    a = np.array([[4.0], [-3], [2], [1]])
    b = np.array([[4.0], [1], [2], [-3]])
    assert M.top_gene_jaccard(Loadings(G, a), Loadings(G, a), top=2)[0] == 1.0
    assert M.top_gene_jaccard(Loadings(G, a), Loadings(G, b), top=2)[0] == pytest.approx(1 / 3)  # {0,1} vs {0,3}
    # ties (zeros): genes in order, so two sparse vectors with the same support agree fully
    s1, s2 = np.array([[5.0], [0], [0], [0]]), np.array([[-1.0], [0], [0], [0]])
    assert M.top_gene_jaccard(Loadings(G, s1), Loadings(G, s2), top=3)[0] == 1.0


def test_neighbourhood_agreement():
    ids = np.arange(6)
    e = Embedding(ids, np.arange(6.0)[:, None])
    assert (M.neighbourhood_agreement(e, e, ids, k=2) == 1.0).all()
    # stretching keeps every neighbourhood; a second dimension of other size is accepted
    assert (M.neighbourhood_agreement(Embedding(ids, np.c_[np.arange(6.0) * 9, np.zeros(6)]), e, ids, k=2) == 1.0).all()
    # cell 5 moved next to cell 0: around cell 0, {1, 2} becomes {5, 1}
    moved = Embedding(ids, np.array([0, 1, 2, 3, 4, 0.5])[:, None])
    assert M.neighbourhood_agreement(moved, e, [0], k=2)[0] == 0.5
    # tie at the k-th distance (cell 2: cells 1 and 3 at distance 1): row order, on both sides
    assert M.neighbourhood_agreement(e, e, [2], k=1)[0] == 1.0


def test_weighted_jaccard():
    a = graph_of([(0, 1), (1, 2)], 3, [1.0, 2.0])
    b = graph_of([(0, 1), (0, 2)], 3, [3.0, 1.0])
    assert M.weighted_jaccard(a, a) == 1.0
    assert M.weighted_jaccard(a, b) == pytest.approx(1 / 6)  # min: 1; max: 3 + 2 + 1
    assert M.weighted_jaccard(a, b) == M.weighted_jaccard(b, a)
    empty = SimilarityGraph(np.arange(3), sp.csr_array((3, 3)))
    assert M.weighted_jaccard(a, empty) == 0.0
    with pytest.raises(ValueError):
        M.weighted_jaccard(empty, empty)


def test_n_clusters():
    c = L(["a"] * 3 + ["b"] * 2 + ["c"])
    assert M.n_clusters(c) == 3 and M.n_clusters(c, min_cells=2) == 2 and M.n_clusters(c, min_cells=4) == 0


# --- bARI, AMI -------------------------------------------------------------

from scbrr_metrics.types import PValues, Truth


def test_balanced_ari():
    from sklearn.metrics import adjusted_rand_score

    # hand case: table a:(4,0) b:(1,1), rows rescaled to 3: (3,0), (1.5,1.5).
    # index 3.75, rows 6, columns 8.25, expected 3.3, max 7.125
    ref, clu = L(list("aaaabb")), L([0, 0, 0, 0, 0, 1])
    assert M.balanced_ari(ref, clu) == pytest.approx(0.45 / 3.825)
    rng = np.random.default_rng(9)
    for _ in range(50):
        t = np.repeat(np.arange(4), 10)  # balanced reference: bARI = ARI
        c = rng.integers(0, 5, 40)
        assert M.balanced_ari(L(t), L(c)) == pytest.approx(adjusted_rand_score(t, c), abs=1e-12)
        p = rng.permutation(40)
        assert M.balanced_ari(L(t[p]), L(c[p] + 7)) == pytest.approx(M.balanced_ari(L(t), L(c)), abs=1e-12)
    # losing a rare cluster costs more than the ARI says
    t = np.r_[np.zeros(95, int), np.ones(5, int)]
    merged = np.zeros(100, int)
    merged[0] = 1  # the rare cluster is merged into the large one, one stray cell
    assert M.balanced_ari(L(t), L(merged)) < 0.01
    assert M.balanced_ari(L(t), L(t)) == 1.0
    assert M.balanced_ari(L([0, 0, 0]), L([5, 5, 5])) == 1.0  # 0/0
    # min_cells drops the cells of small reference clusters first
    assert M.balanced_ari(L(t), L(merged), min_cells=50) == M.balanced_ari(L(t[:95]), L(merged[:95]))
    with pytest.raises(ValueError):
        M.balanced_ari(L(t), L(t), min_cells=96)


def test_ami_against_sklearn():
    from sklearn.metrics import adjusted_mutual_info_score as ami

    rng = np.random.default_rng(10)
    for _ in range(60):
        n = int(rng.integers(2, 80))
        a, b = rng.integers(0, 5, n), rng.integers(0, 7, n)
        if len(set(a)) == n or len(set(b)) == n:
            continue  # all singletons: scikit-learn's value differs by release (audit SK-A6)
        r = M.adjusted_mutual_information(L(a), L(b))
        assert r.arithmetic == pytest.approx(ami(a, b), abs=1e-10)
        assert r.max == pytest.approx(ami(a, b, average_method="max"), abs=1e-10)
    assert M.adjusted_mutual_information(L([0, 0, 1, 1]), L(["x", "x", "y", "y"])) == pytest.approx((1.0, 1.0))
    assert M.adjusted_mutual_information(L([0, 0, 0]), L([1, 1, 1])) == (1.0, 1.0)


# --- DE secondaries --------------------------------------------------------


def test_pvalues_type_and_order():
    with pytest.raises(ValueError):
        PValues([0, 1], [0.5, 1.5])
    with pytest.raises(ValueError):
        PValues([0, 1], [0.5, 0.1], statistic=[1.0, np.nan])
    p = PValues(np.arange(5), [0.0, 0.2, 0.0, np.nan, 0.0], statistic=[-3.0, 1, 9, np.nan, 3])
    assert list(p.order()) == [2, 0, 4, 1, 3]  # ties at 0 by |statistic|, then gene order; failed last
    assert list(PValues(np.arange(3), [0.0, 0.0, 0.0]).order()) == [0, 1, 2]


def test_neglog10p_error():
    g = np.arange(4)
    ref = PValues(g, [1e-2, 1e-4, 0.0, 1.0])
    assert M.neglog10p_error(PValues(g, [1e-3, 1e-4, 0.0, 1.0]), ref, p=1.0) == pytest.approx(1.0)
    assert M.neglog10p_error(PValues(g, [1e-2, 1e-4, 1e-305, 1.0]), ref, p=1.0) == 0.0  # both past the cap
    assert M.neglog10p_error(PValues(g, [1e-2, np.nan, 0.0, 1.0]), ref, p=1.0) == np.inf
    assert M.neglog10p_error(PValues(g, [1e-2, np.nan, 0.0, 1.0]), ref, p=0.75) == 0.0
    with pytest.raises(ValueError):
        M.neglog10p_error(ref, PValues(g, [1e-2, np.nan, 0.0, 1.0]))


def test_aucc_and_top_k_jaccard():
    g = np.arange(6)
    a = PValues(g, [0.01, 0.02, 0.03, 0.04, 0.05, 0.06])  # order 0 1 2 3 4 5
    assert M.aucc(a, a, k=4) == 1.0
    swapped = PValues(g, [0.02, 0.01, 0.03, 0.04, 0.05, 0.06])  # order 1 0 2 3 4 5: overlaps 0, 2, 3
    assert M.aucc(a, swapped, k=3) == pytest.approx(5 / 6)
    assert M.top_k_jaccard(a, swapped, k=3) == 1.0  # the order inside the top k is invisible here
    rev = PValues(g, a.values[::-1].copy())
    assert M.aucc(a, rev, k=3) == 0.0 and M.top_k_jaccard(a, rev, k=3) == 0.0
    assert M.top_k_jaccard(a, rev, k=4) == pytest.approx(2 / 6)
    # against the definition, on random rankings
    rng = np.random.default_rng(11)
    for _ in range(20):
        x, y = PValues(np.arange(50), rng.random(50)), PValues(np.arange(50), rng.random(50))
        ox, oy = np.argsort(x.values), np.argsort(y.values)
        want = sum(len(set(ox[:j]) & set(oy[:j])) for j in range(1, 21)) / 210
        assert M.aucc(x, y, k=20) == pytest.approx(want)
    # the statistic settles P values that underflowed
    zero = np.zeros(6)
    assert M.aucc(PValues(g, zero, statistic=[6, 5, 4, 3, 2, 1.0]), PValues(g, zero, statistic=[1, 2, 3, 4, 5, 6.0]), k=3) == 0.0


def test_bh_and_mcc():
    from scipy.stats import false_discovery_control
    from sklearn.metrics import matthews_corrcoef

    rng = np.random.default_rng(12)
    p = rng.random(200) ** 3
    assert np.allclose(M.bh_adjust(p), false_discovery_control(p))
    with_nan = np.r_[p, np.nan, np.nan]  # failed genes count in m
    assert np.allclose(M.bh_adjust(with_nan)[:200], M.bh_adjust(np.r_[p, 1.0, 1.0])[:200])
    assert np.isnan(M.bh_adjust(with_nan)[200:]).all()

    truth = rng.random(200) < 0.2
    p[truth] *= 1e-4
    g = np.arange(200)
    got = M.mcc(PValues(g, p), Truth(g, truth))
    assert got == pytest.approx(matthews_corrcoef(truth, false_discovery_control(p) < 0.05))
    assert 0.5 < got <= 1.0
    assert M.mcc(PValues(g, np.ones(200)), Truth(g, truth)) == 0.0  # nothing called
    perfect = np.where(truth, 0.0, 1.0)
    assert M.mcc(PValues(g, perfect), Truth(g, truth)) == 1.0
    failed = perfect.copy()
    failed[np.flatnonzero(truth)[0]] = np.nan  # a failed changed gene is a miss
    assert M.mcc(PValues(g, failed), Truth(g, truth)) < 1.0
    with pytest.raises(ValueError):
        Truth(g, truth.astype(int))


def test_genomic_inflation_and_failures():
    g = np.arange(1001)
    uniform = PValues(g, np.linspace(0, 1, 1001))
    assert M.genomic_inflation(uniform) == pytest.approx(1.0)
    assert M.genomic_inflation(PValues(g, np.linspace(0, 1, 1001) ** 2)) > 1.5  # P values too small
    # z-scores with standard deviation 2: lambda = 4
    from scipy.stats import norm

    z = 2 * norm.ppf(np.linspace(0.0005, 0.9995, 1001))
    assert M.genomic_inflation(PValues(g, 2 * norm.sf(np.abs(z)))) == pytest.approx(4.0, rel=1e-2)
    some_failed = uniform.values.copy()
    some_failed[[0, 1000]] = np.nan
    assert M.genomic_inflation(PValues(g, some_failed)) == pytest.approx(1.0)
    assert M.fraction_failed(PValues(g, some_failed)) == pytest.approx(2 / 1001)
    with pytest.raises(ValueError):
        M.genomic_inflation(PValues([0], [np.nan]))

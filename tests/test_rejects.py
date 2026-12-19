"""Every way an input or a call is refused. One line per rule."""

import numpy as np
import pytest
import scipy.sparse as sp

from scbrr_metrics import metrics as M
from scbrr_metrics.types import (
    Batches, DistanceGraph, Embedding, GeneCovariance, KnnLists, Labels, Loadings, Log2FoldChange, PValues, SimilarityGraph, Truth,
)

I3 = np.arange(3)
SYM = sp.csr_array([[0, 1.0, 0], [1.0, 0, 0], [0, 0, 0]])

BAD_INPUT = [
    lambda: Labels([[0, 1]], [0, 1]),  # ids not one-dimensional
    lambda: Labels(I3, [0, 1]),  # one value missing
    lambda: Labels(I3, [True, False, True]),  # booleans are not labels
    lambda: Labels(I3, np.array([1 + 2j, 0, 0])),
    lambda: Batches(I3, [0, -1, 0]),
    lambda: Embedding(I3, np.zeros((2, 2))),
    lambda: Embedding(I3, np.zeros(3)),
    lambda: Embedding(I3, [[0.0], [np.nan], [0.0]]),
    lambda: KnnLists([0.0], [[1]]),
    lambda: KnnLists([0], [[1.5]]),
    lambda: KnnLists([0, 1], [[1]]),
    lambda: KnnLists([0], [1]),
    lambda: KnnLists([0, 0], [[1], [1]]),
    lambda: KnnLists([-1], [[1]]),
    lambda: SimilarityGraph(np.arange(2), SYM),  # shape
    lambda: SimilarityGraph(I3, -SYM),  # negative weight
    lambda: DistanceGraph(I3, SYM * np.inf),
    lambda: DistanceGraph(I3, sp.csr_array([[0, 1.0, 0], [2.0, 0, 0], [0, 0, 0]])),  # weights differ by direction
    lambda: Loadings(I3, np.zeros((2, 1))),
    lambda: Loadings(I3, np.zeros((3, 4))),  # more components than genes
    lambda: Loadings(I3, np.zeros((3, 0))),
    lambda: Loadings(I3, [[1.0], [np.inf], [0.0]]),
    lambda: GeneCovariance(I3, np.eye(2)),
    lambda: GeneCovariance(I3, np.eye(3) * np.nan),
    lambda: GeneCovariance(I3, np.triu(np.ones((3, 3)))),
    lambda: GeneCovariance.of(I3, np.zeros((1, 3))),
    lambda: Log2FoldChange(I3, [0.0, 1.0]),
    lambda: PValues(I3, [0.1, 0.2]),
    lambda: PValues(I3, [0.1, -0.1, 0.2]),
    lambda: PValues(I3, [0.1, 0.2, 0.3], statistic=[1.0, 2.0]),
    lambda: Truth(I3, [True, False]),
    lambda: Truth(I3, [1, 0, 1]),
]


@pytest.mark.parametrize("make", BAD_INPUT)
def test_bad_input_is_refused(make):
    with pytest.raises(ValueError):
        make()


def test_inputs_are_not_altered_and_ids_are_frozen():
    values = np.array([3, 1, 3])
    lab = Labels(I3.copy(), values)
    assert list(lab.names) == [1, 3] and list(lab.codes) == [1, 0, 1] and values.tolist() == [3, 1, 3]
    with pytest.raises(ValueError):
        lab.ids[0] = 9
    with pytest.raises(AttributeError):
        lab.codes = None  # ty: ignore[invalid-assignment]
    # a graph given with explicit zeros or duplicate entries is normalised, not refused
    g = SimilarityGraph(np.arange(2), sp.coo_array(([0.5, 0.5, 1.0, 0.0], ([0, 0, 1, 1], [1, 1, 0, 1])), shape=(2, 2)))
    assert g.w.nnz == 2 and g.w[0, 1] == 1.0


E3 = Embedding(I3, np.arange(3.0)[:, None])
L3 = Labels(I3, [0, 0, 1])
B3 = Batches(I3, [0, 0, 1])
G4 = np.arange(4)
Z = Loadings(G4, np.eye(4)[:, :2])
P4 = PValues(G4, [0.1, 0.2, 0.3, 0.4])
EMPTY_L = Labels(np.arange(0), np.arange(0))

BAD_CALLS = [
    lambda: M.nvi(EMPTY_L, EMPTY_L),
    lambda: M.balanced_ari(EMPTY_L, EMPTY_L),
    lambda: M.recall_at_k(E3, KnnLists([0], [[1]]), k=3),
    lambda: M.recall_at_k(E3, KnnLists([0], [[1]]), k=0),
    lambda: M.recall_at_k(E3, KnnLists([7], [[1]]), k=1),
    lambda: M.neighbourhood_agreement(E3, E3, [0], k=3),
    lambda: M.neighbourhood_agreement(E3, E3, [3], k=1),
    lambda: M.neighbourhood_agreement(E3, E3, [0.0], k=1),
    lambda: M.clisi(E3, L3, [0], perplexity=0),
    lambda: M.ilisi(E3, B3, [[0]]),
    lambda: M.subspace_distance(Loadings(G4, np.ones((4, 2))), Z),  # rank 1
    lambda: M.explained_variance_loss(Z, GeneCovariance(G4, np.zeros((4, 4)))),
    lambda: M.loading_correlation(Loadings(G4, np.eye(4)[:, :1]), Z),
    lambda: M.top_gene_jaccard(Z, Z, top=5),
    lambda: M.top_gene_jaccard(Z, Z, top=0),
    lambda: M.aucc(P4, P4, k=5),
    lambda: M.top_k_jaccard(P4, P4, k=0),
    lambda: M.fraction_failed(PValues(np.arange(0), [])),
    lambda: M.percentile([], 0.5),
    lambda: M.percentile([1.0], 0.0),
    lambda: M.percentile([1.0], 1.5),
    lambda: M.agrees_with_exact_reference([], 0.5, True),
    lambda: M.agrees_with_exact_reference([np.nan], 0.5, True),
    lambda: M.agrees_with_stochastic_reference([np.nan], [0.1]),
]


@pytest.mark.parametrize("call", BAD_CALLS)
def test_bad_call_is_refused(call):
    with pytest.raises(ValueError):
        call()


def test_every_function_checks_the_kind_of_its_arguments():
    g = SimilarityGraph(I3, SYM)
    d = DistanceGraph(I3, SYM)
    for call in [
        lambda: M.nvi(L3, B3),  # ty: ignore[invalid-argument-type]
        lambda: M.balanced_ari(B3, L3),  # ty: ignore[invalid-argument-type]
        lambda: M.adjusted_mutual_information(L3, B3),  # ty: ignore[invalid-argument-type]
        lambda: M.recall_at_k(np.zeros((3, 1)), KnnLists([0], [[1]]), 1),  # ty: ignore[invalid-argument-type]
        lambda: M.recall_at_k(E3, [[1]], 1),  # ty: ignore[invalid-argument-type]
        lambda: M.modularity(d, L3),  # ty: ignore[invalid-argument-type]
        lambda: M.disconnected_communities(d, L3),  # ty: ignore[invalid-argument-type]
        lambda: M.weighted_jaccard(g, d),  # ty: ignore[invalid-argument-type]
        lambda: M.pcr_batch(E3, L3),  # ty: ignore[invalid-argument-type]
        lambda: M.per_vector_error(Z, np.eye(4)),  # ty: ignore[invalid-argument-type]
        lambda: M.subspace_distance(Z, np.eye(4)[:, :2]),  # ty: ignore[invalid-argument-type]
        lambda: M.log2fc_error(P4, P4),  # ty: ignore[invalid-argument-type]
        lambda: M.mcc(P4, [True] * 4),  # ty: ignore[invalid-argument-type]
        lambda: M.genomic_inflation([0.5]),  # ty: ignore[invalid-argument-type]
        lambda: M.n_clusters(B3),  # ty: ignore[invalid-argument-type]
    ]:
        with pytest.raises(TypeError):
            call()


def test_exact_agreement_rule():
    assert M.agrees_with_exact_reference([0.96, 0.95], 0.95, higher_is_better=True)
    assert not M.agrees_with_exact_reference([0.96, 0.94], 0.95, higher_is_better=True)  # every seed, not the mean
    assert M.agrees_with_exact_reference([1e-3, 1e-2], 1e-2, higher_is_better=False)
    assert not M.agrees_with_exact_reference([1e-3, 2e-2], 1e-2, higher_is_better=False)


def test_covariance_sparse_equals_dense_and_keeps_digits_with_large_means():
    rng = np.random.default_rng(0)
    x = rng.poisson(0.3, size=(500, 12)).astype(float)
    g = np.arange(12)
    want = np.cov(x, rowvar=False)
    for chunk in (4096, 7):
        assert np.allclose(GeneCovariance.of(g, sp.csr_array(x), chunk=chunk).c, want, rtol=1e-12, atol=1e-14)
        assert np.allclose(GeneCovariance.of(g, x, chunk=chunk).c, want, rtol=1e-12, atol=1e-14)
    # means of 1e8 against variances of about 0.3: the shortcut X'X - n*mean*mean' has no digit left
    far = x + 1e8
    assert np.allclose(GeneCovariance.of(g, far).c, want, rtol=1e-6, atol=1e-8)
    shortcut = (far.T @ far - len(far) * np.outer(far.mean(0), far.mean(0))) / (len(far) - 1)
    assert not np.allclose(shortcut, want, rtol=1e-2, atol=1e-2)

"""Metrics. Plain 64-bit numpy, written to be read; speed comes later.

Every public metric has a docstring with these fields (tests/test_metrics.py checks them):

    Paper: the publication that introduces the metric.
    Reference implementation: the code other people's numbers come from.
    Definition: the formula computed here.
    Departures: where this differs from the reference implementation, and the value
        chosen in degenerate cases. "None" if there are none.

A citation says how far it was checked: "checked <date>" means the source text or code
was read; otherwise the docstring names what was seen (preprint, abstract, secondary source).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.special import gammaln
from scipy.stats import chi2

from .types import (
    Batches, Embedding, GeneCovariance, KnnLists, Labels, Loadings, Log2FoldChange, PValues, SimilarityGraph, Truth, same_cells, typed,
)

DOC_FIELDS = ("Paper:", "Reference implementation:", "Definition:", "Departures:")


def _xlogx_sum(counts: np.ndarray) -> float:
    # fsum is exactly rounded, so the result does not depend on the order of the counts:
    # two partitions that differ only in label names give NVI = 0 exactly, not a few ulp.
    return math.fsum(int(c) * math.log(int(c)) for c in counts)


def _distances_from(x: np.ndarray, q: int) -> np.ndarray:
    """Euclidean distance from row q to every row, by direct differences (not
    |x|^2 + |y|^2 - 2xy, which cancels far from the origin). The entry of q itself is inf."""
    d = np.sqrt(((x - x[q]) ** 2).sum(axis=1))
    d[q] = np.inf
    return d


def percentile(values, p: float) -> float:
    """The one percentile of this library: the smallest value with at least a share p of
    the data at or below it. No interpolation, so the result is always an observed value
    (per-query recall has k + 1 possible values; an interpolated one would be none of them).

    Paper: Hyndman & Fan (1996), Am. Stat. 50:361-365, definition 1, p. 362: "the inverse of
        the empirical distribution function", no averaging (checked 2026-12-20).
    Reference implementation: numpy.quantile(method="inverted_cdf"); R quantile(type = 1).
    Definition: sorted(values)[ceil(p * n) - 1], for 0 < p <= 1.
    Departures: None. NaN in the input raises; infinite values are ordinary values.
    """
    v = np.asarray(values, dtype=float)
    if v.size == 0 or np.isnan(v).any() or not 0 < p <= 1:
        raise ValueError("need values without NaN and 0 < p <= 1")
    return float(np.quantile(v, p, method="inverted_cdf"))


class Nvi(NamedTuple):
    nvi: float
    split: float
    merge: float


@typed
def nvi(reference: Labels, clusters: Labels) -> Nvi:
    """Normalised variation of information between two partitions, with its two parts.

    Paper: Vinh, Epps & Bailey (2010), JMLR 11:2837-2854 (normalisation by the joint
        entropy; proof that it is a metric). VI itself: Meila (2007), J. Multivar. Anal.
        98:873-895, eq. (21) (checked 2026-12-20 on the author's revised manuscript).
        Vinh et al. (Table 3, Theorem 3) credit the formula and the first proof to
        Kraskov et al. (2005).
    Reference implementation: aricode::NVI (R). `~/phd/mcm/proofs/NVI.lean` holds the
        definition used here, with range, symmetry, invariance and triangle inequality proved.
    Definition: with T = reference, C = clusters, natural logarithm,
        split = H(C|T) / H(C,T)   large if a reference cluster is spread over several clusters
        merge = H(T|C) / H(C,T)   large if a cluster holds several reference clusters
        nvi   = split + merge = 1 - I(C;T) / H(C,T), in [0, 1]; 0 iff the partitions are equal.
    Departures: when H(C,T) = 0 (one cluster on both sides) all three values are 0;
        aricode returns NaN, 0, 1 or -1 there depending on n.
    """
    same_cells(reference, clusters)
    n = len(reference)
    if n == 0:
        raise ValueError("no cells")
    _, joint = np.unique(np.stack([reference.codes, clusters.codes]), axis=1, return_counts=True)
    s_joint = _xlogx_sum(joint)
    s_ref = _xlogx_sum(np.bincount(reference.codes))
    s_clu = _xlogx_sum(np.bincount(clusters.codes))
    h_joint = n * math.log(n) - s_joint  # n * H(C,T)
    if h_joint <= 0:
        return Nvi(0.0, 0.0, 0.0)
    # n*H(C|T) = s_ref - s_joint >= 0 in exact arithmetic; max() removes a negative ulp.
    split = max(s_ref - s_joint, 0.0) / h_joint
    merge = max(s_clu - s_joint, 0.0) / h_joint
    return Nvi(split + merge, split, merge)


@typed
def recall_at_k(embedding: Embedding, knn: KnnLists, k: int, eps: float = 1e-3) -> np.ndarray:
    """Recall@k of neighbour lists against exact search on the same embedding, per query cell.

    Paper: Aumuller, Bernhardsson & Faithfull (2020), Information Systems 87:101374,
        doi:10.1016/j.is.2019.02.006, Section 2.1, recall_eps (checked 2026-12-20 on
        arXiv:1807.05614v2).
    Reference implementation: ann-benchmarks, metric "epsilon"
        (`ann_benchmarks/plotting/metrics.py`, `epsilon_threshold`): a hit if
        d <= d_k * (1 + eps), default eps = 0.01. Its plain recall "k-nn" uses an absolute
        tolerance instead, d <= d_k + 1e-3 (checked 2026-12-20).
    Definition: for query cell q, let d_k be the Euclidean distance to its k-th nearest
        other cell. A returned cell j is a hit if d(q, j) <= (1 + eps) * d_k. The value
        is hits / k. So a cell tied with the k-th neighbour is a hit, whichever was returned.
    Departures: eps defaults to 1e-3 (registered report §3.7.2), not the 0.01 of
        ann-benchmarks. d(q, j) is recomputed from the returned row, as in ann-benchmarks
        (`runner.py`), but in 64-bit, as sqrt(sum((x_q - x_j)^2)); distances reported by
        the method are never read. In ann-benchmarks the queries are held out of the data;
        here q is a data row, is never a neighbour, and is removed by row, not by position.
        Only the first k entries of a list are read. A repeated row counts once
        (ann-benchmarks asserts that the candidates are unique). Rows that are
        negative or out of range are misses, as are entries missing from a short list.
    """
    x = embedding.x
    n = len(embedding)
    if not 1 <= k < n:
        raise ValueError(f"k = {k} with {n} cells")
    if (knn.queries >= n).any():
        raise ValueError("query row out of range")
    out = np.empty(len(knn.queries))
    # ponytail: one pass over all cells per query, O(queries * n * d). Block the
    # queries and use a selection per block when 10^4 queries on 10^6 cells is too slow.
    for r, q in enumerate(knn.queries):
        d = _distances_from(x, q)
        d_k = np.partition(d, k - 1)[k - 1]
        got = np.unique(knn.indices[r, :k])
        got = got[(got >= 0) & (got < n) & (got != q)]
        out[r] = (d[got] <= (1 + eps) * d_k).sum() / k
    return out


class PerLabel(NamedTuple):
    names: np.ndarray
    per_label: np.ndarray
    mean: float


def _pieces(graph, labels) -> tuple[np.ndarray, np.ndarray]:
    """Per label: number of connected components of its induced subgraph, and the size of
    the largest. One pass: drop the edges between labels, then components of what is left."""
    w = graph.w.tocoo()
    keep = labels.codes[w.row] == labels.codes[w.col]
    n = len(labels)
    inside = sp.csr_array((w.data[keep], (w.row[keep], w.col[keep])), shape=(n, n))
    _, comp = connected_components(inside, directed=False)
    comp_label = np.empty(comp.max() + 1, dtype=np.int64)
    comp_label[comp] = labels.codes  # every cell of a component has the same label
    sizes = np.bincount(comp)
    n_labels = len(labels.names)
    count = np.bincount(comp_label, minlength=n_labels)
    largest = np.zeros(n_labels, dtype=np.int64)
    np.maximum.at(largest, comp_label, sizes)
    return count, largest


@typed
def graph_connectivity(graph: SimilarityGraph, labels: Labels) -> PerLabel:
    """Share of each label's cells in the largest connected piece of the label's subgraph.

    Paper: Luecken et al. (2022), Nat. Methods 19:41-50, doi:10.1038/s41592-021-01336-8.
    Reference implementation: scib.metrics.graph_connectivity.
        `~/phd/mcm/proofs/GraphConnectivity.lean` holds the definition and its properties.
    Definition: for label c with cells V_c, take the subgraph induced by V_c and its
        largest connected component LCC_c. per_label[c] = |LCC_c| / |V_c|;
        mean = average over labels, each label weighing the same.
    Departures: the graph is undirected by type; scib takes strongly connected
        components of whatever it is given, which differs on a directed kNN graph.
        A label with one cell scores 1, so the minimum of the mean is not 0.
        Labels without cells cannot exist in `Labels`.
    """
    same_cells(graph, labels)
    _, largest = _pieces(graph, labels)
    scores = largest / np.bincount(labels.codes)
    return PerLabel(labels.names, scores, float(scores.mean()))


class PerVectorError(NamedTuple):
    error: float  # the maximum over components: the primary metric
    per_component: np.ndarray
    orthonormality: float  # max |Z'Z - I|; 0 for exact output


@typed
def per_vector_error(loadings: Loadings, covariance: GeneCovariance) -> PerVectorError:
    """Maximum normalised per-vector error of a PCA against the exact eigenvalues.

    Paper: Musco & Musco (2015), NeurIPS 28, "Randomized block Krylov methods for stronger
        and faster approximate singular value decomposition", arXiv:1504.05477, eq. (3):
        |u_i'AA'u_i - z_i'AA'z_i| <= eps * sigma_(k+1)^2 for every i. `error` is the smallest
        such eps (checked 2026-12-20 on the arXiv version).
    Reference implementation: none known; this one.
    Definition: C = gene covariance with eigenvalues l_1 >= l_2 >= ...; z_i = column i of
        the loadings, k columns. per_component[i] = |l_i - z_i'C z_i / z_i'z_i| / l_(k+1);
        error = max over i. It measures how well each returned direction solves the
        variance problem, not how close it is to one choice of eigenvector.
    Departures: the variance along z_i is divided by z_i'z_i, which changes nothing for unit
        vectors and removes the effect of 32-bit normalisation. Components are paired with
        eigenvalues in the order returned, not after sorting (open point of METRICS-REVIEW §3.1).
        The metric assumes orthonormal columns: max |Z'Z - I| is returned, and above 1e-3
        this raises. l_(k+1) <= 0 (rank at most k) raises. Needs more genes than components.
    """
    same_cells(loadings, covariance)
    z, c = loadings.z, covariance.c
    g, k = z.shape
    if k >= g:
        raise ValueError(f"{k} components with {g} genes: no eigenvalue k + 1")
    orth = float(np.abs(z.T @ z - np.eye(k)).max())
    if orth > 1e-3:
        raise ValueError(f"loadings are not orthonormal: max |Z'Z - I| = {orth:.3g}")
    lam = np.linalg.eigvalsh(c)[::-1]
    if lam[k] <= 0:
        raise ValueError("eigenvalue k + 1 is not positive")
    var = np.einsum("gi,gh,hi->i", z, c, z) / np.einsum("gi,gi->i", z, z)
    err = np.abs(lam[:k] - var) / lam[k]
    return PerVectorError(float(err.max()), err, orth)


_TIE = 1e-12  # relative to d^2; rounding of a 64-bit d^2 is about 1e-15


def _simpson(d2: np.ndarray, codes: np.ndarray, n_codes: int, perplexity: float) -> float:
    """Simpson index sum_b p_b^2 of the codes around one cell, with p_j proportional to
    exp(-beta * d_j^2) and beta such that the entropy of p is ln(perplexity)."""
    a = d2 - d2.min()  # logits -beta * a, largest exactly 0: nothing underflows to a zero sum
    # LISI is scale-free in `a`, so without this a spread of 1e-16 (rounding) is read like a
    # spread of 1. Differences the coordinates cannot resolve are ties.
    a[a <= _TIE * d2.max()] = 0.0
    target = math.log(perplexity)

    def weights(beta):
        w = np.exp(-beta * a)
        return w / w.sum()

    def entropy(beta):
        p = weights(beta)
        p = p[p > 0]
        return -float((p * np.log(p)).sum())

    ties = a == 0
    if math.log(ties.sum()) >= target or a.max() == 0:
        p = ties / ties.sum()  # the limit beta -> inf: the entropy cannot go below ln(ties)
    else:
        lo, hi = 0.0, 1.0 / a[a > 0].min()  # entropy(0) = ln(K) > target
        while entropy(hi) > target:
            hi *= 2.0
        # Bisection until no double lies strictly between lo and hi: no tolerance to choose.
        while lo < (mid := (lo + hi) / 2) < hi:
            lo, hi = (mid, hi) if entropy(mid) > target else (lo, mid)
        p = weights((lo + hi) / 2)
    # Normalise after grouping: with one value present this is s^2 / s^2 = 1 exactly,
    # where summing normalised weights gives 1 - ulp and a LISI below 1.
    s = np.bincount(codes, weights=p, minlength=n_codes)
    return float((s**2).sum() / s.sum() ** 2)


def _lisi(embedding, partition, queries, perplexity):
    same_cells(embedding, partition)
    x, n = embedding.x, len(embedding)
    queries = np.asarray(queries)
    k = 3 * perplexity
    if queries.dtype.kind not in "iu" or queries.ndim != 1 or (queries < 0).any() or (queries >= n).any():
        raise ValueError("queries must be rows of the embedding")
    if perplexity < 1 or n <= k:
        raise ValueError(f"perplexity {perplexity} needs {k} other cells, there are {n - 1}")
    out = np.empty(len(queries))
    # ponytail: exact search, one pass over all cells per query, as recall_at_k.
    for r, q in enumerate(queries):
        d = _distances_from(x, q)
        nn = np.argpartition(d, k - 1)[:k]
        out[r] = 1.0 / _simpson(d[nn] ** 2, partition.codes[nn], len(partition.names), perplexity)
    return out


_LISI_DOC = """

    Paper: Korsunsky et al. (2019), Nat. Methods 16:1289-1296, doi:10.1038/s41592-019-0619-0.
    Reference implementation: immunogenomics/lisi, `compute_lisi` (R and C++); harmonypy and
        scib carry ports of it.
    Definition: for a query cell, take its K = 3 * perplexity nearest other cells (exact,
        Euclidean). Weights p_j proportional to exp(-beta * d_j^2), with beta such that the
        entropy of p equals ln(perplexity). The value is 1 / sum_b (sum of p_j over
        neighbours with value b)^2: the effective number of values in the neighbourhood,
        between 1 and the number of values. One value per query row; no scaling, no median.
    Departures: decision D4 of METRICS-REVIEW.md (2026-12-19) is to follow the paper.
        - Gaussian kernel in d^2. The paper says "Gaussian kernel based distributions of
          neighborhoods" (Online Methods) and gives no formula; exp(-beta * d^2) is the
          reading of "Gaussian" taken here. The reference code (`src/utils.cpp`) uses exp(-beta * d)
          on the unsquared distance, so its values, and every published LISI, differ from
          these: per cell by up to 0.34, on average 0.03 to 0.05 lower
          (`~/phd/mcm/audit/libs/SUMMARY.md`, L1). Do not compare these numbers with
          published ones. Paper and code checked 2026-12-20.
          The package was run on 2026-12-20 (`refs/lisi.R`, 300 cells): iLISI here is
          higher by 0.036 on average and differs by up to 0.18 per cell; this gap is the
          kernel and the neighbour count only (tests/test_refs.py).
        - 64-bit, with the largest weight exactly 1. The reference sums weights in single
          precision, which underflows on large distances and can return values above the
          number of batches, below 1, or -1 (audit L2, L7).
        - K = 90 for perplexity 30; the reference takes 3 * perplexity - 1 = 89.
        - The cell itself is removed by row, not by position (duplicate points).
        - beta is solved to the resolution of a double; the reference stops at 50 steps or 1e-5.
        - If the ties at the smallest distance already carry entropy >= ln(perplexity), no
          beta exists; the weights are then uniform over those ties (the limit beta -> inf).
        - Squared distances within 1e-12 (relative to the largest of the K) of the smallest
          are ties. LISI depends only on the differences of d^2 relative to their spread,
          so without this rule neighbours that are equidistant up to rounding get weights
          decided by the rounding. The sensitivity to the coordinates is about
          d_1^2 / (d_K^2 - d_1^2) in general.
    """


def _with_lisi_doc(f):
    f.__doc__ = (f.__doc__ or "") + _LISI_DOC
    return f


@_with_lisi_doc
@typed
def ilisi(embedding: Embedding, batches: Batches, queries, perplexity: int = 30) -> np.ndarray:
    """iLISI: effective number of batches around each query cell. Higher = batches mixed."""
    return _lisi(embedding, batches, queries, perplexity)


@_with_lisi_doc
@typed
def clisi(embedding: Embedding, labels: Labels, queries, perplexity: int = 30) -> np.ndarray:
    """cLISI: effective number of labels around each query cell. 1 = labels separated."""
    return _lisi(embedding, labels, queries, perplexity)


@typed
def log2fc_error(method: Log2FoldChange, reference: Log2FoldChange, p: float = 0.95) -> float:
    """Error of the log2 fold change against the reference of the same model: a percentile over genes.

    Paper: none for this statistic; it is defined in the registered report §3.7.5. The paper
        cited there, Santacatterina et al. (2026), Nat. Commun. 17:7734,
        doi:10.1038/s41467-026-74451-9, compares DEVIL on GPU and CPU by the Pearson
        correlation of per-gene log fold changes (Supplementary Fig. 1C), not by a
        percentile of absolute differences (checked 2026-12-20).
    Reference implementation: none known; this one.
    Definition: percentile p (see `percentile`) over genes of |method - reference|, in log2 units.
    Departures: the genes are those of the reference, and every one counts. A gene where the
        method has NaN or an infinite value has infinite error, so a method cannot gain by
        failing on hard genes; with more than a share 1 - p of failed genes the result is inf.
        The reference must be finite on every gene: subset both to its finite genes before.
        Both inputs must be in log2; natural-log coefficients have to be divided by ln 2 first.
    """
    same_cells(method, reference)
    if not np.isfinite(reference.values).all():
        raise ValueError("reference has genes without a finite value")
    with np.errstate(invalid="ignore"):
        err = np.abs(method.values - reference.values)
    err[~np.isfinite(method.values)] = np.inf
    return percentile(err, p)


def _orthonormal(z: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(z)
    if np.abs(np.diag(r)).min() <= 1e-12 * np.abs(np.diag(r)).max():
        raise ValueError("loadings do not have full column rank")
    return q


@typed
def subspace_distance(loadings: Loadings, reference: Loadings) -> float:
    """Distance between the spans of two sets of loadings: root mean square of the sines of
    the principal angles. 0 = same subspace, 1 = orthogonal subspaces.

    Paper: Bjorck & Golub (1973), Math. Comp. 27:579-594 (principal angles and how to compute them).
    Reference implementation: scipy.linalg.subspace_angles.
    Definition: with P, P_ref the orthogonal projectors onto the two spans (gene space) and
        k components each, ||P - P_ref||_F / sqrt(2k) = sqrt(mean_i sin^2(theta_i)).
    Departures: computed as ||(I - Q_ref Q_ref')Q||_F / sqrt(k) from orthonormal bases Q, which
        keeps small angles (sqrt(1 - cos^2) cannot go below about 1e-8). The spans are taken
        by QR, so the columns need not be orthonormal, only independent; a rotation or a
        rescaling of the components inside the span does not change the value.
        Both inputs must have the same number of components.
    """
    same_cells(loadings, reference)
    if loadings.z.shape != reference.z.shape:
        raise ValueError(f"{loadings.z.shape[1]} components against {reference.z.shape[1]}")
    q, qr = _orthonormal(loadings.z), _orthonormal(reference.z)
    resid = q - qr @ (qr.T @ q)
    return float(np.linalg.norm(resid) / math.sqrt(q.shape[1]))


@typed
def explained_variance_loss(loadings: Loadings, covariance: GeneCovariance) -> float:
    """Share of the attainable variance that the span of the loadings misses.

    Paper: the bound is Ky Fan (1949), Proc. Natl Acad. Sci. USA 35:652-655,
        doi:10.1073/pnas.35.11.652, Theorem 1 (checked 2026-12-20);
        as a PCA accuracy measure, the registered report §3.7.1.
    Reference implementation: none known; this one.
    Definition: 1 - tr(P C) / (l_1 + ... + l_k), with P the orthogonal projector onto the
        span of the k loadings and l_i the largest eigenvalues of the covariance C.
        In [0, 1]; 0 iff the span captures as much variance as the best k-dimensional one.
    Departures: the value is not clamped: an exact PCA can give about -1e-16.
        A rotation of the components inside their span does not change it.
    """
    same_cells(loadings, covariance)
    q = _orthonormal(loadings.z)
    k = q.shape[1]
    best = np.linalg.eigvalsh(covariance.c)[::-1][:k].sum()
    if best <= 0:
        raise ValueError("the covariance has no variance")
    return float(1.0 - np.einsum("gi,gh,hi->", q, covariance.c, q) / best)


@typed
def pcr_batch(embedding: Embedding, batches: Batches) -> float:
    """Share of the variance of an embedding that the batch explains.

    Paper: Buttner et al. (2019), Nat. Methods 16:43-49, doi:10.1038/s41592-018-0254-1
        (principal component regression). Checked 2026-12-20 on the preprint only
        (bioRxiv 10.1101/200345, Methods): Var(C|B) = sum_i Var(C|PC_i) * R^2(PC_i|B).
    Reference implementation: scib.metrics.pcr; the original is kBET, `R/pcRegression.R`.
    Definition: sum over dimensions of the between-batch sum of squares, divided by the sum
        over dimensions of the total sum of squares. This is the R^2 of regressing each
        dimension on the batch, weighted by the variance of the dimension. In [0, 1].
    Departures: no PCA of the embedding is taken: the value is the same in any rotation,
        so the PCA is not needed. scib (`pc_regression`) takes a PCA with n_comps = 50
        and weights R^2 by each component's share of the variance of the retained
        components. With at most 50 dimensions all are retained and the value should equal
        this one (the formula is tested, scib itself was not run); with more, or on a truncated X_pca, it
        differs (`~/phd/mcm/audit/op_batch_integration/SUMMARY.md`, PCR-1).
        An embedding without variance raises.
    """
    same_cells(embedding, batches)
    xc = embedding.x - embedding.x.mean(axis=0)
    total = float((xc**2).sum())
    if total <= 0:
        raise ValueError("the embedding has no variance")
    size = np.bincount(batches.codes)
    sums = np.zeros((len(size), xc.shape[1]))
    np.add.at(sums, batches.codes, xc)
    return float((sums**2 / size[:, None]).sum() / total)


@typed
def modularity(graph: SimilarityGraph, clusters: Labels, resolution: float = 1.0) -> float:
    """Modularity of a partition on a weighted undirected graph, with a resolution parameter.

    Paper: Reichardt & Bornholdt (2006), Phys. Rev. E 74:016110, eqs. (2), (10), (16)
        (resolution parameter gamma on the null-model term; stated for unweighted graphs
        and summed over i != j); Newman & Girvan (2004), Phys. Rev. E 69:026113, eq. (5)
        (modularity). Both checked 2026-12-20 on the arXiv versions.
    Reference implementation: igraph, Graph.modularity(weights=, resolution=).
    Definition: A = symmetric weight matrix, k_i = sum_j A_ij, 2m = sum_ij A_ij,
        Q = (1/2m) * sum_ij (A_ij - resolution * k_i k_j / 2m) * [c_i = c_j]
          = sum over clusters of  W_c / 2m - resolution * (K_c / 2m)^2,
        W_c = weight inside cluster c (each edge in both directions), K_c = sum of k_i in c.
    Departures: None against igraph. leidenalg's RBConfigurationVertexPartition.quality()
        is the same sum without the 1/2m, so 2m times this value (read in
        `RBConfigurationVertexPartition.cpp`; the second formula in its Python docstring
        is half of that). Self-loops cannot occur
        (the type rejects them), so their convention does not arise. A graph without edges raises.
    """
    same_cells(graph, clusters)
    w = graph.w.tocoo()
    two_m = float(w.data.sum())
    if two_m <= 0:
        raise ValueError("the graph has no edges")
    n_c = len(clusters.names)
    same = clusters.codes[w.row] == clusters.codes[w.col]
    inside = np.bincount(clusters.codes[w.row[same]], weights=w.data[same], minlength=n_c)
    degree = np.bincount(clusters.codes[w.row], weights=w.data, minlength=n_c)
    return float((inside / two_m - resolution * (degree / two_m) ** 2).sum())


class Disconnected(NamedTuple):
    communities: float  # share of clusters that are not connected
    cells: float  # share of cells in such clusters


@typed
def disconnected_communities(graph: SimilarityGraph, clusters: Labels) -> Disconnected:
    """Share of clusters whose cells are not all connected to each other inside the cluster.

    Paper: Traag, Waltman & van Eck (2019), Sci. Rep. 9:5233, doi:10.1038/s41598-019-41695-z
        (Louvain can return such communities; Leiden guarantees it does not).
    Reference implementation: none known; this one.
    Definition: a cluster is disconnected if the subgraph induced by its cells has more than
        one connected component. `communities` = disconnected clusters / clusters;
        `cells` = cells in disconnected clusters / cells.
    Departures: None. A cluster of one cell is connected. The report does not say which of
        the two shares it means (METRICS-REVIEW §3.4), so both are returned.
    """
    same_cells(graph, clusters)
    count, _ = _pieces(graph, clusters)
    bad = count > 1
    return Disconnected(float(bad.mean()), float(np.bincount(clusters.codes)[bad].sum() / len(clusters)))


def _same_shape(loadings, reference):
    same_cells(loadings, reference)
    if loadings.z.shape != reference.z.shape:
        raise ValueError(f"{loadings.z.shape[1]} components against {reference.z.shape[1]}")


@typed
def loading_correlation(loadings: Loadings, reference: Loadings) -> np.ndarray:
    """Absolute cosine between each loading vector and the reference vector of the same rank.

    Paper: Tsuyuzaki et al. (2020), Genome Biol. 21:9, doi:10.1186/s13059-019-1900-3.
    Reference implementation: none published (rikenbit/onlinePCA-experiments holds only
        the PCA runs; checked 2026-12-20).
    Definition: per component i, |z_i . u_i| / (|z_i| |u_i|), in [0, 1]. The sign of a
        component is arbitrary, hence the absolute value.
    Departures: the paper (Results, Fig. 5a) takes the absolute inner product of unit
        vectors, as here, but for the cell-wise PCs and for all pairs of components. Here
        it is applied to loadings, and only the same-rank pair (the diagonal) is returned.
        Low by construction when two eigenvalues are close: the vectors then rotate freely.
    """
    _same_shape(loadings, reference)
    z, u = loadings.z, reference.z
    norms = np.linalg.norm(z, axis=0) * np.linalg.norm(u, axis=0)
    if (norms == 0).any():
        raise ValueError("a loading vector is zero")
    return np.minimum(np.abs((z * u).sum(axis=0)) / norms, 1.0)


@typed
def top_gene_jaccard(loadings: Loadings, reference: Loadings, top: int = 50) -> np.ndarray:
    """Overlap of the genes with the largest absolute loadings, per component.

    Paper: Tsuyuzaki et al. (2020), Genome Biol. 21:9, doi:10.1186/s13059-019-1900-3.
    Reference implementation: none published (rikenbit/onlinePCA-experiments holds only
        the PCA runs; checked 2026-12-20).
    Definition: per component i, |A_i & B_i| / |A_i | B_i|, with A_i, B_i the `top` genes
        of largest |loading| in the method and in the reference.
    Departures: the paper (Results, Fig. 5b) reports the number of genes in common among
        the top 500 by |loading|, for all pairs of components. Here it is the Jaccard index
        c / (2 * top - c), default top = 50, same-rank pairs only.
        Among equal |loading| (zeros of a sparse vector) the gene that comes first
        in the gene order is taken, so the sets always have exactly `top` genes.
    """
    _same_shape(loadings, reference)
    g, k = loadings.z.shape
    if not 1 <= top <= g:
        raise ValueError(f"top = {top} with {g} genes")
    out = np.empty(k)
    for i in range(k):
        a, b = (set(np.argsort(-np.abs(m[:, i]), kind="stable")[:top].tolist()) for m in (loadings.z, reference.z))
        out[i] = len(a & b) / len(a | b)
    return out


@typed
def neighbourhood_agreement(embedding: Embedding, reference: Embedding, queries, k: int = 15) -> np.ndarray:
    """Share of each query cell's k nearest cells in the reference embedding that are also
    among its k nearest in the other embedding. Both searches are exact and done here.

    Paper: Lee & Verleysen (2009), Neurocomputing 72:1431-1443,
        doi:10.1016/j.neucom.2008.12.017 (K-ary neighbourhood preservation Q_NX(K), eq. 25,
        stated through the co-ranking matrix; it equals the mean over all points of this
        value; checked 2026-12-20 on the author copy).
    Reference implementation: none standard; `~/phd/biofx-sc-metrics` knn_recall is the same function.
    Definition: per query q, |N_k(q; embedding) & N_k(q; reference)| / k, with N_k the k
        nearest other cells by Euclidean distance.
    Departures: this is not `recall_at_k`: distances in two embeddings cannot be compared,
        so a hit is the same cell, not a near enough one. Cells tied at the k-th distance are
        taken in row order, in both embeddings. The two embeddings may differ in dimension.
    """
    same_cells(embedding, reference)
    n = len(embedding)
    queries = np.asarray(queries)
    if queries.dtype.kind not in "iu" or queries.ndim != 1 or (queries < 0).any() or (queries >= n).any():
        raise ValueError("queries must be rows of the embedding")
    if not 1 <= k < n:
        raise ValueError(f"k = {k} with {n} cells")
    rows = np.arange(n)
    out = np.empty(len(queries))
    for r, q in enumerate(queries):
        a, b = (np.lexsort((rows, _distances_from(e.x, q)))[:k] for e in (embedding, reference))
        out[r] = len(np.intersect1d(a, b)) / k
    return out


@typed
def weighted_jaccard(graph: SimilarityGraph, reference: SimilarityGraph) -> float:
    """Overlap of two weighted graphs on the same cells.

    Paper: Ruzicka (1958), Biologia (Bratislava) 13:647-661, for the weighted form of the
        Jaccard index (original not seen: it is not online; formula and attribution as in
        Levy, Shalom & Chalamish, arXiv:2408.07706).
    Reference implementation: none known; this one.
    Definition: sum over cell pairs of min(w, w') / sum over cell pairs of max(w, w'),
        an absent edge having weight 0. In [0, 1]; 1 iff the graphs are equal.
    Departures: the report names the metric without a formula (METRICS-REVIEW §3.2); this
        is one value for the whole graph, not a mean over cells. Two graphs without edges raise.
    """
    same_cells(graph, reference)
    union = graph.w.maximum(reference.w).sum()
    if union <= 0:
        raise ValueError("both graphs have no edges")
    return float(graph.w.minimum(reference.w).sum() / union)


@typed
def n_clusters(clusters: Labels, min_cells: int = 1) -> int:
    """Number of clusters with at least `min_cells` cells.

    Paper: none.
    Reference implementation: none.
    Definition: the count of distinct values held by at least `min_cells` cells.
    Departures: None. The report counts populations and clusters with a minimum of 50
        cells for the resolution target; pass min_cells=50 for that count.
    """
    return int((np.bincount(clusters.codes) >= min_cells).sum())


def _table(reference, clusters):
    """Contingency table, rows = reference values, columns = cluster values."""
    same_cells(reference, clusters)
    if len(reference) == 0:
        raise ValueError("no cells")
    t = np.zeros((len(reference.names), len(clusters.names)))
    np.add.at(t, (reference.codes, clusters.codes), 1.0)
    return t


def _ari(t: np.ndarray, n: float) -> float:
    """Hubert-Arabie index of a table that may hold real numbers: C(x, 2) = x(x - 1)/2."""
    pairs = lambda x: x * (x - 1.0) / 2.0
    index, a, b = pairs(t).sum(), pairs(t.sum(axis=1)).sum(), pairs(t.sum(axis=0)).sum()
    expected = a * b / pairs(n) if n > 1 else 0.0
    largest = (a + b) / 2.0
    # largest == expected only when both sides are one group, or both all singletons.
    return 1.0 if largest == expected else float((index - expected) / (largest - expected))


@typed
def balanced_ari(reference: Labels, clusters: Labels, min_cells: int = 1) -> float:
    """Adjusted Rand index in which every reference cluster weighs the same, whatever its size.

    Paper: Maan et al. (2024), Nat. Biotechnol. 42:1899-1908, doi:10.1038/s41587-023-02097-9
        (journal Methods not read; the preprint, bioRxiv 10.1101/2022.10.06.511156
        §7.1.2, rescales each reference cluster to the mean size, keeps n, and states no
        rounding; its formulas are images and were not seen). ARI: Hubert & Arabie (1985), J. Classif. 2:193-218.
    Reference implementation: hsmaan/balanced-clustering, `balanced_adjusted_rand_index`.
    Definition: build the contingency table (rows = reference clusters). Multiply each row
        by (n / K) / row sum, K = number of reference clusters, so every row sums to n / K
        and the table still sums to n. The value is the Hubert-Arabie ARI of that table,
        with C(x, 2) = x(x - 1)/2 for real x. Equal to the ARI when the reference is balanced.
        Not symmetric: `reference` is the side that is balanced.
    Departures: the package scales rows to round(n / K), truncates the rescaled cells to
        integers (`utils/contingency.py`, lines 69-72) and keeps the original n (line 111;
        code checked 2026-12-20), which hides errors in large clusters and reads higher, by 0.02 to 0.13 at n = 90
        to 500 and 0.0002 to 0.002 at 28k to 162k cells
        (`~/phd/biofx-sc-metrics/tests/test_balanced_ari.py`). Here the rescaling is exact.
        The package was run on 2026-12-20 (`refs/bari.py`): where the rescaled table is whole
        numbers the two are equal; elsewhere its rounding accounts for the whole gap, and
        it returns -0.003 for a single cluster on 299 cells (tests/test_refs.py).
        `min_cells` drops the cells of reference clusters smaller than that before anything
        else (the report uses 50). When the expected and the maximum index coincide (one
        group on both sides, or all singletons on both sides) the value is 1, as
        `~/phd/mcm/proofs/ARI.lean` derives for the ARI.
    """
    t = _table(reference, clusters)
    t = t[t.sum(axis=1) >= min_cells]
    n = t.sum()
    if n == 0:
        raise ValueError(f"no reference cluster has {min_cells} cells")
    t = t * (n / len(t) / t.sum(axis=1))[:, None]
    return _ari(t, n)


class Ami(NamedTuple):
    arithmetic: float  # normalised by the mean of the two entropies (scikit-learn's default; AMI_sum of the paper)
    max: float  # normalised by the larger entropy (aricode, poem; AMI_max of the paper)


@typed
def adjusted_mutual_information(reference: Labels, clusters: Labels) -> Ami:
    """Mutual information of two partitions, corrected for chance, under both normalisations in use.

    Paper: Vinh, Epps & Bailey (2010), JMLR 11:2837-2854.
    Reference implementation: sklearn.metrics.adjusted_mutual_info_score (average_method
        "arithmetic" and "max"); aricode::AMI for the max form.
    Definition: (I - E[I]) / (norm - E[I]), with E[I] the exact expected mutual information
        over all tables with the observed margins (hypergeometric model), natural logarithm,
        and norm = (H(T) + H(C)) / 2 or max(H(T), H(C)). 1 = equal, about 0 = chance,
        can be negative. Symmetric.
    Departures: None against scikit-learn: one group on both sides gives 1, and a denominator
        within machine epsilon of 0 is moved to +-epsilon. aricode returns NaN or 1 in the
        first case depending on n. The report does not say which normalisation it means
        (METRICS-REVIEW D10), so both are returned.
    """
    t = _table(reference, clusters)
    n = int(t.sum())
    a, b = t.sum(axis=1).astype(int), t.sum(axis=0).astype(int)
    if len(a) == 1 and len(b) == 1:
        return Ami(1.0, 1.0)
    h = lambda c: math.log(n) - _xlogx_sum(c) / n
    h_t, h_c = h(a), h(b)
    mi = h_t + h_c - h(t[t > 0].astype(int))
    lf = gammaln(np.arange(n + 1) + 1.0)  # ln k!
    emi = 0.0
    # ponytail: Python loop over the cells of the table, vectorised over the count x.
    for ai in a:
        for bj in b:
            x = np.arange(max(1, ai + bj - n), min(ai, bj) + 1)
            log_p = lf[ai] + lf[bj] + lf[n - ai] + lf[n - bj] - lf[n] - lf[x] - lf[ai - x] - lf[bj - x] - lf[n + x - ai - bj]
            emi += float((x / n * np.log(n * x / (ai * bj)) * np.exp(log_p)).sum())

    def adjust(norm):
        den = norm - emi
        den = min(den, -np.finfo(float).eps) if den < 0 else max(den, np.finfo(float).eps)
        return (mi - emi) / den

    return Ami(adjust((h_t + h_c) / 2), adjust(max(h_t, h_c)))


# --- differential expression ------------------------------------------------


@typed
def neglog10p_error(method: PValues, reference: PValues, p: float = 0.95, cap: float = 300.0) -> float:
    """Error of -log10 P against the reference of the same model: a percentile over genes.

    Paper: the registered report §3.7.5; no earlier source known.
    Reference implementation: none known; this one.
    Definition: percentile p (see `percentile`) over genes of
        |min(-log10 P_method, cap) - min(-log10 P_reference, cap)|.
    Departures: the report gives no rule for P = 0 (METRICS-REVIEW §3.5). -log10 P is cut
        at `cap`, so P values that underflowed to 0 in both compare as equal; 300 is near
        the smallest double (about 1e-308). A gene the method failed on (NaN) has infinite
        error. The reference must have a P value for every gene.
    """
    same_cells(method, reference)
    if np.isnan(reference.values).any():
        raise ValueError("reference has genes without a P value")
    with np.errstate(divide="ignore"):
        m, r = (np.minimum(-np.log10(x.values), cap) for x in (method, reference))
    return percentile(np.where(np.isnan(m), np.inf, np.abs(m - r)), p)


def _top_k(a: PValues, b: PValues, k: int):
    same_cells(a, b)
    if not 1 <= k <= len(a):
        raise ValueError(f"k = {k} with {len(a)} genes")
    return a.order()[:k], b.order()[:k]


@typed
def aucc(method: PValues, reference: PValues, k: int = 500) -> float:
    """Area under the concordance curve of two rankings of genes by significance.

    Paper: Squair et al. (2021), Nat. Commun. 12:5692, Methods; k = 500 there
        (checked 2026-12-20).
    Reference implementation: neurorestore/DE-analysis, `R/functions/calculate_overlap.R`
        (method = "aucc"); ties in P broken by |test statistic|, as here (checked 2026-12-20).
    Definition: for j = 1..k let overlap(j) = number of genes in the top j of both rankings.
        AUCC = sum_j overlap(j) / (k (k + 1) / 2). 1 = same order in the top k, 0 = disjoint top k.
    Departures: the report glosses this as "the overlap of the 500 most significant genes";
        that is overlap(k) / k, which ignores the order inside the top k and is `top_k_jaccard`
        up to the denominator. Genes are ranked by `PValues.order()`: ties in P by |statistic|
        if given, then by gene order; failed genes last. The authors' code instead removes
        genes with NA P value or statistic from both lists before ranking, and replaces
        P = 0 by the smallest positive P, so those genes tie. On a fixture with tied P values
        and neither NA nor 0 the two agree (`refs/aucc.R`, tests/test_refs.py).
    """
    top_a, top_b = _top_k(method, reference, k)
    seen_a, seen_b = set(), set()
    overlap = area = 0
    for x, y in zip(top_a.tolist(), top_b.tolist()):
        overlap += (x in seen_b) + (y in seen_a) + (x == y)
        seen_a.add(x)
        seen_b.add(y)
        area += overlap
    return area / (k * (k + 1) / 2)


@typed
def top_k_jaccard(a: PValues, b: PValues, k: int = 500) -> float:
    """Jaccard index of the k most significant genes of two runs.

    Paper: none specific; the registered report §3.7.5 (reruns with the same seed).
    Reference implementation: none; this one.
    Definition: |A & B| / |A | B|, with A, B the top k genes of each run.
    Departures: None. Ranking and ties as in `aucc`.
    """
    top_a, top_b = _top_k(a, b, k)
    both = len(np.intersect1d(top_a, top_b))
    return both / (2 * k - both)


@typed
def fraction_failed(pvalues: PValues) -> float:
    """Share of genes for which the method returned no P value.

    Paper: none.
    Reference implementation: none.
    Definition: genes with NaN / genes.
    Departures: the report says "the fit does not converge". A method that reports a P value
        for a fit it flags as not converged must set that P value to NaN to be counted here.
    """
    if len(pvalues) == 0:
        raise ValueError("no genes")
    return float(np.isnan(pvalues.values).mean())


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted P values. NaN stays NaN but counts as a test.

    Paper: Benjamini & Hochberg (1995), J. R. Stat. Soc. B 57:289-300.
    Reference implementation: R stats::p.adjust(method = "BH").
    Definition: with m tests and P values sorted increasingly, adjusted p_(i) =
        min over j >= i of min(1, m * p_(j) / j).
    Departures: m is the number of genes including the failed ones (R's default drops NA
        from m; here it is p.adjust(p, "BH", n = length(p)); run in R 4.6.2 on 2026-12-20,
        equal values). A method cannot shrink its
        multiplicity by failing.
    """
    p = np.asarray(p, dtype=float)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok], kind="stable")]
    scaled = p[order] * len(p) / np.arange(1, len(order) + 1)
    out = np.full(len(p), np.nan)
    out[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return out


@typed
def mcc(pvalues: PValues, truth: Truth, alpha: float = 0.05) -> float:
    """Matthews correlation coefficient of the genes called at a false discovery rate.

    Paper: Matthews (1975), Biochim. Biophys. Acta 405:442-451 (abstract only; formula
        not seen there, it is the one printed in the next paper); as a summary of
        a confusion matrix, Chicco & Jurman (2020), BMC Genomics 21:6, doi:10.1186/s12864-019-6413-7.
    Reference implementation: sklearn.metrics.matthews_corrcoef.
    Definition: a gene is called if its Benjamini-Hochberg adjusted P value (see `bh_adjust`)
        is below alpha. With TP, FP, FN, TN against `truth`,
        (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)).
    Departures: the adjustment is done here from the raw P values, over all genes; a method's
        own adjusted values are not read. A failed gene is not called. A zero denominator
        (nothing called, everything called, or truth all one kind) gives 0, as scikit-learn.
    """
    same_cells(pvalues, truth)
    called = bh_adjust(pvalues.values) < alpha  # NaN compares false
    t = truth.changed
    tp, fp = float((called & t).sum()), float((called & ~t).sum())
    fn, tn = float((~called & t).sum()), float((~called & ~t).sum())
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


@typed
def genomic_inflation(pvalues: PValues) -> float:
    """Genomic inflation factor of the P values of a null dataset. 1 = calibrated, above 1 = too small P values.

    Paper: Devlin & Roeder (1999), Biometrics 55:997-1004, §2.2.1 (genomic control; lambda
        estimated as (median |Y_i| / 0.675)^2 from the test statistics Y_i, which equals
        median(Y_i^2) / 0.455 for chi-square statistics; checked 2026-12-20).
    Reference implementation: none standard; in R, qchisq(median(p), 1, lower.tail = FALSE) / qchisq(0.5, 1).
    Definition: the chi-square (1 degree of freedom) quantile of the median P value, divided
        by the median of that distribution (0.4549...).
    Departures: computed from P values mapped back to chi-square quantiles; the paper uses
        the test statistics directly. Failed genes (NaN) are left out, the only metric here
        that drops them: they
        have no P value to take a median of; report `fraction_failed` next to it. The median
        is the usual one (mean of the two middle values), not `percentile`. Discrete P values
        at low counts bias the value; nothing is done about it. A median of 0 gives inf.
    """
    p = pvalues.values[~np.isnan(pvalues.values)]
    if p.size == 0:
        raise ValueError("no gene has a P value")
    return float(chi2.isf(np.median(p), 1) / chi2.isf(0.5, 1))


def agrees_with_exact_reference(values, threshold: float, higher_is_better: bool) -> bool:
    """Agreement rule of §3.7 for an exact reference (PCA, neighbour search).

    Paper: the registered report, §3.7 "Agreement with the reference".
    Reference implementation: this one.
    Definition: `values` holds the primary metric of each seed of the method. The method
        agrees if every seed meets the threshold: value <= threshold for an error,
        value >= threshold for a recall.
    Departures: None. No values, or a NaN, raises.
    """
    v = np.asarray(values, dtype=float)
    if v.size == 0 or np.isnan(v).any():
        raise ValueError("need at least one value, and no NaN")
    return bool((v >= threshold).all() if higher_is_better else (v <= threshold).all())


def agrees_with_stochastic_reference(method_vs_reference, reference_vs_reference) -> bool:
    """Agreement rule of §3.7 for a reference that depends on the seed.

    Paper: the registered report, §3.7 "Agreement with the reference".
    Reference implementation: this one.
    Definition: D is the primary metric between two runs (lower = closer). The method
        agrees if median(D over method-reference pairs) <= max(D over reference-reference pairs).
    Departures: None. With no reference pairs (one reference seed) this raises.
    """
    m = np.asarray(method_vs_reference, dtype=float)
    r = np.asarray(reference_vs_reference, dtype=float)
    if m.size == 0 or r.size == 0 or np.isnan(m).any() or np.isnan(r).any():
        raise ValueError("need at least one value on each side, and no NaN")
    return bool(np.median(m) <= r.max())

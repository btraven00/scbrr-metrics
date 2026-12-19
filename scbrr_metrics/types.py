"""Input types. Each one validates on construction, so a metric never sees bad input.

The classes are distinct on purpose: a function that takes `Batches` rejects `Labels`,
and one that takes `DistanceGraph` rejects `SimilarityGraph` (scib's graph LISI gave
similarities to Dijkstra as edge lengths). There is no implicit conversion between them.

Constructors take anything numpy can read. The attributes are read-only arrays, and an
object cannot be changed after it is built.
"""

from __future__ import annotations

import functools
import inspect
import typing
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import ArrayLike


def _ro(a: np.ndarray) -> np.ndarray:
    """A read-only view. The caller's own array stays writable."""
    v = a.view()
    v.setflags(write=False)
    return v


def _ids(ids: ArrayLike) -> np.ndarray:
    a = np.asarray(ids)
    if a.ndim != 1:
        raise ValueError("ids must be one-dimensional")
    if len(np.unique(a)) != len(a):
        raise ValueError("ids are not unique")
    return _ro(a)


class _Frozen:
    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} cannot be changed after construction")

    def _set(self, **attributes: Any) -> None:
        for name, value in attributes.items():
            object.__setattr__(self, name, value)


class _Cells(_Frozen):
    """Anything with one entry per id (cells; genes for the gene-level types)."""

    ids: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)


def same_cells(*xs: _Cells) -> None:
    """Raise unless all inputs hold the same ids in the same order.

    Inputs are never reordered silently: align them yourself, on the ids.
    """
    for x in xs[1:]:
        if len(x) != len(xs[0]) or not np.array_equal(x.ids, xs[0].ids):
            raise ValueError(f"{type(xs[0]).__name__} and {type(x).__name__} do not hold the same ids in the same order")


class _Partition(_Cells):
    values: np.ndarray  # one value per cell, as given
    names: np.ndarray  # distinct values, sorted; every one has at least one cell
    codes: np.ndarray  # index into names, per cell

    def __init__(self, ids: ArrayLike, values: ArrayLike) -> None:
        cells = _ids(ids)
        v = np.asarray(values)
        if v.shape != cells.shape:
            raise ValueError(f"{len(cells)} cells but values of shape {v.shape}")
        kind = v.dtype.kind
        if kind not in "iufUO":
            raise ValueError(f"unsupported dtype {v.dtype}")
        if kind == "f" and np.isnan(v).any():
            raise ValueError("missing value (NaN)")
        if kind == "O" and any(x is None or x != x for x in v):
            raise ValueError("missing value (None or NaN)")
        if kind == "i" and (v < 0).any():
            raise ValueError("negative value: unassigned cells are not accepted")
        names, codes = np.unique(v, return_inverse=True)
        self._set(ids=cells, values=_ro(v), names=_ro(names), codes=_ro(codes.astype(np.int64)))


class Labels(_Partition):
    """Cell types or clusters."""


class Batches(_Partition):
    """Donor, site, lane: what integration should remove."""


class Embedding(_Cells):
    """Dense cells x dimensions matrix, 64-bit, finite."""

    x: np.ndarray

    def __init__(self, ids: ArrayLike, x: ArrayLike) -> None:
        cells = _ids(ids)
        m = np.asarray(x, dtype=np.float64)
        if m.ndim != 2 or m.shape[0] != len(cells):
            raise ValueError(f"{len(cells)} cells but matrix of shape {m.shape}")
        if not np.isfinite(m).all():
            raise ValueError("embedding has NaN or infinite values")
        self._set(ids=cells, x=_ro(m))


class KnnLists(_Frozen):
    """Neighbour lists returned by a search, for some query cells.

    `queries[r]` is the row (in the searched embedding) of the cell that list `r`
    belongs to. `indices[r]` are rows of its neighbours, nearest first. Entries may be
    wrong in any way (self, duplicates, -1 padding, out of range): the metric counts
    them as misses. Distances reported by the method are not stored: no metric trusts them.
    """

    queries: np.ndarray
    indices: np.ndarray

    def __init__(self, queries: ArrayLike, indices: ArrayLike) -> None:
        q = np.asarray(queries)
        i = np.asarray(indices)
        if q.dtype.kind not in "iu" or i.dtype.kind not in "iu":
            raise ValueError("queries and indices must be integers")
        if q.ndim != 1 or i.ndim != 2 or i.shape[0] != len(q):
            raise ValueError(f"{q.shape} queries but indices of shape {i.shape}")
        if len(np.unique(q)) != len(q) or (q < 0).any():
            raise ValueError("queries must be distinct, non-negative rows")
        self._set(queries=_ro(q.astype(np.int64)), indices=_ro(i.astype(np.int64)))


class _Graph(_Cells):
    w: sp.csr_array  # symmetric, positive weights, no self-loops

    def __init__(self, ids: ArrayLike, w: Any) -> None:
        cells = _ids(ids)
        m = sp.csr_array(w, dtype=np.float64)
        n = len(cells)
        if m.shape != (n, n):
            raise ValueError(f"{n} cells but graph of shape {m.shape}")
        m.sum_duplicates()
        m.eliminate_zeros()
        if not np.isfinite(m.data).all() or (m.data < 0).any():
            raise ValueError("edge weights must be finite and positive")
        if m.diagonal().any():
            raise ValueError("graph has self-loops")
        if (m != m.T).nnz:
            raise ValueError("graph is not symmetric: symmetrise it explicitly, the rule changes the metric")
        self._set(ids=cells, w=m)


class SimilarityGraph(_Graph):
    """Undirected graph whose weights grow with closeness (connectivities, SNN)."""


class DistanceGraph(_Graph):
    """Undirected graph whose weights are lengths (for shortest paths)."""


class Loadings(_Cells):
    """PCA loadings: genes x components, one column per component, in the order returned."""

    z: np.ndarray

    def __init__(self, ids: ArrayLike, z: ArrayLike) -> None:
        genes = _ids(ids)
        m = np.asarray(z, dtype=np.float64)
        if m.ndim != 2 or m.shape[0] != len(genes) or not 1 <= m.shape[1] <= m.shape[0]:
            raise ValueError(f"{len(genes)} genes but loadings of shape {m.shape}")
        if not np.isfinite(m).all():
            raise ValueError("loadings have NaN or infinite values")
        self._set(ids=genes, z=_ro(m))


class GeneCovariance(_Cells):
    """Covariance between genes of the centred, unscaled input, 64-bit, symmetric."""

    c: np.ndarray

    def __init__(self, ids: ArrayLike, c: ArrayLike) -> None:
        genes = _ids(ids)
        m = np.asarray(c, dtype=np.float64)
        g = len(genes)
        if m.shape != (g, g) or not np.isfinite(m).all():
            raise ValueError(f"{g} genes but covariance of shape {m.shape}, or values not finite")
        if not np.array_equal(m, m.T):
            raise ValueError("covariance is not symmetric")
        self._set(ids=genes, c=_ro(m))

    @classmethod
    def of(cls, genes: ArrayLike, x: Any, chunk: int = 4096) -> GeneCovariance:
        """From a cells x genes matrix, dense or scipy sparse: (X - mean)'(X - mean) / (n - 1).

        Rows are centred before they are multiplied, `chunk` rows at a time, so nothing
        is cancelled afterwards. The shortcut (X'X - n*mean*mean')/(n - 1) loses digits
        when gene means are large against the variances; it is not used.
        """
        n, g = x.shape
        if n < 2:
            raise ValueError("need at least two cells")
        mean = np.asarray(x.sum(axis=0), dtype=np.float64).ravel() / n
        c = np.zeros((g, g))
        for start in range(0, n, chunk):
            block = x[start : start + chunk]
            block = np.asarray(block.toarray() if sp.issparse(block) else block, dtype=np.float64) - mean
            c += block.T @ block
        c /= n - 1
        return cls(genes, (c + c.T) / 2)


class Log2FoldChange(_Cells):
    """One log2 fold change per gene. NaN or infinite = the fit failed for that gene:
    failure is data here, and the metric decides what it costs."""

    values: np.ndarray

    def __init__(self, ids: ArrayLike, values: ArrayLike) -> None:
        genes = _ids(ids)
        v = np.asarray(values, dtype=np.float64)
        if v.shape != genes.shape:
            raise ValueError(f"{len(genes)} genes but values of shape {v.shape}")
        self._set(ids=genes, values=_ro(v))


class PValues(_Cells):
    """One P value per gene, in [0, 1]. NaN = the fit failed for that gene.

    `statistic`, if given, is the test statistic behind each P value (larger absolute
    value = stronger evidence). It only breaks ties between equal P values, which at 10^6
    cells are common: many P values underflow to 0.
    """

    values: np.ndarray
    statistic: np.ndarray | None

    def __init__(self, ids: ArrayLike, values: ArrayLike, statistic: ArrayLike | None = None) -> None:
        genes = _ids(ids)
        v = np.asarray(values, dtype=np.float64)
        if v.shape != genes.shape:
            raise ValueError(f"{len(genes)} genes but values of shape {v.shape}")
        ok = ~np.isnan(v)
        if ((v[ok] < 0) | (v[ok] > 1)).any():
            raise ValueError("P values must be in [0, 1], or NaN for a failed fit")
        t = None
        if statistic is not None:
            t = np.asarray(statistic, dtype=np.float64)
            if t.shape != v.shape or np.isnan(t[ok]).any():
                raise ValueError("statistic must have one value per gene, not NaN where P is given")
            t = _ro(t)
        self._set(ids=genes, values=_ro(v), statistic=t)

    def order(self) -> np.ndarray:
        """Gene rows from the most to the least significant. Equal P values are ordered by
        |statistic| (largest first) if there is one, then by gene order. Failed genes come last."""
        failed = np.isnan(self.values)
        t = np.zeros(len(self)) if self.statistic is None else -np.abs(np.where(failed, 0.0, self.statistic))
        return np.lexsort((np.arange(len(self)), t, np.where(failed, np.inf, self.values)))


class Truth(_Cells):
    """Which genes were changed in a semi-synthetic dataset."""

    changed: np.ndarray

    def __init__(self, ids: ArrayLike, changed: ArrayLike) -> None:
        genes = _ids(ids)
        c = np.asarray(changed)
        if c.dtype != bool or c.shape != genes.shape:
            raise ValueError("changed must be one boolean per gene")
        self._set(ids=genes, changed=_ro(c))


F = typing.TypeVar("F", bound=typing.Callable[..., Any])


def typed(f: F) -> F:
    """Check at call time that each argument is an instance of its annotated class.

    Python does not enforce annotations, and the benchmark modules are scripts that no
    type checker reads. Only annotations that are classes of this module are checked.
    """
    hints = {k: v for k, v in typing.get_type_hints(f).items() if isinstance(v, type) and v.__module__ == __name__}
    sig = inspect.signature(f)
    fname = getattr(f, "__name__", "function")

    @functools.wraps(f)
    def g(*args: Any, **kwargs: Any) -> Any:
        for name, value in sig.bind(*args, **kwargs).arguments.items():
            if name in hints and not isinstance(value, hints[name]):
                raise TypeError(f"{fname}: {name} must be {hints[name].__name__}, got {type(value).__name__}")
        return f(*args, **kwargs)

    return typing.cast(F, g)

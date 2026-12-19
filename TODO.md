# TODO

Open questions and work not started, as of 2026-12-19. Section numbers refer to
`~/phd/scbrr-manuscript/METRICS-REVIEW.md` (the review of manuscript v3, §3.7).

## Needs a decision before code

- [ ] **PWC** (review §3.3): when a cell has as many neighbours inside its label as outside, is it weakly
  connected (poem: purity ≤ 0.5) or not (manuscript: "more outside than inside")? Also k = 10 (poem) or k = 15 (manuscript).
- [ ] **AMSP** (review §3.3):
  - hop count or weighted path length?
  - what value do unreachable pairs get?
  - "a sample of m cells per label": paths inside the whole label subgraph from sampled sources, or inside the sampled subgraph?
- [ ] **Fuzzy graph builder** (review §3.2): bandwidth search (iterations, tolerance), local connectivity, is self in the neighbour list?
- [ ] **SNN graph builder** (review §3.2): do neighbour sets include self? It changes every Jaccard value and what survives the 1/15 cut.
- [ ] **Marchenko–Pastur count** (review §3.1): the edge is for unit-variance genes and the PCA is unscaled, so it needs the
  eigenvalues of the correlation matrix. Count over all components or the first k?
- [ ] **Relative eigenvalue gap** (review §3.1): denominator λ_k or λ_(k+1)?

## No definition in the manuscript yet

- [ ] **BESTest**: which block model (Bernoulli or Poisson, degree-corrected or not), how edge weights enter, the P-value formula, generator and seed.
- [ ] **Area under TPR against FDR**: iCOBRA defines no area. Use AUPRC (as the design table says), or define the curve.
- [ ] **AUROC of marker genes**: which markers, which score, tie rule.
- [ ] **PCA error between reruns**: the per-vector error is defined against exact eigenvalues, not between two runs.
  Candidate: `subspace_distance` between reruns.

## Choices made in the code that you have not confirmed

- [ ] **Per-vector error**: components are paired with eigenvalues in the order returned (alternative: sort by variance first).
- [ ] **AMI**: both normalisations are returned; the manuscript should name one (review D10).
- [ ] **Convergence**: a non-converged fit must have P = NaN to be counted by `fraction_failed`. Alternative: a flag field in `PValues`.
- [ ] **AUCC ties**: equal P values are ordered by |statistic|. With gene-specific degrees of freedom (dreamlet) this is not the order of the true P values.
- [ ] **Loading correlation**: cosine, not Pearson. Check which one Tsuyuzaki et al. (2020) use.
- [ ] **Weighted graph Jaccard**: Σ min / Σ max over the whole graph; the manuscript gives no formula.
- [ ] **Disconnected communities**: share of clusters and share of cells are both returned; the manuscript should name one.
- [ ] **LISI**: 90 neighbours (the `lisi` package takes 89); squared distances within 1e-12 of the smallest are ties.
- [ ] **Recall, LISI median**: the mean and the median over the random part of the query sample are left to the caller.

## Citations marked "(not checked)" in docstrings

Open the paper and confirm the definition, then remove the mark.

- [ ] Meilă (2007), VI
- [ ] Aumüller et al. (2020) and the ann-benchmarks code path, recall
- [ ] Musco & Musco (2015), per-vector error
- [ ] Korsunsky et al. (2019): that the paper states a Gaussian kernel (rests on `~/phd/mcm/audit/libs`, L1)
- [ ] Santacatterina et al. (2026), logFC error
- [ ] Hyndman & Fan (1996), percentile definition 1
- [ ] Ky Fan (1949)
- [ ] Büttner et al. (2019), PCR
- [ ] Reichardt & Bornholdt (2006); Newman & Girvan (2004)
- [ ] Tsuyuzaki et al. (2020) benchmark code
- [ ] Lee & Verleysen (2009)
- [ ] Ružička (1958)
- [ ] Maan et al. (2024): the bARI formula is the one `~/phd/biofx-sc-metrics` read from the package
- [ ] Squair et al. (2021), AUCC
- [ ] Matthews (1975); Devlin & Roeder (1999)
- [ ] R `p.adjust` handling of NA

## Not started

- [ ] Benchmark module entrypoint: read stage outputs into the types, write the metrics records.
- [x] `GeneCovariance.of` for a sparse matrix: rows are centred in chunks, so there is no cancellation (2026-12-19).
- [x] `agrees_with_exact_reference` (2026-12-19).
- [ ] Blocked exact search for `recall_at_k`, `ilisi`, `clisi`, `neighbourhood_agreement` (now one pass over all cells per query).
- [ ] LISI diagnostic d²₁ / (d²₉₀ − d²₁) per query cell, if conditioning on real embeddings is in doubt.
- [ ] First commit.

## Checks

Both must pass before a commit:

    uv run pytest --cov     # fails below 100% line and branch coverage
    uv run ty check         # package and tests

A test that passes the wrong kind on purpose carries `# ty: ignore[...]`. An ignore that ty
no longer needs is an error, so those lines also test that ty rejects the call.

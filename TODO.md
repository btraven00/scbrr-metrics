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
- [ ] **Weighted graph Jaccard**: Σ min / Σ max over the whole graph; the manuscript gives no formula.
- [ ] **Disconnected communities**: share of clusters and share of cells are both returned; the manuscript should name one.
- [ ] **LISI**: 90 neighbours (the `lisi` package takes 89); squared distances within 1e-12 of the smallest are ties.
- [ ] **Recall, LISI median**: the mean and the median over the random part of the query sample are left to the caller.

## Citations: checked 2026-12-20

Every citation was opened; each docstring now says what was read. What is left:

- [ ] Büttner et al. (2019), PCR: read on the preprint only. Open the Nat. Methods Methods section.
- [ ] Maan et al. (2024), bARI: journal Methods not read; the preprint's formulas are images and were not seen.
- [ ] Matthews (1975): abstract only.
- [ ] Ružička (1958): not online; formula taken from a secondary source (arXiv:2408.07706).
- [ ] Björck & Golub (1973): bibliographic details only.
- [ ] Benjamini & Hochberg (1995): bibliographic details only.

## Found by the citation check: text to fix in the manuscript

- [ ] **§3.7.5**: the P95 of |log2FC difference| is not "as described in Santacatterina et al. (2026)". That paper
  compares GPU and CPU by Pearson correlation of per-gene LFC (Supplementary Fig. 1C). The metric is defined by the
  report itself. The reference list lacks the paper: Nat. Commun. 17:7734, doi:10.1038/s41467-026-74451-9.
- [ ] **Loading correlation, top-gene overlap**: Tsuyuzaki et al. (2020) compare cell-wise PCs (not loadings), for all
  pairs of components, and count genes in common among the top 500 (not Jaccard of the top 50). No comparison code is
  published. Say the two metrics are adapted from that paper, or change them to match it.
- [ ] **Recall, eps = 1e-3**: ann-benchmarks uses d <= d_k (1 + 0.01) for "epsilon" and d <= d_k + 1e-3 for plain
  recall. Ours is the multiplicative rule with 1e-3: the report's own choice. Its queries are also held out of the data.
- [ ] **LISI kernel (D4)**: the paper says only "Gaussian kernel based distributions", with no formula.
- [ ] **Disconnected communities**: Traag et al. (2019) report a share of communities ("up to 16%"), not of cells.
- [ ] **NVI**: Vinh et al. (2010) credit the formula and the first metric proof to Kraskov et al. (2005).
- [ ] **AUCC**: the authors' code drops genes with NA before ranking; here failed genes are ranked last.

## Not started

- [ ] Benchmark module entrypoint: read stage outputs into the types, write the metrics records.
- [x] `GeneCovariance.of` for a sparse matrix: rows are centred in chunks, so there is no cancellation (2026-12-19).
- [x] `agrees_with_exact_reference` (2026-12-19).
- [ ] Blocked exact search for `recall_at_k`, `ilisi`, `clisi`, `neighbourhood_agreement` (now one pass over all cells per query).
- [ ] LISI diagnostic d²₁ / (d²₉₀ − d²₁) per query cell, if conditioning on real embeddings is in doubt.
- [x] First commit (2026-12-19).

## Comparison with the original implementations

`refs/` holds a pixi environment that runs the original code on the files in `refs/fixtures/`
and writes `refs/results/*.json` (committed). `tests/test_refs.py` reads the results, so the
tests need neither pixi nor R. To rerun: `cd refs && pixi run all`.

- [x] AUCC against neurorestore/DE-analysis: equal to 15 digits at k = 10, 50, 300 (2026-12-20).
- [x] LISI search against harmonypy 0.0.10 `compute_simpson` on squared distances: within 7e-6 (in pytest, 2026-12-20).
- [x] PCR against the scib formula written in numpy (in pytest, 2026-12-20). scib itself not run.
- [x] NVI and AMI (max form) against aricode 1.1.0: equal to 1e-12 on three cases, one of them a single cluster (2026-12-20).
- [x] bARI against balanced-clustering (own pixi environment, Python 3.10): equal where the rescaled table is whole
  numbers; elsewhere a gap up to 0.013 on 300 cells, reproduced exactly from its rounding rules (2026-12-20).
- [x] LISI against the `lisi` R package at a pinned commit: harmonypy's port equals the package (6e-6), and the port's
  search on squared distances of 90 neighbours equals ours (7e-6). Gap to the package on 300 cells: iLISI +0.036 on
  average, up to 0.18 per cell; cLISI up to 0.03 (2026-12-20).
- [ ] PCR against scib itself; graph connectivity against scib.
- [x] BH against R `p.adjust(n = length(p))` with missing values: equal to 1e-15 (2026-12-20).

## Checks

Both must pass before a commit:

    uv run pytest --cov     # fails below 100% line and branch coverage
    uv run ty check         # package and tests

A test that passes the wrong kind on purpose carries `# ty: ignore[...]`. An ignore that ty
no longer needs is an error, so those lines also test that ty rejects the call.

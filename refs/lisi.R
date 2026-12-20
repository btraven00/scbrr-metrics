# LISI by the reference package (Korsunsky et al. 2019), built from a pinned commit into .cache/.
commit = "a917556310d8d2c66833dcc35aa3d0f4d1b6e0f4"
src = ".cache/LISI"
lib = ".cache/rlib"
if (!dir.exists(src)) stopifnot(system2("git", c("clone", "-q", "https://github.com/immunogenomics/LISI", src)) == 0)
stopifnot(system2("git", c("-C", src, "checkout", "-q", commit)) == 0)
dir.create(lib, showWarnings = FALSE, recursive = TRUE)
# The package asks for C++11 and current Armadillo needs C++14: compile its "C++11" as C++14.
# The source is not changed.
writeLines("CXX11STD = -std=gnu++14", ".cache/Makevars")
Sys.setenv(R_MAKEVARS_USER = normalizePath(".cache/Makevars"))
if (!dir.exists(file.path(lib, "lisi"))) stopifnot(system2("R", c("CMD", "INSTALL", "--no-docs", paste0("--library=", lib), src)) == 0)
library(lisi, lib.loc = lib)
x = read.csv("fixtures/embedding.csv")
X = as.matrix(x[, grep("^x", names(x))])
res = compute_lisi(X, x[, c("batch", "label")], c("batch", "label"), perplexity = 30)
jsonlite::write_json(
  list(source = "immunogenomics/LISI", commit = commit, R = R.version.string,
       input = "fixtures/embedding.csv", perplexity = 30, ilisi = res$batch, clisi = res$label),
  "results/lisi.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)

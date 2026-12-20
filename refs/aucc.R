# AUCC by the authors' own function (Squair et al. 2021), at a pinned commit.
# The repository has no licence, so the file is downloaded, not copied here.
suppressMessages({library(dplyr); library(purrr); library(magrittr); library(forcats)})
commit = "167f55a5bff09f23cfd5b535763e13db2bc278b3"
path = "R/functions/calculate_overlap.R"
src = tempfile(fileext = ".R")
download.file(paste0("https://raw.githubusercontent.com/neurorestore/DE-analysis/", commit, "/", path), src, quiet = TRUE)
source(src)
a = read.csv("fixtures/de_a.csv")
b = read.csv("fixtures/de_b.csv")
ks = c(10, 50, 300)
# cor_method is not used for AUCC, but its default (a vector of two) is an error in R >= 4.2.
values = sapply(ks, function(k) calculate_overlap(a, b, method = "aucc", k = k, cor_method = "pearson"))
jsonlite::write_json(
  list(source = "neurorestore/DE-analysis", commit = commit, file = path, R = R.version.string,
       inputs = c("fixtures/de_a.csv", "fixtures/de_b.csv"), k = ks, aucc = values),
  "results/aucc.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)

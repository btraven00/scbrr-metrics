# Benjamini-Hochberg by R stats::p.adjust, with the missing values counted in m and without.
x = read.csv("fixtures/pvalues.csv")
jsonlite::write_json(
  list(source = "stats::p.adjust", R = R.version.string, input = "fixtures/pvalues.csv",
       counting_na = p.adjust(x$p, "BH", n = length(x$p)), default = p.adjust(x$p, "BH")),
  "results/bh.json", digits = NA, pretty = TRUE, na = "null")

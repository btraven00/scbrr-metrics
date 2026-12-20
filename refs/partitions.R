# NVI and AMI by aricode (Chiquet, Rigaill & Sundqvist), each column against `ref`.
x = read.csv("fixtures/partitions.csv")
cols = setdiff(names(x), "ref")
one = function(f) sapply(cols, function(col) f(factor(x$ref), factor(x[[col]])))  # aricode rejects character labels
jsonlite::write_json(
  list(source = "aricode", version = as.character(packageVersion("aricode")), R = R.version.string,
       input = "fixtures/partitions.csv", clusters = cols,
       nvi = one(aricode::NVI), ami = one(aricode::AMI), nmi_max = one(function(a, b) aricode::NMI(a, b, "max"))),
  "results/partitions.json", digits = NA, auto_unbox = TRUE, pretty = TRUE, na = "null")

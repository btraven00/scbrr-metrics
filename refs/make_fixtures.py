"""Inputs shared by the original implementations (refs/*.R) and by tests/test_refs.py.
Plain arithmetic, no random numbers, so the files are the same on every machine."""

import csv
import math
from pathlib import Path

OUT = Path(__file__).parent / "fixtures"


def de_table(name: str, a: int, b: int, shift: float) -> None:
    # 300 genes, 101 distinct P values (so ties), no zero P and no missing value.
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gene", "p_val", "p_val_adj", "test_statistic", "avg_logFC"])
        for i in range(300):
            p = ((i * a) % 101 + 1) / 1000
            stat = (i * b) % 97 - 48 + shift
            w.writerow([f"g{i:03d}", p, p, stat, stat])


def partitions() -> None:
    # 300 cells. ref: 5 clusters of unequal size. mixed: unrelated to ref by construction.
    # split: every ref cluster cut in two (merge part must be 0). one: a single cluster.
    # exact: two clusters such that the table, with rows rescaled to 300 / 5 = 60, is whole numbers.
    with open(OUT / "partitions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ref", "mixed", "split", "one", "exact"])
        start = [0, 150, 230, 270, 295]
        cut = [100, 40, 30, 15, 2]  # cells of each ref cluster that go to e0, the rest to e1
        for i in range(300):
            ref = 0 if i < 150 else 1 if i < 230 else 2 if i < 270 else 3 if i < 295 else 4
            exact = "e0" if i - start[ref] < cut[ref] else "e1"
            w.writerow([f"t{ref}", f"m{(i * 7) % 11 % 4}", f"s{ref}{i % 2}", "all", exact])


def pvalues() -> None:
    # 200 P values with ties; every 9th is missing (a failed gene).
    with open(OUT / "pvalues.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gene", "p"])
        for i in range(200):
            w.writerow([f"g{i:03d}", "NA" if i % 9 == 4 else ((i * 29) % 67 + 1) ** 2 / 4624])


def embedding() -> None:
    # 300 cells in 5 dimensions: a Kronecker sequence (fractional parts of multiples of square
    # roots), three labels well apart in x0, three batches slightly shifted in x1.
    with open(OUT / "embedding.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch", "label", "x0", "x1", "x2", "x3", "x4"])
        for i in range(300):
            x = [((i + 1) * math.sqrt(q)) % 1 for q in (2, 3, 5, 7, 11)]
            batch, label = i % 3, (i * 7 % 300) // 100
            x[0] += 1.5 * label
            x[1] += 0.3 * batch
            w.writerow([f"b{batch}", f"l{label}", *(repr(v) for v in x)])


if __name__ == "__main__":
    embedding()
    partitions()
    pvalues()
    de_table("de_a.csv", 37, 53, 0.5)
    de_table("de_b.csv", 41, 59, 0.25)

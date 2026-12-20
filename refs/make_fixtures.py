"""Inputs shared by the original implementations (refs/*.R) and by tests/test_refs.py.
Plain arithmetic, no random numbers, so the files are the same on every machine."""

import csv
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


if __name__ == "__main__":
    de_table("de_a.csv", 37, 53, 0.5)
    de_table("de_b.csv", 41, 59, 0.25)

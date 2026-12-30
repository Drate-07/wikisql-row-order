"""Recalculate every score in the README from the saved answers.

Needs only Python 3.8+, no packages and no GPU:  python check_results.py
"""
import csv
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
PHASE_1_ROWS = 2421  # validation rows 0 to 2420 are phase 1, the rest are phase 2
GROUPS = [
    ("First 5,000 rows", ["first_rows_seed42", "first_rows_seed123", "first_rows_seed456"]),
    ("Random rows, phase 1 only", [f"phase1_sample{i}_seed42" for i in (1, 2, 3)]),
    ("Random rows, sample 42, 3 seeds", [f"random_sample42_seed{s}" for s in (42, 123, 456)]),
    ("Random rows, 5 samples", [f"random_sample{i}_seed42" for i in (42, 1, 2, 3, 4)]),
]
# The rank test: 3 LoRA ranks, first or random rows, 3 seeds each
GROUPS += [(f"Rank {rank}, {rows} rows", [f"rank_test/rank{rank}_{rows}_seed{s}" for s in (42, 123, 456)])
           for rows in ("first", "random") for rank in (8, 16, 32)]


def normalize(sql):
    return re.sub(r"\s+", " ", sql.strip().lower().rstrip(";").replace('"', "'"))


def load(name):
    with open(RESULTS / f"{name}.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8421, name
    for r in rows:
        r["right"] = normalize(r["prediction"]) == normalize(r["gold"])
        assert r["right"] == (r["exact"] == "1"), f"{name}, row {r['row']}"
    return rows


def share(rows, keep):
    picked = [r["right"] for r in rows if keep(r)]
    return 100 * sum(picked) / len(picked)


COLUMNS = [
    ("first 500", lambda r: int(r["row"]) < 500),
    ("phase 1", lambda r: int(r["row"]) < PHASE_1_ROWS),
    ("phase 2", lambda r: int(r["row"]) >= PHASE_1_ROWS),
    ("full set", lambda r: True),
    ("2+ conds", lambda r: int(r["n_conditions"]) >= 2),
    ("has >", lambda r: r["has_greater"] == "1"),
    ("has <", lambda r: r["has_less"] == "1"),
]

print(f"{'exact match, %':<38}" + "".join(f"{name:>11}" for name, _ in COLUMNS))
for label, names in GROUPS:
    print()
    scores = []
    for name in names:
        rows = load(name)
        scores.append([share(rows, keep) for _, keep in COLUMNS])
        print(f"  {name:<36}" + "".join(f"{v:>11.1f}" for v in scores[-1]))
    print(f"{label + ', mean':<38}" + "".join(f"{sum(c) / len(c):>11.1f}" for c in zip(*scores)))

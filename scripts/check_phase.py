"""Show that WikiSQL's files are sorted by phase, and how the phases differ."""
import numpy as np
from datasets import load_dataset

import train_v2 as t2

data = load_dataset("Salesforce/wikisql", revision=t2.REVISION,
                    cache_dir=str(t2.OLD_CACHE) if t2.OLD_CACHE.exists() else None)
for split, first in (("train", 5000), ("validation", 500)):
    phase = np.array(list(data[split]["phase"]))
    ops = [sql["conds"]["operator_index"] for sql in data[split]["sql"]]
    many = np.array([len(o) >= 2 for o in ops])
    compare = np.array([1 in o or 2 in o for o in ops])
    print(f"\n{split}: {len(phase)} rows, sorted by phase: {bool((np.diff(phase) >= 0).all())}")
    print(f"  phases in the first {first} rows: {sorted(set(phase[:first].tolist()))}")
    for p in (1, 2):
        keep = phase == p
        print(f"  phase {p}: {keep.sum():>6} rows ({keep.mean():.1%}) | "
              f"two or more conditions {many[keep].mean():.1%} | contains < or > {compare[keep].mean():.1%}")

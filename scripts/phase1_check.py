"""Is the drop caused by the phase, or by the small number of tables in the first rows?

Trains on 5,000 RANDOM rows taken only from phase 1, then scores each model on the full
WikiSQL validation set. These rows cover many more tables than the first 5,000 rows, but
they are still all phase 1. The training seed stays at 42.
Keep this file next to train_v2.py, eval_full.py and sample_check.py.

Run:         python phase1_check.py
Quick test:  python phase1_check.py --quick
Less memory: python phase1_check.py --batch 4 --accum 2 --eval-batch 8

Results go to outputs_v2/phase1_check/. Finished steps are skipped if you start again.
"""
import argparse
import csv
import json

import numpy as np
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import eval_full as ev
import sample_check as sc
import train_v2 as t2

TRAIN_SEED = 42


def n_tables(data):
    return len({t["id"] for t in data["table"]})


def main():
    p = argparse.ArgumentParser(description="Train on random rows from phase 1 only")
    p.add_argument("--samples", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--quick", action="store_true", help="tiny run to check that everything works")
    p.add_argument("--model", default="google-t5/t5-small")
    p.add_argument("--cpu", action="store_true", help="run without a GPU (slow)")
    a = p.parse_args()
    a.train_rows, a.keep_lt, a.epochs, n_train = "phase1_random", False, 3, 5000
    if a.quick:
        a.samples, a.epochs, n_train = a.samples[:1], 1, 128
    if not a.cpu and not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run setup.ps1 and check its final output.")
    device = "cpu" if a.cpu else "cuda"

    raw = load_dataset("Salesforce/wikisql", revision=t2.REVISION,
                       cache_dir=str(t2.OLD_CACHE) if t2.OLD_CACHE.exists() else None)
    train, val = raw["train"], raw["validation"]
    phase_1 = train.select(np.flatnonzero(np.array(list(train["phase"])) == 1).tolist())
    print(f"phase 1 has {len(phase_1)} training rows")
    print(f"first {n_train} rows: {n_tables(train.select(range(n_train)))} tables")
    if a.quick:  # 16 questions from each phase
        val = val.select(list(range(16)) + list(range(len(val) - 16, len(val))))
    rows, phase = list(val), list(val["phase"])

    new = []
    for sample in a.samples:
        data = phase_1.shuffle(seed=sample).select(range(n_train))
        assert set(data["phase"]) == {1}
        print(f"phase 1 sample {sample}: {n_tables(data)} tables")
        folder = t2.OUT / "phase1_check" / (
            f"phase1_sample{sample}_n{n_train}_e{a.epochs}_b{a.batch}x{a.accum}_seed{TRAIN_SEED}")
        done = folder / "scores_full.json"
        if done.exists():
            print(f"Already done, skipping: {folder.name}")
            new.append((f"phase 1 only, sample {sample}", json.loads(done.read_text(encoding="utf-8"))))
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "metrics.json").exists():
            print(f"\n--- training: {folder.name} ---")
            t2.run(TRAIN_SEED, a, data, {}, folder)
        print(f"--- scoring: {folder.name} ---")
        tokenizer = AutoTokenizer.from_pretrained(folder / "adapter")
        base = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32)
        model = PeftModel.from_pretrained(base, str(folder / "adapter")).merge_and_unload().to(device)
        table = ev.make_table(rows, ev.predict(model, tokenizer, rows, True, a.eval_batch,
                                               f"phase 1 sample {sample}"))
        with open(folder / "predictions_full.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        scores = sc.phase_scores([r["exact"] for r in table], phase)
        done.write_text(json.dumps(scores, indent=2), encoding="utf-8")
        new.append((f"phase 1 only, sample {sample}", scores))
        del model, base
        if device == "cuda":
            torch.cuda.empty_cache()

    groups = []
    if not a.quick:
        for kind, label in (("paper", "first 5,000 rows"), ("random", "random rows, both phases")):
            old = [(f"{label}, seed {s}", sc.earlier_scores(kind, s, phase)) for s in (42, 123, 456)]
            groups.append((label, [(n, s) for n, s in old if s]))
    groups.insert(1, ("phase 1 only", new))

    print("\n" + "=" * 72 + f"\n{'trained on':<40}{'full set':>10}{'phase 1':>11}{'phase 2':>11}")
    for label, group in groups:
        for name, s in group:
            print(f"{name:<40}{s['all']:>10.1%}{s['phase_1']:>11.1%}{s['phase_2']:>11.1%}")
        if len(group) > 1:
            m = [np.mean([s[k] for _, s in group]) for k in ("all", "phase_1", "phase_2")]
            print(f"{'  mean':<40}{m[0]:>10.1%}{m[1]:>11.1%}{m[2]:>11.1%}\n")
    print("=" * 72)


if __name__ == "__main__":
    main()

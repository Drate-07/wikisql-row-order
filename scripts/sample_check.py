"""Does the random-rows result depend on WHICH 5,000 random rows were drawn?

Trains one model on each of several new random samples and scores it on the full
WikiSQL validation set. The training seed stays at 42, so only the rows change.
Keep this file next to train_v2.py and eval_full.py. It doesn't change earlier results.

Run:         python sample_check.py
Quick test:  python sample_check.py --quick
Less memory: python sample_check.py --batch 4 --accum 2 --eval-batch 8

Results go to outputs_v2/sample_check/. Finished steps are skipped if you start again.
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
import train_v2 as t2

TRAIN_SEED = 42


def phase_scores(exact, phase):
    exact, phase = np.asarray(exact, dtype=float), np.asarray(phase)

    def mean(keep):
        return float(exact[keep].mean()) if keep.any() else None

    return {"all": float(exact.mean()), "phase_1": mean(phase == 1), "phase_2": mean(phase == 2)}


def earlier_scores(kind, seed, phase):
    """Scores from the predictions that eval_full.py saved, if they are there."""
    path = t2.OUT / f"{kind}_n5000_e3_b8x1_test500_seed{seed}" / "predictions_full.csv"
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8-sig") as f:
        exact = [int(r["exact"]) for r in csv.DictReader(f)]
    return phase_scores(exact, phase) if len(exact) == len(phase) else None


def main():
    p = argparse.ArgumentParser(description="Repeat the random-rows training on new samples")
    p.add_argument("--samples", type=int, nargs="+", default=[1, 2, 3, 4],
                   help="shuffle seeds that pick the training rows (42 was used before)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--quick", action="store_true", help="tiny run to check that everything works")
    p.add_argument("--model", default="google-t5/t5-small")
    p.add_argument("--cpu", action="store_true", help="run without a GPU (slow)")
    a = p.parse_args()
    a.train_rows, a.keep_lt, a.epochs, n_train = "random", False, 3, 5000
    if a.quick:
        a.samples, a.epochs, n_train = a.samples[:2], 1, 128
    if not a.cpu and not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run setup.ps1 and check its final output.")
    device = "cpu" if a.cpu else "cuda"

    raw = load_dataset("Salesforce/wikisql", revision=t2.REVISION,
                       cache_dir=str(t2.OLD_CACHE) if t2.OLD_CACHE.exists() else None)
    val = raw["validation"]
    if a.quick:  # 16 questions from each phase
        val = val.select(list(range(16)) + list(range(len(val) - 16, len(val))))
    rows, phase = list(val), list(val["phase"])

    new = {}
    for sample in a.samples:
        folder = t2.OUT / "sample_check" / (
            f"sample{sample}_n{n_train}_e{a.epochs}_b{a.batch}x{a.accum}_seed{TRAIN_SEED}")
        done = folder / "scores_full.json"
        if done.exists():
            print(f"Already done, skipping: {folder.name}")
            new[sample] = json.loads(done.read_text(encoding="utf-8"))
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "metrics.json").exists():
            print(f"\n--- training: {folder.name} ---")
            data = raw["train"].shuffle(seed=sample).select(range(n_train))
            t2.run(TRAIN_SEED, a, data, {}, folder)
        print(f"--- scoring: {folder.name} ---")
        tokenizer = AutoTokenizer.from_pretrained(folder / "adapter")
        base = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32)
        model = PeftModel.from_pretrained(base, str(folder / "adapter")).merge_and_unload().to(device)
        table = ev.make_table(rows, ev.predict(model, tokenizer, rows, True, a.eval_batch, f"sample {sample}"))
        with open(folder / "predictions_full.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        new[sample] = phase_scores([r["exact"] for r in table], phase)
        done.write_text(json.dumps(new[sample], indent=2), encoding="utf-8")
        del model, base
        if device == "cuda":
            torch.cuda.empty_cache()

    first, random_rows = [], []
    if not a.quick:
        for seed in (42, 123, 456):
            s = earlier_scores("paper", seed, phase)
            if s:
                first.append((f"first 5,000 rows, seed {seed}", s))
        s = earlier_scores("random", TRAIN_SEED, phase)
        if s:
            random_rows.append(("random sample 42 (earlier run)", s))
    random_rows += [(f"random sample {k}", s) for k, s in new.items()]

    print("\n" + "=" * 66 + f"\n{'trained on':<34}{'full set':>10}{'phase 1':>11}{'phase 2':>11}")
    for group, name in ((first, "first rows"), (random_rows, "random samples")):
        if not group:
            continue
        for label, s in group:
            print(f"{label:<34}{s['all']:>10.1%}{s['phase_1']:>11.1%}{s['phase_2']:>11.1%}")
        for word, func in (("lowest", min), ("mean", np.mean), ("highest", max)):
            v = [func([s[k] for _, s in group]) for k in ("all", "phase_1", "phase_2")]
            print(f"  {name + ' ' + word:<32}{v[0]:>10.1%}{v[1]:>11.1%}{v[2]:>11.1%}")
        print()
    print("=" * 66)


if __name__ == "__main__":
    main()

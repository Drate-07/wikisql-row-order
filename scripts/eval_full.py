"""Score every finished train_v2.py model on the full WikiSQL validation set (8,421 questions).

No training happens here. Keep this file next to train_v2.py.

Run:         python eval_full.py
Quick test:  python eval_full.py --limit 64
Less memory: python eval_full.py --eval-batch 8

Each model folder in outputs_v2/ gets predictions_full.csv and metrics_full.json.
Finished models are skipped, so you can stop and start again.
"""
import argparse
import csv
import json
import time

import numpy as np
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import train_v2 as t2

FIRST = 500  # the part of the validation set the paper scores


@torch.no_grad()
def predict(model, tokenizer, rows, fix_lt, batch_size, label):
    model.eval()
    texts = [t2.make_input(r, fix_lt) for r in rows]
    # Longest first: if memory is too small, it fails at the start and not at the end.
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    preds, start, shown = [None] * len(texts), time.time(), 0
    for at in range(0, len(order), batch_size):
        ids = order[at:at + batch_size]
        enc = tokenizer([texts[i] for i in ids], return_tensors="pt", padding=True,
                        truncation=True, max_length=256).to(model.device)
        out = model.generate(**enc, max_new_tokens=128, num_beams=4, early_stopping=True)
        for i, text in zip(ids, tokenizer.batch_decode(out, skip_special_tokens=True)):
            preds[i] = t2.show_lt(text, fix_lt)
        done = at + len(ids)
        if done - shown >= 1000 or done == len(order):
            shown = done
            print(f"  {label}: {done}/{len(order)} after {time.time() - start:.0f} s", flush=True)
    return preds


def make_table(rows, preds):
    table = []
    for i, (row, pred) in enumerate(zip(rows, preds)):
        gold, ops = t2.gold_sql(row), row["sql"]["conds"]["operator_index"]
        table.append({
            "row": i,
            "table_id": row["table"]["id"],
            "question": row["question"],
            "gold": gold,
            "prediction": pred,
            "exact": int(t2.exact_match(pred, gold)),
            "exact_any_order": int(t2.same_any_order(pred, gold)),
            "n_conditions": len(ops),
            "has_greater": int(1 in ops),
            "has_less": int(2 in ops),
        })
    return table


def scores(table):
    def mean(key, keep=lambda r: True):
        vals = [r[key] for r in table if keep(r)]
        return round(float(np.mean(vals)), 4) if vals else None

    def compares(r):
        return r["has_greater"] or r["has_less"]

    return {
        "n": len(table),
        "all": mean("exact"),
        "all_any_order": mean("exact_any_order"),
        "first_500": mean("exact", lambda r: r["row"] < FIRST),
        "after_500": mean("exact", lambda r: r["row"] >= FIRST),
        "simple": mean("exact", lambda r: r["n_conditions"] == 1 and not compares(r)),
        "two_plus_conditions": mean("exact", lambda r: r["n_conditions"] >= 2),
        "less_or_greater": mean("exact", compares),
    }


def main():
    p = argparse.ArgumentParser(description="Score trained models on the full validation set")
    p.add_argument("--runs", default="*_n5000_e3_*_seed*", help="which folders in outputs_v2 to score")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (for a test)")
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--model", default="google-t5/t5-small")
    p.add_argument("--cpu", action="store_true", help="run without a GPU (slow)")
    a = p.parse_args()
    if not a.cpu and not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run setup.ps1 and check its final output.")
    device = "cpu" if a.cpu else "cuda"

    folders = [m.parent for m in sorted(t2.OUT.glob(f"{a.runs}/metrics.json"))]
    if not folders:
        raise SystemExit(f"No finished runs found in {t2.OUT}. Run train_v2.py first.")
    raw = load_dataset("Salesforce/wikisql", revision=t2.REVISION,
                       cache_dir=str(t2.OLD_CACHE) if t2.OLD_CACHE.exists() else None)
    val = raw["validation"]
    rows = list(val.select(range(min(a.limit, len(val)))) if a.limit else val)
    tag = f"test{len(rows)}" if a.limit else "full"
    print(f"{len(folders)} models, {len(rows)} questions each")

    results = []
    for folder in folders:
        info = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        out = folder / f"metrics_{tag}.json"
        if out.exists():
            print(f"Already done, skipping: {folder.name}")
            results.append(json.loads(out.read_text(encoding="utf-8")))
            continue
        print(f"\n--- {folder.name} ---")
        tokenizer = AutoTokenizer.from_pretrained(folder / "adapter")
        base = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32)
        model = PeftModel.from_pretrained(base, str(folder / "adapter")).merge_and_unload().to(device)
        preds = predict(model, tokenizer, rows, info["less_than_fix"], a.eval_batch,
                        f"{info['train_rows']} seed {info['seed']}")
        table = make_table(rows, preds)
        with open(folder / f"predictions_{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        result = {"train_rows": info["train_rows"], "seed": info["seed"], **scores(table)}
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")  # last, so it marks "done"
        results.append(result)
        old = info.get("paper_first", {})
        if old.get("n") == FIRST and len(rows) >= FIRST:
            print(f"  check: first 500 now {result['first_500']:.1%}, during training run {old['exact']:.1%}")
        del model, base
        if device == "cuda":
            torch.cuda.empty_cache()

    cols = ["all", "all_any_order", "first_500", "after_500", "simple", "two_plus_conditions", "less_or_greater"]
    heads = ["all", "any order", "first 500", "after 500", "simple", "2+ conds", "< or >"]
    show = lambda v: f"{v:>11.1%}" if v is not None else f"{'-':>11}"
    line = "=" * (20 + 11 * len(cols))
    print("\n" + line + f"\n{'trained on':<12}{'seed':>8}" + "".join(f"{h:>11}" for h in heads))
    for kind in sorted({r["train_rows"] for r in results}):
        group = sorted((r for r in results if r["train_rows"] == kind), key=lambda r: r["seed"])
        for r in group:
            print(f"{kind:<12}{r['seed']:>8}" + "".join(show(r[c]) for c in cols))
        means = [None if any(r[c] is None for r in group) else np.mean([r[c] for r in group]) for c in cols]
        print(f"{kind:<12}{'mean':>8}" + "".join(show(m) for m in means) + "\n")
    print(line)


if __name__ == "__main__":
    main()

"""LoRA on T5-small for WikiSQL: a closer match to arXiv 2607.25583, scored on two test sets.

How it works
  1. Predictions are compared with the original SQL, not with the decoded labels,
     and every prediction is saved.
  2. T5 has no "<" token, so "<" is written as "less than" for the model and
     changed back before scoring. Use --keep-lt to switch this off, as in the paper.
  3. Training uses the paper's first 5,000 rows and three seeds. Every model is tested on
     the paper's first 500 questions AND on 500 random ones.
  4. The model loads in float32 (mixed precision stays on) with a real batch of 8.

Run:         python train_v2.py
Quick test:  python train_v2.py --quick
Less memory: python train_v2.py --batch 4 --accum 2

Results go to outputs_v2/. Finished runs are skipped, so you can stop and start again.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_v2"
OLD_CACHE = ROOT / "outputs" / "datasets-cache"  # reuse an earlier download if there is one
REVISION = "ffb108056803c73fa7d761ea754c4dc0cfa9dc91"
PAPER = {42: 0.596, 123: 0.552, 456: 0.524}  # published exact match, rank 16
SAMPLE_SEED = 42  # picks the random rows; the same for every training seed


# ---------- text in and out ----------
def hide_lt(text, on):
    return re.sub(r"\s*<\s*", " less than ", text) if on else text


def show_lt(text, on):
    return text.replace(" less than ", " < ") if on else text


def make_input(row, fix_lt):
    headers = " | ".join(row["table"]["header"])
    return hide_lt(f"translate English to SQL: {row['question']} table: {headers}", fix_lt)


def gold_sql(row):
    return row["sql"]["human_readable"]


# ---------- scoring ----------
def normalize(sql):  # same rules as the paper
    return re.sub(r"\s+", " ", sql.strip().lower().rstrip(";").replace('"', "'"))


def exact_match(pred, gold):
    return normalize(pred) == normalize(gold)


def same_any_order(pred, gold):
    """Also accept the right conditions written in a different order."""
    def parts(sql):
        select, _, where = normalize(sql).partition(" where ")
        return select, sorted(where.split(" and "))
    return parts(pred) == parts(gold)


@torch.no_grad()
def predict(model, tokenizer, rows, fix_lt, batch_size):
    model.eval()
    texts = [make_input(r, fix_lt) for r in rows]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # less padding
    preds = [None] * len(texts)
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        enc = tokenizer([texts[i] for i in ids], return_tensors="pt", padding=True,
                        truncation=True, max_length=256).to(model.device)
        out = model.generate(**enc, max_new_tokens=128, num_beams=4, early_stopping=True)
        for i, text in zip(ids, tokenizer.batch_decode(out, skip_special_tokens=True)):
            preds[i] = show_lt(text, fix_lt)
    return preds


def score(rows, preds, path):
    """Save every prediction to `path` and return the scores."""
    table = []
    for row, pred in zip(rows, preds):
        gold = gold_sql(row)
        table.append({
            "question": row["question"],
            "gold": gold,
            "prediction": pred,
            "exact": int(exact_match(pred, gold)),
            "exact_any_order": int(same_any_order(pred, gold)),
            "n_conditions": len(row["sql"]["conds"]["column_index"]),
            "has_less_than": int(2 in row["sql"]["conds"]["operator_index"]),
            "headers": " | ".join(row["table"]["header"]),
        })
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def mean(key, keep=lambda r: True):
        vals = [r[key] for r in table if keep(r)]
        return round(float(np.mean(vals)), 4) if vals else None

    return {
        "n": len(table),
        "exact": mean("exact"),
        "exact_any_order": mean("exact_any_order"),
        "exact_one_condition": mean("exact", lambda r: r["n_conditions"] == 1),
        "exact_two_plus_conditions": mean("exact", lambda r: r["n_conditions"] >= 2),
        "exact_less_than_rows": mean("exact", lambda r: r["has_less_than"] == 1),
    }


# ---------- one training run ----------
def run(seed, a, data, tests, folder):
    set_seed(seed)
    fix_lt = not a.keep_lt
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM, r=16, lora_alpha=32, lora_dropout=0.1,
        target_modules=["q", "v"], bias="none"))
    model.print_trainable_parameters()

    def encode(row):
        item = tokenizer(make_input(row, fix_lt), max_length=256, truncation=True)
        item["labels"] = tokenizer(text_target=hide_lt(gold_sql(row), fix_lt),
                                   max_length=128, truncation=True)["input_ids"]
        return item

    train = data.map(encode, remove_columns=data.column_names, desc="Tokenizing")
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=str(folder / "trainer"),
            learning_rate=5e-4,
            per_device_train_batch_size=a.batch,
            gradient_accumulation_steps=a.accum,
            num_train_epochs=a.epochs,
            fp16=not a.cpu,
            use_cpu=a.cpu,
            eval_strategy="no",
            save_strategy="no",
            logging_steps=50,
            report_to="none",
            seed=seed,
        ),
        train_dataset=train,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8),
        processing_class=tokenizer,
    )
    # With --accum above 1, T5 returns a loss that this Trainer would not divide,
    # so the logged loss came out multiplied by the number of steps.
    trainer.model_accepts_loss_kwargs = False

    start = time.time()
    trainer.train()
    result = {"seed": seed, "train_rows": a.train_rows, "n_train": len(train),
              "epochs": a.epochs, "less_than_fix": fix_lt,
              "train_seconds": round(time.time() - start),
              "final_train_loss": next((round(h["loss"], 4) for h in reversed(trainer.state.log_history)
                                        if "loss" in h), None)}
    model.save_pretrained(folder / "adapter")
    tokenizer.save_pretrained(folder / "adapter")
    for name, rows in tests.items():
        preds = predict(model, tokenizer, rows, fix_lt, a.eval_batch)
        result[name] = score(rows, preds, folder / f"predictions_{name}.csv")
        print(f"seed {seed} | {name}: exact match {result[name]['exact']:.1%}")
    # Written last, so a run that stopped halfway is done again.
    (folder / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def summary(results, tests, is_paper_setup):
    print("\n" + "=" * 62)
    print(f"{'seed':>6} {'paper':>8}" + "".join(f"{t:>22}" for t in tests))
    for r in results:
        paper = f"{PAPER[r['seed']]:.1%}" if is_paper_setup and r["seed"] in PAPER else "-"
        print(f"{r['seed']:>6} {paper:>8}" + "".join(f"{r[t]['exact']:>22.1%}" for t in tests))
    if len(results) > 1:
        paper = f"{np.mean(list(PAPER.values())):.1%}" if is_paper_setup else "-"
        print(f"{'mean':>6} {paper:>8}" + "".join(
            f"{np.mean([r[t]['exact'] for r in results]):>22.1%}" for t in tests))
    print("=" * 62)


def main():
    p = argparse.ArgumentParser(description="LoRA text-to-SQL, scored on two test sets")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    p.add_argument("--train-rows", choices=["paper", "random"], default="paper",
                   help="paper = first rows of the training set, random = shuffled rows")
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--keep-lt", action="store_true", help='leave "<" as it is, like the paper')
    p.add_argument("--quick", action="store_true", help="tiny run to check that everything works")
    p.add_argument("--model", default="google-t5/t5-small")
    p.add_argument("--cpu", action="store_true", help="run without a GPU (slow)")
    a = p.parse_args()
    if a.quick:
        a.seeds, a.n_train, a.n_test, a.epochs = a.seeds[:1], 128, 32, 1
    if not a.cpu and not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Run setup.ps1 and check its final output.")

    raw = load_dataset("Salesforce/wikisql", revision=REVISION,
                       cache_dir=str(OLD_CACHE) if OLD_CACHE.exists() else None)
    train, val = raw["train"], raw["validation"]
    if a.train_rows == "random":
        train = train.shuffle(seed=SAMPLE_SEED)
    train = train.select(range(min(a.n_train, len(train))))
    n = min(a.n_test, len(val))
    tests = {"paper_first": list(val.select(range(n))),
             "random": list(val.shuffle(seed=SAMPLE_SEED).select(range(n)))}

    results = []
    for seed in a.seeds:
        name = (f"{a.train_rows}_n{len(train)}_e{a.epochs:g}_b{a.batch}x{a.accum}_test{n}"
                f"{'_keeplt' if a.keep_lt else ''}_seed{seed}")
        folder = OUT / name
        done = folder / "metrics.json"
        if done.exists():
            print(f"Already done, skipping: {name}")
            results.append(json.loads(done.read_text(encoding="utf-8")))
            continue
        print(f"\n--- {name} ---")
        folder.mkdir(parents=True, exist_ok=True)
        results.append(run(seed, a, train, tests, folder))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    paper_setup = (a.train_rows == "paper" and len(train) == 5000 and a.epochs == 3 and n == 500)
    summary(results, list(tests), paper_setup)
    print(f"Adapters, scores and predictions are in: {OUT}")


if __name__ == "__main__":
    main()

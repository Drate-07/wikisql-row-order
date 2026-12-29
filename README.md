# Taking the first rows of WikiSQL leaves out most of the dataset

WikiSQL's files are sorted by collection phase: all of phase 1 comes first, then all of phase 2. If you take the first N rows without shuffling, you can end up with phase 1 only. That leaves out most queries that use `<`, `>` or several conditions.

This repo reproduces one result from [How Small Can You Go?](https://arxiv.org/abs/2607.25583) (T5-small, LoRA rank 16) and measures what this row order does to it.

**[Read the 4-page report](report/wikisql-first-rows-report.pdf)**

![Accuracy by phase](figures/wikisql_phase_accuracy.png)

## Results

Exact match on the WikiSQL validation set. Every model is T5-small with LoRA rank 16, trained on 5,000 rows for 3 epochs.

| Trained on | Paper's 500 questions | Phase 1 | Phase 2 | Full set (8,421) |
|---|---|---|---|---|
| First 5,000 rows (3 seeds) | 57.7% | 52.9% | 38.2% | **42.4%** |
| Random rows from phase 1 only (3 samples) | 58.4% | 54.9% | 37.9% | **42.7%** |
| Random rows from both phases (5 samples) | 54.8% | 48.4% | 51.5% | **50.6%** |

The last row averages five different random samples, one model each. The report's main comparison and the chart use three training seeds on one of those samples instead, so their averages differ slightly (for example 54.1% and 50.2%, where this table has 54.8% and 50.6%).

- **The paper's score reproduces.** On its own 500 questions we get 57.7%, and the paper reports 55.7% on average over the same three seeds.
- **The first rows cost about 8 points on the full set.** All five random samples score between 50.2% and 51.0%.
- **The results point to the missing phase 2 rows as the main cause, not the smaller number of tables.** Random phase 1 rows cover more than twice as many tables, but score about the same as the first rows.
- **The models never learn `>`.** The first 5,000 rows have 19 examples of it. Models trained on them got 0 of 910 such questions right.

The paper's scores hold up for the questions it used. They don't show how the model does on phase 2, which is about 71% of the validation set.

## Check the numbers

No GPU or packages needed. This recalculates the scores from the saved answers:

```
python check_results.py
```

## Run it yourself

You need an NVIDIA GPU. We used an RTX 3050 Laptop GPU on Windows, where training one model took about 3 minutes and scoring it on the full set took about 5. Install PyTorch first, as described in `requirements.txt`.

```
pip install -r requirements.txt
cd scripts
python check_phase.py                      # shows the row order
python train_v2.py                         # first 5,000 rows, 3 seeds
python train_v2.py --train-rows random     # random rows, 3 seeds
python eval_full.py                        # scores those 6 models on the full set
python sample_check.py                     # 4 more random samples
python phase1_check.py                     # 3 random samples from phase 1 only
```

If the GPU runs out of memory, add `--batch 4 --accum 2` to the training commands and `--eval-batch 8` to `eval_full.py`. New runs are saved in `scripts/outputs_v2/`. In the scripts, `paper` means the first 5,000 rows.

## What's here

| Path | Contents |
|---|---|
| `report/` | The full report, with method, limits and related work |
| `results/` | Every model's answer to all 8,421 validation questions |
| `scripts/` | Training, scoring and chart code |
| `figures/` | The chart |
| `check_results.py` | Recalculates the scores from `results/` |

## Limits

- One model (T5-small), one LoRA rank (16) and one dataset. We didn't test the paper's other settings.
- Exact match marks some correct SQL as wrong.
- One change from the paper: T5 has no `<` token, so we write it as "less than" for the model and change it back before scoring.
- We found no prior report of this row-order effect in a limited search. Related work is in the report.

## Advice

Shuffle WikiSQL before taking a subset, and state which rows you used:

```python
train = dataset["train"].shuffle(seed=42).select(range(5000))
```

## Credits

- Paper: Mahendra Singh Rathor and Anagheem Azzam, [arXiv 2607.25583](https://arxiv.org/abs/2607.25583), [code](https://github.com/mahendrarathore1742/efficient_peft_small_models).
- Data: [WikiSQL](https://github.com/salesforce/WikiSQL) by Zhong, Xiong and Socher, BSD 3-Clause. See `results/WIKISQL-LICENSE.txt`.
- The scripts, analysis and report were prepared with help from Claude, an AI assistant. The models were trained and run by the author.

The code is under the MIT licence.

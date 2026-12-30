# Taking the first rows of WikiSQL leaves out most of the dataset

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25806426.svg)](https://doi.org/10.5281/zenodo.25806426)

WikiSQL's files are sorted by collection phase: all of phase 1 comes first, then all of phase 2. If you take the first N rows without shuffling, you can end up with phase 1 only. That leaves out most queries that use `<`, `>` or several conditions.

This repo reproduces one result from [How Small Can You Go?](https://arxiv.org/abs/2607.25583) (T5-small, LoRA rank 16) and measures what this row order does to it.

**[Read the 4-page report](report/wikisql-first-rows-report.pdf)**

![Accuracy by phase](figures/wikisql_phase_accuracy.png)

## Results

Exact match on the WikiSQL validation set. Every model in this table is T5-small with LoRA rank 16, trained on 5,000 rows for 3 epochs.

| Trained on | Paper's 500 questions | Phase 1 | Phase 2 | Full set (8,421) |
|---|---|---|---|---|
| First 5,000 rows (3 seeds) | 57.7% | 52.9% | 38.2% | **42.4%** |
| Random rows from phase 1 only (3 samples) | 58.4% | 54.9% | 37.9% | **42.7%** |
| Random rows from both phases (5 samples) | 54.8% | 48.4% | 51.5% | **50.6%** |

The last row averages five different random samples, one model each. The report's main comparison and the chart use three training seeds on one of those samples instead, so their averages differ slightly (for example 54.1% and 50.2%, where this table has 54.8% and 50.6%).

- **The paper's score reproduces.** On its own 500 questions we get 57.7%, and the paper reports 55.7% on average over the same three seeds.
- **The first rows cost about 8 points on the full set.** All five random samples score between 50.2% and 51.0%.
- **The results point to the missing phase 2 rows as the main cause, not the smaller number of tables.** Random phase 1 rows cover more than twice as many tables, but score about the same as the first rows.
- **The rank 16 models never learn `>`.** The first 5,000 rows have 19 examples of it. Models trained on them got 0 of 910 such questions right.

The paper's scores hold up for the questions it used. They don't show how the model does on phase 2, which is about 71% of the validation set.

## Other LoRA ranks

After writing the report, we trained 18 more models on Kaggle: ranks 8, 16 and 32, each with the first or random rows and three seeds. LoRA alpha is twice the rank, as in the paper. The scores are averages over the three seeds. Rank 16 was trained again here, on a different GPU, so its scores differ a little from the table above (59.0% and 57.7% on the paper's 500 questions, 42.3% and 42.4% on the full set).

| Rank | Paper's score | First rows, paper's 500 | First rows, full set | Random rows, full set |
|---|---|---|---|---|
| 8 | 49.1% | 53.3% | 38.3% | **45.3%** |
| 16 | 55.7% | 59.0% | 42.3% | **50.0%** |
| 32 | 58.9% | 62.7% | 45.4% | **54.3%** |

- **Row order matters at every rank we tried.** Random rows score 7 to 9 points higher on the full set. Rank 8 with random rows scores about the same as rank 32 with the first rows.
- **Rank 32 beats rank 16.** It does so on every seed, by 3.1 points with the first rows and 4.3 with random rows (full set). The paper's abstract says ranks above 16 give no measurable gain, but its own three-seed averages also favour rank 32.
- **A higher rank doesn't teach `>`.** With the first rows, rank 32 gets 0 or 1 of 910 such questions right per seed. With random rows it gets 34.8% on average.

Our scores are 3 to 4 points above the paper's at every rank. We don't know why.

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
python rank_test.py --rows paper           # ranks 8, 16 and 32, first 5,000 rows
python rank_test.py --rows random          # ranks 8, 16 and 32, random rows
```

If the GPU runs out of memory, add `--batch 4 --accum 2` to the training commands and `--eval-batch 8` to `eval_full.py`. `rank_test.py` doesn't take these options. New runs are saved in `scripts/outputs_v2/`, and the rank test in `scripts/outputs_rank/`. `scripts/rank_test_kaggle.ipynb` is the notebook we ran on Kaggle, which took about an hour on two T4 GPUs. In the scripts, `paper` means the first 5,000 rows.

## What's here

| Path | Contents |
|---|---|
| `report/` | The full report, with method, limits and related work |
| `results/` | Every model's answer to all 8,421 validation questions. The rank test is in `results/rank_test/` |
| `scripts/` | Training, scoring and chart code |
| `figures/` | The chart |
| `check_results.py` | Recalculates the scores from `results/` |

## Limits

- One model (T5-small), three LoRA ranks (8, 16 and 32) and one dataset. We didn't test ranks above 32 or the paper's other settings. The report covers rank 16 only.
- Exact match marks some correct SQL as wrong.
- One change from the paper: T5 has no `<` token, so we write it as "less than" for the model and change it back before scoring.
- We found no prior report of this row-order effect in a limited search. Related work is in the report.

## Advice

Shuffle WikiSQL before taking a subset, and state which rows you used:

```python
train = dataset["train"].shuffle(seed=42).select(range(5000))
```

## Cite this work

Anand, A. (2026). *Taking the first rows of WikiSQL leaves out most of the dataset*. Zenodo. https://doi.org/10.5281/zenodo.25806426

This DOI always leads to the latest version. Version 1.0.0 is [10.5281/zenodo.25806427](https://doi.org/10.5281/zenodo.25806427).

## Credits

- Paper: Mahendra Singh Rathor and Anagheem Azzam, [arXiv 2607.25583](https://arxiv.org/abs/2607.25583), [code](https://github.com/mahendrarathore1742/efficient_peft_small_models).
- Data: [WikiSQL](https://github.com/salesforce/WikiSQL) by Zhong, Xiong and Socher, BSD 3-Clause. See `results/WIKISQL-LICENSE.txt`.
- The scripts, analysis and report were prepared with help from Claude, an AI assistant. The models were trained and run by the author.

The code is under the MIT licence.

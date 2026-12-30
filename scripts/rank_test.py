"""LoRA ranks 8, 16 and 32 on T5-small / WikiSQL, using the published scripts unchanged.

Only two settings differ from the published runs: the rank, and alpha = 2 x rank
(the rule in arXiv 2607.25583). Finished models are skipped if you run it again.

Run:  python rank_test.py --rows paper     (first 5,000 rows)
      python rank_test.py --rows random
If you have several GPUs, set CUDA_VISIBLE_DEVICES=0 so the batch size stays 8.
"""
import argparse
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--scripts", default=str(Path(__file__).resolve().parent))
p.add_argument("--out", default=str(Path(__file__).resolve().parent / "outputs_rank"))
p.add_argument("--rows", choices=["paper", "random"], required=True)
p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
p.add_argument("--quick", action="store_true")
p.add_argument("--cpu", action="store_true")
a = p.parse_args()

sys.path.insert(0, a.scripts)
import train_v2 as t2
import eval_full as ef

PAPER = {8: {42: .534, 123: .450, 456: .490},
         16: {42: .596, 123: .552, 456: .524},
         32: {42: .604, 123: .580, 456: .582}}
original_config = t2.LoraConfig

for rank in a.ranks:
    def config(rank=rank, **kw):
        kw.update(r=rank, lora_alpha=2 * rank)
        return original_config(**kw)

    t2.LoraConfig = config
    t2.PAPER = PAPER[rank]
    t2.OUT = Path(a.out) / f"rank{rank}"
    print(f"\n##### rank {rank}, alpha {2 * rank}, rows: {a.rows}", flush=True)
    extra = ["--cpu"] if a.cpu else []
    sys.argv = ["train_v2.py", "--train-rows", a.rows] + (["--quick"] if a.quick else []) + extra
    t2.main()
    sys.argv = (["eval_full.py", "--runs", f"{a.rows}_n{128 if a.quick else 5000}_*_seed*"]
                + (["--limit", "64"] if a.quick else []) + extra)
    ef.main()
print("ALL DONE", flush=True)

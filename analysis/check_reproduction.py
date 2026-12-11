"""
Re-simulate a random sample of the stored sessions and compare the outcomes with data/sessions.csv.

    python analysis/check_reproduction.py                    # 2 sessions per block (a few minutes)
    python analysis/check_reproduction.py --per-block 5 --blocks core dqn

Every session is deterministic given its seed. Built as in the Makefile, the engine reproduces the
stored sessions to rounding error (with and without -march=native on x86-64). The DQN kernels are
compiled with -ffast-math, so DQN sessions may differ on other processors or compilers.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import design            # noqa: E402
import run               # noqa: E402

FIELDS = ["price_0", "price_1", "profit_0", "profit_1", "cs", "iters", "cycle", "devgain_leader", "devgain_follower"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-block", type=int, default=2)
    ap.add_argument("--blocks", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=12345, help="seed for drawing the sample")
    args = ap.parse_args(argv)
    data = pd.read_csv(os.path.join(ROOT, "data", "sessions.csv"))
    cells = {c["cell"]: c for c in design.all_cells()}
    blocks = args.blocks or sorted(data.block.unique())
    rows = []
    for b in blocks:
        sub = data[data.block == b]
        for _, r0 in sub.sample(min(args.per_block, len(sub)), random_state=args.seed).iterrows():
            c = cells[int(r0.cell)]
            s = int(r0.seed) - 1_000_003 * c.get("seed_cell", c["cell"])
            t = time.time()
            row, _ = run.simulate((c, s))
            diff = max(abs(float(row[k]) - float(r0[k])) for k in FIELDS)
            rows.append(dict(block=b, cell=int(r0.cell), seed=int(r0.seed), seconds=round(time.time() - t, 1),
                             max_abs_diff=diff))
            print(f"{b:24s} cell {int(r0.cell):5d} seed {int(r0.seed):11d}  max |diff| = {diff:.2e}  "
                  f"({rows[-1]['seconds']} s)", flush=True)
    from model import lib
    print("DQN gradient check, largest relative error:", f"{lib().mlp_gradcheck(2, 32, 15, 3):.1e}")
    out = pd.DataFrame(rows)
    tab = out[~out.block.str.startswith("dqn")]
    print(f"\ntabular sessions: {len(tab)}, largest difference {tab.max_abs_diff.max():.2e}")
    if (out.block.str.startswith("dqn")).any():
        print(f"DQN sessions: {(out.block.str.startswith('dqn')).sum()}, largest difference "
              f"{out[out.block.str.startswith('dqn')].max_abs_diff.max():.2e}")
    return 0 if (tab.max_abs_diff < 1e-8).all() else 1


if __name__ == "__main__":
    sys.exit(main())

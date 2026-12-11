"""
Benchmark against Calvano et al. (2020): symmetric duopoly, simultaneous timing (D = 1), 40 sessions
(seeds 0-39). Reported in Appendix B of the paper.

    python experiments/calvano_benchmark.py
"""
import os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from model import Market, LearnCfg, run_one   # noqa: E402


def main():
    mk = Market(nL=1, nF=1, beta=4.0, eta=0.0, b=(8.0, 8.0), cost=(1.0, 1.0), Lam=1.0)
    bm = mk.benchmarks()
    grid = mk.grid(15, 0.1, bm)
    tabs = mk.tables(grid)
    cfg = LearnCfg(D=1, alpha=0.15, delta=0.95, beps=4e-6)
    piN, piM = bm["nash"]["profit"].sum(), bm["joint"]["profit"].sum()
    t = time.time()
    res = [run_one(mk, grid, tabs, cfg, seed=s) for s in range(40)]
    gain = np.array([(r["profit"].sum() - piN) / (piM - piN) for r in res])
    print(f"Nash price {bm['nash']['p'][0]:.3f}, joint-profit price {bm['joint']['p'][0]:.3f}")
    print(f"40 sessions in {time.time() - t:.0f} s: profit gain {gain.mean():.2f} (sd {gain.std():.2f}), "
          f"converged {np.mean([r['converged'] for r in res]):.2f}, "
          f"mean periods to convergence {np.mean([r['iters'] for r in res]):.2g}")


if __name__ == "__main__":
    main()

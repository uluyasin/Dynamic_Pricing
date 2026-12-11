"""
Run learning sessions of the experimental design.

    python experiments/run.py                          # every block (several hours on two cores)
    python experiments/run.py --blocks core myopic     # selected blocks (prefix match)
    python experiments/run.py --out output/simulations --workers 2

Writes to the output folder:
    sessions.csv              one row per session (appended as sessions finish; rerunning
                              the same command skips sessions that are already there)
    benchmarks.csv            static benchmarks and price grid of every market
    impulse_responses.npz     forced-deviation price paths of the core block
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from model import Market, LearnCfg, run_one      # noqa: E402
import design                                    # noqa: E402

COLUMNS = ["cell", "block", "seed", "nL", "nF", "m", "D", "phi", "stochastic", "alpha", "delta", "beps",
           "Lam", "algo", "lam", "mem", "market", "converged", "iters", "cycle", "stability", "cs",
           "devgain_leader", "devgain_follower"] + \
          [f"{k}_{i}" for i in range(4) for k in ("cost", "price", "profit", "gross")]

_cache = {}


def prep(market_key, m):
    key = (market_key, m)
    if key not in _cache:
        mk = Market(**json.loads(market_key))
        bm = mk.benchmarks()
        grid = mk.grid(m, 0.1, bm)
        _cache[key] = (mk, bm, grid, mk.tables(grid))
    return _cache[key]


def simulate(task):
    cell, s = task
    key = json.dumps(cell["market"], sort_keys=True)
    mk, bm, grid, tabs = prep(key, cell["m"])
    cfg = LearnCfg(**cell["cfg"])
    sd = design.seed(cell, s)
    r = run_one(mk, grid, tabs, cfg, sd)
    row = dict(cell=cell["cell"], block=cell["block"], seed=sd, nL=mk.nL, nF=mk.nF, m=cell["m"], D=cfg.D,
               phi=cfg.phi, stochastic=cfg.stochastic, alpha=cfg.alpha, delta=cfg.delta, beps=cfg.beps,
               Lam=mk.Lam, algo=cfg.algo, lam=cfg.lam, mem=cfg.mem, market=key,
               converged=r["converged"], iters=r["iters"], cycle=r["cycle"], stability=r["stability"],
               cs=r["cs"], devgain_leader=r["devgain"][0], devgain_follower=r["devgain"][1])
    for i in range(mk.n):
        row[f"cost_{i}"] = mk.cvec()[i]; row[f"price_{i}"] = r["price"][i]
        row[f"profit_{i}"] = r["profit"][i]; row[f"gross_{i}"] = r["gross"][i]
    return row, r["ir"].astype(np.float32)


def benchmark_table(cells):
    rows = []
    for key, m in sorted({(json.dumps(c["market"], sort_keys=True), c["m"]) for c in cells}):
        mk, bm, grid, _ = prep(key, m)
        rec = dict(market=key, m=m, grid_lo=grid[0], grid_hi=grid[-1], grid_step=grid[1] - grid[0])
        for name, v in bm.items():
            for i in range(mk.n):
                rec[f"{name}_p{i}"] = v["p"][i]; rec[f"{name}_pi{i}"] = v["profit"][i]
            rec[f"{name}_cs"] = v["cs"]; rec[f"{name}_pisum"] = v["profit"].sum()
        rows.append(rec)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", nargs="*", default=None, help="block names or prefixes (default: all)")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "simulations"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    cells = design.all_cells()
    if args.blocks:
        cells = [c for c in cells if any(c["block"].startswith(b) for b in args.blocks)]
    bpath = os.path.join(args.out, "benchmarks.csv")
    bm = benchmark_table(cells)
    if os.path.exists(bpath):          # keep the markets of blocks run earlier into the same folder
        bm = pd.concat([pd.read_csv(bpath), bm]).drop_duplicates(["market", "m"], keep="last")
    bm.sort_values(["market", "m"]).to_csv(bpath, index=False)
    path = os.path.join(args.out, "sessions.csv")
    done = set()
    if os.path.exists(path):
        prev = pd.read_csv(path, usecols=["cell", "seed"])
        done = set(zip(prev.cell, prev.seed))
    # interleave cells so that an interrupted run is balanced; slow blocks first
    slow = {"structure_long": 0, "dqn": 1, "qlambda": 2}
    rank = lambda c: min([v for k, v in slow.items() if c["block"].startswith(k)] + [9])
    tasks = [(c, s) for c in cells for s in range(c["nsess"]) if (c["cell"], design.seed(c, s)) not in done]
    tasks.sort(key=lambda t: (rank(t[0]), t[1], t[0]["cell"]))
    print(f"{len(done)} sessions already in {path}; {len(tasks)} to run", flush=True)
    npz_path = os.path.join(args.out, "impulse_responses.npz")
    irs = dict(np.load(npz_path)) if os.path.exists(npz_path) else {}
    buf, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (row, ir) in enumerate(ex.map(simulate, tasks, chunksize=1)):
            buf.append(row)
            if row["block"] == "core":
                irs[f"ir_{row['cell']}_{row['seed']}"] = ir
            if len(buf) >= 20 or k + 1 == len(tasks):
                pd.DataFrame(buf).reindex(columns=COLUMNS).to_csv(
                    path, mode="a", header=not os.path.exists(path), index=False)
                buf = []
            if (k + 1) % 200 == 0:
                print(f"{k + 1}/{len(tasks)} sessions, {time.time() - t0:.0f} s", flush=True)
                if irs:
                    np.savez_compressed(npz_path, **irs)
    if irs:
        np.savez_compressed(npz_path, **irs)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

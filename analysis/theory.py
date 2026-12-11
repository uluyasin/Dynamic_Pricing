"""
Equilibrium benchmarks of Section 4 (Proposition 1 and its corollaries) for the duopoly.

Writes
  output/theory_frontier.csv     maximal profit gain sustainable under grim trigger, by c_L, D and delta,
                                 over a fine grid of collusive prices (grid = 0) and over the learning grid (grid = 1)
  output/theory_thresholds.csv   critical discount factors at the joint-profit maximum and the largest latency
                                 at which it remains sustainable

    python analysis/theory.py
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Market      # noqa: E402
from common import out_path   # noqa: E402

DELTAS = np.round(np.concatenate([np.arange(0.30, 0.99, 0.01), [0.975, 0.99]]), 3)
LATENCIES = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24]
CAND = np.linspace(1.30, 2.10, 641)    # collusive prices
FINE = np.linspace(1.0, 2.6, 6401)     # deviation prices


def duopoly(cL):
    return Market(nL=1, nF=1, beta=4.0, eta=0.0, b=(8.0, 8.0), cost=(cL, 1.0), Lam=1.0)


def profits_grid(mk, PL, PF):
    """Leader and follower profit matrices over leader prices PL (rows) and follower prices PF (columns)."""
    b, c, beta = mk.bvec(), mk.cvec(), mk.beta
    eL = np.exp(b[0] - beta * PL)[:, None]
    eF = np.exp(b[1] - beta * PF)[None, :]
    Z = np.exp(mk.eta) + eL + eF
    return (PL[:, None] - c[0]) * mk.Lam * eL / Z, (PF[None, :] - c[1]) * mk.Lam * eF / Z


def frontier(mk, cand, devgrid, deltas, Ds, bm):
    """Largest industry profit gain among collusive pairs in cand x cand that satisfy the conditions of
    Proposition 1, deviations restricted to devgrid. Returns {(D, delta): (Delta_bar, pL, pF)}."""
    piL, piF = profits_grid(mk, cand, cand)
    dL, _ = profits_grid(mk, devgrid, cand)
    _, dF = profits_grid(mk, cand, devgrid)
    piL_dev = np.broadcast_to(dL.max(0)[None, :], piL.shape)     # best leader deviation, given pF
    piF_dev = np.broadcast_to(dF.max(1)[:, None], piF.shape)     # best follower deviation, given pL
    N, S, M = bm["nash"], bm["stackelberg"], bm["joint"]
    PiN, PiM = N["profit"].sum(), M["profit"].sum()
    Pi = piL + piF
    with np.errstate(divide="ignore", invalid="ignore"):
        okL0 = piL >= S["profit"][0] - 1e-12                                   # D = 0: leader, delta-free
        thrF0 = np.where(piF >= S["profit"][1], (piF_dev - piF) / (piF_dev - S["profit"][1]), np.inf)
        thrF1 = np.where(piF >= N["profit"][1], (piF_dev - piF) / (piF_dev - N["profit"][1]), np.inf)
        thrL1 = np.where(piL >= N["profit"][0], (piL_dev - piL) / (piL_dev - N["profit"][0]), np.inf)
    out = {}
    for D in Ds:
        for d in deltas:
            ok = okL0 & (d >= thrF0) if D == 0 else (d >= thrF1) & (d ** D >= thrL1)
            if ok.any():
                i, j = np.unravel_index(np.argmax(np.where(ok, Pi, -np.inf)), Pi.shape)
                out[(D, d)] = ((Pi[i, j] - PiN) / (PiM - PiN), cand[i], cand[j])
            else:
                out[(D, d)] = (np.nan, np.nan, np.nan)
    return out


def main():
    rows, thr = [], []
    for cL in (0.9, 1.0):
        mk = duopoly(cL)
        bm = mk.benchmarks()
        grid = mk.grid(15, 0.1, bm)
        for g, (cand, dev) in enumerate([(CAND, FINE), (grid, grid)]):
            for (D, dd), (v, pL, pF) in frontier(mk, cand, dev, DELTAS, LATENCIES, bm).items():
                rows.append(dict(cL=cL, D=D, delta=dd, Delta_bar=v, pL=pL, pF=pF, grid=g))
        pM = bm["joint"]["p"]
        piLM, piFM = mk.profit(pM)
        piLdev = max(mk.profit(np.array([x, pM[1]]))[0] for x in FINE)
        piFdev = max(mk.profit(np.array([pM[0], x]))[1] for x in FINE)
        N, S = bm["nash"]["profit"], bm["stackelberg"]["profit"]
        thr.append(dict(cL=cL, piL_M=piLM, piF_M=piFM, piL_dev=piLdev, piF_dev=piFdev, piL_S=S[0], piF_S=S[1],
                        piL_N=N[0], piF_N=N[1], dL_N=(piLdev - piLM) / (piLdev - N[0]),
                        dF_N=(piFdev - piFM) / (piFdev - N[1]), dF_S=(piFdev - piFM) / (piFdev - S[1])))
    pd.DataFrame(rows).to_csv(out_path("theory_frontier.csv"), index=False)
    thr = pd.DataFrame(thr)
    for dd, name in [(0.95, "Dbar_095"), (0.90, "Dbar_090"), (0.80, "Dbar_080")]:
        thr[name] = np.floor(np.log(thr.dL_N) / np.log(dd))
    thr.to_csv(out_path("theory_thresholds.csv"), index=False)
    print(thr[["cL", "dF_N", "dL_N", "dF_S", "Dbar_095"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

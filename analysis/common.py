"""
Shared helpers for the analysis scripts: data loading, session-level metrics,
bootstrap confidence intervals and the selections used by several tables and figures.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))     # folder with sessions.csv, benchmarks.csv, impulse_responses.npz
OUT = os.path.join(ROOT, "output")
TABLES = os.path.join(OUT, "tables")
FIGURES = os.path.join(OUT, "figures")
BOOT_SEED = 20261211
BOOT_REPS = 10_000


def out_path(*parts):
    path = os.path.join(OUT, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def load(sessions_csv=None, bench_csv=None):
    """Read the session data and add the outcome measures used in the paper.

    Delta  industry profit gain, (Pi - Pi^N) / (Pi^M - Pi^N)
    Gamma  consumer-surplus loss, (CS^N - CS) / (CS^N - CS^M)
    pL, pF, piL, piF  role averages of prices and profits (leaders are the first nL firms)
    fixed  1 if the limit cycle is a single price profile
    """
    df = pd.read_csv(sessions_csv or os.path.join(DATA, "sessions.csv"))
    bm_all = pd.read_csv(bench_csv or os.path.join(DATA, "benchmarks.csv"))
    # static benchmarks do not depend on the grid; take them from the 15-price grid
    bm = bm_all[bm_all.m == 15].set_index("market") if "m" in bm_all else bm_all.set_index("market")
    n = (df.nL + df.nF).astype(int)
    P = np.vstack([df[f"profit_{i}"].values for i in range(4)]).T
    pr = np.vstack([df[f"price_{i}"].values for i in range(4)]).T
    b = bm.loc[df.market]
    df["Pi"] = np.nansum(P, axis=1)
    df["Delta"] = (df.Pi.values - b.nash_pisum.values) / (b.joint_pisum.values - b.nash_pisum.values)
    df["DeltaS"] = (b.stackelberg_pisum.values - b.nash_pisum.values) / (b.joint_pisum.values - b.nash_pisum.values)
    df["Gamma"] = (b.nash_cs.values - df.cs.values) / (b.nash_cs.values - b.joint_cs.values)
    nL = df.nL.values.astype(int)
    idx = np.arange(4)[None, :]
    isL = idx < nL[:, None]
    isF = (idx >= nL[:, None]) & (idx < n.values[:, None])
    df["pL"] = np.nansum(np.where(isL, pr, 0), 1) / isL.sum(1)
    df["pF"] = np.nansum(np.where(isF, pr, 0), 1) / isF.sum(1)
    df["piL"] = np.nansum(np.where(isL, P, 0), 1) / isL.sum(1)
    df["piF"] = np.nansum(np.where(isF, P, 0), 1) / isF.sum(1)
    last = (n - 1).values
    for name in ["nash", "stackelberg", "joint"]:
        df[f"{name}_pL"] = b[f"{name}_p0"].values
        df[f"{name}_piL"] = b[f"{name}_pi0"].values
        df[f"{name}_pF"] = np.array([b[f"{name}_p{k}"].values[j] for j, k in enumerate(last)])
        df[f"{name}_piF"] = np.array([b[f"{name}_pi{k}"].values[j] for j, k in enumerate(last)])
        df[f"{name}_cs"] = b[f"{name}_cs"].values
    df["fixed"] = (df.cycle == 1).astype(int)
    return df, bm


def boot_ci(x, reps=BOOT_REPS, level=0.95, seed=BOOT_SEED):
    """Mean and percentile bootstrap confidence interval (sessions resampled with replacement)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(reps, len(x)))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return x.mean(), lo, hi


def summarise(d, by):
    rows = []
    for key, g in d.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        m, lo, hi = boot_ci(g.Delta)
        gm, glo, ghi = boot_ci(g.Gamma)
        rows.append(dict(zip(by, key), n=len(g), conv=g.converged.mean(), fixed=g.fixed.mean(),
                         cycle=g.cycle.mean(), pL=g.pL.mean(), pF=g.pF.mean(), piL=g.piL.mean(), piF=g.piF.mean(),
                         Delta=m, Delta_lo=lo, Delta_hi=hi, Gamma=gm, Gamma_lo=glo, Gamma_hi=ghi,
                         DeltaS=g.DeltaS.iloc[0],
                         nash_pL=g.nash_pL.iloc[0], nash_pF=g.nash_pF.iloc[0],
                         stack_pL=g.stackelberg_pL.iloc[0], stack_pF=g.stackelberg_pF.iloc[0],
                         nash_piL=g.nash_piL.iloc[0], nash_piF=g.nash_piF.iloc[0],
                         stack_piL=g.stackelberg_piL.iloc[0], stack_piF=g.stackelberg_piF.iloc[0],
                         devL_unprof=(g.devgain_leader < 0).mean(), devF_unprof=(g.devgain_follower < 0).mean(),
                         iters=g.iters.mean()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- selections

def core(d, cL=None, phi=None):
    g = d[d.block == "core"]
    if cL is not None:
        g = g[g.cost_0 == cL]
    if phi is not None:
        g = g[g.phi == phi]
    return g


def baseline(d):
    """Duopoly, 10% leader cost advantage, phi = 0, delta = 0.95 (core design)."""
    return core(d, 0.9, 0.0)


def delta08_pooled(d):
    """delta = 0.8, D in {0, 1}: robustness block pooled with the sweep cells of the same design."""
    sw = d[(d.block == "delta_sweep") & np.isclose(d.delta, 0.8) & d.D.isin([0, 1])].copy()
    sw["block"] = "robust_delta080"
    return pd.concat([d[d.block == "robust_delta080"], sw])


def sweep_sessions(d):
    """All duopoly sessions with a leader cost advantage and phi = 0, by (D, delta)."""
    return pd.concat([d[d.block == "delta_sweep"], baseline(d),
                      d[(d.block == "myopic") & (d.cost_0 == 0.9)], d[d.block == "robust_delta080"]])


def structure_sessions(d):
    """Market-structure comparison; the four-firm D = 4 cell comes from its longer run."""
    st = d[(d.block == "structure") & ~((d.nL == 1) & (d.nF == 3) & (d.D == 4))]
    lg = d[d.block == "structure_long"]
    duo = baseline(d)[lambda x: x.D.isin([0, 1, 4])]
    out = pd.concat([duo, st, lg]).copy()
    out["structure"] = out.nL.astype(str) + "L" + out.nF.astype(str) + "F"
    return out


LEARNERS = [("qlearning", "Q-learning (baseline)"), ("sarsa", "SARSA"),
            ("qlambda05", "Q($\\lambda$), $\\lambda=0.5$"), ("qlambda09", "Q($\\lambda$), $\\lambda=0.9$"),
            ("memory1_m7", "7 prices, 1-period memory"), ("memory2_m7", "7 prices, 2-period memory"),
            ("dqn", "Deep Q-network")]


def learner_sessions(d):
    q = baseline(d).copy()
    q["block"] = "qlearning"
    other = d[d.block.isin([b for b, _ in LEARNERS[1:]] + ["dqn_myopic"])]
    return pd.concat([q, other])


def sweep_summary(d, frontier):
    """Learned profit gain by (D, delta) with the equilibrium frontier Delta_bar (continuous, c_L = 0.9)."""
    sw = summarise(sweep_sessions(d), ["D", "delta"])
    fr = frontier[(frontier.cL == 0.9) & (frontier.grid == 0)]

    def dbar(D, dd):
        m = fr[(fr.D == D) & np.isclose(fr.delta, dd)]
        return float(m.Delta_bar.iloc[0]) if len(m) else np.nan
    sw["Delta_bar"] = [dbar(int(r.D), r.delta) for _, r in sw.iterrows()]
    sw["gap"] = sw.Delta_bar - sw.Delta
    return sw


def effective_discount(sw):
    """Learned gain at D in {2, 4} against the D = 1 curve evaluated at delta^D (linear interpolation)."""
    ref = sw[sw.D == 1].sort_values("delta")
    rows = []
    for _, r in sw[sw.D.isin([2, 4]) & (sw.delta > 0)].iterrows():
        de = r.delta ** r.D
        rows.append(dict(D=int(r.D), delta=r.delta, delta_eff=de, learned=r.Delta, lo=r.Delta_lo, hi=r.Delta_hi,
                         D1_at_eff=float(np.interp(de, ref.delta.values, ref.Delta.values))))
    out = pd.DataFrame(rows)
    out["diff"] = out.learned - out.D1_at_eff
    return out


def monitoring(d):
    """Role profits, industry profit, consumer surplus and welfare by latency (core, phi = 0)."""
    rows = []
    for cL in (1.0, 0.9):
        g = core(d, cL, 0.0)
        for D in (0, 1, 2, 4):
            x = g[g.D == D]
            mL, loL, hiL = boot_ci(x.piL)
            mF, loF, hiF = boot_ci(x.piF)
            rows.append(dict(cL=cL, D=D, piL=mL, piL_lo=loL, piL_hi=hiL, piF=mF, piF_lo=loF, piF_hi=hiF,
                             Pi=(x.piL + x.piF).mean(), CS=x.cs.mean(), W=(x.piL + x.piF + x.cs).mean(),
                             CS_minus_nash=x.cs.mean() - x.nash_cs.iloc[0], Gamma=x.Gamma.mean()))
    return pd.DataFrame(rows)


def impulse_responses(path=None):
    return np.load(path or os.path.join(DATA, "impulse_responses.npz"))


def ir_paths(Z, sub, deviator):
    """(sessions, periods, firms) price paths after a forced deviation by firm `deviator` (0 leader, 1 follower)."""
    return np.array([Z[f"ir_{int(r.cell)}_{int(r.seed)}"][deviator] for _, r in sub.iterrows()]).astype(float)


def phi_diagnostics(d, Z):
    """Cycle, deviation and adjustment-cost diagnostics by (c_L, D, phi), and punishment depth after deviations."""
    c = core(d).copy()
    c["adj_share"] = 1 - c[["profit_0", "profit_1"]].sum(1) / c[["gross_0", "gross_1"]].sum(1)
    g = c.groupby(["cost_0", "D", "phi"]).agg(
        n=("seed", "size"), Delta=("Delta", "mean"), fixed=("fixed", "mean"), cyc_mean=("cycle", "mean"),
        adj_share=("adj_share", "mean"), devL_unprof=("devgain_leader", lambda x: (x < 0).mean()),
        devF_unprof=("devgain_follower", lambda x: (x < 0).mean())).reset_index()
    rows = []
    for D in [0, 1, 2, 4]:
        for phi in [0.0, 50.0]:
            sub = c[(c.cost_0 == 0.9) & (c.D == D) & (c.phi == phi) & (c.fixed == 1)]
            pre = sub[["price_0", "price_1"]].values
            for dv, who in [(0, "leader"), (1, "follower")]:
                P = ir_paths(Z, sub, dv)
                rival = 1 - dv
                win = P[:, 1:9, rival] - pre[:, [rival]]
                rows.append(dict(cL=0.9, D=D, phi=phi, deviator=who, n=len(sub),
                                 rival_cuts_tau1_8=(win.min(1) < -1e-4).mean(),
                                 mean_max_cut_pct=100 * np.mean(win.min(1) / pre[:, rival]),
                                 back_by_tau24=(np.abs(P[:, -1, :] - pre).max(1) < 1e-4).mean()))
    return g, pd.DataFrame(rows)

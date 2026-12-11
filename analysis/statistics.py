"""
Numbers quoted in the text of the paper, recomputed from the session data.

    python analysis/statistics.py      (run analysis/theory.py first)

Writes output/text_statistics.csv with one row per quoted number: where it appears, what it is,
the value computed here, the value printed in the paper and whether the two agree at the
paper's rounding (or, for test statistics, whether the stated bound holds). Shares are in %.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402

ROWS = []


def claim(where, what, value, quoted, tol=None, bound=None):
    """Record a quoted number. `tol`: agreement within tol; `bound`: '<' or '>=' for test statistics."""
    value = float(value)
    if bound == "<":
        ok = value < quoted
    elif bound == ">=":
        ok = value >= quoted
    else:
        ok = abs(value - quoted) <= (tol if tol is not None else 0.005)
    ROWS.append(dict(where=where, what=what, computed=value, paper=(bound or "") + f"{quoted:g}", ok=bool(ok)))


def mwu(x, y):
    return mannwhitneyu(x, y).pvalue


def cell(g, **kw):
    for k, v in kw.items():
        g = g[np.isclose(g[k], v)] if isinstance(v, float) else g[g[k] == v]
    return g


def main():
    d, bm = C.load()
    frontier = pd.read_csv(C.out_path("theory_frontier.csv"))
    thr = pd.read_csv(C.out_path("theory_thresholds.csv")).set_index("cL")
    Z = C.impulse_responses()

    # ------------------------------------------------------------ design and theory
    n_struct_long = (d.block == "structure_long").sum()
    claim("Results", "sessions (structure_long reruns 50 sessions with a longer cap)", len(d) - n_struct_long, 14690, 0)
    claim("Sec. 7.4", "discount-factor sweep sessions", (d.block == "delta_sweep").sum(), 2300, 0)
    claim("Sec. 4", "delta_F^N, joint maximum, c_L = 0.9", thr.loc[0.9, "dF_N"], 0.533, 0.0005)
    claim("Sec. 4", "delta_L^N, joint maximum, c_L = 0.9", thr.loc[0.9, "dL_N"], 0.270, 0.0005)
    claim("Sec. 4", "delta_F^S, joint maximum, c_L = 0.9", thr.loc[0.9, "dF_S"], 0.850, 0.0005)
    claim("Sec. 4", "largest latency sustaining the joint maximum at delta = 0.95", thr.loc[0.9, "Dbar_095"], 25, 0)
    claim("Sec. 4", "same, equal costs", thr.loc[1.0, "Dbar_095"], 18, 0)
    for g_, lab in [(0, "fine price grid"), (1, "learning grid")]:
        f = frontier[(frontier.cL == 0.9) & (frontier.grid == g_) & (frontier.D <= 4) & (frontier.delta >= 0.8)]
        claim("Sec. 4", f"smallest sustainable profit gain, D <= 4, delta >= 0.8 ({lab})", f.Delta_bar.min(), 0.99, bound=">=")

    # ------------------------------------------------------------ validation
    my = d[d.block == "myopic"]
    for cL, qL, qF in [(0.9, 1.589, 1.544), (1.0, 1.613, 1.544)]:
        g = cell(my, cost_0=cL, D=0)
        claim("Sec. 7.1", f"myopic, D = 0, leader price, c_L = {cL}", g.pL.mean(), qL, 0.0005)
        claim("Sec. 7.1", f"myopic, D = 0, follower price, c_L = {cL}", g.pF.mean(), qF, 0.0005)
    stale = my[my.D >= 2].groupby(["cost_0", "D"]).agg(pL=("pL", "mean"), pF=("pF", "mean"), nL=("nash_pL", "first"),
                                                       nF=("nash_pF", "first"), Delta=("Delta", "mean"))
    claim("Sec. 7.1", "myopic, D >= 2: largest distance of mean prices from Nash prices",
          np.max(np.abs(np.r_[stale.pL - stale.nL, stale.pF - stale.nF])), 0.013, bound="<")
    claim("Sec. 7.1", "myopic, D >= 2: lowest profit gain", stale.Delta.min(), -0.04)
    claim("Sec. 7.1", "myopic, D >= 2: highest profit gain", stale.Delta.max(), 0.00)

    # ------------------------------------------------------------ results 1-3
    c0 = C.core(d, phi=0.0)
    for cL, q in [(0.9, dict(D0=0.86, D1=0.82, D2=0.69, D4=0.37, S=0.34, G0=0.75, G4=0.29, f=[96, 65, 28, 16], p01=0.011)),
                  (1.0, dict(D0=0.87, D1=0.84, D2=0.71, D4=0.38, S=0.38, G0=0.73, G4=0.29, f=[97, 65, 24, 11], p01=0.09))]:
        g = c0[c0.cost_0 == cL]
        for D in DS4:
            claim("Results 1-2", f"profit gain, D = {D}, c_L = {cL}", g[g.D == D].Delta.mean(), q[f"D{D}"])
        claim("Result 1", f"Stackelberg profit gain, c_L = {cL}", g.DeltaS.iloc[0], q["S"])
        claim("Results 1-2", f"consumer-surplus loss, D = 0, c_L = {cL}", g[g.D == 0].Gamma.mean(), q["G0"])
        claim("Result 2", f"consumer-surplus loss, D = 4, c_L = {cL}", g[g.D == 4].Gamma.mean(), q["G4"])
        for D, qf in zip(DS4, q["f"]):
            claim("Results 1-2", f"sessions at a fixed price pair (%), D = {D}, c_L = {cL}", 100 * g[g.D == D].fixed.mean(), qf, 0.5)
        claim("Result 2", f"Mann-Whitney p, D = 0 vs 1, c_L = {cL}", mwu(g[g.D == 0].Delta, g[g.D == 1].Delta), q["p01"],
              0.0005 if cL == 0.9 else 0.005)
    g = c0[c0.cost_0 == 0.9]
    claim("Result 2", "Mann-Whitney p, D = 1 vs 2", mwu(g[g.D == 1].Delta, g[g.D == 2].Delta), 1e-9, bound="<")
    claim("Result 2", "Mann-Whitney p, D = 2 vs 4", mwu(g[g.D == 2].Delta, g[g.D == 4].Delta), 1e-41, bound="<")
    claim("Result 1", "prices at D = 0, leader", g[g.D == 0].pL.mean(), 1.78)
    claim("Result 1", "prices at D = 0, follower", g[g.D == 0].pF.mean(), 1.78)
    ge = c0[(c0.cost_0 == 1.0) & (c0.D == 0)]
    claim("Result 3", "equal costs, D = 0: follower profit", ge.piF.mean(), 0.331, 0.0005)
    claim("Result 3", "equal costs, D = 0: leader profit", ge.piL.mean(), 0.315, 0.0005)
    prem = {D: (100 * (g[g.D == D].piL.mean() / g.nash_piL.iloc[0] - 1), 100 * (g[g.D == D].piF.mean() / g.nash_piF.iloc[0] - 1))
            for D in DS4}
    for D, qF in zip(DS4, [62, 53, 39, 19]):
        claim("Result 3", f"follower profit above own Nash profit (%), D = {D}", prem[D][1], qF, 0.5)
    claim("Result 3", "leader profit above own Nash profit (%), D = 0", prem[0][0], 38, 0.5)
    claim("Result 3", "same, lowest for D <= 2", min(prem[D][0] for D in (0, 1, 2)), 38, 0.5)
    claim("Result 3", "same, highest for D <= 2", max(prem[D][0] for D in (0, 1, 2)), 41, 0.5)
    claim("Result 3", "same, D = 4", prem[4][0], 22, 0.5)

    # ------------------------------------------------------------ result 4: forced deviations
    for D in DS4:
        sub = g[(g.D == D) & (g.fixed == 1)]
        pre = sub[["price_0", "price_1"]].values
        for dv, who in [(0, "leader"), (1, "follower")]:
            P = C.ir_paths(Z, sub, dv)
            rival = 1 - dv
            tol = 1e-4
            stats = dict(cut_tau0=100 * (P[:, 0, rival] < pre[:, rival] - tol).mean(),
                         cut_tau1=100 * (P[:, 1, rival] < pre[:, rival] - tol).mean(),
                         cut_within5=100 * (P[:, 1:6, rival] < pre[:, [rival]] - tol).any(1).mean(),
                         depth5=-100 * np.mean(np.min(P[:, 1:6, rival] - pre[:, [rival]], axis=1) / pre[:, rival]),
                         back10=100 * (np.abs(P[:, 10, :] - pre).max(1) < tol).mean())
            if D == 0 and who == "leader":
                claim("Result 4", "D = 0, leader deviates: follower cuts in the same period (%)", stats["cut_tau0"], 99, 0.5)
            if D == 0 and who == "follower":
                claim("Result 4", "D = 0, follower deviates: leader cuts in the next period (%)", stats["cut_tau1"], 97, 0.5)
            if D == 0:
                claim("Result 4", f"D = 0, {who} deviates: back at pre-shock prices after ten periods (%)", stats["back10"], 100, 0)
            if D == 2 and who == "leader":
                claim("Result 4", "D = 2, leader deviates: back at pre-shock prices after ten periods (%)", stats["back10"], 47, 0.5)
            if D == 4 and who == "leader":
                claim("Result 4", "D = 4, leader deviates: punished within five periods (%)", stats["cut_within5"], 50, 3)
                claim("Result 4", "D = 4, leader deviates: deepest cut within five periods (%)", stats["depth5"], 5, 1)
    phi_g, phi_ir = C.phi_diagnostics(d, Z)
    cuts0 = phi_ir[(phi_ir.phi == 0) & (phi_ir.D <= 2)].mean_max_cut_pct.abs()
    claim("Results 4, 9", "deepest cut within eight periods, D = 0, smallest (%)", phi_ir[(phi_ir.phi == 0) & (phi_ir.D == 0)].mean_max_cut_pct.abs().min(), 15, 0.5)
    claim("Results 4, 9", "deepest cut within eight periods, D = 0, largest (%)", phi_ir[(phi_ir.phi == 0) & (phi_ir.D == 0)].mean_max_cut_pct.abs().max(), 21, 0.5)
    claim("Result 9", "deepest cut, phi = 0, D <= 2, smallest (%)", cuts0.min(), 15, 0.5)
    claim("Result 9", "deepest cut, phi = 0, D <= 2, largest (%)", cuts0.max(), 21, 0.5)
    cuts50 = phi_ir[(phi_ir.phi == 50) & (phi_ir.D <= 2)].mean_max_cut_pct.abs()
    claim("Result 9", "deepest cut, phi = 50, D <= 2, smallest (%)", cuts50.min(), 4, 0.5)
    claim("Result 9", "deepest cut, phi = 50, D <= 2, largest (%)", cuts50.max(), 8, 0.5)
    for D, qL, qF in [(0, 100, 99.5), (1, 94, 94), (2, 87, 90), (4, 60, 74)]:
        x = g[g.D == D]
        claim("Result 4", f"leader deviation unprofitable (%), D = {D}", 100 * (x.devgain_leader < 0).mean(), qL, 0.5)
        claim("Result 4", f"follower deviation unprofitable (%), D = {D}", 100 * (x.devgain_follower < 0).mean(), qF, 0.5)

    # ------------------------------------------------------------ results 5-7: theory versus learning
    sw = C.sweep_summary(d, frontier)
    S = lambda D, dd: sw[(sw.D == D) & np.isclose(sw.delta, dd)].iloc[0]
    claim("Result 5", "gap between sustainable and learned gain, D = 0, delta = 0.95", S(0, 0.95).gap, 0.14)
    claim("Result 5", "gap, D = 4, delta = 0.95", S(4, 0.95).gap, 0.63)
    claim("Result 5", "gap, D = 4, delta = 0.8", S(4, 0.8).gap, 0.84)
    claim("Result 5", "sustainable gain at delta = 0.95, smallest over D <= 4", min(S(D, 0.95).Delta_bar for D in DS4), 1.00)
    col = C.effective_discount(sw)
    c2, c4 = col[col.D == 2], col[col.D == 4]
    claim("Result 6", "D = 2: mean absolute difference from the D = 1 curve at delta^2", c2["diff"].abs().mean(), 0.06)
    claim("Result 6", "D = 2: largest absolute difference at delta >= 0.95", c2[c2.delta >= 0.95]["diff"].abs().max(), 0.02, bound="<")
    claim("Result 6", "D = 2, delta = 0.95: learned gain", S(2, 0.95).Delta, 0.69)
    claim("Result 6", "D = 1, delta = 0.90: learned gain", S(1, 0.90).Delta, 0.69)
    claim("Result 6", "D = 4: mean difference from the D = 1 curve at delta^4", c4["diff"].mean(), -0.11)
    claim("Result 6", "D = 4: difference at delta = 0.975", c4[np.isclose(c4.delta, 0.975)]["diff"].iloc[0], -0.25)
    claim("Result 7", "D = 0, delta = 0.975", S(0, 0.975).Delta, 0.90)
    claim("Result 7", "D = 0, delta = 0.5", S(0, 0.5).Delta, 0.63)
    claim("Result 7", "D = 1, delta = 0.975", S(1, 0.975).Delta, 0.90)
    claim("Result 7", "D = 1, delta = 0.5", S(1, 0.5).Delta, 0.24)
    allx = C.sweep_sessions(d)
    pooled = allx           # at delta = 0.8, D <= 1, the sweep cells and the robustness block share one design
    for dd, q0, q1, p, kind in [(0.8, 0.79, 0.49, 1e-45, "<"), (0.9, 0.82, 0.69, 1e-8, "<"), (0.975, 0.90, 0.90, 0.48, None)]:
        a = pooled[(pooled.D == 0) & np.isclose(pooled.delta, dd)].Delta
        b = pooled[(pooled.D == 1) & np.isclose(pooled.delta, dd)].Delta
        claim("Result 7", f"delta = {dd}: D = 0", a.mean(), q0)
        claim("Result 7", f"delta = {dd}: D = 1", b.mean(), q1)
        claim("Result 7", f"delta = {dd}: Mann-Whitney p, D = 0 vs 1", mwu(a, b), p, bound=kind)
    claim("Sec. 7.4", "every sweep session converged (share)", d[d.block == "delta_sweep"].converged.mean(), 1, 0)

    # ------------------------------------------------------------ result 8: who wants latency
    mon = C.monitoring(d).set_index(["cL", "D"])
    for cL, q in [(0.9, dict(r=36, s=26, L=2.3, p01=0.003, p12=0.004, CS=0.19, W=0.065, CSp=28, Wp=9.6, L2=0.2, L4=-12)),
                  (1.0, dict(r=28, s=22, L=2.2, p01=0.0008, p12=1e-6, CS=0.17, W=0.058, CSp=27, Wp=9.0, L2=-1.5, L4=-13))]:
        m = mon.loc[cL]
        claim("Result 8", f"follower: real-time vs D = 4 profit (%), c_L = {cL}", 100 * (m.piF[0] / m.piF[4] - 1), q["r"], 0.5)
        claim("Result 8", f"follower: gain as % of real-time profit, c_L = {cL}", 100 * (m.piF[0] - m.piF[4]) / m.piF[0], q["s"], 0.5)
        claim("Results 8, 8b", f"leader: D = 1 vs D = 0 profit (%), c_L = {cL}", 100 * (m.piL[1] / m.piL[0] - 1), q["L"], 0.05)
        g = c0[c0.cost_0 == cL]
        claim("Result 8", f"leader profit, Mann-Whitney p, D = 0 vs 1, c_L = {cL}", mwu(g[g.D == 0].piL, g[g.D == 1].piL),
              q["p01"], 0.0005 if cL == 0.9 else 0.00005)
        claim("Result 8", f"leader profit, Mann-Whitney p, D = 1 vs 2, c_L = {cL}", mwu(g[g.D == 1].piL, g[g.D == 2].piL),
              q["p12"], **(dict(tol=0.0005) if cL == 0.9 else dict(bound="<")))
        claim("Result 8", f"latency maximising industry profit, c_L = {cL}", m.Pi.idxmax(), 0, 0)
        claim("Result 8", f"latency maximising consumer surplus, c_L = {cL}", m.CS.idxmax(), 4, 0)
        claim("Result 8", f"latency maximising total welfare, c_L = {cL}", m.W.idxmax(), 4, 0)
        claim("Result 8b", f"consumer surplus, D = 4 minus D = 0, c_L = {cL}", m.CS[4] - m.CS[0], q["CS"])
        claim("Result 8b", f"total welfare, D = 4 minus D = 0, c_L = {cL}", m.W[4] - m.W[0], q["W"], 0.0005)
        claim("Result 8b", f"same, consumer surplus in % of industry profit at D = 0, c_L = {cL}", 100 * (m.CS[4] - m.CS[0]) / m.Pi[0], q["CSp"], 0.5)
        claim("Result 8b", f"same, welfare in % of industry profit at D = 0, c_L = {cL}", 100 * (m.W[4] - m.W[0]) / m.Pi[0], q["Wp"], 0.05)
        claim("Result 8b", f"leader: D = 2 vs D = 0 profit (%), c_L = {cL}", 100 * (m.piL[2] / m.piL[0] - 1), q["L2"], 0.05)
        claim("Result 8b", f"leader: D = 4 vs D = 0 profit (%), c_L = {cL}", 100 * (m.piL[4] / m.piL[0] - 1), q["L4"], 0.5)
    m = mon.loc[0.9]
    for D, q, qs, qe in [(1, 0.019, 6, 4), (2, 0.045, 14, 9), (4, 0.085, 26, 22)]:
        claim("Result 8b", f"follower's value of real-time over D = {D}, per period", m.piF[0] - m.piF[D], q, 0.0005)
        claim("Result 8b", f"same, % of real-time profit", 100 * (m.piF[0] - m.piF[D]) / m.piF[0], qs, 0.5)
        me = mon.loc[1.0]
        claim("Result 8b", f"same, % of real-time profit, equal costs", 100 * (me.piF[0] - me.piF[D]) / me.piF[0], qe, 0.5)
    claim("Result 8b", "leader's value of D = 1 over D = 0, per period", m.piL[1] - m.piL[0], 0.008, 0.0005)
    claim("Result 8b", "ratio of the two values", (m.piF[0] - m.piF[4]) / (m.piL[1] - m.piL[0]), 10, 0.5)
    claim("Result 8b", "consumer-surplus loss at D = 0 (%)", 100 * m.Gamma[0], 75, 0.5)
    claim("Result 8b", "consumer-surplus loss at D = 4 (%)", 100 * m.Gamma[4], 29, 0.5)

    # ------------------------------------------------------------ result 9: adjustment costs
    pg = phi_g[phi_g.cost_0 == 0.9].set_index(["D", "phi"])
    for D, q0, q50 in [(0, 0.86, 0.78), (1, 0.82, 0.70), (2, 0.69, 0.57), (4, 0.37, 0.52)]:
        claim("Result 9", f"profit gain, D = {D}, phi = 0", pg.loc[(D, 0.0), "Delta"], q0)
        claim("Result 9", f"profit gain, D = {D}, phi = 50", pg.loc[(D, 50.0), "Delta"], q50)
    claim("Result 9", "D = 4, phi = 0: sessions at a fixed price pair (%)", 100 * pg.loc[(4, 0.0), "fixed"], 16, 0.5)
    claim("Result 9", "D = 4, phi = 0: mean cycle length", pg.loc[(4, 0.0), "cyc_mean"], 8.0, 0.05)
    claim("Result 9", "D = 4, phi = 0: leader deviation unprofitable (%)", 100 * pg.loc[(4, 0.0), "devL_unprof"], 60, 0.5)
    claim("Result 9", "D = 4, phi = 50: sessions at a fixed price pair (%)", 100 * pg.loc[(4, 50.0), "fixed"], 98.5, 0.05)
    claim("Result 9", "D = 4, phi = 50: mean cycle length", pg.loc[(4, 50.0), "cyc_mean"], 1.0, 0.05)
    claim("Result 9", "D = 4, phi = 50: leader deviation unprofitable (%)", 100 * pg.loc[(4, 50.0), "devL_unprof"], 84, 0.5)
    claim("Result 9", "adjustment costs paid, largest cell mean (% of gross profit)", 100 * phi_g.adj_share.max(), 0.6, bound="<")

    # ------------------------------------------------------------ result 10: market structure
    st = C.structure_sessions(d)
    for s_, q0, q4 in [("1L2F", 0.61, 0.26), ("2L1F", 0.67, 0.30), ("1L3F", 0.54, 0.10)]:
        g = st[st.structure == s_]
        claim("Result 10", f"{s_}: profit gain, D = 0", g[g.D == 0].Delta.mean(), q0)
        claim("Result 10", f"{s_}: profit gain, D = 4", g[g.D == 4].Delta.mean(), q4)
        claim("Result 10", f"{s_}: Mann-Whitney p, D = 0 vs 4", mwu(g[g.D == 0].Delta, g[g.D == 4].Delta), 1e-16, bound="<")
        claim("Result 10", f"{s_}: Mann-Whitney p, D = 0 vs 1", mwu(g[g.D == 0].Delta, g[g.D == 1].Delta), 0.066, bound=">=")
    claim("Result 10", "largest Stackelberg profit gain with three or four firms", st[st.nL + st.nF > 2].DeltaS.max(), 0.055, 0.0005)
    byc = st.groupby(["structure", "D"])[["piL", "piF"]].mean()
    claim("Result 10", "cells in which leaders earn more than followers (share)", (byc.piL > byc.piF).mean(), 1, 0)
    old = d[(d.block == "structure") & (d.nL == 1) & (d.nF == 3) & (d.D == 4)]
    new = d[d.block == "structure_long"]
    claim("Result 10", "four firms, D = 4, cap 2e7: converged sessions", old.converged.sum(), 0, 0)
    claim("Result 10", "four firms, D = 4, cap 5e7: converged sessions", new.converged.sum(), 5, 0)
    claim("Result 10", "four firms, D = 4, cap 2e7: profit gain", old.Delta.mean(), 0.12)
    claim("Result 10", "four firms, D = 4, cap 5e7: profit gain", new.Delta.mean(), 0.10)

    # ------------------------------------------------------------ robustness
    rb = pd.concat([d[d.block.str.startswith("robust") & (d.block != "robust_delta080")], C.delta08_pooled(d)])
    R = lambda b, D: rb[(rb.block == b) & (rb.D == D)].Delta.mean()
    for b, q0, q1 in [("robust_stoch", 0.88, 0.84), ("robust_beps1e6", 0.85, 0.74), ("robust_alpha005", 0.82, 0.87),
                      ("robust_beps2e5", 0.79, 0.82), ("robust_delta080", 0.79, 0.49),
                      ("robust_ecommerce_1L1F", 0.75, 0.67), ("robust_ecommerce_1L2F", 0.56, 0.53)]:
        claim("Sec. 7.8", f"{b}: profit gain, D = 0", R(b, 0), q0)
        claim("Sec. 7.8", f"{b}: profit gain, D = 1", R(b, 1), q1)
    lp = [R(b, D) for b in ["robust_alpha005", "robust_alpha025", "robust_beps1e6", "robust_beps2e5"] for D in (0, 1)]
    claim("Sec. 7.8", "learning-parameter variants: lowest profit gain", min(lp), 0.74)
    claim("Sec. 7.8", "learning-parameter variants: highest profit gain", max(lp), 0.87)
    x = rb[rb.block == "robust_delta080"]
    claim("Sec. 7.8", "delta = 0.8: Mann-Whitney p, D = 0 vs 1", mwu(x[x.D == 0].Delta, x[x.D == 1].Delta), 1e-45, bound="<")
    claim("Sec. 7.8", "every robustness session converged (share)", rb.converged.mean(), 1, 0)
    for b, q in [("robust_ecommerce_1L1F", 0.125), ("robust_ecommerce_1L2F", 0.059)]:
        claim("Sec. 7.8", f"{b}: Stackelberg profit gain", rb[rb.block == b].DeltaS.iloc[0], q, 0.0005)

    # ------------------------------------------------------------ result 11: other learners
    L = C.learner_sessions(d)
    tab = L[L.block.isin(["sarsa", "qlambda05", "qlambda09", "memory1_m7", "memory2_m7"])]
    claim("Sec. 7.9", "tabular learner sessions", len(tab), 4000, 0)
    claim("Sec. 7.9", "tabular learner sessions that did not converge", (tab.converged == 0).sum(), 1, 0)
    M = lambda b, D: L[(L.block == b) & (L.D == D)].Delta
    v0 = [M(b, 0).mean() for b in ["sarsa", "qlambda05", "qlambda09"]]
    v4 = [M(b, 4).mean() for b in ["sarsa", "qlambda05", "qlambda09"]]
    claim("Result 11", "SARSA and Q(lambda), D = 0: lowest", min(v0), 0.79)
    claim("Result 11", "SARSA and Q(lambda), D = 0: highest", max(v0), 0.83)
    claim("Result 11", "SARSA and Q(lambda), D = 4: lowest", min(v4), 0.30)
    claim("Result 11", "SARSA and Q(lambda), D = 4: highest", max(v4), 0.35)
    claim("Result 11", "SARSA and Q(lambda): largest Mann-Whitney p, D = 0 vs 4",
          max(mwu(M(b, 0), M(b, 4)) for b in ["sarsa", "qlambda05", "qlambda09"]), 1e-60, bound="<")
    for b, D, q in [("memory2_m7", 2, 0.73), ("memory2_m7", 1, 0.76), ("memory1_m7", 2, 0.52), ("memory1_m7", 1, 0.71),
                    ("memory2_m7", 4, 0.51), ("memory2_m7", 0, 0.74), ("memory1_m7", 0, 0.86),
                    ("dqn", 0, 0.82), ("dqn", 1, 0.77), ("dqn", 2, 0.58), ("dqn", 4, 0.52)]:
        claim("Result 11", f"{b}: profit gain, D = {D}", M(b, D).mean(), q)
    claim("Result 11", "two-period memory: Mann-Whitney p, D = 1 vs 4", mwu(M("memory2_m7", 1), M("memory2_m7", 4)), 1e-43, bound="<")
    claim("Result 11", "DQN: largest Mann-Whitney p, D <= 1 vs 4", max(mwu(M("dqn", D), M("dqn", 4)) for D in (0, 1)), 1e-11, bound="<")
    claim("Result 11", "DQN: Mann-Whitney p, D = 2 vs 4", mwu(M("dqn", 2), M("dqn", 4)), 0.07)
    dq = L[L.block == "dqn"]
    claim("Result 11", "DQN, D = 4: sessions at a fixed price pair (%)", 100 * dq[dq.D == 4].fixed.mean(), 57, 0.5)
    claim("Result 11", "Q-learning, D = 4: sessions at a fixed price pair (%)",
          100 * L[(L.block == "qlearning") & (L.D == 4)].fixed.mean(), 16, 0.5)
    du = dq.groupby("D").devgain_leader.apply(lambda x: 100 * (x < 0).mean())
    claim("Result 11", "DQN: leader deviation unprofitable, lowest (%)", du.min(), 41, 0.5)
    claim("Result 11", "DQN: leader deviation unprofitable, highest (%)", du.max(), 66, 0.5)
    qu = L[L.block == "qlearning"].groupby("D").devgain_leader.apply(lambda x: 100 * (x < 0).mean())
    claim("Result 11", "Q-learning: leader deviation unprofitable, lowest (%)", qu.min(), 60, 0.5)
    claim("Result 11", "Q-learning: leader deviation unprofitable, highest (%)", qu.max(), 100, 0.5)

    out = pd.DataFrame(ROWS)
    out.to_csv(C.out_path("text_statistics.csv"), index=False)
    bad = out[~out.ok]
    print(f"{len(out)} quoted numbers recomputed; {len(out) - len(bad)} agree with the paper")
    if len(bad):
        print(bad.to_string(index=False))


DS4 = [0, 1, 2, 4]

if __name__ == "__main__":
    main()

"""
LaTeX tables of the paper (Tables 1-8) and of the online supplement (Tables S1-S2).

    python analysis/tables.py          (run analysis/theory.py first)

Writes output/tables/tab_*.tex.
"""
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402

f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"


def write(name, lines):
    with open(C.out_path("tables", name), "w") as f:
        f.write("\n".join(lines) + "\n")


def ci(r, k="Delta"):
    return f"{r[k]:.2f} [{r[k + '_lo']:.2f}, {r[k + '_hi']:.2f}]"


# ---------------------------------------------------------------- Table: static benchmarks

def tab_benchmarks(bm):
    rows = []
    for key, b in bm.iterrows():
        mk = json.loads(key)
        nL, nF = mk["nL"], mk["nF"]
        n = nL + nF
        scale = "e-commerce" if mk["beta"] == 0.25 else "baseline"
        if scale == "baseline" and mk["Lam"] != 1.0:
            continue      # the Poisson-arrival market scales the duopoly benchmarks by Lambda
        last = n - 1
        rows.append(dict(order=(scale != "baseline", n, nL, -mk["cost"][0]), scale=scale, market=f"{nL}L{nF}F",
                         cL=mk["cost"][0], pNL=b.nash_p0, pNF=b[f"nash_p{last}"], pSL=b.stackelberg_p0,
                         pSF=b[f"stackelberg_p{last}"], pML=b.joint_p0, pMF=b[f"joint_p{last}"], piNL=b.nash_pi0,
                         piNF=b[f"nash_pi{last}"], piSL=b.stackelberg_pi0, piSF=b[f"stackelberg_pi{last}"],
                         DS=(b.stackelberg_pisum - b.nash_pisum) / (b.joint_pisum - b.nash_pisum), step=b.grid_step))
    bt = pd.DataFrame(rows).sort_values("order")
    fmt = lambda x: f"{x:.3f}" if x < 10 else f"{x:.2f}"
    lines = [r"\begin{table}[htbp]\centering\footnotesize",
             r"\caption{Static benchmarks of the stage game for every simulated market: Bertrand--Nash ($N$), Stackelberg ($S$) and joint-profit maximum ($M$). Prices and profits are per firm (leader $L$, follower $F$); $\Delta^S$ is the profit gain of the Stackelberg outcome; ``Step'' is the distance between adjacent prices on the 15-point grid.}\label{tab:bench}",
             r"\setlength{\tabcolsep}{3pt}\begin{tabular}{llccccccccccccc}\toprule",
             r"Scale & Market & $c_L$ & $p^N_L$ & $p^N_F$ & $p^S_L$ & $p^S_F$ & $p^M_L$ & $p^M_F$ & $\pi^N_L$ & $\pi^N_F$ & $\pi^S_L$ & $\pi^S_F$ & $\Delta^S$ & Step\\\midrule"]
    for _, r in bt.iterrows():
        lines.append(f"{r.scale} & {r.market} & {r.cL:g} & {fmt(r.pNL)} & {fmt(r.pNF)} & {fmt(r.pSL)} & {fmt(r.pSF)} & "
                     f"{fmt(r.pML)} & {fmt(r.pMF)} & {fmt(r.piNL)} & {fmt(r.piNF)} & {fmt(r.piSL)} & {fmt(r.piSF)} & "
                     f"{r.DS:.3f} & {fmt(r.step)}\\\\")
    lines += [r"\bottomrule\end{tabular}",
              r"\par\smallskip\footnotesize Baseline scale: $\beta=4$, $b_i=8$, $\eta=0$, $c_F=1$, $\Lambda=1$. E-commerce scale: $\beta=0.25$, $b_i=0$, $\eta=-8.5$, $c_F=28$, $\Lambda=50$.",
              r"\end{table}"]
    write("tab_benchmarks.tex", lines)


# ---------------------------------------------------------------- Table: myopic validation

def tab_myopic(d):
    s = C.summarise(d[d.block == "myopic"], ["cost_0", "D"]).sort_values(["cost_0", "D"], ascending=[False, True])
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Validation with myopic learners ($\delta=0$; 100 sessions per cell): average limit-cycle prices against the static benchmarks. The grid step is 0.048 ($c_L=0.9$) and 0.039 ($c_L=1$).}\label{tab:myopic}",
             r"\begin{tabular}{rrcccccccc}\toprule",
             r" & & \multicolumn{2}{c}{Learned} & \multicolumn{2}{c}{Nash} & \multicolumn{2}{c}{Stackelberg} & & \\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"$c_L$ & $D$ & $p_L$ & $p_F$ & $p^N_L$ & $p^N_F$ & $p^S_L$ & $p^S_F$ & $\Delta$ & Fixed\\\midrule"]
    prev = None
    for _, r in s.iterrows():
        if prev is not None and r.cost_0 != prev:
            lines.append(r"\midrule")
        prev = r.cost_0
        lines.append(f"{r.cost_0:.1f} & {int(r.D)} & {f3(r.pL)} & {f3(r.pF)} & {f3(r.nash_pL)} & {f3(r.nash_pF)} & "
                     f"{f3(r.stack_pL)} & {f3(r.stack_pF)} & {f2(r.Delta)} & {f2(r.fixed)}\\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    write("tab_myopic.tex", lines)


# ---------------------------------------------------------------- Table: core design

def tab_core(d):
    s = C.summarise(C.core(d), ["cost_0", "D", "phi"]).sort_values(["cost_0", "D", "phi"], ascending=[False, True, True])
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Core design: limit-cycle outcomes by leader cost, follower latency $D$ and adjustment-cost intensity $\phi$ (200 sessions per cell). $\Delta$: profit gain with 95\% bootstrap confidence interval; $\Gamma$: consumer-surplus loss; Fixed: share of sessions ending at a single price pair; Unprof.\ dev.: share of sessions in which a one-period deviation to the static best response is unprofitable for the leader (L) and the follower (F). All sessions converged.}\label{tab:core}",
             r"\begin{tabular}{rrrcccccccc}\toprule",
             r"$c_L$ & $D$ & $\phi$ & $p_L$ & $p_F$ & $\pi_L$ & $\pi_F$ & $\Delta$ [95\% CI] & $\Gamma$ & Fixed & Unprof.\ dev.\ (L/F)\\\midrule"]
    prev = None
    for _, r in s.iterrows():
        if prev is not None and r.cost_0 != prev:
            lines.append(r"\midrule")
        prev = r.cost_0
        lines.append(f"{r.cost_0:.1f} & {int(r.D)} & {int(r.phi)} & {f3(r.pL)} & {f3(r.pF)} & {f3(r.piL)} & {f3(r.piF)} & "
                     f"{ci(r)} & {f2(r.Gamma)} & {f2(r.fixed)} & {f2(r.devL_unprof)}/{f2(r.devF_unprof)}\\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    write("tab_core.tex", lines)


# ---------------------------------------------------------------- Table: who gains from latency

def tab_monitoring(d):
    mon = C.monitoring(d)
    mon.to_csv(C.out_path("monitoring.csv"), index=False)
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Who gains from latency? Average per-period profit of each role, industry profit $\Pi$, consumer surplus CS relative to its Nash level, and total welfare $W=\Pi+\mathrm{CS}$ (CS and $W$ are defined up to a common constant) by follower latency $D$ (duopoly, $\phi=0$, 200 sessions per cell; 95\% bootstrap confidence intervals in brackets). Bold: the latency each party prefers.}\label{tab:monitoring}",
             r"\begin{tabular}{rrccccc}\toprule",
             r"$c_L$ & $D$ & Leader profit $\pi_L$ & Follower profit $\pi_F$ & $\Pi$ & CS $-$ CS$^N$ & $W$\\\midrule"]
    bf = lambda s, cond: f"\\textbf{{{s}}}" if cond else s
    for cL in (1.0, 0.9):
        m = mon[mon.cL == cL].sort_values("D")
        best = {k: m.loc[m[k].idxmax(), "D"] for k in ["piL", "piF", "Pi", "CS", "W"]}
        for _, r in m.iterrows():
            lines.append(f"{cL:.1f} & {int(r.D)} & " + bf(f"{r.piL:.3f}", r.D == best["piL"]) + f" [{r.piL_lo:.3f}, {r.piL_hi:.3f}] & "
                         + bf(f"{r.piF:.3f}", r.D == best["piF"]) + f" [{r.piF_lo:.3f}, {r.piF_hi:.3f}] & "
                         + bf(f"{r.Pi:.3f}", r.D == best["Pi"]) + " & " + bf(f"{r.CS_minus_nash:.3f}", r.D == best["CS"])
                         + " & " + bf(f"{r.W:.3f}", r.D == best["W"]) + "\\\\")
        if cL == 1.0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    write("tab_monitoring.tex", lines)


# ---------------------------------------------------------------- Table: market structure

def tab_structure(d):
    s = C.summarise(C.structure_sessions(d), ["structure", "D"])
    s["o"] = s.structure.map({"1L1F": 0, "1L2F": 1, "2L1F": 2, "1L3F": 3})
    s = s.sort_values(["o", "D"])
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Market structure: limit-cycle outcomes with a 10\% leader cost advantage and no adjustment cost. $n_L$L$n_F$F denotes $n_L$ leaders and $n_F$ followers; prices and profits are role averages. $\Delta^S$: profit gain of the static Stackelberg outcome. Sessions per cell: 200 (duopoly), 100 (three firms), 50 (four firms). The four-firm cell with $D=4$ is run for up to $5\times10^{7}$ periods.}\label{tab:structure}",
             r"\begin{tabular}{lrcccccccc}\toprule",
             r"Market & $D$ & $p_L$ & $p_F$ & $\pi_L$ & $\pi_F$ & $\Delta$ [95\% CI] & $\Delta^S$ & $\Gamma$ & Fixed\\\midrule"]
    prev = None
    for _, r in s.iterrows():
        if prev is not None and r.structure != prev:
            lines.append(r"\midrule")
        prev = r.structure
        lines.append(f"{r.structure} & {int(r.D)} & {r.pL:.3f} & {r.pF:.3f} & {r.piL:.3f} & {r.piF:.3f} & {ci(r)} & "
                     f"{r.DeltaS:.2f} & {r.Gamma:.2f} & {r.fixed:.2f}\\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    write("tab_structure.tex", lines)


# ---------------------------------------------------------------- Table: robustness

ROBUST = {"baseline": "Baseline", "robust_stoch": "Poisson arrivals ($\\Lambda=50$)",
          "robust_alpha005": "$\\alpha=0.05$", "robust_alpha025": "$\\alpha=0.25$",
          "robust_beps1e6": "$\\beta_\\varepsilon=10^{-6}$ (slower)",
          "robust_beps2e5": "$\\beta_\\varepsilon=2\\times10^{-5}$ (faster)", "robust_delta080": "$\\delta=0.8$",
          "robust_ecommerce_1L1F": "E-commerce scale, 1L1F", "robust_ecommerce_1L2F": "E-commerce scale, 1L2F"}


def robust_sessions(d):
    base = C.baseline(d)[lambda x: x.D.isin([0, 1])].copy()
    base["block"] = "baseline"
    other = d[d.block.str.startswith("robust") & (d.block != "robust_delta080")]
    return pd.concat([base, other, C.delta08_pooled(d)])


def tab_robust(d):
    s = C.summarise(robust_sessions(d), ["block", "D"])
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Robustness: profit gain $\Delta$ (95\% bootstrap CI), consumer-surplus loss $\Gamma$ and share of converged sessions under sequential ($D=0$) and simultaneous ($D=1$) timing; leader cost advantage, $\phi=0$; 100 sessions per cell. The baseline ($\alpha=0.15$, $\beta_\varepsilon=4\times10^{-6}$, $\delta=0.95$) has 200 sessions per cell; the $\delta=0.8$ row pools the 100 sessions of this block with the 100 of the discount-factor sweep (Table~\ref{tab:sweep}), which share its design. The e-commerce scale uses $\beta=0.25$, $\eta=-8.5$, $b_i=0$, $c_L=24$, $c_F=28$, $\Lambda=50$.}\label{tab:robust}",
             r"\begin{tabular}{lcccccc}\toprule",
             r" & \multicolumn{3}{c}{$D=0$ (sequential)} & \multicolumn{3}{c}{$D=1$ (simultaneous)}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Variant & $\Delta$ [95\% CI] & $\Gamma$ & Conv. & $\Delta$ [95\% CI] & $\Gamma$ & Conv.\\\midrule"]
    for blk, lab in ROBUST.items():
        r0 = s[(s.block == blk) & (s.D == 0)].iloc[0]
        r1 = s[(s.block == blk) & (s.D == 1)].iloc[0]
        lines.append(f"{lab} & {ci(r0)} & {r0.Gamma:.2f} & {r0.conv:.2f} & {ci(r1)} & {r1.Gamma:.2f} & {r1.conv:.2f}\\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    write("tab_robust.tex", lines)


# ---------------------------------------------------------------- Tables: other learners

def tab_learners(d):
    allL = C.learner_sessions(d)
    s = C.summarise(allL, ["block", "D"])
    s.to_csv(C.out_path("learners.csv"), index=False)
    lines = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\caption{Other learning algorithms: profit gain $\Delta$ (95\% bootstrap confidence interval) by follower latency $D$ in the duopoly with a leader cost advantage ($\phi=0$, $\delta=0.95$). The two memory rows use Q-learning on a 7-point price grid. $n$: sessions per cell. Table~S2 of the online supplement reports fixed-point shares, deviation tests and the myopic validation of the deep Q-network.}\label{tab:learners}",
             r"\begin{tabular}{lrcccc}\toprule",
             r"Learner & $n$ & $D=0$ & $D=1$ & $D=2$ & $D=4$\\\midrule"]
    for blk, lab in C.LEARNERS:
        g = s[s.block == blk].set_index("D")
        lines.append(f"{lab} & {int(g.n.min())} & " + " & ".join(ci(g.loc[D]) for D in [0, 1, 2, 4]) + "\\\\")
        if blk in ("qlearning", "qlambda09", "memory2_m7"):
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    write("tab_learners.tex", lines)

    lines = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\caption{Other learning algorithms (Section~\ref*{sec:learners} of the paper): details by learner and follower latency $D$ (duopoly with a leader cost advantage, $\phi=0$, $\delta=0.95$). Conv.: share of sessions meeting the stopping rule (tabular learners; the DQN is trained for a fixed $4\times10^{5}$ periods). Fixed: share of sessions ending at a single price pair. Cycle: mean length of the limit cycle. Unprof.\ dev.: share of sessions in which a one-period deviation to the static best response is unprofitable for the leader / follower. At a Bertrand--Nash outcome the static best response is the price already charged, so the deviation gain is zero and is not counted as unprofitable; this explains the zeros in the last block. The last block is the DQN with myopic firms ($\delta=0$; 10 sessions per latency), whose static benchmarks on the grid are the Stackelberg outcome for $D=0$ ($\Delta^S=0.34$) and the Bertrand--Nash outcome for $D\ge1$ ($\Delta=0$).}\label{tab:learners_detail}",
             r"\begin{tabular}{llrcccccc}\toprule",
             r"Learner & $D$ & $n$ & $\Delta$ & $\Gamma$ & Conv. & Fixed & Cycle & Unprof.\ dev.\ (L/F)\\\midrule"]
    for blk, lab in C.LEARNERS + [("dqn_myopic", "DQN, myopic ($\\delta=0$)")]:
        g = s[s.block == blk].set_index("D")
        for i, D in enumerate([0, 1, 2, 4]):
            r = g.loc[D]
            conv = "--" if blk.startswith("dqn") else f"{r.conv:.2f}"
            lines.append(f"{lab if i == 0 else ''} & {D} & {int(r.n)} & {r.Delta:.2f} & {r.Gamma:.2f} & {conv} & "
                         f"{r.fixed:.2f} & {r.cycle:.1f} & {r.devL_unprof:.2f} / {r.devF_unprof:.2f}\\\\")
        if blk != "dqn_myopic":
            lines.append(r"\addlinespace[3pt]")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    write("tab_learners_detail.tex", lines)


# ---------------------------------------------------------------- Table: discount factor x latency

def tab_sweep(d, frontier):
    sw = C.sweep_summary(d, frontier)
    sw.to_csv(C.out_path("sweep.csv"), index=False)
    C.effective_discount(sw).to_csv(C.out_path("sweep_effective_discount.csv"), index=False)
    lines = [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\caption{Discount-factor $\times$ latency sweep (duopoly with leader cost advantage, $\phi=0$): learned profit gain $\Delta$ with 95\% bootstrap confidence interval and the maximal profit gain $\bar\Delta$ sustainable in equilibrium (Proposition~\ref{prop:ic}). 100 sessions per cell; 200 at $\delta=0.95$ and, for $D\in\{0,1\}$, at $\delta=0.8$, where the cell pools the robustness block of Table~\ref{tab:robust}. All sessions converged.}\label{tab:sweep}",
             r"\begin{tabular}{rcccccccc}\toprule",
             r" & \multicolumn{2}{c}{$D=0$} & \multicolumn{2}{c}{$D=1$} & \multicolumn{2}{c}{$D=2$} & \multicolumn{2}{c}{$D=4$}\\\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"$\delta$ & $\Delta$ & $\bar\Delta$ & $\Delta$ & $\bar\Delta$ & $\Delta$ & $\bar\Delta$ & $\Delta$ & $\bar\Delta$\\\midrule"]
    for dd in sorted(sw.delta.unique()):
        if dd == 0:
            continue
        cells = []
        for D in (0, 1, 2, 4):
            r = sw[(sw.D == D) & np.isclose(sw.delta, dd)]
            cells += [ci(r.iloc[0]), f"{r.iloc[0].Delta_bar:.2f}"] if len(r) else ["--", "--"]
        lines.append(f"{dd:g} & " + " & ".join(cells) + "\\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    write("tab_sweep.tex", lines)


# ---------------------------------------------------------------- Table S1: adjustment costs

def tab_phi_diag(d, Z):
    g, ir = C.phi_diagnostics(d, Z)
    g.to_csv(C.out_path("phi_diagnostics.csv"), index=False)
    ir.to_csv(C.out_path("phi_impulse_responses.csv"), index=False)
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{How adjustment costs act (duopoly, $\phi\in\{0,10,50\}$, 200 sessions per cell; Result~9 of the paper). Fixed: share of sessions whose limit cycle is a single price pair. Cycle: mean length of the limit cycle in periods. Unprof.\ dev.\ $L$: share of sessions in which a leader deviation to its static best response is unprofitable. AC paid: adjustment costs paid along the limit cycle, in \% of gross profit. Cut: the rival's deepest price cut within eight periods after a forced deviation by the leader (follower), in \% of its price, over sessions that end at a fixed price pair; computed for $\phi\in\{0,50\}$ and the leader cost advantage only (dashes elsewhere).}\label{tab:phi_diag}",
             r"\setlength{\tabcolsep}{4pt}\begin{tabular}{rrrcccccc}\toprule",
             r"$c_L$ & $D$ & $\phi$ & $\Delta$ & Fixed & Cycle & Unprof.\ dev.\ $L$ & AC paid (\%) & Cut after $L$ / $F$ dev.\ (\%)\\\midrule"]
    for cL in [0.9, 1.0]:
        for D in [0, 1, 2, 4]:
            for phi in [0.0, 10.0, 50.0]:
                r = g[(g.cost_0 == cL) & (g.D == D) & (g.phi == phi)].iloc[0]
                cut = "--"
                if cL == 0.9 and phi in (0.0, 50.0):
                    a = ir[(ir.D == D) & (ir.phi == phi) & (ir.deviator == "leader")].iloc[0]
                    b = ir[(ir.D == D) & (ir.phi == phi) & (ir.deviator == "follower")].iloc[0]
                    cut = f"{-a.mean_max_cut_pct:.1f} / {-b.mean_max_cut_pct:.1f}"
                lines.append(f"{cL:.1f} & {D} & {phi:g} & {r.Delta:.2f} & {r.fixed:.2f} & {r.cyc_mean:.1f} & "
                             f"{r.devL_unprof:.2f} & {100 * max(r.adj_share, 0):.2f} & {cut}\\\\")
            if not (cL == 1.0 and D == 4):
                lines.append(r"\addlinespace[2pt]" if D < 4 else r"\midrule")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    write("tab_phi_diag.tex", lines)


def main():
    d, bm = C.load()
    Z = C.impulse_responses()
    frontier = pd.read_csv(C.out_path("theory_frontier.csv"))
    tab_benchmarks(bm)
    tab_myopic(d)
    tab_core(d)
    tab_monitoring(d)
    tab_structure(d)
    tab_robust(d)
    tab_learners(d)
    tab_sweep(d, frontier)
    tab_phi_diag(d, Z)
    print("tables written to", C.TABLES)


if __name__ == "__main__":
    main()

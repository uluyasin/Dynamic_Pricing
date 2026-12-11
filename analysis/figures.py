"""
Figures 2-5 of the paper (Figure 1 is a diagram drawn in LaTeX).

    python analysis/figures.py         (run analysis/theory.py first)

Writes output/figures/fig_core.png, fig_ir.png, fig_theory.png and fig_phi.png.
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402

C_ADV, C_SYM = "#00798c", "#8c8c8c"      # leader cost advantage / equal costs
C_L, C_F = "#2b6cb0", "#dd6b20"          # leader / follower
COLS_D = {0: "#08306b", 1: "#2171b5", 2: "#4292c6", 4: "#9ecae1", 8: "#969696", 16: "#525252"}
DS = [0, 1, 2, 4]
XPOS = np.arange(4)


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight",
        "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.labelweight": "normal",
        "lines.linewidth": 1.5, "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})


def panel_letter(ax, letter, dx):
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left")


def errorbars(ax, x, values, color, **kw):
    ms, los, his = zip(*[C.boot_ci(v) for v in values])
    ms = np.array(ms)
    ax.errorbar(x, ms, yerr=[ms - np.array(los), np.array(his) - ms], color=color, marker="o", ms=3.5, lw=1.4,
                capsize=0, **kw)
    return ms


def save(fig, name):
    fig.savefig(C.out_path("figures", name))
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2: core results

def fig_core(d):
    c0 = C.core(d, phi=0.0)
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 3, figsize=(6.27, 2.6), gridspec_kw=dict(wspace=0.5))
    ax = axes[0]
    for cL, col, lab, off in [(1.0, C_SYM, "equal costs", -0.12), (0.9, C_ADV, "leader cost\nadvantage", 0.12)]:
        g = c0[c0.cost_0 == cL]
        for k, D in enumerate(DS):
            x = g[g.D == D].Delta.values
            ax.scatter(XPOS[k] + off + rng.uniform(-0.05, 0.05, len(x)), x, s=2, color=col, alpha=0.15, lw=0, zorder=1)
        errorbars(ax, XPOS + off, [g[g.D == D].Delta.values for D in DS], col, zorder=3, label=lab)
        ax.axhline(g.DeltaS.iloc[0], color=col, lw=0.8, ls="--", zorder=0)
    ax.text(-0.4, 0.30, "Stackelberg", fontsize=7, color="0.35", ha="left", va="top")
    ax.set_xticks(XPOS, [str(D) for D in DS]); ax.set_xlabel("Follower latency $D$")
    ax.set_ylabel(r"Profit gain $\Delta$"); ax.set_ylim(-0.02, 1.02); ax.set_xlim(-0.45, 3.45)
    ax.set_title("Latency erodes\ncoordination", loc="left")
    ax.legend(loc="lower left", fontsize=7, handlelength=1.2, borderaxespad=0.1)

    ax = axes[1]
    g = c0[c0.cost_0 == 0.9]
    b0 = g.iloc[0]
    for role, nref, sref, col, lab, off in [("piL", b0.nash_piL, b0.stackelberg_piL, C_L, "leader", -0.08),
                                            ("piF", b0.nash_piF, b0.stackelberg_piF, C_F, "follower", 0.08)]:
        errorbars(ax, XPOS + off, [100 * (g[g.D == D][role].values / nref - 1) for D in DS], col, label=lab)
        ax.axhline(100 * (sref / nref - 1), color=col, lw=0.8, ls="--", zorder=0)
    ax.text(-0.4, 34.0, "Stackelberg", fontsize=7, color="0.35", ha="left", va="top")
    ax.set_xticks(XPOS, [str(D) for D in DS]); ax.set_xlabel("Follower latency $D$")
    ax.set_ylabel("Profit above own Nash profit (%)"); ax.set_xlim(-0.45, 3.45); ax.set_ylim(0, 70)
    ax.set_title("The follower bears\nthe loss", loc="left")
    ax.legend(loc="lower left", fontsize=7, handlelength=1.2, borderaxespad=0.1)

    ax = axes[2]
    for cL, col, off in [(1.0, C_SYM, -0.12), (0.9, C_ADV, 0.12)]:
        gg = c0[c0.cost_0 == cL]
        errorbars(ax, XPOS + off, [gg[gg.D == D].Gamma.values for D in DS], col)
    ax.set_xticks(XPOS, [str(D) for D in DS]); ax.set_xlabel("Follower latency $D$")
    ax.set_ylabel(r"Consumer-surplus loss $\Gamma$"); ax.set_ylim(-0.02, 1.02); ax.set_xlim(-0.45, 3.45)
    ax.set_title("Consumers gain\nfrom latency", loc="left")
    for a, letter in zip(axes, "abc"):
        panel_letter(a, letter, dx=-0.32)
    save(fig, "fig_core.png")


# ---------------------------------------------------------------- Figure 3: impulse responses

def fig_ir(d, Z):
    cad = C.baseline(d)
    T = 16
    tau = np.arange(-2, T)
    fig, axes = plt.subplots(2, 4, figsize=(6.27, 3.6), sharey=True, sharex=True,
                             gridspec_kw=dict(wspace=0.08, hspace=0.3))
    for c, D in enumerate(DS):
        sub = cad[(cad.D == D) & (cad.fixed == 1)]
        pre = sub[["price_0", "price_1"]].values
        for r, dv in enumerate([0, 1]):
            P = C.ir_paths(Z, sub, dv)[:, :T, :]
            rel = 100 * (P - pre[:, None, :]) / pre[:, None, :]
            ax = axes[r, c]
            for i, col in [(0, C_L), (1, C_F)]:
                ax.plot(tau, np.concatenate([[0, 0], rel[:, :, i].mean(0)]), color=col, lw=1.4, marker="o", ms=2.2)
            ax.axhline(0, color="0.6", lw=0.6, ls=":")
            ax.axvline(0, color="0.85", lw=0.6)
            if r == 0:
                ax.set_title(f"$D={D}$ ($n={len(sub)}$)", loc="left")
            if c == 0:
                ax.set_ylabel(("Leader deviates" if dv == 0 else "Follower deviates") + "\nprice vs pre-shock (%)")
    axes[0, 0].text(3, 8, "leader", color=C_L, fontsize=7)
    axes[0, 0].text(3, -24, "follower", color=C_F, fontsize=7)
    axes[0, 0].set_ylim(-28, 12)
    for ax in axes.ravel():
        ax.set_xticks([0, 5, 10, 15])
    fig.supxlabel("Periods after the forced deviation", fontsize=9, y=0.0)
    panel_letter(axes[0, 0], "a", dx=-0.85)
    panel_letter(axes[1, 0], "b", dx=-0.85)
    save(fig, "fig_ir.png")


# ---------------------------------------------------------------- Figure 4: theory versus learning

def fig_theory(d, frontier):
    fr9 = frontier[(frontier.cL == 0.9) & (frontier.grid == 0)]
    sw = C.sweep_summary(d, frontier)
    col = C.effective_discount(sw)
    fig, axes = plt.subplots(1, 3, figsize=(6.27, 2.7), gridspec_kw=dict(wspace=0.5))
    ax = axes[0]
    for D, ls in [(0, "-"), (1, "-"), (4, "-"), (8, "--"), (16, ":")]:
        f = fr9[(fr9.D == D) & (fr9.delta >= 0.3)].sort_values("delta")
        ax.plot(f.delta, f.Delta_bar, color=COLS_D[D], lw=1.4, ls=ls, label=f"$D={D}$")
    ax.legend(loc="lower right", fontsize=7, handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    ax.set_xlim(0.3, 1.0); ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"Discount factor $\delta$"); ax.set_ylabel(r"Maximal sustainable $\bar\Delta$")
    ax.set_title("Equilibrium: latency\nbarely matters", loc="left")

    ax = axes[1]
    for D in DS:
        s = sw[(sw.D == D) & (sw.delta >= 0.4)].sort_values("delta")
        ax.errorbar(s.delta, s.Delta, yerr=[s.Delta - s.Delta_lo, s.Delta_hi - s.Delta], color=COLS_D[D], marker="o",
                    ms=3, lw=1.3, capsize=0, label=f"$D={D}$")
    ax.legend(loc="upper left", fontsize=7, ncol=2, handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)
    ax.set_xlim(0.38, 1.0); ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"Discount factor $\delta$"); ax.set_ylabel(r"Learned profit gain $\Delta$")
    ax.set_title("Learning: latency\nmatters a lot", loc="left")

    ax = axes[2]
    s1 = sw[(sw.D == 1) & (sw.delta >= 0.4)].sort_values("delta")
    ax.plot(s1.delta, s1.Delta, color=COLS_D[1], lw=1.3, marker="o", ms=3, label="$D=1$")
    for D, mk in [(2, "s"), (4, "^")]:
        c_ = col[col.D == D]
        ax.errorbar(c_.delta_eff, c_.learned, yerr=[c_.learned - c_.lo, c_.hi - c_.learned], color=COLS_D[D],
                    marker=mk, ms=3.5, lw=0, elinewidth=1, capsize=0, label=f"$D={D}$")
    ax.set_xlim(0.38, 1.0); ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"Effective discount $\delta^{D}$"); ax.set_ylabel(r"Learned profit gain $\Delta$")
    ax.set_title("Latency acts like\nimpatience (to $D=2$)", loc="left")
    ax.legend(loc="upper left", fontsize=7, handlelength=1.0, borderaxespad=0.1)
    for a, letter in zip(axes, "abc"):
        panel_letter(a, letter, dx=-0.32)
    save(fig, "fig_theory.png")


# ---------------------------------------------------------------- Figure 5: adjustment costs

def fig_phi(d):
    ca = C.core(d, cL=0.9)
    phis = [0, 10, 50]
    xp = np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(6.27, 2.5), gridspec_kw=dict(wspace=0.45))
    for D in DS:
        g = ca[ca.D == D]
        ms = errorbars(axes[0], xp, [g[g.phi == ph].Delta.values for ph in phis], COLS_D[D])
        axes[1].plot(xp, [100 * g[g.phi == ph].fixed.mean() for ph in phis], color=COLS_D[D], marker="o", ms=3.5, lw=1.4)
        axes[0].text(2.12, ms[-1], f"$D={D}$", color=COLS_D[D], fontsize=8, va="center")
    for ax in axes:
        ax.set_xticks(xp, ["0", "10", "50"]); ax.set_xlabel(r"Adjustment-cost intensity $\phi$")
    axes[0].set_xlim(-0.2, 2.6); axes[1].set_xlim(-0.2, 2.2)
    axes[0].set_ylabel(r"Profit gain $\Delta$"); axes[0].set_ylim(0.3, 0.9)
    axes[0].set_title("Frictions cut prices when\ninformation is fresh, not when stale", loc="left")
    axes[1].set_ylabel("Sessions ending at a\nfixed price pair (%)"); axes[1].set_ylim(0, 105)
    axes[1].set_title("Frictions remove price cycles\n(colours as in a)", loc="left")
    for a, letter in zip(axes, "ab"):
        panel_letter(a, letter, dx=-0.22)
    save(fig, "fig_phi.png")


def main():
    style()
    d, _ = C.load()
    Z = C.impulse_responses()
    frontier = pd.read_csv(C.out_path("theory_frontier.csv"))
    fig_core(d)
    fig_ir(d, Z)
    fig_theory(d, frontier)
    fig_phi(d)
    print("figures written to", C.FIGURES)


if __name__ == "__main__":
    main()

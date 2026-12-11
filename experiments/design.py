"""
Experimental design: every learning session reported in the paper.

Each cell is a dict with keys
  block   name of the experimental block (see README)
  market  keyword arguments of model.Market
  m       number of prices on the grid
  nsess   number of independent sessions
  cfg     keyword arguments of model.LearnCfg
  cell    cell id; session s of a cell uses the random seed 1_000_003 * seed_cell + s,
          where seed_cell is the cell id unless stated otherwise

Cell ids: 0-56 main design, 1000-1022 discount-factor sweep, 2000-2028 learner block.
"""
import itertools

# DQN settings: hidden width, Adam learning rate, batch size, train every k periods, target-network
# sync every k updates, replay capacity, training periods, exploration decay, warm-up periods,
# gap for the policy-stability check
DQN_PAR = (32, 5e-4, 32, 2, 500, 50_000, 400_000, 1.5e-5, 2_000, 50_000)


def calv(nL, nF, cL=1.0, cF=1.0, Lam=1.0):
    """Calvano et al. (2020) normalisation: a = 2, a0 = 0, mu = 1/4."""
    n = nL + nF
    return dict(nL=nL, nF=nF, beta=4.0, eta=0.0, b=tuple([8.0] * n),
                cost=tuple([cL] * nL + [cF] * nF), Lam=Lam)


def ecommerce(nL, nF, Lam=50.0):
    """Unnormalised e-commerce calibration with prices in currency units."""
    n = nL + nF
    return dict(nL=nL, nF=nF, beta=0.25, eta=-8.5, b=tuple([0.0] * n),
                cost=tuple([24.0] * nL + [28.0] * nF), Lam=Lam)


def design_main():
    cells = []

    def add(block, mkt, nsess, **cfg):
        cells.append(dict(block=block, market=mkt, m=15, nsess=nsess, cfg=cfg))
    # core factorial: leader cost x latency x adjustment cost
    for cL, D, phi in itertools.product([1.0, 0.9], [0, 1, 2, 4], [0.0, 10.0, 50.0]):
        add("core", calv(1, 1, cL, 1.0), 200, D=D, phi=phi)
    # myopic learners (delta = 0)
    for cL, D in itertools.product([1.0, 0.9], [0, 1, 2, 4]):
        add("myopic", calv(1, 1, cL, 1.0), 100, D=D, delta=0.0)
    # market structure
    for (nL, nF), D in itertools.product([(1, 2), (2, 1), (1, 3)], [0, 1, 4]):
        add("structure", calv(nL, nF, 0.9, 1.0), 100 if nL + nF == 3 else 50, D=D)
    # robustness (duopoly with a leader cost advantage)
    for D in [0, 1]:
        base = calv(1, 1, 0.9, 1.0)
        add("robust_stoch", calv(1, 1, 0.9, 1.0, Lam=50.0), 100, D=D, stochastic=1, max_iter=10_000_000)
        add("robust_alpha005", base, 100, D=D, alpha=0.05)
        add("robust_alpha025", base, 100, D=D, alpha=0.25)
        add("robust_beps1e6", base, 100, D=D, beps=1e-6, max_iter=40_000_000)
        add("robust_beps2e5", base, 100, D=D, beps=2e-5)
        add("robust_delta080", base, 100, D=D, delta=0.80)
        add("robust_ecommerce_1L1F", ecommerce(1, 1), 100, D=D)
        add("robust_ecommerce_1L2F", ecommerce(1, 2), 100, D=D)
    for k, c in enumerate(cells):
        c["cell"] = k
    return cells


def design_sweep():
    cells = []
    base = calv(1, 1, 0.9, 1.0)
    grid = [(D, d) for D, d in itertools.product([0, 1, 2, 4], [0.80, 0.85, 0.90, 0.975])]
    grid += [(1, d) for d in [0.40, 0.50, 0.60, 0.70]]
    grid += [(0, d) for d in [0.50, 0.60, 0.70]]
    for D, d in grid:
        cells.append(dict(block="delta_sweep", market=base, m=15, nsess=100,
                          cfg=dict(D=D, delta=d, max_iter=40_000_000 if d >= 0.975 else 20_000_000)))
    for k, c in enumerate(cells):
        c["cell"] = 1000 + k
    return cells


def design_learners(dqn_par=DQN_PAR):
    cells = []

    def add(block, mkt, nsess, m=15, **cfg):
        cells.append(dict(block=block, market=mkt, m=m, nsess=nsess, cfg=cfg))
    base = calv(1, 1, 0.9, 1.0)
    for lam, D in itertools.product([0.5, 0.9], [0, 1, 2, 4]):
        add(f"qlambda{int(lam * 10):02d}", base, 200, D=D, algo=2, lam=lam)
    for D in [0, 1, 2, 4]:
        add("sarsa", base, 200, D=D, algo=1)
    for mem, D in itertools.product([1, 2], [0, 1, 2, 4]):
        add(f"memory{mem}_m7", base, 200, m=7, D=D, mem=mem)
    for D in [0, 1, 2, 4]:
        add("dqn", base, 100, D=D, algo=3, dqn=tuple(dqn_par))
    for D in [0, 1, 2, 4]:
        add("dqn_myopic", base, 10, D=D, algo=3, delta=0.0, dqn=tuple(dqn_par))
    # the four-firm, D = 4 cell of the structure block, run again with a longer cap and the same seeds
    old = [c for c in design_main() if c["block"] == "structure" and c["market"]["nL"] == 1
           and c["market"]["nF"] == 3 and c["cfg"]["D"] == 4][0]
    cells.append(dict(block="structure_long", market=old["market"], m=15, nsess=old["nsess"],
                      cfg=dict(D=4, max_iter=50_000_000), seed_cell=old["cell"]))
    for k, c in enumerate(cells):
        c["cell"] = 2000 + k
    return cells


def all_cells():
    return design_main() + design_sweep() + design_learners()


def seed(cell, s):
    return 1_000_003 * cell.get("seed_cell", cell["cell"]) + s

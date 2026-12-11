# Who sees whom, and when? Price leadership, information latency and the outcomes of algorithmic pricing

Replication package for the paper by Furkan Oral and Yasin Ulukus.

The package contains the simulation engine (tabular Q-learning, SARSA, Q(λ) and a deep Q-network in a
repeated multinomial-logit price game with leaders, followers and a follower observation latency `D`),
the complete experimental design, the session-level results of every learning session reported in the
paper, and the scripts that turn them into every table, figure and number in the text.

## Requirements

* A C compiler (tested with gcc 13.3 on x86-64 Linux).
* Python 3.10 or later with `numpy`, `scipy`, `pandas` and `matplotlib` (`pip install -r requirements.txt`;
  tested with numpy 2.5, scipy 1.18, pandas 3.0 and matplotlib 3.11).

## Quick start

```bash
make            # build the engine, src/libqlearn.so
make analysis   # tables, figures and text statistics from data/ (under a minute)
make check      # re-simulate two stored sessions of every block and compare them with data/ (a few minutes)
make simulate   # rerun every learning session from scratch (three to four hours with two workers)
```

`make analysis` reads only `data/`, so the tables and figures can be reproduced without running the
simulations. `make simulate` writes new session data, in the same format, to `output/simulations/`;
`DATA_DIR=output/simulations make analysis` builds the tables and figures from them.

## Layout

```
src/            simulation engine
  qlearn.c        learning sessions: Q-learning, SARSA, Q(lambda), memory, limit cycles, deviation tests
  mlp.c           neural-network kernels of the deep Q-network
  model.py        logit demand, static benchmarks (Nash, Stackelberg, joint maximum), price grid,
                  ctypes driver (Market, LearnCfg, run_one)
experiments/
  design.py       the experimental design: every cell, its market, learner settings and number of sessions
  run.py          runs sessions of the design in parallel (resumable)
  calvano_benchmark.py   comparison with Calvano et al. (2020), Appendix B
analysis/
  common.py       loading, outcome measures, bootstrap confidence intervals, shared selections
  theory.py       equilibrium frontier and thresholds of Proposition 1 (Section 4)
  tables.py       all tables
  figures.py      all figures
  statistics.py   every number quoted in the text, compared with the value printed in the paper
  check_reproduction.py  re-simulates stored sessions
data/           session-level results (inputs to the analysis)
output/         everything the analysis scripts produce
```

## Tables, figures and numbers

| Paper | Produced by | Output |
|---|---|---|
| Table 1 (static benchmarks) | `tables.py: tab_benchmarks` | `output/tables/tab_benchmarks.tex` |
| Table 2 (myopic learners) | `tables.py: tab_myopic` | `output/tables/tab_myopic.tex` |
| Table 3 (core design) | `tables.py: tab_core` | `output/tables/tab_core.tex` |
| Table 4 (who gains from latency) | `tables.py: tab_monitoring` | `output/tables/tab_monitoring.tex` |
| Table 5 (market structure) | `tables.py: tab_structure` | `output/tables/tab_structure.tex` |
| Table 6 (robustness) | `tables.py: tab_robust` | `output/tables/tab_robust.tex` |
| Table 7 (other learners) | `tables.py: tab_learners` | `output/tables/tab_learners.tex` |
| Table 8 (discount factor × latency) | `tables.py: tab_sweep` | `output/tables/tab_sweep.tex` |
| Table S1 (adjustment costs) | `tables.py: tab_phi_diag` | `output/tables/tab_phi_diag.tex` |
| Table S2 (other learners, details) | `tables.py: tab_learners` | `output/tables/tab_learners_detail.tex` |
| Figure 2 (core results) | `figures.py: fig_core` | `output/figures/fig_core.png` |
| Figure 3 (impulse responses) | `figures.py: fig_ir` | `output/figures/fig_ir.png` |
| Figure 4 (theory versus learning) | `figures.py: fig_theory` | `output/figures/fig_theory.png` |
| Figure 5 (adjustment costs) | `figures.py: fig_phi` | `output/figures/fig_phi.png` |
| Section 4 thresholds and frontier | `theory.py` | `output/theory_thresholds.csv`, `output/theory_frontier.csv` |
| Numbers in the text | `statistics.py` | `output/text_statistics.csv` |
| Appendix B (Calvano et al. benchmark) | `experiments/calvano_benchmark.py` | printed |

Figure 1, the timing diagram, is drawn in LaTeX.

`statistics.py` recomputes every number quoted in the results section (profit gains, shares,
Mann–Whitney tests, the monitoring game, the adjustment-cost diagnostics and so on) and lists it next to
the value printed in the paper. The intermediate summaries behind the tables are also written to
`output/` (`monitoring.csv`, `learners.csv`, `sweep.csv`, `sweep_effective_discount.csv`,
`phi_diagnostics.csv`, `phi_impulse_responses.csv`).

## Experimental design

All sessions use the price grid of Calvano et al. (2020): `m` equally spaced prices (15 unless stated)
spanning the Nash and joint-profit prices extended by `xi = 0.1` of their distance on each side. The
baseline market has `beta = 4`, `b_i = 8`, `eta = 0`, `c_F = 1`, `Lambda = 1`; learning uses
`alpha = 0.15`, `delta = 0.95`, exploration `exp(-beta_eps t)` with `beta_eps = 4e-6`; a session stops
when greedy policies have not changed for 1e5 periods, or after 2e7 periods.

| Block | Cells | Sessions per cell | Content |
|---|---|---|---|
| `core` | 0–23 | 200 | duopoly; leader cost 1 or 0.9; `D` ∈ {0, 1, 2, 4}; adjustment cost `phi` ∈ {0, 10, 50} |
| `myopic` | 24–31 | 100 | as core with `phi = 0` and `delta = 0` |
| `structure` | 32–40 | 100 / 50 | 1L2F, 2L1F, 1L3F; leader cost 0.9; `D` ∈ {0, 1, 4} |
| `robust_*` | 41–56 | 100 | duopoly with leader cost 0.9, `D` ∈ {0, 1}: Poisson demand, `alpha`, `beta_eps`, `delta = 0.8`, e-commerce calibration (1L1F and 1L2F) |
| `delta_sweep` | 1000–1022 | 100 | duopoly with leader cost 0.9; `delta` from 0.4 to 0.975 crossed with `D` |
| `qlambda05`, `qlambda09` | 2000–2007 | 200 | Watkins's Q(λ), λ = 0.5 and 0.9 |
| `sarsa` | 2008–2011 | 200 | SARSA |
| `memory1_m7`, `memory2_m7` | 2012–2019 | 200 | Q-learning with one or two periods of memory, 7-point grid |
| `dqn` | 2020–2023 | 100 | deep Q-network |
| `dqn_myopic` | 2024–2027 | 10 | deep Q-network with `delta = 0` |
| `structure_long` | 2028 | 50 | the 1L3F, `D = 4` cell (40) rerun with the same seeds and a cap of 5e7 periods |

`experiments/design.py` holds the exact settings of every cell. Session `s` of cell `k` uses the
random seed `1000003 k + s`; `structure_long` reuses the seeds of cell 40. The data hold 14,740 rows:
the 14,690 sessions of the paper plus the 50 longer runs of cell 40, which replace that cell in
Table 5. Some tables pool blocks that share a design: the `delta = 0.8`, `D ≤ 1` cells of the sweep and
the `robust_delta080` block (Tables 6 and 8), and the `phi = 0`, leader-cost-0.9 core cells, which
serve as the `delta = 0.95` column of the sweep and as the Q-learning baseline of Table 7.

## Data

`data/sessions.csv`, one row per session:

| Column | Meaning |
|---|---|
| `cell`, `block`, `seed` | design cell, experimental block, random seed |
| `nL`, `nF`, `m` | number of leaders and followers, number of prices on the grid |
| `D`, `phi`, `stochastic`, `alpha`, `delta`, `beps`, `Lam` | latency, adjustment cost, Poisson demand (0/1), learning rate, discount factor, exploration decay, market size |
| `algo`, `lam`, `mem` | learner (0 Q-learning, 1 SARSA, 2 Q(λ), 3 DQN), trace decay of Q(λ), periods of memory |
| `market` | the market as JSON (keyword arguments of `model.Market`); key into `benchmarks.csv` |
| `converged`, `iters` | stopping rule met (0/1) and periods simulated (DQN: training periods) |
| `cycle` | length of the limit cycle of greedy play (1 = a fixed price profile) |
| `stability` | DQN only: share of states whose greedy action did not change over the last 50,000 periods |
| `price_i`, `profit_i`, `gross_i`, `cost_i` | firm `i`'s average price, profit net of adjustment costs and gross profit over the limit cycle, and its marginal cost (firms `0 … nL-1` are leaders; empty for absent firms) |
| `cs` | consumer surplus (logit log-sum, defined up to an additive constant), averaged over the limit cycle |
| `devgain_leader`, `devgain_follower` | discounted gain of the first leader (first follower) from a one-period deviation to its static best response, over 25 periods of greedy play; negative = unprofitable |

`data/benchmarks.csv`: for every market and grid, the Nash (`nash_*`), Stackelberg (`stackelberg_*`) and
joint-profit (`joint_*`) prices `p{i}`, profits `pi{i}`, their sum `pisum` and consumer surplus `cs`, and
the grid's lowest price, highest price and step.

`data/impulse_responses.npz`: for every core session, key `ir_{cell}_{seed}`, an array of shape
`(2, 25, 2)` with the prices of both firms in the 25 periods after a forced one-period deviation by
the leader (first index 0) or the follower (1). Figure 3 and Table S1 use them.

The outcome measures are computed in `analysis/common.load`: the profit gain
`Delta = (Pi - Pi^N) / (Pi^M - Pi^N)` and the consumer-surplus loss `Gamma = (CS^N - CS) / (CS^N - CS^M)`.
Confidence intervals are percentile bootstrap intervals over sessions (10,000 resamples, seed 20261211).

## Reproducibility

* Every session is deterministic given its seed. `make check` re-simulates a random sample of stored
  sessions; on x86-64 they agree with `data/` to rounding error, whether or not the engine is built
  with `-march=native` (`make ARCH=` builds without it).
* The neural-network kernels in `mlp.c` are compiled with `-ffast-math`, so deep Q-network sessions
  may differ on processors or compilers other than those tested.
* With two worker processes on a 2.3 GHz Xeon, the 4,800 sessions of the core block take about eight
  minutes and `make simulate` takes three to four hours, two thirds of it for the deep Q-network block
  (about 30 seconds per session). `experiments/run.py` appends sessions as they finish and
  skips sessions already in its output, so an interrupted run can be resumed with the same command.
  `--blocks` selects blocks by name or prefix, for example `--blocks core myopic`.

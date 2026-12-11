"""
model.py -- MNL leader-follower price game: demand, static benchmarks
(Bertrand-Nash, Stackelberg, joint-profit maximum), and a ctypes driver
for the C Q-learning engine (libqlearn.so).

Utility of firm i: u_i = b_i - beta * p_i ; outside option utility eta.
Expected demand: q_i = Lam * exp(u_i) / (exp(eta) + sum_j exp(u_j)).
Consumer surplus (logsum): CS = (Lam / beta) * log(exp(eta) + sum_j exp(u_j)).
"""
import ctypes, os, itertools
import numpy as np
from dataclasses import dataclass, field, asdict
from scipy.optimize import minimize_scalar, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = None


def lib():
    global _lib
    if _lib is None:
        path = os.path.join(HERE, "libqlearn.so")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found; build the engine with `make` first")
        _lib = ctypes.CDLL(path)
        D = ctypes.POINTER(ctypes.c_double)
        _lib.run_session.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     D, D, D, D,
                                     ctypes.c_double, ctypes.c_int,
                                     ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                     ctypes.c_long, ctypes.c_long, ctypes.c_uint64,
                                     ctypes.c_int, ctypes.c_long, ctypes.c_int,
                                     D, D, D, D, D, D, D, D]
        _lib.run_session.restype = ctypes.c_int
        _lib.run_session_ext.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                         D, D, D, D,
                                         ctypes.c_double, ctypes.c_int,
                                         ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                         ctypes.c_long, ctypes.c_long, ctypes.c_uint64,
                                         ctypes.c_int, ctypes.c_long, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_double, ctypes.c_int, D,
                                         D, D, D, D, D, D, D, D]
        _lib.run_session_ext.restype = ctypes.c_int
        _lib.mlp_gradcheck.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
        _lib.mlp_gradcheck.restype = ctypes.c_double
    return _lib


@dataclass
class Market:
    nL: int = 1
    nF: int = 1
    beta: float = 0.25
    eta: float = -8.5
    b: tuple = None          # quality intercepts, default zeros
    cost: tuple = None       # unit costs (leaders first)
    Lam: float = 50.0        # expected arrivals per period

    @property
    def n(self):
        return self.nL + self.nF

    def bvec(self):
        return np.zeros(self.n) if self.b is None else np.asarray(self.b, float)

    def cvec(self):
        return np.asarray(self.cost, float)

    # ---------------- demand ----------------
    def shares(self, p):
        p = np.asarray(p, float)
        u = self.bvec() - self.beta * p
        mx = max(u.max(), self.eta)
        e = np.exp(u - mx); e0 = np.exp(self.eta - mx)
        Z = e0 + e.sum()
        return e / Z, e0 / Z

    def demand(self, p):
        s, _ = self.shares(p)
        return self.Lam * s

    def profit(self, p):
        return (np.asarray(p, float) - self.cvec()) * self.demand(p)

    def cs(self, p):
        u = self.bvec() - self.beta * np.asarray(p, float)
        mx = max(u.max(), self.eta)
        return self.Lam / self.beta * (mx + np.log(np.exp(self.eta - mx) + np.exp(u - mx).sum()))

    # ---------------- static benchmarks ----------------
    def best_response(self, i, p):
        """Exact BR of firm i (continuous prices). FOC: p_i - c_i = 1/(beta(1-s_i))."""
        c = self.cvec()[i]
        def negpi(x):
            q = p.copy(); q[i] = x
            return -self.profit(q)[i]
        r = minimize_scalar(negpi, bounds=(c, c + 60 / self.beta), method="bounded",
                            options={"xatol": 1e-10})
        return r.x

    def nash(self, fixed=None, tol=1e-11, it=10000):
        """Bertrand-Nash among all firms not in `fixed` (dict i -> price)."""
        fixed = fixed or {}
        p = self.cvec() + 1.0 / self.beta
        for i, v in fixed.items():
            p[i] = v
        free = [i for i in range(self.n) if i not in fixed]
        for _ in range(it):
            old = p.copy()
            for i in free:
                s, _ = self.shares(p)
                # damped fixed point on the FOC
                p[i] = self.cvec()[i] + 1.0 / (self.beta * (1.0 - s[i]))
            if np.max(np.abs(p - old)) < tol:
                break
        # polish with exact BR
        for _ in range(50):
            old = p.copy()
            for i in free:
                p[i] = self.best_response(i, p)
            if np.max(np.abs(p - old)) < 1e-10:
                break
        return p

    def stackelberg(self):
        """Leaders move first (Nash among leaders), followers play Nash given leader prices."""
        L = list(range(self.nL))
        def follower_eq(pL):
            return self.nash(fixed={i: pL[i] for i in L})
        pL = self.nash()[: self.nL].copy()
        for _ in range(200):
            old = pL.copy()
            for i in L:
                def negpi(x):
                    q = pL.copy(); q[i] = x
                    return -self.profit(follower_eq(q))[i]
                c = self.cvec()[i]
                r = minimize_scalar(negpi, bounds=(c, c + 60 / self.beta), method="bounded",
                                    options={"xatol": 1e-9})
                pL[i] = r.x
            if np.max(np.abs(pL - old)) < 1e-8:
                break
        return follower_eq(pL)

    def joint_max(self):
        """Joint-profit (cartel) maximum."""
        x0 = self.cvec() + 2.0 / self.beta
        r = minimize(lambda p: -self.profit(p).sum(), x0, method="Nelder-Mead",
                     options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000})
        r = minimize(lambda p: -self.profit(p).sum(), r.x, method="BFGS")
        return r.x

    def benchmarks(self):
        out = {}
        for name, f in [("nash", self.nash), ("stackelberg", self.stackelberg), ("joint", self.joint_max)]:
            p = f()
            out[name] = dict(p=p, profit=self.profit(p), cs=self.cs(p), q=self.demand(p))
        return out

    # ---------------- price grid and tables ----------------
    def grid(self, m=15, xi=0.1, bm=None):
        bm = bm or self.benchmarks()
        lo = bm["nash"]["p"].min(); hi = bm["joint"]["p"].max()
        return np.linspace(lo - xi * (hi - lo), hi + xi * (hi - lo), m)

    def tables(self, prices):
        m, n = len(prices), self.n
        S = m ** n
        qtab = np.zeros((S, n)); cstab = np.zeros(S)
        for j in range(S):
            x, a = j, []
            for i in range(n):
                a.append(x % m); x //= m
            p = prices[a]
            qtab[j] = self.demand(p)
            cstab[j] = self.cs(p)
        return np.ascontiguousarray(qtab.ravel()), cstab


@dataclass
class LearnCfg:
    D: int = 1               # follower latency (0 = sequential/Stackelberg timing)
    phi: float = 0.0         # Rotemberg adjustment cost
    stochastic: int = 0
    alpha: float = 0.15
    delta: float = 0.95
    beps: float = 4e-6
    max_iter: int = 20_000_000
    conv_window: int = 100_000
    irT: int = 25
    trace_every: int = 20_000
    ntrace: int = 200
    # learning algorithm and memory
    algo: int = 0            # 0 Q-learning, 1 SARSA, 2 Watkins Q(lambda), 3 DQN
    lam: float = 0.0         # trace decay for algo 2
    mem: int = 1             # periods of memory in the state (tabular algorithms)
    dqn: tuple = ()          # DQN settings, see qlearn.c (algo 3)


def run_one(market: Market, prices: np.ndarray, tabs, cfg: LearnCfg, seed: int):
    n, m = market.n, len(prices)
    qtab, cstab = tabs
    P = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    prices = np.ascontiguousarray(prices, float)
    cost = np.ascontiguousarray(market.cvec(), float)
    op = np.zeros(n); oprof = np.zeros(n); og = np.zeros(n); ocs = np.zeros(1)
    misc = np.zeros(4); ir = np.zeros(2 * cfg.irT * n); dg = np.zeros(2)
    tr = np.zeros(cfg.ntrace * n)
    if cfg.algo == 0 and cfg.mem == 1:
        rc = lib().run_session(n, market.nL, m, cfg.D, P(prices), P(cost), P(qtab), P(cstab),
                               cfg.phi, cfg.stochastic, cfg.alpha, cfg.delta, cfg.beps,
                               cfg.max_iter, cfg.conv_window, ctypes.c_uint64(seed),
                               cfg.irT, cfg.trace_every, cfg.ntrace,
                               P(op), P(oprof), P(og), P(ocs), P(misc), P(ir), P(dg), P(tr))
    else:
        dq = np.ascontiguousarray(cfg.dqn if cfg.dqn else [0.0] * 10, float)
        rc = lib().run_session_ext(n, market.nL, m, cfg.D, P(prices), P(cost), P(qtab), P(cstab),
                                   cfg.phi, cfg.stochastic, cfg.alpha, cfg.delta, cfg.beps,
                                   cfg.max_iter, cfg.conv_window, ctypes.c_uint64(seed),
                                   cfg.irT, cfg.trace_every, cfg.ntrace,
                                   cfg.algo, cfg.lam, cfg.mem, P(dq),
                                   P(op), P(oprof), P(og), P(ocs), P(misc), P(ir), P(dg), P(tr))
    if rc != 0:
        raise RuntimeError(f"run_session failed rc={rc}")
    return dict(price=op, profit=oprof, gross=og, cs=float(ocs[0]), iters=int(misc[0]),
                converged=int(misc[1]), cycle=int(misc[2]), stability=float(misc[3]),
                ir=ir.reshape(2, cfg.irT, n), devgain=dg, trace=tr.reshape(cfg.ntrace, n))

/*
 * qlearn.c -- Independent tabular Q-learning in a repeated multinomial-logit
 * price game with leaders and followers and a follower observation latency D.
 *
 *   D = 0 : sequential (Stackelberg) timing. Leaders post p_L,t first; followers
 *           observe p_L,t before posting p_F,t.
 *   D = 1 : simultaneous (Bertrand) timing. Everyone observes p_{t-1}.
 *   D >= 2: followers observe leader prices with delay D (p_L,t-D); everything
 *           else as in D = 1.
 *
 * Leader state  : (a_{t-1,1..n})                         -> m^n states
 * Follower state: (a_{t-D,leaders}, a_{t-1,followers})    -> m^n states
 * (for D = 0 the leader block is the current leader action a_{t,leaders})
 *
 * Payoff of firm i in period t (expected or Poisson-realised demand):
 *   r_i = (p_i - c_i) q_i  -  (phi/2) ((p_i - p_i,t-1)/p_i,t-1)^2 * p_i q_i
 * (Rotemberg adjustment cost, revenue-weighted).
 *
 * The Q-update of period t is performed at t+1, once every agent's next state
 * is known (needed for D = 0, where the follower's next state contains p_L,t+1).
 *
 * run_session_ext offers further learners (run_session is the Q-learning entry point):
 *   algo 0  Q-learning (one-step, as above)
 *   algo 1  SARSA (one-step, on-policy target r + delta Q(s', a'))
 *   algo 2  Watkins's Q(lambda) with replacing eligibility traces
 *   algo 3  DQN: a small neural network per firm (replay buffer, target network,
 *           Adam, Huber loss), trained for a fixed number of periods; its greedy
 *           policy on the price grid is then evaluated exactly like a Q-table.
 *   mem     number of past periods in the state (1 or 2; tabular algorithms only).
 *           Leader: actions of all firms at lags 1..mem. Follower: leader actions at
 *           lags D..D+mem-1 (lag 0 = current period), follower actions at lags 1..mem.
 *
 * Build (see the Makefile):
 *   gcc -O3 -march=native -fPIC -c qlearn.c
 *   gcc -O3 -march=native -ffast-math -fPIC -c mlp.c     (DQN kernels only)
 *   gcc -shared -o libqlearn.so qlearn.o mlp.o -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXN 6
#define MAXH 16
#define MAXCYC 4096
#define MAXMEM 3
#define KTRACE 256

/* ---------------- RNG: splitmix64 + xoshiro256** ---------------- */
typedef struct { uint64_t s[4]; } rng_t;
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_next(rng_t *r) {
    uint64_t *s = r->s;
    const uint64_t result = rotl(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl(s[3], 45);
    return result;
}
static inline double rng_unif(rng_t *r) { return (rng_next(r) >> 11) * 0x1.0p-53; }
static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
}
static int rng_poisson(rng_t *r, double mu) {
    /* inversion by multiplication; fine for mu <= ~200 */
    if (mu <= 0) return 0;
    if (mu > 200) { /* normal approximation for very large means */
        double u1 = rng_unif(r), u2 = rng_unif(r);
        double z = sqrt(-2 * log(u1 + 1e-300)) * cos(2 * M_PI * u2);
        int k = (int)floor(mu + sqrt(mu) * z + 0.5);
        return k < 0 ? 0 : k;
    }
    double L = exp(-mu), p = 1.0; int k = 0;
    do { k++; p *= rng_unif(r); } while (p > L);
    return k - 1;
}

/* ---------------- helpers ---------------- */
typedef struct {
    int n, nL, m, D, H, mem;
    long S;                    /* number of states, m^(n*mem) */
    long J;                    /* number of joint actions, m^n */
    long pw[MAXN * MAXMEM];    /* m^i */
} game_t;

static inline int argmax_row(const double *row, int m) {
    int best = 0; double bv = row[0];
    for (int a = 1; a < m; a++) if (row[a] > bv) { bv = row[a]; best = a; }
    return best;
}
static inline double max_row(const double *row, int m) {
    double bv = row[0];
    for (int a = 1; a < m; a++) if (row[a] > bv) bv = row[a];
    return bv;
}

/* hist[k*n + i] = action of firm i at time t-1-k (k = 0 is the most recent) */
static inline long enc_leader(const game_t *g, const int *hist) {
    long s = 0; int d = 0;
    for (int l = 0; l < g->mem; l++)
        for (int i = 0; i < g->n; i++) s += hist[l * g->n + i] * g->pw[d++];
    return s;
}
static inline long enc_follower(const game_t *g, const int *hist, const int *curL) {
    long s = 0; int d = 0;
    for (int l = 0; l < g->mem; l++)
        for (int i = 0; i < g->n; i++) {
            int a;
            if (i < g->nL) { int lag = g->D + l; a = (lag == 0) ? curL[i] : hist[(lag - 1) * g->n + i]; }
            else a = hist[l * g->n + i];
            s += a * g->pw[d++];
        }
    return s;
}
static inline void push_hist(const game_t *g, int *hist, const int *a) {
    memmove(hist + g->n, hist, sizeof(int) * g->n * (g->H - 1));
    memcpy(hist, a, sizeof(int) * g->n);
}
static inline long joint_index(const game_t *g, const int *a) {
    long s = 0;
    for (int i = 0; i < g->n; i++) s += a[i] * g->pw[i];
    return s;
}

/* expected payoff of firm i given joint action a and own previous action aprev */
static inline double payoff(const game_t *g, int i, const int *a, int aprev,
                            const double *prices, const double *cost, const double *qtab,
                            double phi) {
    long j = joint_index(g, a);
    double p = prices[a[i]], q = qtab[j * g->n + i];
    double r = (p - cost[i]) * q;
    if (phi > 0) {
        double pp = prices[aprev];
        double d = (p - pp) / pp;
        r -= 0.5 * phi * d * d * p * q;
    }
    return r;
}

/* greedy joint action given history (no exploration) */
static void greedy_step(const game_t *g, const double *Q, const int *hist, int *a) {
    long SM = g->S * g->m;
    for (int i = 0; i < g->nL; i++) {
        long s = enc_leader(g, hist);
        a[i] = argmax_row(Q + i * SM + s * g->m, g->m);
    }
    for (int i = g->nL; i < g->n; i++) {
        long s = enc_follower(g, hist, a);
        a[i] = argmax_row(Q + i * SM + s * g->m, g->m);
    }
}

/* static best response of firm k to the others' actions in a (expected profit, no AC) */
static int static_br(const game_t *g, int k, const int *a, const double *prices,
                     const double *cost, const double *qtab) {
    int tmp[MAXN]; memcpy(tmp, a, sizeof(int) * g->n);
    int best = 0; double bv = -1e300;
    for (int x = 0; x < g->m; x++) {
        tmp[k] = x;
        long j = joint_index(g, tmp);
        double v = (prices[x] - cost[k]) * qtab[j * g->n + k];
        if (v > bv) { bv = v; best = x; }
    }
    return best;
}

/* ======================= DQN (algo 3) ======================= */
typedef struct {
    int din, h, dout; long P;
    long oW1, ob1, oW2, ob2, oW3, ob3;
} mlp_t;
static void mlp_init_layout(mlp_t *M, int din, int h, int dout) {
    M->din = din; M->h = h; M->dout = dout;
    M->oW1 = 0; M->ob1 = M->oW1 + (long)h * din; M->oW2 = M->ob1 + h;
    M->ob2 = M->oW2 + (long)h * h; M->oW3 = M->ob2 + h; M->ob3 = M->oW3 + (long)dout * h;
    M->P = M->ob3 + dout;
}
static double rng_normal(rng_t *r) {
    double u1 = rng_unif(r), u2 = rng_unif(r);
    return sqrt(-2 * log(u1 + 1e-300)) * cos(2 * M_PI * u2);
}
static void mlp_init_params(const mlp_t *M, double *th, rng_t *R) {
    for (long k = 0; k < M->P; k++) th[k] = 0.0;
    double s1 = sqrt(2.0 / M->din), s2 = sqrt(2.0 / M->h), s3 = sqrt(1.0 / M->h);
    for (long k = 0; k < (long)M->h * M->din; k++) th[M->oW1 + k] = s1 * rng_normal(R);
    for (long k = 0; k < (long)M->h * M->h; k++) th[M->oW2 + k] = s2 * rng_normal(R);
    for (long k = 0; k < (long)M->dout * M->h; k++) th[M->oW3 + k] = s3 * rng_normal(R);
}
/* dense-layer kernels, defined in mlp.c */
void mlp_forward(const mlp_t *M, const double *th, const double *x, double *z1, double *a1,
                 double *z2, double *a2, double *out);
double mlp_backward(const mlp_t *M, const double *th, const double *x, const double *z1, const double *a1,
                    const double *z2, const double *a2, int a, double err, double *gr);
/* Huber loss value, for the gradient check */
static double huber(double e) { double a = fabs(e); return a <= 1.0 ? 0.5 * e * e : a - 0.5; }

/* exposed for testing: max relative error between analytic and numerical gradients */
double mlp_gradcheck(int din, int h, int dout, uint64_t seed) {
    mlp_t M; mlp_init_layout(&M, din, h, dout);
    rng_t R; rng_seed(&R, seed);
    double *th = malloc(sizeof(double) * M.P), *gr = calloc(M.P, sizeof(double));
    mlp_init_params(&M, th, &R);
    for (long k = 0; k < M.P; k++) th[k] += 0.1 * rng_normal(&R);
    double x[64], z1[256], a1[256], z2[256], a2[256], out[64];
    for (int k = 0; k < din; k++) x[k] = 2 * rng_unif(&R) - 1;
    int a = dout / 2; double y = 0.3;
    mlp_forward(&M, th, x, z1, a1, z2, a2, out);
    mlp_backward(&M, th, x, z1, a1, z2, a2, a, out[a] - y, gr);
    double worst = 0, eps = 1e-6;
    for (long k = 0; k < M.P; k++) {
        double keep = th[k];
        th[k] = keep + eps; mlp_forward(&M, th, x, z1, a1, z2, a2, out); double lp = huber(out[a] - y);
        th[k] = keep - eps; mlp_forward(&M, th, x, z1, a1, z2, a2, out); double lm = huber(out[a] - y);
        th[k] = keep;
        double num = (lp - lm) / (2 * eps), an = gr[k];
        double rel = fabs(num - an) / fmax(1e-8, fabs(num) + fabs(an));
        if (fabs(num - an) > 1e-7 && rel > worst) worst = rel;
    }
    free(th); free(gr);
    return worst;
}

/*
 * dqn_par: [0] hidden width, [1] learning rate (Adam), [2] batch size, [3] train every k periods,
 *          [4] target-network sync every k updates, [5] replay capacity, [6] training periods T,
 *          [7] exploration decay beta (eps_t = exp(-beta t)), [8] warm-up periods,
 *          [9] gap for the policy-stability check
 * Fills Q (greedy-value table on the price grid) and hist (final history);
 * misc_iter = periods run; misc_stab = share of states whose greedy action is unchanged over the gap.
 */
static int dqn_train(const game_t *g, const double *prices, const double *cost, const double *qtab,
                     double phi, int stochastic, double delta, const double *par, rng_t *R,
                     double *Q, int *hist, double *out_trace, long trace_every, int ntrace,
                     double *misc_iter, double *misc_stab) {
    int n = g->n, nL = g->nL, m = g->m;
    int H1 = (int)par[0]; double lr = par[1]; int B = (int)par[2]; int tf = (int)par[3];
    int tsync = (int)par[4]; long cap = (long)par[5]; long T = (long)par[6]; double beta = par[7];
    long warm = (long)par[8]; long gap = (long)par[9];
    if (H1 > 256 || n * g->mem > 64) return -3;
    int din = n * g->mem;
    mlp_t M; mlp_init_layout(&M, din, H1, m);
    long P = M.P, S = g->S, SM = S * m;
    /* feature table: price index scaled to [-1, 1] for every digit of the state */
    double *feat = malloc(sizeof(double) * S * din);
    for (long s = 0; s < S; s++) { long x = s; for (int k = 0; k < din; k++) { feat[s * din + k] = 2.0 * (x % m) / (m - 1) - 1.0; x /= m; } }
    double *th = malloc(sizeof(double) * P * n), *thT = malloc(sizeof(double) * P * n);
    double *gr = malloc(sizeof(double) * P), *am = calloc(P * n, sizeof(double)), *av = calloc(P * n, sizeof(double));
    long *adam_t = calloc(n, sizeof(long)); long *nupd = calloc(n, sizeof(long));
    for (int i = 0; i < n; i++) { mlp_init_params(&M, th + i * P, R); memcpy(thT + i * P, th + i * P, sizeof(double) * P); }
    int *rs = malloc(sizeof(int) * cap * n), *ra = malloc(sizeof(int) * cap * n), *rs2 = malloc(sizeof(int) * cap * n);
    double *rr = malloc(sizeof(double) * cap * n);
    long rcount = 0, rpos = 0;
    int *pol_snap = malloc(sizeof(int) * S * n);
    double z1[256], a1[256], z2[256], a2[256], out[64], outT[64];
    long sprev[MAXN]; int aprev[MAXN]; double rprev[MAXN]; long s[MAXN]; int a[MAXN];
    double trace_acc[MAXN] = {0}; long trace_cnt = 0; int trace_k = 0;
    for (int k = 0; k < ntrace * n; k++) out_trace[k] = NAN;
    long t;
    for (t = 0; t < T; t++) {
        double eps = exp(-beta * (double)t);
        for (int i = 0; i < n; i++) {
            s[i] = (i < nL) ? enc_leader(g, hist) : enc_follower(g, hist, a);
            if (rng_unif(R) < eps) a[i] = (int)(rng_unif(R) * m);
            else { mlp_forward(&M, th + i * P, feat + s[i] * din, z1, a1, z2, a2, out); a[i] = argmax_row(out, m); }
        }
        if (t > 0) {
            for (int i = 0; i < n; i++) {
                long k = i * cap + rpos;
                rs[k] = (int)sprev[i]; ra[k] = aprev[i]; rr[k] = rprev[i]; rs2[k] = (int)s[i];
            }
            rpos = (rpos + 1) % cap; if (rcount < cap) rcount++;
            if (t >= warm && (t % tf) == 0) {
                for (int i = 0; i < n; i++) {
                    double *thi = th + i * P, *thTi = thT + i * P;
                    memset(gr, 0, sizeof(double) * P);
                    for (int b = 0; b < B; b++) {
                        long k = i * cap + (long)(rng_unif(R) * rcount);
                        mlp_forward(&M, thTi, feat + (long)rs2[k] * din, z1, a1, z2, a2, outT);
                        double y = rr[k] + delta * max_row(outT, m);
                        const double *x = feat + (long)rs[k] * din;
                        mlp_forward(&M, thi, x, z1, a1, z2, a2, out);
                        mlp_backward(&M, thi, x, z1, a1, z2, a2, ra[k], out[ra[k]] - y, gr);
                    }
                    /* Adam */
                    adam_t[i]++;
                    double b1 = 0.9, b2 = 0.999, c1 = 1 - pow(b1, adam_t[i]), c2 = 1 - pow(b2, adam_t[i]);
                    double *mi = am + i * P, *vi = av + i * P;
                    for (long p = 0; p < P; p++) {
                        double gp = gr[p] / B;
                        mi[p] = b1 * mi[p] + (1 - b1) * gp; vi[p] = b2 * vi[p] + (1 - b2) * gp * gp;
                        thi[p] -= lr * (mi[p] / c1) / (sqrt(vi[p] / c2) + 1e-8);
                    }
                    if (++nupd[i] % tsync == 0) memcpy(thTi, thi, sizeof(double) * P);
                }
            }
        }
        long j = joint_index(g, a);
        for (int i = 0; i < n; i++) {
            double p = prices[a[i]];
            double q = stochastic ? (double)rng_poisson(R, qtab[j * n + i]) : qtab[j * n + i];
            double r = (p - cost[i]) * q;
            if (phi > 0) { double pp = prices[hist[i]]; double d = (p - pp) / pp; r -= 0.5 * phi * d * d * p * q; }
            rprev[i] = r; sprev[i] = s[i]; aprev[i] = a[i];
        }
        if (trace_every > 0 && trace_k < ntrace) {
            for (int i = 0; i < n; i++) trace_acc[i] += a[i];
            if (++trace_cnt == trace_every) {
                for (int i = 0; i < n; i++) { out_trace[trace_k * n + i] = trace_acc[i] / trace_cnt; trace_acc[i] = 0; }
                trace_cnt = 0; trace_k++;
            }
        }
        if (t == T - gap) {
            for (int i = 0; i < n; i++) for (long ss = 0; ss < S; ss++) {
                mlp_forward(&M, th + i * P, feat + ss * din, z1, a1, z2, a2, out); pol_snap[i * S + ss] = argmax_row(out, m);
            }
        }
        push_hist(g, hist, a);
    }
    long same = 0;
    for (int i = 0; i < n; i++) for (long ss = 0; ss < S; ss++) {
        mlp_forward(&M, th + i * P, feat + ss * din, z1, a1, z2, a2, out);
        for (int x = 0; x < m; x++) Q[i * SM + ss * m + x] = out[x];
        if (argmax_row(out, m) == pol_snap[i * S + ss]) same++;
    }
    *misc_iter = (double)t; *misc_stab = (double)same / (double)(S * n);
    free(feat); free(th); free(thT); free(gr); free(am); free(av); free(adam_t); free(nupd);
    free(rs); free(ra); free(rs2); free(rr); free(pol_snap);
    return 0;
}

/*
 * Run one learning session.
 *  qtab : expected demand per firm for every joint action, size m^n * n
 *  cstab: expected consumer surplus for every joint action, size m^n
 * Outputs (all pre-allocated by caller):
 *  out_price[n], out_profit[n] (net of AC), out_gross[n], out_cs[1]
 *  out_misc[4] = {iterations, converged(0/1), cycle_length, policy-stability share (DQN only)}
 *  out_ir[2 * irT * n] prices along impulse responses (dev. by firm 0 / by firm nL)
 *  out_devgain[2] discounted (delta) profit of deviator along IR path minus no-deviation path
 *  out_trace[ntrace * n] average price indices in consecutive blocks of trace_every periods
 */
int run_session_ext(int n, int nL, int m, int D,
                    const double *prices, const double *cost,
                    const double *qtab, const double *cstab,
                    double phi, int stochastic,
                    double alpha, double delta, double beps,
                    long max_iter, long conv_window, uint64_t seed,
                    int irT, long trace_every, int ntrace,
                    int algo, double lambda, int mem, const double *dqn_par,
                    double *out_price, double *out_profit, double *out_gross,
                    double *out_cs, double *out_misc, double *out_ir, double *out_devgain,
                    double *out_trace)
{
    if (mem < 1 || mem > MAXMEM || n > MAXN) return -1;
    game_t g; g.n = n; g.nL = nL; g.m = m; g.D = D; g.mem = mem;
    int Hs = (D + mem - 1 > mem) ? D + mem - 1 : mem;   /* action vectors that determine the next states */
    g.H = Hs + 1;
    if (g.H > MAXH) return -1;
    g.pw[0] = 1; for (int i = 1; i < n * mem; i++) g.pw[i] = g.pw[i - 1] * m;
    g.S = g.pw[n * mem - 1] * m;
    g.J = 1; for (int i = 0; i < n; i++) g.J *= m;
    long SM = g.S * m;
    double *Q = (double *)malloc(sizeof(double) * SM * n);
    if (!Q) return -2;
    rng_t R; rng_seed(&R, seed);
    for (int k = 0; k < 4; k++) out_misc[k] = 0;

    int hist[MAXH * MAXN];
    int converged = 0;
    long t = 0;

    if (algo != 3) {
    /* Q initialisation: discounted payoff against uniformly random rivals */
    {
        double *avg = (double *)calloc((size_t)n * m, sizeof(double));
        int a[MAXN];
        for (long j = 0; j < g.J; j++) {
            long x = j;
            for (int i = 0; i < n; i++) { a[i] = x % m; x /= m; }
            for (int i = 0; i < n; i++)
                avg[i * m + a[i]] += (prices[a[i]] - cost[i]) * qtab[j * n + i];
        }
        double denom = (double)(g.J / m) * (1.0 - delta);
        for (int i = 0; i < n; i++)
            for (long s = 0; s < g.S; s++)
                for (int x = 0; x < m; x++)
                    Q[i * SM + s * m + x] = avg[i * m + x] / denom;
        free(avg);
    }

    for (int k = 0; k < g.H * n; k++) hist[k] = (int)(rng_unif(&R) * m);

    long sprev[MAXN]; int aprev[MAXN]; double rprev[MAXN];
    int a[MAXN]; long s[MAXN];
    long stable = 0;
    double trace_acc[MAXN] = {0}; long trace_cnt = 0; int trace_k = 0;
    for (int k = 0; k < ntrace * n; k++) out_trace[k] = NAN;
    /* eligibility traces (algo 2) */
    static long es[MAXN][KTRACE]; static int ea[MAXN][KTRACE]; static double ev[MAXN][KTRACE];
    int ne[MAXN] = {0};
    double decay = delta * lambda, cut = 0.01;

    for (t = 0; t < max_iter; t++) {
        double eps = exp(-beps * (double)t);
        /* leaders */
        for (int i = 0; i < nL; i++) {
            s[i] = enc_leader(&g, hist);
            if (rng_unif(&R) < eps) a[i] = (int)(rng_unif(&R) * m);
            else a[i] = argmax_row(Q + i * SM + s[i] * m, m);
        }
        /* followers */
        for (int i = nL; i < n; i++) {
            s[i] = enc_follower(&g, hist, a);
            if (rng_unif(&R) < eps) a[i] = (int)(rng_unif(&R) * m);
            else a[i] = argmax_row(Q + i * SM + s[i] * m, m);
        }
        /* delayed update for period t-1 */
        if (t > 0) {
            int changed = 0;
            for (int i = 0; i < n; i++) {
                double *rowS = Q + i * SM + s[i] * m;
                if (algo == 0 || algo == 1) {
                    double *row = Q + i * SM + sprev[i] * m;
                    int before = argmax_row(row, m);
                    double target = rprev[i] + delta * (algo == 0 ? max_row(rowS, m) : rowS[a[i]]);
                    row[aprev[i]] = (1.0 - alpha) * row[aprev[i]] + alpha * target;
                    if (argmax_row(row, m) != before) changed = 1;
                } else { /* Watkins's Q(lambda), replacing traces */
                    int astar = argmax_row(rowS, m);
                    double qstar = rowS[astar];
                    int greedy_next = (rowS[a[i]] == qstar);
                    double err = rprev[i] + delta * qstar - Q[i * SM + sprev[i] * m + aprev[i]];
                    /* insert (sprev, aprev) with trace 1 at the front, dropping an older copy */
                    int keep = 0;
                    for (int k = 0; k < ne[i]; k++)
                        if (!(es[i][k] == sprev[i] && ea[i][k] == aprev[i])) {
                            es[i][keep] = es[i][k]; ea[i][keep] = ea[i][k]; ev[i][keep] = ev[i][k]; keep++;
                        }
                    if (keep == KTRACE) keep--;
                    memmove(&es[i][1], &es[i][0], sizeof(long) * keep);
                    memmove(&ea[i][1], &ea[i][0], sizeof(int) * keep);
                    memmove(&ev[i][1], &ev[i][0], sizeof(double) * keep);
                    es[i][0] = sprev[i]; ea[i][0] = aprev[i]; ev[i][0] = 1.0; ne[i] = keep + 1;
                    for (int k = 0; k < ne[i]; k++) {
                        double *row = Q + i * SM + es[i][k] * m;
                        int before = argmax_row(row, m);
                        row[ea[i][k]] += alpha * err * ev[i][k];
                        if (argmax_row(row, m) != before) changed = 1;
                    }
                    if (greedy_next) {
                        int keep2 = 0;
                        for (int k = 0; k < ne[i]; k++) {
                            double v = ev[i][k] * decay;
                            if (v >= cut) { es[i][keep2] = es[i][k]; ea[i][keep2] = ea[i][k]; ev[i][keep2] = v; keep2++; }
                        }
                        ne[i] = keep2;
                    } else ne[i] = 0;
                }
            }
            if (changed) stable = 0; else stable++;
            if (stable >= conv_window) { converged = 1; break; }
        }
        /* payoffs */
        long j = joint_index(&g, a);
        for (int i = 0; i < n; i++) {
            double p = prices[a[i]];
            double q;
            if (stochastic) q = (double)rng_poisson(&R, qtab[j * n + i]);
            else q = qtab[j * n + i];
            double r = (p - cost[i]) * q;
            if (phi > 0) {
                double pp = prices[hist[i]];
                double d = (p - pp) / pp;
                r -= 0.5 * phi * d * d * p * q;
            }
            rprev[i] = r; sprev[i] = s[i]; aprev[i] = a[i];
        }
        /* trace */
        if (trace_every > 0 && trace_k < ntrace) {
            for (int i = 0; i < n; i++) trace_acc[i] += a[i];
            trace_cnt++;
            if (trace_cnt == trace_every) {
                for (int i = 0; i < n; i++) { out_trace[trace_k * n + i] = trace_acc[i] / trace_cnt; trace_acc[i] = 0; }
                trace_cnt = 0; trace_k++;
            }
        }
        push_hist(&g, hist, a);
    }
    out_misc[0] = (double)t; out_misc[1] = converged;
    } else {
        if (mem != 1 || !dqn_par) { free(Q); return -4; }
        for (int k = 0; k < g.H * n; k++) hist[k] = (int)(rng_unif(&R) * m);
        double it = 0, stab = 0;
        int rc = dqn_train(&g, prices, cost, qtab, phi, stochastic, delta, dqn_par, &R, Q, hist,
                           out_trace, trace_every, ntrace, &it, &stab);
        if (rc != 0) { free(Q); return rc; }
        out_misc[0] = it; out_misc[1] = (stab == 1.0); out_misc[3] = stab;
    }
    /* ---------- limit path under greedy play: find the cycle ---------- */
    static int path[MAXCYC + 1][MAXN];
    static int win[MAXCYC + 1][MAXH * MAXN];
    int h2[MAXH * MAXN]; memcpy(h2, hist, sizeof(int) * g.H * n);
    int start = -1, len = 0, k;
    memcpy(win[0], h2, sizeof(int) * Hs * n);
    for (k = 0; k < MAXCYC; k++) {
        greedy_step(&g, Q, h2, path[k]);
        push_hist(&g, h2, path[k]);
        memcpy(win[k + 1], h2, sizeof(int) * Hs * n);
        for (int l = 0; l <= k; l++) {
            if (memcmp(win[l], win[k + 1], sizeof(int) * Hs * n) == 0) { start = l; len = k + 1 - l; break; }
        }
        if (start >= 0) break;
    }
    if (start < 0) { start = 0; len = k; }
    out_misc[2] = len;
    for (int i = 0; i < n; i++) { out_price[i] = 0; out_profit[i] = 0; out_gross[i] = 0; }
    out_cs[0] = 0;
    /* path[start .. start+len-1] is the cycle; previous action for path[start] is the
       most recent action in win[start] */
    for (int c = 0; c < len; c++) {
        int *ac = path[start + c];
        const int *prevv = win[start + c];   /* most recent vector of the window = previous action */
        long jj = joint_index(&g, ac);
        for (int i = 0; i < n; i++) {
            out_price[i] += prices[ac[i]];
            out_gross[i] += (prices[ac[i]] - cost[i]) * qtab[jj * n + i];
            out_profit[i] += payoff(&g, i, ac, prevv[i], prices, cost, qtab, phi);
        }
        out_cs[0] += cstab[jj];
    }
    for (int i = 0; i < n; i++) { out_price[i] /= len; out_profit[i] /= len; out_gross[i] /= len; }
    out_cs[0] /= len;

    /* ---------- impulse responses ---------- */
    /* start from the cycle state win[start]; history buffer must hold H vectors:
       rebuild from path (window holds Hs >= H-1 most recent vectors) */
    for (int dv = 0; dv < 2; dv++) {
        int dev = (dv == 0) ? 0 : nL;
        if (dev >= n) { for (int q = 0; q < irT * n; q++) out_ir[dv * irT * n + q] = NAN; out_devgain[dv] = NAN; continue; }
        int hA[MAXH * MAXN], hB[MAXH * MAXN];
        memset(hA, 0, sizeof(hA));
        memcpy(hA, win[start], sizeof(int) * Hs * n);
        if (g.H > Hs) memcpy(hA + Hs * n, hA + (Hs - 1) * n, sizeof(int) * n); /* oldest slot is never read */
        memcpy(hB, hA, sizeof(hA));
        double vdev = 0, vbase = 0, disc = 1.0;
        for (int tau = 0; tau < irT; tau++) {
            int aa[MAXN], ab[MAXN];
            /* deviation path */
            if (tau == 0) {
                /* undeviated choices first, then replace deviator by static BR to them */
                int und[MAXN]; greedy_step(&g, Q, hA, und);
                memcpy(aa, und, sizeof(int) * n);
                aa[dev] = static_br(&g, dev, und, prices, cost, qtab);
                /* followers in sequential timing react within the period to a leader deviation */
                if (D == 0 && dev < nL) {
                    for (int i = nL; i < n; i++) {
                        long sf = enc_follower(&g, hA, aa);
                        aa[i] = argmax_row(Q + i * SM + sf * m, m);
                    }
                }
            } else {
                greedy_step(&g, Q, hA, aa);
            }
            greedy_step(&g, Q, hB, ab);
            vdev += disc * payoff(&g, dev, aa, hA[dev], prices, cost, qtab, phi);
            vbase += disc * payoff(&g, dev, ab, hB[dev], prices, cost, qtab, phi);
            disc *= delta;
            for (int i = 0; i < n; i++) out_ir[dv * irT * n + tau * n + i] = prices[aa[i]];
            push_hist(&g, hA, aa); push_hist(&g, hB, ab);
        }
        out_devgain[dv] = vdev - vbase;
    }
    free(Q);
    return 0;
}

/* entry point for one-step Q-learning with one period of memory */
int run_session(int n, int nL, int m, int D,
                const double *prices, const double *cost,
                const double *qtab, const double *cstab,
                double phi, int stochastic,
                double alpha, double delta, double beps,
                long max_iter, long conv_window, uint64_t seed,
                int irT, long trace_every, int ntrace,
                double *out_price, double *out_profit, double *out_gross,
                double *out_cs, double *out_misc, double *out_ir, double *out_devgain,
                double *out_trace)
{
    return run_session_ext(n, nL, m, D, prices, cost, qtab, cstab, phi, stochastic, alpha, delta, beps,
                           max_iter, conv_window, seed, irT, trace_every, ntrace, 0, 0.0, 1, NULL,
                           out_price, out_profit, out_gross, out_cs, out_misc, out_ir, out_devgain, out_trace);
}

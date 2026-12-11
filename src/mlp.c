/* mlp.c -- dense-layer kernels of the DQN learner (compiled with -ffast-math). */
#include <math.h>
typedef struct {
    int din, h, dout; long P;
    long oW1, ob1, oW2, ob2, oW3, ob3;
} mlp_t;
/* forward pass; z1,a1,z2,a2 may be NULL-free scratch of size h */
void mlp_forward(const mlp_t *M, const double *th, const double *x, double *z1, double *a1,
                        double *z2, double *a2, double *out) {
    int h = M->h, din = M->din;
    for (int j = 0; j < h; j++) {
        double v = th[M->ob1 + j]; const double *w = th + M->oW1 + (long)j * din;
        for (int k = 0; k < din; k++) v += w[k] * x[k];
        z1[j] = v; a1[j] = v > 0 ? v : 0;
    }
    for (int j = 0; j < h; j++) {
        double v = th[M->ob2 + j]; const double *w = th + M->oW2 + (long)j * h;
        for (int k = 0; k < h; k++) v += w[k] * a1[k];
        z2[j] = v; a2[j] = v > 0 ? v : 0;
    }
    for (int o = 0; o < M->dout; o++) {
        double v = th[M->ob3 + o]; const double *w = th + M->oW3 + (long)o * h;
        for (int k = 0; k < h; k++) v += w[k] * a2[k];
        out[o] = v;
    }
}
/* accumulate gradient of 0.5*(q[a]-y)^2 (Huber with kappa = 1) w.r.t. parameters */
double mlp_backward(const mlp_t *M, const double *th, const double *x, const double *z1, const double *a1,
                           const double *z2, const double *a2, int a, double err, double *gr) {
    int h = M->h, din = M->din;
    double g = err; if (g > 1.0) g = 1.0; if (g < -1.0) g = -1.0;
    double da2[256], dz2[256], da1[256], dz1[256];
    gr[M->ob3 + a] += g;
    const double *w3 = th + M->oW3 + (long)a * h; double *gw3 = gr + M->oW3 + (long)a * h;
    for (int k = 0; k < h; k++) { gw3[k] += g * a2[k]; da2[k] = g * w3[k]; }
    for (int j = 0; j < h; j++) dz2[j] = z2[j] > 0 ? da2[j] : 0.0;
    for (int k = 0; k < h; k++) da1[k] = 0.0;
    for (int j = 0; j < h; j++) {
        if (dz2[j] == 0.0) continue;
        gr[M->ob2 + j] += dz2[j];
        const double *w = th + M->oW2 + (long)j * h; double *gw = gr + M->oW2 + (long)j * h;
        for (int k = 0; k < h; k++) { gw[k] += dz2[j] * a1[k]; da1[k] += dz2[j] * w[k]; }
    }
    for (int j = 0; j < h; j++) dz1[j] = z1[j] > 0 ? da1[j] : 0.0;
    for (int j = 0; j < h; j++) {
        if (dz1[j] == 0.0) continue;
        gr[M->ob1 + j] += dz1[j];
        double *gw = gr + M->oW1 + (long)j * din;
        for (int k = 0; k < din; k++) gw[k] += dz1[j] * x[k];
    }
    return g;
}

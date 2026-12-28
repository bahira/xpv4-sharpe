/*
 * xp_sharpe_cov.c — Multi-Regime Correlated Markowitz Sharpe via DISK_SVD Dinkelbach
 *
 * Unlike static scalar-volatility Sharpe (xp_sharpe.c), this solver indexes N raw
 * portfolio weight vectors ONCE and answers arbitrary rank-r correlated covariance
 * regimes Sigma_k = M_k^T M_k with ZERO index rebuild and 0 false negatives.
 *
 * Joint spectral lower bound:
 *   ||M_k w||_2^2 >= max(0, ||M_k mu||_2 - sigma_max(M_k) * R)^2
 * where sigma_max(M_k) is computed via exact Jacobi eigendecomposition of the r x r
 * Gram matrix M_k M_k^T.
 *
 * MIT License — Copyright (c) 2026 Romain Abdel-Aal
 */
#define _POSIX_C_SOURCE 200809L
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t g_rng = 0x5348415250434F56ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double ru01(void) { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
static double rnorm(void) {
    double u1 = ru01(); if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * ru01());
}
static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static inline double up_signsafe(double x, double eta, double delta) {
    return x + eta * fabs(x) + delta;
}
static inline double down_signsafe(double x, double eta, double delta) {
    return x - eta * fabs(x) - delta;
}
static inline double box_dot_ub(const float *q, const float *L, const float *U, int dim) {
    double s = 0.0;
    for (int d = 0; d < dim; d++) s += (double)q[d] * (double)(q[d] < 0.0f ? L[d] : U[d]);
    return s;
}
static double matr_sigma_max(const float *M, int r, int dim) {
    double G[32 * 32];
    for (int i = 0; i < r; i++) {
        for (int j = i; j < r; j++) {
            double s = 0.0;
            for (int d = 0; d < dim; d++) s += (double)M[i * dim + d] * (double)M[j * dim + d];
            G[i * r + j] = G[j * r + i] = s;
        }
    }
    for (int sweep = 0; sweep < 50; sweep++) {
        double max_off = 0.0;
        int p = 0, q = 1;
        for (int i = 0; i < r; i++) {
            for (int j = i + 1; j < r; j++) {
                double a = fabs(G[i * r + j]);
                if (a > max_off) { max_off = a; p = i; q = j; }
            }
        }
        if (max_off < 1e-14) break;
        double app = G[p * r + p], aqq = G[q * r + q], apq = G[p * r + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
        for (int k = 0; k < r; k++) {
            if (k == p || k == q) continue;
            double gkp = G[k * r + p], gkq = G[k * r + q];
            G[k * r + p] = G[p * r + k] = c * gkp - s * gkq;
            G[k * r + q] = G[q * r + k] = s * gkp + c * gkq;
        }
        G[p * r + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        G[q * r + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        G[p * r + q] = G[q * r + p] = 0.0;
    }
    double max_ev = 0.0;
    for (int i = 0; i < r; i++) if (G[i * r + i] > max_ev) max_ev = G[i * r + i];
    return (max_ev > 0.0) ? up_signsafe(sqrt(max_ev), 1e-12, 1e-14) : 0.0;
}

typedef struct { int b; double ub; } ord_t;
static int cmp_ord_desc(const void *pa, const void *pb) {
    double a = ((const ord_t *)pa)->ub, b = ((const ord_t *)pb)->ub;
    return (a > b) ? -1 : ((a < b) ? 1 : 0);
}

typedef struct {
    int n, dim, bs, nb;
    float *W, *L, *U, *mu;
    double *R;
} pindex_t;

static int build_index(pindex_t *idx, const float *W, int n, int dim, int bs) {
    int nb = (n + bs - 1) / bs;
    idx->n = n; idx->dim = dim; idx->bs = bs; idx->nb = nb;
    idx->W  = (float *)malloc((size_t)n * (size_t)dim * sizeof(float));
    idx->L  = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->U  = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->mu = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->R  = (double *)malloc((size_t)nb * sizeof(double));
    if (!idx->W || !idx->L || !idx->U || !idx->mu || !idx->R) return -1;
    memcpy(idx->W, W, (size_t)n * (size_t)dim * sizeof(float));
    for (int b = 0; b < nb; b++) {
        int t0 = b * bs, t1 = t0 + bs;
        if (t1 > n) t1 = n;
        float *L = idx->L + (size_t)b * (size_t)dim;
        float *U = idx->U + (size_t)b * (size_t)dim;
        float *mu = idx->mu + (size_t)b * (size_t)dim;
        for (int d = 0; d < dim; d++) { L[d] = U[d] = W[(size_t)t0 * (size_t)dim + (size_t)d]; mu[d] = 0.0f; }
        for (int t = t0; t < t1; t++) {
            const float *w = W + (size_t)t * (size_t)dim;
            for (int d = 0; d < dim; d++) {
                if (w[d] < L[d]) L[d] = w[d];
                if (w[d] > U[d]) U[d] = w[d];
                mu[d] += w[d];
            }
        }
        float inv = 1.0f / (float)(t1 - t0);
        for (int d = 0; d < dim; d++) mu[d] *= inv;
        double mr2 = 0.0;
        for (int t = t0; t < t1; t++) {
            const float *w = W + (size_t)t * (size_t)dim;
            double r2 = 0.0;
            for (int d = 0; d < dim; d++) { double df = (double)w[d] - (double)mu[d]; r2 += df * df; }
            if (r2 > mr2) mr2 = r2;
        }
        idx->R[b] = up_signsafe(sqrt(mr2), 1e-6, 1e-12);
    }
    return 0;
}

static void free_index(pindex_t *idx) {
    free(idx->W); free(idx->L); free(idx->U); free(idx->mu); free(idx->R);
    memset(idx, 0, sizeof(*idx));
}

typedef struct {
    int best_idx;
    double best_ratio;
    int iters;
    uint64_t opened, total;
} qres_t;

static int solve_dinkelbach(
    const pindex_t *idx, const float *mu_ret, double rf,
    const float *M, int r, double c_den, int use_svd, qres_t *out
) {
    int dim = idx->dim, nb = idx->nb;
    double *rnorms = (double *)malloc((size_t)r * sizeof(double));
    double *ubA = (double *)malloc((size_t)nb * sizeof(double));
    double *lbD = (double *)malloc((size_t)nb * sizeof(double));
    ord_t *ord = (ord_t *)malloc((size_t)nb * sizeof(ord_t));
    if (!rnorms || !ubA || !lbD || !ord) { free(rnorms); free(ubA); free(lbD); free(ord); return -1; }

    for (int j = 0; j < r; j++) {
        double s2 = 0.0;
        for (int d = 0; d < dim; d++) s2 += (double)M[j * dim + d] * (double)M[j * dim + d];
        rnorms[j] = sqrt(s2);
    }
    double smax = use_svd ? matr_sigma_max(M, r, dim) : 0.0;
    double normA = 0.0;
    for (int d = 0; d < dim; d++) normA += (double)mu_ret[d] * (double)mu_ret[d];
    normA = sqrt(normA);

    for (int b = 0; b < nb; b++) {
        const float *L = idx->L + (size_t)b * (size_t)dim;
        const float *U = idx->U + (size_t)b * (size_t)dim;
        const float *mu = idx->mu + (size_t)b * (size_t)dim;
        double dm = 0.0;
        for (int d = 0; d < dim; d++) dm += (double)mu_ret[d] * (double)mu[d];
        double u_ball = dm + normA * idx->R[b];
        double u_box = box_dot_ub(mu_ret, L, U, dim);
        ubA[b] = up_signsafe(u_box < u_ball ? u_box : u_ball, 1e-11, 1e-12) - rf;
        double lb_m = 0.0;
        if (use_svd) {
            double nm2 = 0.0;
            for (int j = 0; j < r; j++) {
                double dot = 0.0;
                for (int d = 0; d < dim; d++) dot += (double)M[j * dim + d] * (double)mu[d];
                nm2 += dot * dot;
            }
            double ld = sqrt(nm2) - smax * idx->R[b];
            lb_m = (ld > 0.0) ? (ld * ld) : 0.0;
        } else {
            for (int j = 0; j < r; j++) {
                double dot = 0.0;
                for (int d = 0; d < dim; d++) dot += (double)M[j * dim + d] * (double)mu[d];
                double ld = fabs(dot) - rnorms[j] * idx->R[b];
                if (ld > 0.0) lb_m += ld * ld;
            }
        }
        double g = (lb_m > 0.0) ? down_signsafe(lb_m, 1e-11, 0.0) : 0.0;
        lbD[b] = (g > 0.0 ? g : 0.0) + c_den;
    }

    double num0 = -rf, den0 = c_den;
    for (int d = 0; d < dim; d++) num0 += (double)mu_ret[d] * (double)idx->W[d];
    for (int j = 0; j < r; j++) {
        double dt = 0.0;
        for (int d = 0; d < dim; d++) dt += (double)M[j * dim + d] * (double)idx->W[d];
        den0 += dt * dt;
    }
    double lam = num0 / den0;
    int best_i = 0;
    double best_num = num0, best_den = den0;
    uint64_t opened = 0;
    int it = 0;

    for (it = 0; it < 20; it++) {
        for (int b = 0; b < nb; b++) {
            ord[b].b = b;
            ord[b].ub = (lam >= 0.0) ? (ubA[b] - lam * lbD[b]) : (ubA[b] - lam * (c_den));
        }
        qsort(ord, (size_t)nb, sizeof(ord_t), cmp_ord_desc);
        double best_h = -DBL_MAX;
        int iter_i = best_i;
        double iter_num = best_num, iter_den = best_den;
        for (int k = 0; k < nb; k++) {
            if (k > 0 && ord[k].ub + 1e-11 * (1.0 + fabs(best_h)) < best_h) break;
            int b = ord[k].b;
            opened++;
            int t0 = b * idx->bs, t1 = t0 + idx->bs;
            if (t1 > idx->n) t1 = idx->n;
            for (int t = t0; t < t1; t++) {
                const float *w = idx->W + (size_t)t * (size_t)dim;
                double nm = -rf, dn = c_den;
                for (int d = 0; d < dim; d++) nm += (double)mu_ret[d] * (double)w[d];
                for (int j = 0; j < r; j++) {
                    double dt = 0.0;
                    for (int d = 0; d < dim; d++) dt += (double)M[j * dim + d] * (double)w[d];
                    dn += dt * dt;
                }
                double h = nm - lam * dn;
                if (h > best_h) { best_h = h; iter_i = t; iter_num = nm; iter_den = dn; }
            }
        }
        double nl = iter_num / iter_den;
        best_i = iter_i; best_num = iter_num; best_den = iter_den;
        if (nl <= lam + 1e-12 * (1.0 + fabs(lam))) { lam = nl; it++; break; }
        lam = nl;
    }

    out->best_idx = best_i;
    out->best_ratio = best_num / best_den;
    out->iters = it;
    out->opened = opened;
    out->total = (uint64_t)nb * (uint64_t)it;
    free(rnorms); free(ubA); free(lbD); free(ord);
    return 0;
}

int main(void) {
    const int N = 65536, D = 32, BS = 64, R = 8, REGIMES = 4;
    const double rf = 0.02, c_den = 1e-4;
    float *W = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    float *M = (float *)malloc((size_t)R * (size_t)D * sizeof(float));
    if (!W || !M) { free(W); free(M); return 1; }

    for (int b = 0; b < N / BS; b++) {
        float c[32];
        for (int d = 0; d < D; d++) c[d] = (float)(ru01() * 0.15);
        for (int j = 0; j < BS; j++) {
            float *w = W + (size_t)(b * BS + j) * (size_t)D, s = 0.0f;
            for (int d = 0; d < D; d++) { float v = c[d] + 0.01f * (float)fabs(rnorm()); w[d] = v; s += v; }
            for (int d = 0; d < D; d++) w[d] /= s;
        }
    }

    pindex_t idx;
    double tbuild = now_ms();
    if (build_index(&idx, W, N, D, BS) != 0) { free(W); free(M); return 1; }
    double build_ms = now_ms() - tbuild;
    printf("Built single index (N=%d, D=%d, BS=%d) in %.2f ms — 0 rebuilds across %d regimes\n",
           N, D, BS, build_ms, REGIMES);
    printf("%-8s %8s %8s %8s %10s %10s %8s %9s %7s\n",
           "Regime", "BF_ms", "SEP_ms", "SVD_ms", "SEP_blks", "SVD_blks", "Ratio", "vsNaive", "Exact");

    int exact_count = 0;
    for (int k = 0; k < REGIMES; k++) {
        float mu_ret[32];
        for (int d = 0; d < D; d++) mu_ret[d] = 0.02f + 0.18f * (float)ru01();
        double scale = 0.20 + 0.05 * (double)k;
        for (int i = 0; i < R * D; i++) M[i] = (float)(rnorm() * scale);

        double tbf = now_ms(), bf_r = -DBL_MAX, best_ns = -DBL_MAX;
        int bf_i = 0, naive_i = 0;
        for (int t = 0; t < N; t++) {
            const float *w = W + (size_t)t * (size_t)D;
            double er = -rf, var = c_den, wn2 = 0.0;
            for (int d = 0; d < D; d++) { er += (double)mu_ret[d] * (double)w[d]; wn2 += (double)w[d] * (double)w[d]; }
            for (int j = 0; j < R; j++) {
                double dt = 0.0;
                for (int d = 0; d < D; d++) dt += (double)M[j * D + d] * (double)w[d];
                var += dt * dt;
            }
            if (er / var > bf_r) { bf_r = er / var; bf_i = t; }
            double ns = er / (sqrt(wn2) + 1e-9);
            if (ns > best_ns) { best_ns = ns; naive_i = t; }
        }
        double bf_ms = now_ms() - tbf;

        /* Evaluate true Markowitz ratio of naive norm-Sharpe winner */
        double n_er = -rf, n_var = c_den;
        const float *wn = W + (size_t)naive_i * (size_t)D;
        for (int d = 0; d < D; d++) n_er += (double)mu_ret[d] * (double)wn[d];
        for (int j = 0; j < R; j++) {
            double dt = 0.0;
            for (int d = 0; d < D; d++) dt += (double)M[j * D + d] * (double)wn[d];
            n_var += dt * dt;
        }
        double naive_mk = n_er / n_var;

        qres_t rsep = {0}, rsvd = {0};
        double ts = now_ms(); if (solve_dinkelbach(&idx, mu_ret, rf, M, R, c_den, 0, &rsep) != 0) return 1; double sep_ms = now_ms() - ts;
        double tv = now_ms(); if (solve_dinkelbach(&idx, mu_ret, rf, M, R, c_den, 1, &rsvd) != 0) return 1; double svd_ms = now_ms() - tv;
        int ok = (rsep.best_idx == bf_i && rsvd.best_idx == bf_i && fabs(rsvd.best_ratio - bf_r) < 1e-9 * (1.0 + fabs(bf_r)));
        if (ok) exact_count++;
        double uplift = (naive_mk > 1e-12) ? (rsvd.best_ratio / naive_mk) : 0.0;
        printf("%-8d %8.2f %8.2f %8.2f %4llu/%-5llu %4llu/%-5llu %8.4f %8.2fx %7s\n",
               k, bf_ms, sep_ms, svd_ms,
               (unsigned long long)rsep.opened, (unsigned long long)rsep.total,
               (unsigned long long)rsvd.opened, (unsigned long long)rsvd.total,
               rsvd.best_ratio, uplift, ok ? "YES" : "NO");
    }

    printf("RESULT: %d/%d regimes exact == brute force\n", exact_count, REGIMES);
    free_index(&idx); free(W); free(M);
    return (exact_count == REGIMES) ? 0 : 1;
}

/* My own implementation of the trajectory-envelope distance described in
 * sma/scripts/metrics.py, written from the description, not by calling it.
 * d is the number of columns, so the same code scores position only,
 * position + rotation vector, position + quaternion, position + matrix.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <stdint.h>

#define MAXK 64

/* Bezier curve with control points x[idx[0..K-1]] sampled at n points */
static void bezier(const double *x, int d, const int *idx, int nk, int n,
                   double *out) {
    int K = nk - 1;
    double binom[MAXK];
    binom[0] = 1.0;
    for (int i = 1; i <= K; i++) binom[i] = binom[i - 1] * (K - i + 1) / i;
    for (int s = 0; s < n; s++) {
        double t = (n == 1) ? 0.0 : (double)s / (double)(n - 1);
        double u = 1.0 - t;
        double tp[MAXK], up[MAXK];
        tp[0] = up[0] = 1.0;
        for (int i = 1; i <= K; i++) { tp[i] = tp[i - 1] * t; up[i] = up[i - 1] * u; }
        for (int c = 0; c < d; c++) out[s * d + c] = 0.0;
        for (int i = 0; i <= K; i++) {
            double b = binom[i] * up[K - i] * tp[i];
            const double *p = x + (size_t)idx[i] * d;
            for (int c = 0; c < d; c++) out[s * d + c] += b * p[c];
        }
    }
}

static int has(const int *a, int n, int v) {
    for (int i = 0; i < n; i++) if (a[i] == v) return 1;
    return 0;
}

/* greedy refine, keep the best of at most mref curves */
static void envelope(const double *x, int n, int d, int k0, int mref,
                     double lam, double *best) {
    if (n < 4) { memcpy(best, x, sizeof(double) * n * d); return; }
    int idx[MAXK], nk = 0;
    int k = k0 < n ? k0 : n;
    for (int i = 0; i < k; i++) {
        /* numpy linspace then truncation */
        double step = (double)(n - 1) / (double)(k - 1);
        double v = (i == k - 1) ? (double)(n - 1) : i * step;
        int j = (int)v;
        if (!nk || idx[nk - 1] != j) idx[nk++] = j;
    }
    double *cur = malloc(sizeof(double) * n * d);
    double bs = DBL_MAX;
    for (int it = 0; it < mref; it++) {
        bezier(x, d, idx, nk, n, cur);
        double sum = 0, mx = -1; int am = 0;
        for (int s = 0; s < n; s++) {
            double q = 0;
            for (int c = 0; c < d; c++) { double e = x[s * d + c] - cur[s * d + c]; q += e * e; }
            q = sqrt(q);
            sum += q;
            if (q > mx) { mx = q; am = s; }
        }
        double score = sum / n + lam * nk / n;
        if (score < bs) { bs = score; memcpy(best, cur, sizeof(double) * n * d); }
        if (has(idx, nk, am) || nk >= n) break;
        int p = nk;
        while (p > 0 && idx[p - 1] > am) { idx[p] = idx[p - 1]; p--; }
        idx[p] = am; nk++;
    }
    free(cur);
}

/* segs: nseg pairs (start,end). r = fraction at each end of a segment */
void ted_envelope(const double *z, int n, int d, const int *segs, int nseg,
                  double r, int k0, int mref, double lam, double *env) {
    for (int q = 0; q < nseg; q++) {
        int s = segs[2 * q], e = segs[2 * q + 1], L = e - s;
        const double *x = z + (size_t)s * d;
        double *o = env + (size_t)s * d;
        if (L < 4) { memcpy(o, x, sizeof(double) * L * d); continue; }
        int m = (int)(r * L);
        if (m < 2) m = 2;
        envelope(x, m, d, k0, mref, lam, o);
        if (L > 2 * m) envelope(x + (size_t)m * d, L - 2 * m, d, k0, mref, lam, o + (size_t)m * d);
        envelope(x + (size_t)(L - m) * d, m, d, k0, mref, lam, o + (size_t)(L - m) * d);
    }
}

static double euclid(const double *a, const double *b, int d) {
    double q = 0;
    for (int c = 0; c < d; c++) { double e = a[c] - b[c]; q += e * e; }
    return sqrt(q);
}

/* dynamic time warping restricted to [lo[i],hi[i]]; returns cost, writes path */
static double dtw_band(const double *x, int n, const double *y, int m, int d,
                       const double *cost, const int *lo, const int *hi,
                       int *pi, int *pj, int *plen) {
    size_t W = (size_t)m + 1;
    double *D = malloc(sizeof(double) * (n + 1) * W);
    unsigned char *B = malloc((size_t)(n + 1) * W);
    for (size_t i = 0; i < (size_t)(n + 1) * W; i++) D[i] = INFINITY;
    D[0] = 0;
    for (int i = 1; i <= n; i++) {
        int a = lo ? lo[i - 1] : 0, b = hi ? hi[i - 1] : m - 1;
        for (int j = a + 1; j <= b + 1; j++) {
            double c = cost ? cost[(size_t)(i - 1) * m + (j - 1)]
                            : euclid(x + (size_t)(i - 1) * d, y + (size_t)(j - 1) * d, d);
            double u = D[(size_t)(i - 1) * W + j] + c;
            double l = D[(size_t)i * W + j - 1] + c;
            double g = D[(size_t)(i - 1) * W + j - 1] + c;
            double v = u; unsigned char w = 0;
            if (l < v) { v = l; w = 1; }
            if (g < v) { v = g; w = 2; }
            D[(size_t)i * W + j] = v; B[(size_t)i * W + j] = w;
        }
    }
    double out = D[(size_t)n * W + m];
    int i = n, j = m, k = 0;
    while (!(i == 0 && j == 0)) {
        pi[k] = i - 1; pj[k] = j - 1; k++;
        unsigned char w = B[(size_t)i * W + j];
        if (w == 0) i--; else if (w == 1) j--; else { i--; j--; }
        if (i < 0 || j < 0) break;
    }
    for (int a = 0, b = k - 1; a < b; a++, b--) {
        int t = pi[a]; pi[a] = pi[b]; pi[b] = t;
        t = pj[a]; pj[a] = pj[b]; pj[b] = t;
    }
    *plen = k;
    free(D); free(B);
    return out;
}

static double fast_rec(const double *x, int n, const double *y, int m, int d,
                       int radius, int *pi, int *pj, int *plen) {
    if (n < radius + 2 || m < radius + 2)
        return dtw_band(x, n, y, m, d, NULL, NULL, NULL, pi, pj, plen);
    int n2 = n / 2, m2 = m / 2;
    double *xs = malloc(sizeof(double) * n2 * d), *ys = malloc(sizeof(double) * m2 * d);
    for (int i = 0; i < n2; i++) for (int c = 0; c < d; c++)
        xs[i * d + c] = (x[2 * i * d + c] + x[(2 * i + 1) * d + c]) / 2;
    for (int i = 0; i < m2; i++) for (int c = 0; c < d; c++)
        ys[i * d + c] = (y[2 * i * d + c] + y[(2 * i + 1) * d + c]) / 2;
    int *ci = malloc(sizeof(int) * (n2 + m2 + 4)), *cj = malloc(sizeof(int) * (n2 + m2 + 4)), cl;
    fast_rec(xs, n2, ys, m2, d, radius, ci, cj, &cl);
    int *lo = malloc(sizeof(int) * n), *hi = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) {
        int ic = i / 2, a = 1 << 30, b = -(1 << 30);
        for (int k = 0; k < cl; k++)
            if (ci[k] >= ic - radius && ci[k] <= ic + radius) {
                if (cj[k] - radius < a) a = cj[k] - radius;
                if (cj[k] + radius > b) b = cj[k] + radius;
            }
        a *= 2; b = 2 * b + 1;
        if (a < 0) a = 0;
        if (b > m - 1) b = m - 1;
        lo[i] = a; hi[i] = b;
    }
    double out = dtw_band(x, n, y, m, d, NULL, lo, hi, pi, pj, plen);
    free(xs); free(ys); free(ci); free(cj); free(lo); free(hi);
    return out;
}

/* FastDTW cost / path length between z and env */
double ted_fastdtw(const double *x, const double *y, int n, int d, int radius,
                   double *total, int *steps) {
    int *pi = malloc(sizeof(int) * (4 * n + 8)), *pj = malloc(sizeof(int) * (4 * n + 8)), k;
    double c = fast_rec(x, n, y, n, d, radius, pi, pj, &k);
    *total = c; *steps = k;
    free(pi); free(pj);
    return c / k;
}

/* exact DTW on a given n x n cost matrix, cost / path length */
double ted_exact(const double *cost, int n, double *total, int *steps) {
    int *pi = malloc(sizeof(int) * (4 * n + 8)), *pj = malloc(sizeof(int) * (4 * n + 8)), k;
    double c = dtw_band(NULL, n, NULL, n, 0, cost, NULL, NULL, pi, pj, &k);
    *total = c; *steps = k;
    free(pi); free(pj);
    return c / k;
}

/* whole score for many rollouts of possibly different length.
 * off: start row of each rollout in Z (length N+1)
 * segs/segoff: contact segments per rollout (pairs), offsets in pairs */
/* off/segoff are int64_t, matching the np.int64 arrays passed by checks/lib.py
 * and consistent across LP64 (Linux) and LLP64 (Windows) platforms. */
void ted_batch(const double *Z, int d, const int64_t *off, int N,
               const int *segs, const int64_t *segoff, double r, int k0,
               int mref, double lam, int radius, double *score, double *stepres) {
    for (int q = 0; q < N; q++) {
        int n = (int)(off[q + 1] - off[q]);
        const double *z = Z + (size_t)off[q] * d;
        double *env = malloc(sizeof(double) * n * d);
        ted_envelope(z, n, d, segs + 2 * segoff[q], (int)(segoff[q + 1] - segoff[q]),
                     r, k0, mref, lam, env);
        double tot; int st;
        score[q] = ted_fastdtw(z, env, n, d, radius, &tot, &st);
        if (stepres)
            for (int i = 0; i < n; i++)
                stepres[off[q] + i] = euclid(z + (size_t)i * d, env + (size_t)i * d, d);
        free(env);
    }
}

/* ------------------------------------------------------------------------
 * Orientation handled the way the published text describes it: rotations are
 * averaged on the rotation group over a short window, and the DTW cost uses
 * the angle between the two rotations.
 * ---------------------------------------------------------------------- */
static double qdot(const double *a, const double *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}
static void qmulc(const double *a, const double *b, double *o) { /* a* . b */
    double ax = -a[0], ay = -a[1], az = -a[2], aw = a[3];
    o[0] = aw * b[0] + ax * b[3] + ay * b[2] - az * b[1];
    o[1] = aw * b[1] - ax * b[2] + ay * b[3] + az * b[0];
    o[2] = aw * b[2] + ax * b[1] - ay * b[0] + az * b[3];
    o[3] = aw * b[3] - ax * b[0] - ay * b[1] - az * b[2];
}
static void qmulq(const double *a, const double *b, double *o) {
    o[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    o[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    o[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    o[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}
static double qang(const double *a, const double *b) {
    double o[4];
    qmulc(a, b, o);
    double s = sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
    return 2 * atan2(s, fabs(o[3]));
}
static void karcher(const double *Q, int a, int b, double *mean) {
    double m[4];
    memcpy(m, Q + 4 * a, sizeof m);
    for (int it = 0; it < 50; it++) {
        double g[3] = {0, 0, 0};
        for (int i = a; i < b; i++) {
            double o[4];
            qmulc(m, Q + 4 * i, o);
            if (o[3] < 0) for (int c = 0; c < 4; c++) o[c] = -o[c];
            double s = sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
            double k = s > 1e-12 ? 2 * atan2(s, o[3]) / s : 2.0;
            for (int c = 0; c < 3; c++) g[c] += k * o[c];
        }
        double n = 0;
        for (int c = 0; c < 3; c++) { g[c] /= (b - a); n += g[c] * g[c]; }
        n = sqrt(n);
        double e[4] = {0, 0, 0, 1}, r[4];
        if (n > 1e-15) {
            double s = sin(n / 2) / n;
            e[0] = g[0] * s; e[1] = g[1] * s; e[2] = g[2] * s; e[3] = cos(n / 2);
        }
        qmulq(m, e, r);
        double z = sqrt(qdot(r, r));
        for (int c = 0; c < 4; c++) m[c] = r[c] / z;
        if (n < 1e-10) break;
    }
    memcpy(mean, m, sizeof m);
}

/* literal Algorithm 1 without the corridor fallback */
static void envelope_lit(const double *x, int n, int d, int k0, int mref,
                         double eps, double budget, double *best) {
    if (n < 4) { memcpy(best, x, sizeof(double) * n * d); return; }
    int idx[MAXK], nk = 0, k = k0 < n ? k0 : n;
    for (int i = 0; i < k; i++) {
        double v = (i == k - 1) ? (double)(n - 1) : i * ((double)(n - 1) / (double)(k - 1));
        int j = (int)v;
        if (!nk || idx[nk - 1] != j) idx[nk++] = j;
    }
    double *cur = malloc(sizeof(double) * n * d);
    double bs = DBL_MAX;
    for (int it = 0; it < mref; it++) {
        bezier(x, d, idx, nk, n, cur);
        double sum = 0, pen = 0, mx = -1; int am = 0;
        for (int s = 0; s < n; s++) {
            double q = euclid(x + s * d, cur + s * d, d);
            sum += q;
            if (q > eps) pen += (q - eps) * (q - eps);
            if (q > mx) { mx = q; am = s; }
        }
        double A = sum / (n - 1);
        if (A + pen < bs) { bs = A + pen; memcpy(best, cur, sizeof(double) * n * d); }
        if (A <= budget && pen <= 1e-12) break;
        if (mx <= budget) break;
        if (has(idx, nk, am) || nk >= n || nk >= MAXK - 1) break;
        int p = nk;
        while (p > 0 && idx[p - 1] > am) { idx[p] = idx[p - 1]; p--; }
        idx[p] = am; nk++;
    }
    free(cur);
}

/* mode 0: position envelope as in the released code; mode 1: literal Alg. 1 */
void rinse_batch(const double *P, const double *Q, const int64_t *off, int N,
                 const int *segs, const int64_t *segoff, double r, int win,
                 double wori, int mode, double budget, double *score) {
    for (int q = 0; q < N; q++) {
        int n = (int)(off[q + 1] - off[q]);
        const double *x = P + 3 * off[q], *R = Q + 4 * off[q];
        const int *sg = segs + 2 * segoff[q];
        int ns = (int)(segoff[q + 1] - segoff[q]);
        double *env = malloc(sizeof(double) * n * 3), *qs = malloc(sizeof(double) * n * 4);
        if (mode == 0) {
            ted_envelope(x, n, 3, sg, ns, r, 10, 20, 0.1, env);
        } else {
            for (int a = 0; a < ns; a++) {
                int s = sg[2 * a], L = sg[2 * a + 1] - s;
                const double *u = x + 3 * s; double *o = env + 3 * s;
                if (L < 4) { memcpy(o, u, sizeof(double) * L * 3); continue; }
                int m = (int)(r * L); if (m < 2) m = 2;
                envelope_lit(u, m, 3, 10, 20, 0.10, budget, o);
                if (L > 2 * m) envelope_lit(u + 3 * m, L - 2 * m, 3, 12, 20, 0.05, budget, o + 3 * m);
                envelope_lit(u + 3 * (L - m), m, 3, 10, 20, 0.10, budget, o + 3 * (L - m));
            }
        }
        for (int a = 0; a < ns; a++) {
            int s = sg[2 * a], e = sg[2 * a + 1];
            for (int t = s; t < e; t++) {
                int lo = t - win / 2, hi = lo + win;   /* win frames around t */
                if (lo < s) lo = s;
                if (hi > e) hi = e;
                karcher(R, lo, hi, qs + 4 * t);
            }
        }
        double *C = malloc(sizeof(double) * (size_t)n * n);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            double a = 0;
            for (int c = 0; c < 3; c++) { double e = x[3 * i + c] - env[3 * j + c]; a += e * e; }
            double th = wori > 0 ? wori * qang(R + 4 * i, qs + 4 * j) : 0.0;
            C[(size_t)i * n + j] = sqrt(a + th * th);
        }
        double tot; int st;
        score[q] = ted_exact(C, n, &tot, &st);
        free(C); free(env); free(qs);
    }
}

/* the released recipe but with exact DTW instead of FastDTW */
void ted_batch_exact(const double *Z, int d, const int64_t *off, int N,
                     const int *segs, const int64_t *segoff, double r, int k0,
                     int mref, double lam, double *score) {
    for (int q = 0; q < N; q++) {
        int n = (int)(off[q + 1] - off[q]);
        const double *z = Z + (size_t)off[q] * d;
        double *env = malloc(sizeof(double) * n * d);
        ted_envelope(z, n, d, segs + 2 * segoff[q], (int)(segoff[q + 1] - segoff[q]),
                     r, k0, mref, lam, env);
        double *C = malloc(sizeof(double) * (size_t)n * n);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++)
            C[(size_t)i * n + j] = euclid(z + (size_t)i * d, env + (size_t)j * d, d);
        double tot; int st;
        score[q] = ted_exact(C, n, &tot, &st);
        free(C); free(env);
    }
}

/* DTW score for envelopes computed elsewhere: position envelope E, smoothed
 * rotations from the window mean, angle between rotations */
void rinse_env_batch(const double *P, const double *E, const double *Q,
                     const int64_t *off, int N, const int *segs, const int64_t *segoff,
                     int win, double wori, double *score) {
    for (int q = 0; q < N; q++) {
        int n = (int)(off[q + 1] - off[q]);
        const double *x = P + 3 * off[q], *env = E + 3 * off[q], *R = Q + 4 * off[q];
        const int *sg = segs + 2 * segoff[q];
        int ns = (int)(segoff[q + 1] - segoff[q]);
        double *qs = malloc(sizeof(double) * n * 4);
        for (int a = 0; a < ns; a++) {
            int s = sg[2 * a], e = sg[2 * a + 1];
            for (int t = s; t < e; t++) {
                int lo = t - win / 2, hi = lo + win;
                if (lo < s) lo = s;
                if (hi > e) hi = e;
                karcher(R, lo, hi, qs + 4 * t);
            }
        }
        double *C = malloc(sizeof(double) * (size_t)n * n);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            double a = 0;
            for (int c = 0; c < 3; c++) { double e = x[3 * i + c] - env[3 * j + c]; a += e * e; }
            double th = wori > 0 ? wori * qang(R + 4 * i, qs + 4 * j) : 0.0;
            C[(size_t)i * n + j] = sqrt(a + th * th);
        }
        double tot; int st;
        score[q] = ted_exact(C, n, &tot, &st);
        free(C); free(qs);
    }
}

/* Tree solver for any contact set and any holding voltage.
   Voltages are mV relative to -70, conductances nS, capacitance pF, time ms.
   Membrane equations (HCN and M currents, see Methods of the article):
     I_h = cap*hv*( h*(V-25) + 25*h(-70) ),  I_M = cap*mv*( m*(V+15) - 15*m(-70) ).
   Implicit midpoint for voltage, exact gate steps on the half grid.
   mode 0: every compartment held at H (compensating current at each point).
   mode 1: current injected at the soma only, dendrites settle to their own steady state. */
#include <math.h>
#include <stdlib.h>
static void kin(double v, double *hi, double *hr, double *mi, double *mr) {
    double x = v - 70., u = (x + 154.9) / 11.9;
    double a = fabs(u) < 1e-6 ? .00643 * 11.9 * (1 - u / 2) : .00643 * 11.9 * u / expm1(u),
           b = .193 * exp(x / 33.1);
    double p = .0033 * exp(.1 * (x + 35)), q = .0033 * exp(-.1 * (x + 35));
    *hi = a / (a + b);
    *hr = a + b;
    *mi = p / (p + q);
    *mr = (p + q) * pow(2.3, 1.3);
}
static double ion(double v, double h, double m, double h0, double m0, double hv, double mv) {
    return hv * (h * (v - 25.) + 25. * h0) + mv * (m * (v + 15.) - 15. * m0);
}
/* v: steady voltages (out). returns injected soma current in pA through inj. */
int steady(int n, const int *par, const double *edge, const double *cap, const double *diag, const double *hv,
           const double *mv, double H, int mode, double *v, double *inj) {
    double h0, m0, s;
    kin(0., &h0, &s, &m0, &s);
    for (int i = 0; i < n; i++)
        v[i] = H;
    double *d = malloc(3 * (size_t)n * sizeof(double));
    if (!d)
        return 1;
    double *f = d + n, *x = f + n;
    int it = 0, bad = 1;
    for (; it < 60; it++) {
        for (int i = 0; i < n; i++) {
            double h, m, hp, mp;
            kin(v[i], &h, &s, &m, &s);
            kin(v[i] + 1e-4, &hp, &s, &mp, &s);
            double I = ion(v[i], h, m, h0, m0, hv[i], mv[i]),
                   J = (ion(v[i] + 1e-4, hp, mp, h0, m0, hv[i], mv[i]) - I) / 1e-4;
            f[i] = -(diag[i] * v[i] + cap[i] * I);
            d[i] = diag[i] + cap[i] * J;
        }
        for (int i = 1; i < n; i++) {
            f[i] += edge[i] * v[par[i]];
            f[par[i]] += edge[i] * v[i];
        }
        *inj = -f[0];
        if (mode == 0) {
            bad = 0;
            break;
        }
        double worst = 0;
        for (int i = n - 1; i > 0; i--)
            if (par[i] > 0) {
                double w = edge[i] / d[i];
                d[par[i]] -= w * edge[i];
                f[par[i]] += w * f[i];
            }
        x[0] = 0.;
        for (int i = 1; i < n; i++) {
            x[i] = (f[i] + edge[i] * x[par[i]]) / d[i];
            if (fabs(x[i]) > worst)
                worst = fabs(x[i]);
        }
        for (int i = 1; i < n; i++)
            v[i] += x[i];
        if (worst < 1e-10) {
            bad = 0;
            break;
        }
    }
    free(d);
    return bad ? 2 : 0;
}
#define GRID 100
#define LO (-60.)
#define NG 16000
/* wave: nt x ns conductances in nS. E relative to -70. trace: soma voltage at midpoints minus its steady
 * value. */
int run(int n, int nt, int ns, const int *par, const int *site, const double *edge, const double *cap,
        const double *diag, const double *hv, const double *mv, const double *v0, const double *wave,
        double dt, double E, double *trace) {
    double h0, m0, s;
    kin(0., &h0, &s, &m0, &s);
    int active = 0;
    for (int i = 0; i < n; i++)
        if (hv[i] != 0. || mv[i] != 0.) {
            active = 1;
            break;
        }
    double *T = NULL;
    if (active) {
        T = malloc(4 * (size_t)(NG + 1) * sizeof(double));
        if (!T)
            return 1;
        for (int j = 0; j <= NG; j++) {
            double hi, hr, mi, mr;
            kin(LO + (double)j / GRID, &hi, &hr, &mi, &mr);
            double bh = -expm1(-dt * hr), bm = -expm1(-dt * mr);
            T[4 * j] = bh * hi;
            T[4 * j + 1] = bh;
            T[4 * j + 2] = bm * mi;
            T[4 * j + 3] = bm;
        }
    }
    double *w = malloc(6 * (size_t)n * sizeof(double));
    if (!w) {
        free(T);
        return 1;
    }
    double *v = w, *h = v + n, *m = h + n, *d = m + n, *r = d + n, *comp = r + n;
    for (int i = 0; i < n; i++) {
        v[i] = v0[i];
        kin(v[i], h + i, &s, m + i, &s);
        comp[i] = diag[i] * v[i] + cap[i] * ion(v[i], h[i], m[i], h0, m0, hv[i], mv[i]);
    }
    for (int i = 1; i < n; i++) {
        comp[i] -= edge[i] * v0[par[i]];
        comp[par[i]] -= edge[i] * v0[i];
    }
    for (int t = 0; t < nt; t++) {
        for (int i = 0; i < n; i++) {
            double b = 2. * cap[i] / dt;
            d[i] = diag[i] + b;
            r[i] = b * v[i] + comp[i];
            if (active) {
                double a = (v[i] - LO) * GRID;
                if (!(a >= 0 && a < NG)) {
                    free(w);
                    free(T);
                    return 3;
                }
                int j = (int)a;
                double f = a - j;
                const double *l = T + 4 * j, *u = l + 4;
                h[i] += (1 - f) * (l[0] - h[i] * l[1]) + f * (u[0] - h[i] * u[1]);
                m[i] += (1 - f) * (l[2] - m[i] * l[3]) + f * (u[2] - m[i] * u[3]);
                d[i] += cap[i] * (hv[i] * h[i] + mv[i] * m[i]);
                r[i] += cap[i] * (25. * hv[i] * (h[i] - h0) - 15. * mv[i] * (m[i] - m0));
            }
        }
        for (int j = 0; j < ns; j++) {
            double g = wave[t * ns + j];
            d[site[j]] += g;
            r[site[j]] += g * E;
        }
        for (int i = n - 1; i > 0; i--) {
            double f = edge[i] / d[i];
            d[par[i]] -= f * edge[i];
            r[par[i]] += f * r[i];
        }
        r[0] /= d[0];
        for (int i = 1; i < n; i++)
            r[i] = (r[i] + edge[i] * r[par[i]]) / d[i];
        for (int i = 0; i < n; i++)
            v[i] = 2. * r[i] - v[i];
        trace[t] = r[0] - v0[0];
    }
    free(w);
    free(T);
    return 0;
}

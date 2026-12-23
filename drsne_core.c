/* Optimization of DR-SNE (Kazanskii 2026): loss, warm-up, gradient clipping and Adam steps follow the
   published PyTorch code. P: n x n similarities, nb: n x k neighbors, lrh: logarithm of the normalized data
   density, Z: n x 2 positions (input and output). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define EPS 1e-8f
void drsne(int n, int k, const float* P, const int* nb, const float* lrh, float* Z, int iters, int warm,
           float lr, float lam) {
  float *g = calloc(2 * n, 4), *m = calloc(2 * n, 4), *v = calloc(2 * n, 4), *zx = malloc(4 * n),
        *zy = malloc(4 * n), *rs = malloc(4 * n), *vol = malloc(4 * n);
  double Ps = 0;
  for (long a = 0; a < (long)n * n; a++)
    Ps += P[a];
  for (int t = 0; t < iters; t++) {
    for (int i = 0; i < n; i++) {
      zx[i] = Z[2 * i];
      zy[i] = Z[2 * i + 1];
    }
    double S = 0;
#pragma omp parallel for reduction(+ : S)
    for (int i = 0; i < n; i++) {
      float s = 0, x = zx[i], y = zy[i];
      for (int j = 0; j < n; j++) {
        float dx = x - zx[j], dy = y - zy[j];
        s += 1.f / (1.f + EPS + dx * dx + dy * dy);
      }
      S += s - 1.f / (1.f + EPS);
    }
    float iS = 1.0 / S;
    memset(g, 0, 8 * n);
    double W = 0;
    if (t < warm) {
      float c = 1.0 / Ps / n;
#pragma omp parallel for reduction(+ : W)
      for (int i = 0; i < n; i++) {
        const float* p = P + (long)i * n;
        float w = 0, gx = 0, gy = 0, x = zx[i], y = zy[i];
        for (int j = 0; j < n; j++) {
          float dx = x - zx[j], dy = y - zy[j], q = 1.f / (1.f + EPS + dx * dx + dy * dy),
                a = p[j] * c / (q * iS + EPS);
          w += a * q;
          float f = a * q * q;
          gx += f * dx;
          gy += f * dy;
        }
        W += w;
        g[2 * i] = 4 * gx * iS;
        g[2 * i + 1] = 4 * gy * iS;
      }
    } else {
      for (int i = 0; i < n; i++)
        for (int a = 0; a < k; a++) {
          int j = nb[i * k + a];
          float dx = zx[i] - zx[j], dy = zy[i] - zy[j], q = 1.f / (1.f + EPS + dx * dx + dy * dy),
                w = P[(long)i * n + j] / n / (q * iS + EPS);
          W += w * q;
          float f = 2 * w * q * q * iS;
          g[2 * i] += f * dx;
          g[2 * i + 1] += f * dy;
          g[2 * j] -= f * dx;
          g[2 * j + 1] -= f * dy;
        }
      double mr = 0;
      for (int i = 0; i < n; i++) {
        float s = 0;
        for (int a = 0; a < k; a++) {
          int j = nb[i * k + a];
          float dx = zx[i] - zx[j], dy = zy[i] - zy[j];
          s += sqrtf(dx * dx + dy * dy + EPS);
        }
        vol[i] = s;
        mr += k / s;
      }
      mr = mr / n + EPS;
      for (int i = 0; i < n; i++) {
        float r = k / vol[i] / mr, c = lam * 2.f / n * (lrh[i] - logf(r + EPS)) * r / (r + EPS) / vol[i];
        for (int a = 0; a < k; a++) {
          int j = nb[i * k + a];
          float dx = zx[i] - zx[j], dy = zy[i] - zy[j], f = c / sqrtf(dx * dx + dy * dy + EPS);
          g[2 * i] += f * dx;
          g[2 * i + 1] += f * dy;
          g[2 * j] -= f * dx;
          g[2 * j + 1] -= f * dy;
        }
      }
    }
    float c = -4.0 * W * iS * iS;
#pragma omp parallel for
    for (int i = 0; i < n; i++) {
      float gx = 0, gy = 0, x = zx[i], y = zy[i];
      for (int j = 0; j < n; j++) {
        float dx = x - zx[j], dy = y - zy[j], q = 1.f / (1.f + EPS + dx * dx + dy * dy);
        q *= q;
        gx += q * dx;
        gy += q * dy;
      }
      g[2 * i] += c * gx;
      g[2 * i + 1] += c * gy;
    }
    double nn = 0;
    for (int a = 0; a < 2 * n; a++)
      nn += (double)g[a] * g[a];
    float cl = 1.0 / (sqrt(nn) + 1e-6);
    if (cl > 1)
      cl = 1;
    double b1 = 1 - pow(.9, t + 1), b2 = 1 - pow(.999, t + 1);
    for (int a = 0; a < 2 * n; a++) {
      float q = g[a] * cl;
      m[a] = .9f * m[a] + .1f * q;
      v[a] = .999f * v[a] + .001f * q * q;
      Z[a] -= lr * (m[a] / b1) / (sqrt(v[a] / b2) + 1e-8);
    }
  }
  free(g);
  free(m);
  free(v);
  free(zx);
  free(zy);
  free(rs);
  free(vol);
}

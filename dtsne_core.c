/* Optimization of dtSNE (Fischer, Burkholz & Vreeken 2023): t-SNE with map distances divided by the local
   distance scales of the data. P: n x n similarities (sum 1), g: n x n scaling factors (largest value 1), Y:
   n x 2 positions (input and output). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <xmmintrin.h>
#include <pmmintrin.h>
double dtsne(int n, const float* P, const float* g, double* Y, int iters, int early, float ex, float lr) {
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
  float *x = malloc(4 * n), *y = malloc(4 * n);
  double *v = calloc(2 * n, 8), *G = malloc(16 * n), *gain = malloc(16 * n), *R = malloc(16 * n), KL = 0;
  for (int a = 0; a < 2 * n; a++)
    gain[a] = 1;
  for (int t = 0; t <= iters; t++) {
    float e = t < early ? ex : 1.f;
    double S = 0;
    for (int i = 0; i < n; i++) {
      x[i] = Y[2 * i];
      y[i] = Y[2 * i + 1];
    }
    for (int i = 0; i < n; i++) {
      const float *p = P + (long)i * n, *q = g + (long)i * n;
      float s = 0, ax = 0, ay = 0, rx = 0, ry = 0, X = x[i], Z = y[i];
      for (int j = 0; j < n; j++) {
        float dx = X - x[j], dy = Z - y[j], k = 1.f / (1.f + q[j] * (dx * dx + dy * dy)),
              a = p[j] * e * q[j] * k, r = k * k * q[j];
        s += k;
        ax += a * dx;
        ay += a * dy;
        rx += r * dx;
        ry += r * dy;
      }
      S += s - 1.f;
      G[2 * i] = ax;
      G[2 * i + 1] = ay;
      R[2 * i] = rx;
      R[2 * i + 1] = ry;
    }
    if (t == iters) {
      for (int i = 0; i < n; i++) {
        const float *p = P + (long)i * n, *q = g + (long)i * n;
        for (int j = 0; j < n; j++)
          if (j != i && p[j] > 0) {
            float dx = x[i] - x[j], dy = y[i] - y[j];
            KL += p[j] * log(p[j] * S * (1 + q[j] * (dx * dx + dy * dy)));
          }
      }
      break;
    }
    double mo = t < 20 ? .5 : .8, mx = 0, my = 0;
    for (int a = 0; a < 2 * n; a++) {
      double d = 4 * (G[a] - R[a] / S);
      gain[a] = (d > 0) != (v[a] > 0) ? gain[a] + .2 : gain[a] * .8;
      if (gain[a] < .01)
        gain[a] = .01;
      v[a] = mo * v[a] - lr * gain[a] * d;
      Y[a] += v[a];
    }
    for (int i = 0; i < n; i++) {
      mx += Y[2 * i];
      my += Y[2 * i + 1];
    }
    for (int i = 0; i < n; i++) {
      Y[2 * i] -= mx / n;
      Y[2 * i + 1] -= my / n;
    }
  }
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
  free(x);
  free(y);
  free(v);
  free(G);
  free(gain);
  free(R);
  return KL;
}

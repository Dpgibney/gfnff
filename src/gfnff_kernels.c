/*
 * This file is part of gfnff.
 *
 * gfnff is free software: you can redistribute it and/or modify it under
 * the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * gfnff is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with gfnff. If not, see <https://www.gnu.org/licenses/>.
 */

/*
 * Row kernels of the GFN-FF energy and gradient: the pair terms of one atom i
 * with its partners j, as loops without dependencies between iterations on
 * contiguous arrays (called from gfnff_engrad.F90, gfnff_gdisp0.f90 and
 * gfnff_cn.F90, interfaces in gfnff_vecmath.f90).
 *
 * They are in C, and in one file, for one reason: every kernel is compiled
 * here for three instruction sets, x86-64 baseline (SSE2, two numbers per
 * operation), AVX2 (four) and AVX-512 (eight), and the best one the CPU has
 * is chosen once, when the program starts. A wider instruction set does the
 * same IEEE operations on more elements at a time: there is no fused
 * multiply-add and no reordering in any of the three versions, so all of them
 * return the same bytes, those of the scalar loop (each expression below is
 * written in the order of the Fortran loop over pairs it stands for).
 * GFNFF_KERNELS = base | avx2 | avx512 in the environment limits the choice.
 *
 * With another compiler than GCC, or on another architecture, there is only
 * the plain version.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* exp, erf and pow of an array with the values of the C library
   (gfnff_vexp.c, gfnff_verf.c, gfnff_vpow.c) */
void gfnff_vexp (int n, double *x);
void gfnff_verf (int n, double *x);
void gfnff_vpow (int n, double *x, double y);

#if defined(__GNUC__) && !defined(__clang__)
/* No a*b+c as one operation (it rounds once instead of twice); vector code for
   every loop that is marked; sqrt as an instruction; a division may be
   computed for an element whose result is not used (needed for the loops with
   a condition to become vector code; it changes no value).  */
#pragma GCC optimize ("O3", "fp-contract=off", "no-math-errno", "no-trapping-math")
#define ALWAYS_INLINE static inline __attribute__ ((always_inline))
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#define ALWAYS_INLINE static inline __attribute__ ((always_inline))
#else
#define ALWAYS_INLINE static inline
#endif

#define K_STR_(x) #x
#define K_STR(x) K_STR_ (x)
#ifdef _OPENMP
#define SIMD_LOOP _Pragma ("omp simd")
#define SIMD_LOOP_SUM(v) _Pragma (K_STR (omp simd reduction (+ : v)))
#elif defined(__GNUC__) && !defined(__clang__)
#define SIMD_LOOP _Pragma ("GCC ivdep")
#define SIMD_LOOP_SUM(v) _Pragma ("GCC ivdep")
#else
#define SIMD_LOOP
#define SIMD_LOOP_SUM(v)
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define K_MULTI 1
#define K_AVX2 __attribute__ ((target ("avx2")))
#define K_AVX512 \
  __attribute__ ((target ("avx512f,avx512dq,avx512vl,avx512bw,prefer-vector-width=512")))
#else
#define K_MULTI 0
#endif

/* The square root of a number that is not negative (a distance).  Written so
   that the compiler sees that: the sqrt of the C library sets errno for a
   negative argument, which stands in the way of vector code, and fabs changes
   nothing for the arguments in question.  */
ALWAYS_INLINE double
sqrt_nn (double x)
{
  return sqrt (fabs (x));
}

typedef const double *restrict cdp; /* an input array */
typedef double *restrict dp;        /* an output or work array */
typedef const int *restrict cip;

/* Some sums over the partners of an atom must be formed in the order of the
   partners (a sum of floating-point numbers depends on its order), one
   addition after the other, each waiting for the one before.  The kernels
   that return such sums compute the terms of K_CHUNK partners as vector code
   and then add them, so that the processor works on the terms of the next
   partners while the additions wait.  */
#define K_CHUNK 8

/* ------------------------------------------------------------------------- */
/* Distances of atom i (at xi, yi, zi) to its partners j = 0..m-1: r2[j] the
   squared distance and r[j] the distance.  Returns the number of partners
   with r2 < thr.  */

ALWAYS_INLINE int
dist_row_body (int m, double xi, double yi, double zi, cdp x, cdp y, cdp z,
               double thr, dp r2, dp r)
{
  int cnt = 0;
  SIMD_LOOP_SUM (cnt)
  for (int j = 0; j < m; j++)
    {
      double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
      double s = dx * dx + dy * dy + dz * dz;
      r2[j] = s;
      r[j] = sqrt (s);
      cnt += (s < thr);
    }
  return cnt;
}

/* Number of elements of r2 that are <= thr.  */

ALWAYS_INLINE int
count_le_body (int m, cdp r2, double thr)
{
  int cnt = 0;
  SIMD_LOOP_SUM (cnt)
  for (int j = 0; j < m; j++)
    cnt += (r2[j] <= thr);
  return cnt;
}

/* ------------------------------------------------------------------------- */
/* Non-bonded repulsion of atom i with the partners j = 0..m-1 as they are
   stored (none is left out): t16 = rab**1.5, t8 = t16*alp,
   t26 = exp(-t8)*repz(i)*repz(j)*repscal, energy e = t26/rab and
   r3 = (r_i-r_j)*t26*(1.5*t8+1)/t16**2.  A partner counts if r2 <= thr and
   it is not bonded to i (bp != 1); for the others e and r3 are zero (their
   exponent is replaced by a harmless one).  r3 is added to the gradients of
   the partners (gsx, gsy, gsz).  ex is a work array.  (Everything is computed
   for every partner and then selected, one condition after the other, with bp
   as a floating-point number: the form that becomes vector code with SSE2
   too.)  */

#define REP_PAIR(k)                                                           \
  {                                                                           \
    double t16 = e[k];                                                        \
    double t19 = t16 * t16;                                                   \
    double t8 = t16 * alp[k];                                                 \
    double t26 = ((ex[k] * zi_rep) * zj_rep[k]) * repscal;                    \
    double t27 = (t26 * (1.5 * t8 + 1.0)) / t19;                              \
    double ee = t26 / rab[k];                                                 \
    double px = (xi - xj[k]) * t27;                                           \
    double py = (yi - yj[k]) * t27;                                           \
    double pz = (zi - zj[k]) * t27;                                           \
    double bonded = (double) bp[k];                                           \
    double in = (r2[k] <= thr) ? 1.0 : 0.0;                                   \
    in = (bonded != 1.0) ? in : 0.0;                                          \
    ee = (in != 0.0) ? ee : 0.0;                                              \
    px = (in != 0.0) ? px : 0.0;                                              \
    py = (in != 0.0) ? py : 0.0;                                              \
    pz = (in != 0.0) ? pz : 0.0;                                              \
    e[k] = ee;                                                                \
    r3x[k] = px;                                                              \
    r3y[k] = py;                                                              \
    r3z[k] = pz;                                                              \
    gsx[k] = gsx[k] + px;                                                     \
    gsy[k] = gsy[k] + py;                                                     \
    gsz[k] = gsz[k] + pz;                                                     \
  }

/* the sums in the order of the partners: energy and gradient of atom i */
#define REP_SUMS(k)                                                           \
  {                                                                           \
    er += e[k];                                                               \
    ax -= r3x[k];                                                             \
    ay -= r3y[k];                                                             \
    az -= r3z[k];                                                             \
  }

ALWAYS_INLINE void
rep_dense_body (int m, double xi, double yi, double zi, double zi_rep,
                double repscal, cdp xj, cdp yj, cdp zj, cdp r2, cdp rab,
                cdp alp, cdp zj_rep, cip bp, double thr, dp ex, dp e, dp r3x,
                dp r3y, dp r3z, dp gsx, dp gsy, dp gsz, dp erep, dp gacc)
{
  SIMD_LOOP
  for (int k = 0; k < m; k++)
    {
      double t16 = rab[k] * sqrt_nn (rab[k]);
      double v = -(t16 * alp[k]);
      double bonded = (double) bp[k];
      e[k] = t16;
      v = (r2[k] <= thr) ? v : -1.0;
      v = (bonded != 1.0) ? v : -1.0;
      ex[k] = v;
    }
  gfnff_vexp (m, ex);
  /* the terms of K_CHUNK partners, then their part of the ordered sums (see
     K_CHUNK) */
  double er = *erep, ax = 0.0, ay = 0.0, az = 0.0;
  int k0 = 0;
  for (; k0 + K_CHUNK <= m; k0 += K_CHUNK)
    {
      SIMD_LOOP
      for (int k = k0; k < k0 + K_CHUNK; k++)
        REP_PAIR (k)
      for (int k = k0; k < k0 + K_CHUNK; k++)
        REP_SUMS (k)
    }
  SIMD_LOOP
  for (int k = k0; k < m; k++)
    REP_PAIR (k)
  for (int k = k0; k < m; k++)
    REP_SUMS (k)
  *erep = er;
  gacc[0] = ax;
  gacc[1] = ay;
  gacc[2] = az;
}

/* The same for m partners that were collected (all of them count): e and r3
   only.  */

ALWAYS_INLINE void
rep_list_body (int m, double xi, double yi, double zi, double zi_rep,
               double repscal, cdp xj, cdp yj, cdp zj, cdp rab, cdp alp,
               cdp zj_rep, dp ex, dp e, dp r3x, dp r3y, dp r3z)
{
  SIMD_LOOP
  for (int k = 0; k < m; k++)
    {
      double t16 = rab[k] * sqrt_nn (rab[k]);
      e[k] = t16;
      ex[k] = -(t16 * alp[k]);
    }
  gfnff_vexp (m, ex);
  SIMD_LOOP
  for (int k = 0; k < m; k++)
    {
      double t16 = e[k];
      double t19 = t16 * t16;
      double t8 = t16 * alp[k];
      double t26 = ((ex[k] * zi_rep) * zj_rep[k]) * repscal;
      double t27 = (t26 * (1.5 * t8 + 1.0)) / t19;
      e[k] = t26 / rab[k];
      r3x[k] = (xi - xj[k]) * t27;
      r3y[k] = (yi - yj[k]) * t27;
      r3z[k] = (zi - zj[k]) * t27;
    }
}

/* ------------------------------------------------------------------------- */
/* EEQ pair terms of atom i (charge qi) with j = 0..m-1:
   dd = (2*gam*exp(-gam**2*r2)/(sqrtpi*r2) - erf/(rab*r2))*qi*qj and
   r3 = (r_i-r_j)*dd, with eeq[2j] = gam and eeq[2j+1] = erf(gam*rab).  r3 is
   subtracted from the gradients of the partners.  The exponent is limited to
   -100: from gam**2*r2 = 42.25 on the first term of dd is less than half a
   unit in the last place of the second, so dd is the same for any smaller
   value of the exponential (which would be a subnormal number or zero from
   708 on: slow to compute with).  */

static const double k_sqrtpi = 1.77245385091;

#define ES_PAIR(j)                                                            \
  {                                                                           \
    double g = eeq[2 * (j)], erfv = eeq[2 * (j) + 1];                         \
    double dd = ((((2.0 * g) * ex[j]) / (k_sqrtpi * r2[j])                    \
                  - erfv / (rab[j] * r2[j]))                                  \
                 * qi)                                                        \
                * qj[j];                                                      \
    double px = (xi - xj[j]) * dd;                                            \
    double py = (yi - yj[j]) * dd;                                            \
    double pz = (zi - zj[j]) * dd;                                            \
    r3x[j] = px;                                                              \
    r3y[j] = py;                                                              \
    r3z[j] = pz;                                                              \
    gsx[j] = gsx[j] - px;                                                     \
    gsy[j] = gsy[j] - py;                                                     \
    gsz[j] = gsz[j] - pz;                                                     \
  }

ALWAYS_INLINE void
es_row_body (int m, double xi, double yi, double zi, double qi, cdp xj,
             cdp yj, cdp zj, cdp qj, cdp r2, cdp rab, cdp eeq, dp ex, dp r3x,
             dp r3y, dp r3z, dp gsx, dp gsy, dp gsz, dp gacc)
{
  SIMD_LOOP
  for (int j = 0; j < m; j++)
    {
      double g = eeq[2 * j];
      double v = -((g * g) * r2[j]);
      ex[j] = v > -100.0 ? v : -100.0;
    }
  gfnff_vexp (m, ex);
  /* the terms of K_CHUNK partners, then their part of the ordered sums (see
     K_CHUNK) */
  double ax = 0.0, ay = 0.0, az = 0.0;
  int j0 = 0;
  for (; j0 + K_CHUNK <= m; j0 += K_CHUNK)
    {
      SIMD_LOOP
      for (int j = j0; j < j0 + K_CHUNK; j++)
        ES_PAIR (j)
      for (int j = j0; j < j0 + K_CHUNK; j++)
        {
          ax += r3x[j];
          ay += r3y[j];
          az += r3z[j];
        }
    }
  SIMD_LOOP
  for (int j = j0; j < m; j++)
    ES_PAIR (j)
  for (int j = j0; j < m; j++)
    {
      ax += r3x[j];
      ay += r3y[j];
      az += r3z[j];
    }
  gacc[0] = ax;
  gacc[1] = ay;
  gacc[2] = az;
}

/* ------------------------------------------------------------------------- */
/* EEQ matrix elements of atom i with j = 0..m-1: eeq[2j] = gam[j],
   eeq[2j+1] = erf(gam[j]*r[j]) and acol[j] = eeq[2j+1]/r[j].  */

ALWAYS_INLINE void
eeq_row_body (int m, cdp gam, cdp r, dp eeq, dp acol)
{
  SIMD_LOOP
  for (int j = 0; j < m; j++)
    acol[j] = gam[j] * r[j];
  gfnff_verf (m, acol);
  SIMD_LOOP
  for (int j = 0; j < m; j++)
    {
      double v = acol[j];
      eeq[2 * j] = gam[j];
      eeq[2 * j + 1] = v;
      acol[j] = v / r[j];
    }
}

/* ------------------------------------------------------------------------- */
/* D3 pair terms of atom i with m partners j: ev = dE, gx, gy, gz = dG,
   di = dc6i*disp, dj = dc6j*disp per pair.  tj is the element type of each
   partner (counted from 1); r03c, r04c and rrc hold r0**3, r0**4 and
   2*r4r2ij for the type of atom i and each partner type.  */

#define D3_PAIR                                                               \
  double rx = xi - xj[k], ry = yi - yj[k], rz = zi - zj[k];                   \
  double r2 = rx * rx + ry * ry + rz * rz;                                    \
  int t = tj[k] - 1;                                                          \
  double rr = rrc[t];                                                         \
  double r4 = r2 * r2;                                                        \
  double t6 = 1.0 / (r4 * r2 + r03c[t]);                                      \
  double t8 = 1.0 / (r4 * r4 + r04c[t]);                                      \
  double d6 = -((6.0 * r4) * (t6 * t6));                                      \
  double d8 = -((8.0 * (r4 * r2)) * (t8 * t8));                               \
  double disp = ((t6 + rr * t8) * zeta[k]) * dispscale;                       \
  double ddisp = ((d6 + rr * d8) * zeta[k]) * dispscale;                      \
  double cd = -(c6[k] * ddisp);                                               \
  double e_ = (-(c6[k] * disp)) * 0.5;                                        \
  double gx_ = cd * rx, gy_ = cd * ry, gz_ = cd * rz;                         \
  double dj_ = dcj[k] * disp;                                                 \
  ev[k] = e_;                                                                 \
  gx[k] = gx_;                                                                \
  gy[k] = gy_;                                                                \
  gz[k] = gz_;                                                                \
  di[k] = dci[k] * disp;                                                      \
  dj[k] = dj_;

ALWAYS_INLINE void
d3_row_body (int m, double xi, double yi, double zi, cdp xj, cdp yj, cdp zj,
             cip tj, cdp r03c, cdp r04c, cdp rrc, cdp c6, cdp dci, cdp dcj,
             cdp zeta, double dispscale, dp ev, dp di, dp dj, dp gx, dp gy,
             dp gz)
{
  SIMD_LOOP
  for (int k = 0; k < m; k++)
    {
      D3_PAIR
    }
}

/* The same for the partners 0..m-1 as they are stored, with the terms added
   to them: energies += ev, dEdcn -= dj, gradient (gsx, gsy, gsz) -= dG.  */

ALWAYS_INLINE void
d3_dense_body (int m, double xi, double yi, double zi, cdp xj, cdp yj, cdp zj,
               cip tj, cdp r03c, cdp r04c, cdp rrc, cdp c6, cdp dci, cdp dcj,
               cdp zeta, double dispscale, dp ev, dp di, dp dj, dp gx, dp gy,
               dp gz, dp energies, dp dEdcn, dp gsx, dp gsy, dp gsz)
{
  SIMD_LOOP
  for (int k = 0; k < m; k++)
    {
      D3_PAIR
      energies[k] = energies[k] + e_;
      dEdcn[k] = dEdcn[k] - dj_;
      gsx[k] = gsx[k] - gx_;
      gsy[k] = gsy[k] - gy_;
      gsz[k] = gsz[k] - gz_;
    }
}

/* C6 of atom i with j = 0..m-1 and its derivatives with respect to the
   coordination numbers of i and j:
     c6[j] = sum_r gw[r]*u[j + r*ld], dci[j] = sum_r dgw[r]*u[j + r*ld],
     dcj[j] = sum_r gw[r]*ud[j + r*ld],
   each sum from zero in the order of the references r = 0..nr-1 of atom i
   (u and ud: the sums over the references of j, one column per r).  */

#define C6_REF(r)                                                             \
  a = a + gw[r] * u[j + (r) * (ptrdiff_t) ld];                                            \
  b = b + dgw[r] * u[j + (r) * (ptrdiff_t) ld];                                           \
  c = c + gw[r] * ud[j + (r) * (ptrdiff_t) ld];

#define C6_LOOP(refs)                                                         \
  SIMD_LOOP                                                                   \
  for (int j = 0; j < m; j++)                                                 \
    {                                                                         \
      double a = 0.0, b = 0.0, c = 0.0;                                       \
      refs c6[j] = a;                                                         \
      dci[j] = b;                                                             \
      dcj[j] = c;                                                             \
    }

ALWAYS_INLINE void
c6_row_body (int m, int nr, cdp gw, cdp dgw, cdp u, cdp ud, int ld, dp c6,
             dp dci, dp dcj)
{
  switch (nr)
    {
    case 1:
      C6_LOOP (C6_REF (0))
      break;
    case 2:
      C6_LOOP (C6_REF (0) C6_REF (1))
      break;
    case 3:
      C6_LOOP (C6_REF (0) C6_REF (1) C6_REF (2))
      break;
    case 4:
      C6_LOOP (C6_REF (0) C6_REF (1) C6_REF (2) C6_REF (3))
      break;
    case 5:
      C6_LOOP (C6_REF (0) C6_REF (1) C6_REF (2) C6_REF (3) C6_REF (4))
      break;
    case 6:
      C6_LOOP (C6_REF (0) C6_REF (1) C6_REF (2) C6_REF (3) C6_REF (4)
               C6_REF (5))
      break;
    case 7:
      C6_LOOP (C6_REF (0) C6_REF (1) C6_REF (2) C6_REF (3) C6_REF (4)
               C6_REF (5) C6_REF (6))
      break;
    default:
      /* any number of references: one after the other */
      SIMD_LOOP
      for (int j = 0; j < m; j++)
        {
          c6[j] = 0.0;
          dci[j] = 0.0;
          dcj[j] = 0.0;
        }
      for (int r = 0; r < nr; r++)
        {
          double g = gw[r], d = dgw[r];
          const double *restrict ur = u + r * (ptrdiff_t) ld;
          const double *restrict udr = ud + r * (ptrdiff_t) ld;
          SIMD_LOOP
          for (int j = 0; j < m; j++)
            {
              c6[j] = c6[j] + g * ur[j];
              dci[j] = dci[j] + d * ur[j];
              dcj[j] = dcj[j] + g * udr[j];
            }
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Terms of the CN gradient of atom i with m partners j:
   p = f * derfCN/dr * (r_j - r_i)/r,
   derfCN/dr = kn/sqrtpi*exp(-kn**2*dr**2)/r0, dr = (r-r0)/r0, kn = -7.5.
   ex is a work array.  */

ALWAYS_INLINE void
cn_grad_row_body (int m, double xi, double yi, double zi, cdp xj, cdp yj,
                  cdp zj, cdp r, cdp r0, cdp f, dp ex, dp px, dp py, dp pz)
{
  static const double kn2 = 7.5 * 7.5;
  static const double knsp = -7.5 / 1.77245385091;
  SIMD_LOOP
  for (int k = 0; k < m; k++)
    {
      double dr = (r[k] - r0[k]) / r0[k];
      ex[k] = -((kn2 * dr) * dr);
    }
  gfnff_vexp (m, ex);
  SIMD_LOOP
  for (int k = 0; k < m; k++)
    {
      double derivative = (knsp * ex[k]) / r0[k];
      px[k] = f[k] * ((derivative * (xj[k] - xi)) / r[k]);
      py[k] = f[k] * ((derivative * (yj[k] - yi)) / r[k]);
      pz[k] = f[k] * ((derivative * (zj[k] - zi)) / r[k]);
    }
}

/* ------------------------------------------------------------------------- */
/* Bonded three-body (ATM) terms of n triples i, j, k.  Input, one column of
   length ld per quantity: the squared distances r2ij, r2jk, r2ik, the
   distances sij, sjk, sik, the strength c9 and the vectors r_j-r_i, r_k-r_i,
   r_k-r_j (x, y, z each).  Output columns: the energy, the gradients of the
   atoms i, j and k (x, y, z each), and one work column.
     rijk3 = r2ij*r2jk*r2ik, rav3 = rijk3**1.5,
     energy = c9*(0.375*ijmk*imjk*mijk/rijk3+1)/rav3
   and its derivatives with respect to the three distances, as in the loop over
   triples this stands for.  */

/* the polynomial of the derivative with respect to the distance whose square
   is a; b and c are the squares of the other two */
#define BATM_P(a, b, c)                                                       \
  (((((a) * (a)) * (a) + ((a) * (a)) * ((b) + (c)))                           \
    + (a) * ((3.0 * ((b) * (b)) + (2.0 * (b)) * (c)) + 3.0 * ((c) * (c))))    \
   - (5.0 * (((b) - (c)) * ((b) - (c)))) * ((b) + (c)))

ALWAYS_INLINE void
batm_body (int n, int ld, cdp in, dp out)
{
  const ptrdiff_t l = ld;
  cdp r2ij = in, r2jk = in + l, r2ik = in + 2 * l;
  cdp sij = in + 3 * l, sjk = in + 4 * l, sik = in + 5 * l, c9 = in + 6 * l;
  cdp ijx = in + 7 * l, ijy = in + 8 * l, ijz = in + 9 * l;
  cdp ikx = in + 10 * l, iky = in + 11 * l, ikz = in + 12 * l;
  cdp jkx = in + 13 * l, jky = in + 14 * l, jkz = in + 15 * l;
  dp e = out;
  dp g1x = out + l, g1y = out + 2 * l, g1z = out + 3 * l;
  dp g2x = out + 4 * l, g2y = out + 5 * l, g2z = out + 6 * l;
  dp g3x = out + 7 * l, g3y = out + 8 * l, g3z = out + 9 * l;
  dp rav3 = out + 10 * l;

  SIMD_LOOP
  for (int t = 0; t < n; t++)
    rav3[t] = (r2ij[t] * r2jk[t]) * r2ik[t];
  gfnff_vpow (n, rav3, 1.5);
  SIMD_LOOP
  for (int t = 0; t < n; t++)
    {
      double a = r2ij[t], b = r2jk[t], c = r2ik[t];
      double mijk = (-a + b) + c;
      double imjk = (a - b) + c;
      double ijmk = (a + b) - c;
      double rijk3 = (a * b) * c;
      double r9 = rav3[t];
      double ang = (((0.375 * ijmk) * imjk) * mijk) / rijk3;
      double angr9 = (ang + 1.0) / r9;
      /* dE/dr of the three distances (drij = -dang*c9 with
         dang = -0.375*P/(r*rijk3*rav3)) */
      double drij = ((0.375 * BATM_P (a, b, c)) / ((sij[t] * rijk3) * r9)) * c9[t];
      double drjk = ((0.375 * BATM_P (b, c, a)) / ((sjk[t] * rijk3) * r9)) * c9[t];
      double drik = ((0.375 * BATM_P (c, b, a)) / ((sik[t] * rijk3) * r9)) * c9[t];
      double ax = (drij * ijx[t]) / sij[t];
      double ay = (drij * ijy[t]) / sij[t];
      double az = (drij * ijz[t]) / sij[t];
      double bx = (drik * ikx[t]) / sik[t];
      double by = (drik * iky[t]) / sik[t];
      double bz = (drik * ikz[t]) / sik[t];
      double cx = (drjk * jkx[t]) / sjk[t];
      double cy = (drjk * jky[t]) / sjk[t];
      double cz = (drjk * jkz[t]) / sjk[t];
      e[t] = c9[t] * angr9;
      g1x[t] = ax + bx;
      g1y[t] = ay + by;
      g1z[t] = az + bz;
      g2x[t] = cx - ax;
      g2y[t] = cy - ay;
      g2z[t] = cz - az;
      g3x[t] = -bx - cx;
      g3y[t] = -by - cy;
      g3z[t] = -bz - cz;
    }
}

/* ------------------------------------------------------------------------- */
/* The versions and the choice between them.  */

#define P_DIST                                                                \
  (int m, double xi, double yi, double zi, cdp x, cdp y, cdp z, double thr,   \
   dp r2, dp r)
#define A_DIST (m, xi, yi, zi, x, y, z, thr, r2, r)
#define P_COUNT (int m, cdp r2, double thr)
#define A_COUNT (m, r2, thr)
#define P_REPD                                                                \
  (int m, double xi, double yi, double zi, double zi_rep, double repscal,     \
   cdp xj, cdp yj, cdp zj, cdp r2, cdp rab, cdp alp, cdp zj_rep, cip bp,      \
   double thr, dp ex, dp e, dp r3x, dp r3y, dp r3z, dp gsx, dp gsy, dp gsz,   \
   dp erep, dp gacc)
#define A_REPD                                                                \
  (m, xi, yi, zi, zi_rep, repscal, xj, yj, zj, r2, rab, alp, zj_rep, bp, thr, \
   ex, e, r3x, r3y, r3z, gsx, gsy, gsz, erep, gacc)
#define P_REPL                                                                \
  (int m, double xi, double yi, double zi, double zi_rep, double repscal,     \
   cdp xj, cdp yj, cdp zj, cdp rab, cdp alp, cdp zj_rep, dp ex, dp e, dp r3x, \
   dp r3y, dp r3z)
#define A_REPL                                                                \
  (m, xi, yi, zi, zi_rep, repscal, xj, yj, zj, rab, alp, zj_rep, ex, e, r3x,  \
   r3y, r3z)
#define P_ES                                                                  \
  (int m, double xi, double yi, double zi, double qi, cdp xj, cdp yj, cdp zj, \
   cdp qj, cdp r2, cdp rab, cdp eeq, dp ex, dp r3x, dp r3y, dp r3z, dp gsx,   \
   dp gsy, dp gsz, dp gacc)
#define A_ES                                                                  \
  (m, xi, yi, zi, qi, xj, yj, zj, qj, r2, rab, eeq, ex, r3x, r3y, r3z, gsx,   \
   gsy, gsz, gacc)
#define P_EEQ (int m, cdp gam, cdp r, dp eeq, dp acol)
#define A_EEQ (m, gam, r, eeq, acol)
#define P_D3                                                                  \
  (int m, double xi, double yi, double zi, cdp xj, cdp yj, cdp zj, cip tj,    \
   cdp r03c, cdp r04c, cdp rrc, cdp c6, cdp dci, cdp dcj, cdp zeta,           \
   double dispscale, dp ev, dp di, dp dj, dp gx, dp gy, dp gz)
#define A_D3                                                                  \
  (m, xi, yi, zi, xj, yj, zj, tj, r03c, r04c, rrc, c6, dci, dcj, zeta,        \
   dispscale, ev, di, dj, gx, gy, gz)
#define P_D3D                                                                 \
  (int m, double xi, double yi, double zi, cdp xj, cdp yj, cdp zj, cip tj,    \
   cdp r03c, cdp r04c, cdp rrc, cdp c6, cdp dci, cdp dcj, cdp zeta,           \
   double dispscale, dp ev, dp di, dp dj, dp gx, dp gy, dp gz, dp energies,   \
   dp dEdcn, dp gsx, dp gsy, dp gsz)
#define A_D3D                                                                 \
  (m, xi, yi, zi, xj, yj, zj, tj, r03c, r04c, rrc, c6, dci, dcj, zeta,        \
   dispscale, ev, di, dj, gx, gy, gz, energies, dEdcn, gsx, gsy, gsz)
#define P_C6                                                                  \
  (int m, int nr, cdp gw, cdp dgw, cdp u, cdp ud, int ld, dp c6, dp dci,      \
   dp dcj)
#define A_C6 (m, nr, gw, dgw, u, ud, ld, c6, dci, dcj)
#define P_BATM (int n, int ld, cdp in, dp out)
#define A_BATM (n, ld, in, out)
#define P_CNG                                                                 \
  (int m, double xi, double yi, double zi, cdp xj, cdp yj, cdp zj, cdp r,     \
   cdp r0, cdp f, dp ex, dp px, dp py, dp pz)
#define A_CNG (m, xi, yi, zi, xj, yj, zj, r, r0, f, ex, px, py, pz)

/* one version of every kernel: SFX is the suffix of the names, ATTR the
   instruction set */
#define K_VERSION(SFX, ATTR)                                                  \
  ATTR static int dist_row##SFX P_DIST { return dist_row_body A_DIST; }       \
  ATTR static int count_le##SFX P_COUNT { return count_le_body A_COUNT; }     \
  ATTR static void rep_dense##SFX P_REPD { rep_dense_body A_REPD; }           \
  ATTR static void rep_list##SFX P_REPL { rep_list_body A_REPL; }             \
  ATTR static void es_row##SFX P_ES { es_row_body A_ES; }                     \
  ATTR static void eeq_row##SFX P_EEQ { eeq_row_body A_EEQ; }                 \
  ATTR static void d3_row##SFX P_D3 { d3_row_body A_D3; }                     \
  ATTR static void d3_dense##SFX P_D3D { d3_dense_body A_D3D; }               \
  ATTR static void c6_row##SFX P_C6 { c6_row_body A_C6; }                     \
  ATTR static void cn_grad_row##SFX P_CNG { cn_grad_row_body A_CNG; }         \
  ATTR static void batm##SFX P_BATM { batm_body A_BATM; }                     \
  static const struct kernels kernels##SFX                                    \
    = { dist_row##SFX, count_le##SFX,    rep_dense##SFX, rep_list##SFX,       \
        es_row##SFX,   eeq_row##SFX,     d3_row##SFX,    d3_dense##SFX,       \
        c6_row##SFX,   cn_grad_row##SFX, batm##SFX };

struct kernels
{
  int (*dist_row) P_DIST;
  int (*count_le) P_COUNT;
  void (*rep_dense) P_REPD;
  void (*rep_list) P_REPL;
  void (*es_row) P_ES;
  void (*eeq_row) P_EEQ;
  void (*d3_row) P_D3;
  void (*d3_dense) P_D3D;
  void (*c6_row) P_C6;
  void (*cn_grad_row) P_CNG;
  void (*batm) P_BATM;
};

K_VERSION (_base, )
#if K_MULTI
K_VERSION (_avx2, K_AVX2)
K_VERSION (_avx512, K_AVX512)
#endif

/* The kernels in use: the plain ones unless kernels_choose () (run before
   main) finds better ones.  */
static const struct kernels *K = &kernels_base;
static int k_level = 0;

#if K_MULTI
__attribute__ ((constructor)) static void
kernels_choose (void)
{
  int max = 2;
  const char *s = getenv ("GFNFF_KERNELS");
  if (s != NULL)
    {
      if (strcmp (s, "base") == 0)
        max = 0;
      else if (strcmp (s, "avx2") == 0)
        max = 1;
    }
  __builtin_cpu_init ();
  if (max >= 2 && __builtin_cpu_supports ("avx512f")
      && __builtin_cpu_supports ("avx512dq")
      && __builtin_cpu_supports ("avx512vl")
      && __builtin_cpu_supports ("avx512bw"))
    {
      K = &kernels_avx512;
      k_level = 2;
    }
  else if (max >= 1 && __builtin_cpu_supports ("avx2"))
    {
      K = &kernels_avx2;
      k_level = 1;
    }
}
#endif

/* 0 = baseline, 1 = AVX2, 2 = AVX-512 */
int
gfnff_kernel_level (void)
{
  return k_level;
}

/* ------------------------------------------------------------------------- */
/* What Fortran calls.  */

int
gfnff_k_dist_row P_DIST
{
  return K->dist_row A_DIST;
}

int
gfnff_k_count_le P_COUNT
{
  return K->count_le A_COUNT;
}

void
gfnff_k_rep_dense P_REPD
{
  K->rep_dense A_REPD;
}

void
gfnff_k_rep_list P_REPL
{
  K->rep_list A_REPL;
}

void
gfnff_k_es_row P_ES
{
  K->es_row A_ES;
}

void
gfnff_k_eeq_row P_EEQ
{
  K->eeq_row A_EEQ;
}

void
gfnff_k_d3_row P_D3
{
  K->d3_row A_D3;
}

void
gfnff_k_d3_dense P_D3D
{
  K->d3_dense A_D3D;
}

void
gfnff_k_c6_row P_C6
{
  K->c6_row A_C6;
}

void
gfnff_k_cn_grad_row P_CNG
{
  K->cn_grad_row A_CNG;
}

void
gfnff_k_batm P_BATM
{
  K->batm A_BATM;
}

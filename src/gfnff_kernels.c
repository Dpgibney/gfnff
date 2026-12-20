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
 * Kernels of the GFN-FF energy and gradient: the pair terms of one atom i
 * with its partners j, and blocks of three-body, angle and torsion terms, as
 * loops without dependencies between iterations on contiguous arrays (called
 * from gfnff_engrad.F90, gfnff_gdisp0.f90 and gfnff_cn.F90, interfaces in
 * gfnff_vecmath.f90).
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
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* exp, erf and pow of an array with the values of the C library
   (gfnff_vexp.c, gfnff_verf.c, gfnff_vpow.c) */
void gfnff_vexp (int n, double *x);
void gfnff_verf (int n, double *x);
void gfnff_vpow (int n, double *x, double y);
/* log of an array with the values of the C library (gfnff_vlog.c) */
void gfnff_vlog (int n, const double *x, double *y);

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
#define SIMD_LOOP_SUM2(v, w) _Pragma (K_STR (omp simd reduction (+ : v, w)))
#define SIMD_LOOP_MIN(v) _Pragma (K_STR (omp simd reduction (min : v)))
#define SIMD_LOOP_MAX(v) _Pragma (K_STR (omp simd reduction (max : v)))
#elif defined(__GNUC__) && !defined(__clang__)
#define SIMD_LOOP _Pragma ("GCC ivdep")
#define SIMD_LOOP_SUM(v) _Pragma ("GCC ivdep")
#define SIMD_LOOP_SUM2(v, w) _Pragma ("GCC ivdep")
#define SIMD_LOOP_MIN(v) _Pragma ("GCC ivdep")
#define SIMD_LOOP_MAX(v) _Pragma ("GCC ivdep")
#else
#define SIMD_LOOP
#define SIMD_LOOP_SUM(v)
#define SIMD_LOOP_SUM2(v, w)
#define SIMD_LOOP_MIN(v)
#define SIMD_LOOP_MAX(v)
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define K_MULTI 1
#define K_AVX2 __attribute__ ((target ("avx2")))
#define K_AVX512 \
  __attribute__ ((target ("avx512f,avx512dq,avx512vl,avx512bw,prefer-vector-width=512")))
#define K_AVX2_FMA __attribute__ ((target ("avx2,fma")))
#define K_AVX512_FMA \
  __attribute__ ((target ("avx512f,avx512dq,avx512vl,avx512bw,fma,prefer-vector-width=512")))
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
/* The squared distance of two atoms from the differences of their
   coordinates.  It is not kept for all pairs: that array was a seventh of
   what an energy call writes, and the memory a call goes through is what
   limits several of them running side by side.  Whoever needs the number
   forms it again, and it is the same number every time and everywhere (here,
   in gfnff_engrad.F90 and in gfnff_ini2.f90): the differences may have the
   other sign, which changes no square, and then it is the same three products
   and two sums in this order, without a fused multiply-add.  */

ALWAYS_INLINE double
sqdist (double dx, double dy, double dz)
{
  return dx * dx + dy * dy + dz * dz;
}

/* Distances r[j] of atom i (at xi, yi, zi) to its partners j = 0..m-1.
   Returns the number of partners with a squared distance < thr, and in *nle
   the number of those with one <= thr2.  */

ALWAYS_INLINE int
dist_row_body (int m, double xi, double yi, double zi, cdp x, cdp y, cdp z,
               double thr, double thr2, dp r, int *restrict nle)
{
  int cnt = 0, cnt2 = 0;
  SIMD_LOOP_SUM2 (cnt, cnt2)
  for (int j = 0; j < m; j++)
    {
      double s = sqdist (xi - x[j], yi - y[j], zi - z[j]);
      r[j] = sqrt (s);
      cnt += (s < thr);
      cnt2 += (s <= thr2);
    }
  *nle = cnt2;
  return cnt;
}

/* ------------------------------------------------------------------------- */
/* The lists of hydrogen bonds (gfnff_hbset0, gfnff_hbset in gfnff_ini2.f90).
   For every pair A,B of a list of pairs whose squared distance is not above
   a cutoff, and every hydrogen of a list of hydrogens:
     - the hydrogen is bonded to A, and A and B are not bonded to each other:
       an entry (A,B,H) of the list of the bonded hydrogens (list 2);
     - else it is bonded to B, and A and B are not bonded: (B,A,H) in list 2;
     - else, if the three squared distances, (AB + AH) + BH, are below a
       second cutoff: (A,B,H) in list 1.
   What belongs to one atom, its squared distances to the hydrogens and which
   of them are bonded to it, is put into a row when the atom first appears in
   a pair within the cutoff (hb_rows); the question for one pair is then a
   loop over two rows.  The squared distances are the numbers of sqdist.

   hb_rows: for atom a and the hydrogens h[0..m-1] (numbers from 1): r2[k],
   the squared distance, and b[k] = 1 if bpair of the two atoms is 1 (they
   are bonded), else 0.  bpair is the packed triangle over all pairs, the
   pair of the atoms i >= j at j + i*(i-1)/2, counted from 1.
   A row has mp >= m numbers, mp a multiple of HB_BLOCK: the loop over the
   hydrogens of a pair then runs in whole blocks, which matters because m is
   small (a few hydrogens) and the loop is run for every pair.  The numbers
   past m belong to no hydrogen and never count: not bonded, and infinitely
   far away.  */

#define HB_BLOCK 8

ALWAYS_INLINE void
hb_rows (int m, int mp, cip h, cdp xyz, cip bpair, int a, dp r2, dp b)
{
  const double xa = xyz[3 * (ptrdiff_t) (a - 1)];
  const double ya = xyz[3 * (ptrdiff_t) (a - 1) + 1];
  const double za = xyz[3 * (ptrdiff_t) (a - 1) + 2];
  for (int k = 0; k < m; k++)
    {
      const ptrdiff_t nh = h[k];
      const double *p = xyz + 3 * (nh - 1);
      r2[k] = sqdist (xa - p[0], ya - p[1], za - p[2]);
      const ptrdiff_t lo = a < nh ? a : nh, hi = a < nh ? nh : a;
      b[k] = bpair[lo + hi * (hi - 1) / 2 - 1] == 1 ? 1.0 : 0.0;
    }
  for (int k = m; k < mp; k++)
    r2[k] = __builtin_inf (), b[k] = 0.0;
}

/* The loop over the pairs ab[2p], ab[2p+1], p < nab (atom numbers from 1).
   row[a-1] is the row of atom a in r2 and b (nhp numbers each, nhp = nh
   rounded up to a multiple of HB_BLOCK), counted from
   1 and negative as long as the row is not filled.  *n1 and *n2 return the
   numbers of entries of the two lists; with fill != 0 the entries are also
   written to l1 and l2 (three atom numbers each), in the order of the pairs
   and, within a pair, of the hydrogens.  A pair is left out if rab2 > thr1,
   so one whose distance is not a number stays in (and gets its entries of
   list 2), as in the Fortran loops this replaces.  */

ALWAYS_INLINE void
hb_pairs_body (int nab, cip ab, int nh, cip h, cdp xyz, cip bpair, double thr1,
               double thr2, int *restrict row, dp r2, dp b, int fill,
               int *restrict l1, int *restrict l2, int *restrict n1,
               int *restrict n2)
{
  const int nhp = (nh + HB_BLOCK - 1) / HB_BLOCK * HB_BLOCK;
  int tot1 = 0, tot2 = 0;
  /* counting only: one counter per place of a block, added up at the end */
  long long acc1[HB_BLOCK] = { 0 }, acc2[HB_BLOCK] = { 0 };
  for (int p = 0; p < nab; p++)
    {
      const int i = ab[2 * p], j = ab[2 * p + 1];
      const double *xi = xyz + 3 * (ptrdiff_t) (i - 1);
      const double *xj = xyz + 3 * (ptrdiff_t) (j - 1);
      const double rab2 = sqdist (xi[0] - xj[0], xi[1] - xj[1], xi[2] - xj[2]);
      if (rab2 > thr1)
        continue;
      /* A and B not bonded to each other (the place of the pair as the
         Fortran loop took it: j + i*(i-1)/2, the list has i > j) */
      const int nb = bpair[j + (ptrdiff_t) i * (i - 1) / 2 - 1] != 1;
      int ri = row[i - 1], rj = row[j - 1];
      if (ri < 0)
        {
          ri = -ri, row[i - 1] = ri;
          hb_rows (nh, nhp, h, xyz, bpair, i, r2 + (ptrdiff_t) (ri - 1) * nhp,
                   b + (ptrdiff_t) (ri - 1) * nhp);
        }
      if (rj < 0)
        {
          rj = -rj, row[j - 1] = rj;
          hb_rows (nh, nhp, h, xyz, bpair, j, r2 + (ptrdiff_t) (rj - 1) * nhp,
                   b + (ptrdiff_t) (rj - 1) * nhp);
        }
      const double *restrict r2a = r2 + (ptrdiff_t) (ri - 1) * nhp;
      const double *restrict r2b = r2 + (ptrdiff_t) (rj - 1) * nhp;
      const double *restrict ba = b + (ptrdiff_t) (ri - 1) * nhp;
      const double *restrict bb = b + (ptrdiff_t) (rj - 1) * nhp;
      if (!fill)
        {
          const long long nbl = nb;
          for (int k0 = 0; k0 < nhp; k0 += HB_BLOCK)
            {
              SIMD_LOOP
              for (int t = 0; t < HB_BLOCK; t++)
                {
                  const long long bonded
                    = ((ba[k0 + t] != 0.0) | (bb[k0 + t] != 0.0)) & nbl;
                  const long long within
                    = (rab2 + r2a[k0 + t] + r2b[k0 + t]) < thr2;
                  acc2[t] += bonded;
                  acc1[t] += within & (bonded ^ 1);
                }
            }
          continue;
        }
      int cnt1 = 0, cnt2 = 0;
      for (int k0 = 0; k0 < nhp; k0 += HB_BLOCK)
        {
          SIMD_LOOP_SUM2 (cnt1, cnt2)
          for (int k = k0; k < k0 + HB_BLOCK; k++)
            {
              const int bonded = ((ba[k] != 0.0) | (bb[k] != 0.0)) & nb;
              const int within = (rab2 + r2a[k] + r2b[k]) < thr2;
              cnt2 += bonded;
              cnt1 += within & (bonded ^ 1);
            }
        }
      /* Most pairs have no entry, so the hydrogens are gone through one by
         one only for the others.  (Writing what an entry would be for every
         hydrogen and moving on only if it counts, without a branch, was
         tried: slower, by a tenth for cyclosporin and by 40% for
         decaalanine.)  */
      if (cnt1 | cnt2)
        for (int k = 0; k < nh; k++)
          {
            if (ba[k] != 0.0 && nb)
              {
                int *e = l2 + 3 * (ptrdiff_t) tot2++;
                e[0] = i, e[1] = j, e[2] = h[k];
              }
            else if (bb[k] != 0.0 && nb)
              {
                int *e = l2 + 3 * (ptrdiff_t) tot2++;
                e[0] = j, e[1] = i, e[2] = h[k];
              }
            else if ((rab2 + r2a[k] + r2b[k]) < thr2)
              {
                int *e = l1 + 3 * (ptrdiff_t) tot1++;
                e[0] = i, e[1] = j, e[2] = h[k];
              }
          }
    }
  if (!fill)
    for (int t = 0; t < HB_BLOCK; t++)
      tot1 += (int) acc1[t], tot2 += (int) acc2[t];
  *n1 = tot1;
  *n2 = tot2;
}


/* ------------------------------------------------------------------------- */
/* Non-bonded repulsion of atom i with the partners j = 0..m-1 as they are
   stored (none is left out): t16 = rab**1.5, t8 = t16*alp,
   t26 = exp(-t8)*repz(i)*repz(j)*repscal, energy e = t26/rab and
   r3 = (r_i-r_j)*t26*(1.5*t8+1)/t16**2.  A partner counts if its squared
   distance (sqdist) is <= thr and
   it is not bonded to i (bp != 1); for the others e and r3 are zero (their
   exponent is replaced by a harmless one).  r3 is added to the gradients of
   the partners (gsx, gsy, gsz).  ex is a work array; r3x holds the squared
   distance of a partner until its r3 is stored there.  (Everything is computed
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
    double in = (r3x[k] <= thr) ? 1.0 : 0.0;                                  \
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
                double repscal, cdp xj, cdp yj, cdp zj, cdp rab, cdp alp,
                cdp zj_rep, cip bp, double thr, dp ex, dp e, dp r3x, dp r3y,
                dp r3z, dp gsx, dp gsy, dp gsz, dp erep, dp gacc)
{
  SIMD_LOOP
  for (int k = 0; k < m; k++)
    {
      double t16 = rab[k] * sqrt_nn (rab[k]);
      double v = -(t16 * alp[k]);
      double bonded = (double) bp[k];
      double r2 = sqdist (xi - xj[k], yi - yj[k], zi - zj[k]);
      e[k] = t16;
      r3x[k] = r2;
      v = (r2 <= thr) ? v : -1.0;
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
   r3 = (r_i-r_j)*dd, with ef[j] = erf(gam[j]*rab[j]) and r2 the squared
   distance (sqdist; r3x holds it until r3 is stored there).  r3 is
   subtracted from the gradients of the partners.  The exponent is limited to
   -100: from gam**2*r2 = 42.25 on the first term of dd is less than half a
   unit in the last place of the second, so dd is the same for any smaller
   value of the exponential (which would be a subnormal number or zero from
   708 on: slow to compute with).  */

static const double k_sqrtpi = 1.77245385091;

#define ES_PAIR(j)                                                            \
  {                                                                           \
    double g = gam[j], erfv = ef[j];                                          \
    double r2 = r3x[j];                                                       \
    double dd = ((((2.0 * g) * ex[j]) / (k_sqrtpi * r2)                       \
                  - erfv / (rab[j] * r2))                                     \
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
             cdp yj, cdp zj, cdp qj, cdp rab, cdp gam, cdp ef, dp ex, dp r3x,
             dp r3y, dp r3z, dp gsx, dp gsy, dp gsz, dp gacc)
{
  SIMD_LOOP
  for (int j = 0; j < m; j++)
    {
      double g = gam[j];
      double r2 = sqdist (xi - xj[j], yi - yj[j], zi - zj[j]);
      double v = -((g * g) * r2);
      r3x[j] = r2;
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
/* EEQ matrix elements of atom i with j = 0..m-1: ef[j] = erf(gam[j]*r[j])
   and acol[j] = ef[j]/r[j].  */

ALWAYS_INLINE void
eeq_row_body (int m, cdp gam, cdp r, dp ef, dp acol)
{
  SIMD_LOOP
  for (int j = 0; j < m; j++)
    acol[j] = gam[j] * r[j];
  gfnff_verf (m, acol);
  SIMD_LOOP
  for (int j = 0; j < m; j++)
    {
      double v = acol[j];
      ef[j] = v;
      acol[j] = v / r[j];
    }
}

/* ------------------------------------------------------------------------- */
/* D3 pair terms of atom i with m partners j: ev = dE, gx, gy, gz = dG,
   di = dc6i*disp, dj = dc6j*disp per pair.  tj is the element type of each
   partner (counted from 1); r03c, r04c and rrc hold r0**3, r0**4 and
   2*r4r2ij for the type of atom i and each partner type.  The zeta factor of
   a pair is zetai*zeta[k]: the factors of the two atoms, or 1 and the stored
   product (the product of two doubles is the same number wherever it is
   formed, and 1*x is x).  */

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
  double zk = zetai * zeta[k];                                                \
  double disp = ((t6 + rr * t8) * zk) * dispscale;                            \
  double ddisp = ((d6 + rr * d8) * zk) * dispscale;                           \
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
             double zetai, cdp zeta, double dispscale, dp ev, dp di, dp dj,
             dp gx, dp gy, dp gz)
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
               double zetai, cdp zeta, double dispscale, dp ev, dp di, dp dj,
               dp gx, dp gy, dp gz, dp energies, dp dEdcn, dp gsx, dp gsy,
               dp gsz)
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
batm_body (int n, int ld, dp in, dp out)
{
  const ptrdiff_t l = ld;
  dp r2ij = in, r2jk = in + l, r2ik = in + 2 * l;
  cdp sij = in + 3 * l, sjk = in + 4 * l, sik = in + 5 * l, c9 = in + 6 * l;
  cdp ijx = in + 7 * l, ijy = in + 8 * l, ijz = in + 9 * l;
  cdp ikx = in + 10 * l, iky = in + 11 * l, ikz = in + 12 * l;
  cdp jkx = in + 13 * l, jky = in + 14 * l, jkz = in + 15 * l;
  dp e = out;
  dp g1x = out + l, g1y = out + 2 * l, g1z = out + 3 * l;
  dp g2x = out + 4 * l, g2y = out + 5 * l, g2z = out + 6 * l;
  dp g3x = out + 7 * l, g3y = out + 8 * l, g3z = out + 9 * l;
  dp rav3 = out + 10 * l;

  /* the squared distances, from the distance vectors (sqdist) */
  SIMD_LOOP
  for (int t = 0; t < n; t++)
    {
      r2ij[t] = sqdist (ijx[t], ijy[t], ijz[t]);
      r2jk[t] = sqdist (jkx[t], jky[t], jkz[t]);
      r2ik[t] = sqdist (ikx[t], iky[t], ikz[t]);
    }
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
/* Angle and torsion terms, BT_MAX terms at most per call.

   The loops over the angles and the torsions of gfnff_eg called a routine per
   term (egbend, egtors) which called small routines in turn (differences,
   cross products, norms, damping), about 25 calls, 16 divisions and 4 square
   roots per torsion, one term after the other.  Here the terms of a block are
   computed side by side: what a term needs is collected (coordinates of its
   atoms, sums of covalent radii, parameters), the arithmetic runs as loops
   without dependencies between iterations, and the results are added to the
   gradient and the energy in the order of the terms.  Every number is the
   result of the same IEEE operations in the same order as in those routines,
   including the conditions (the scaled norm of the Fortran intrinsic norm2,
   vectors that are too short to be normalized, cosines next to +-1, angles
   next to 180 degrees), and acos, asin, sin and cos are those of the C
   library, called once per term as before.  So energies and gradients are the
   same bytes as with the loops over terms (kept in gfnff_engrad.F90 and used
   with GFNFF_BONDED=fortran in the environment).  */

#define BT_MAX 64

/* The functions of the C library through pointers that are read at every
   call (see gfnff_vexp.c: no vector variants in their place).  */
static double (*volatile libm_acos) (double) = acos;
static double (*volatile libm_asin) (double) = asin;
static double (*volatile libm_sin) (double) = sin;
static double (*volatile libm_cos) (double) = cos;
#if defined(__GLIBC__)
/* sin and cos of one argument are one call of sincos in the compiled Fortran
   (same values as sin and cos) */
extern void sincos (double, double *, double *);
static void (*volatile libm_sincos) (double, double *, double *) = sincos;
#define BT_SINCOS(x, s, c) libm_sincos (x, s, c)
#else
#define BT_SINCOS(x, s, c) (*(s) = libm_sin (x), *(c) = libm_cos (x))
#endif

/* c = a x b */
#define BT_CROSS(ax, ay, az, bx, by, bz, cx, cy, cz)                          \
  const double cx = (ay) * (bz) - (az) * (by);                                \
  const double cy = (az) * (bx) - (ax) * (bz);                                \
  const double cz = (ax) * (by) - (ay) * (bx);

/* gfnffdampa, gfnffdampt: damping of a term with the distance of two atoms,
   1/(1+(r2/rcut)**2) with rcut = atcut*(sum of the covalent radii)**2, and
   the factor of its derivative */
#define BT_DAMP(SUM, R2, DAMP, DDAMP)                                         \
  {                                                                           \
    const double rcut_ = atcut * ((SUM) * (SUM));                             \
    const double q_ = (R2) / rcut_;                                           \
    const double rr_ = q_ * q_;                                               \
    const double opr_ = 1.0 + rr_;                                            \
    DAMP = 1.0 / opr_;                                                        \
    DDAMP = -((4.0 * rr_) / ((R2) * (opr_ * opr_)));                          \
  }

/* The Fortran intrinsic norm2 of a vector of three numbers as gfortran
   computes it in line: the largest magnitude so far is the scale, the sum is
   one of squares of ratios to it.  (A zero component is skipped there; it
   adds +0 here, which is the same.)  */
ALWAYS_INLINE double
bt_norm2 (double x, double y, double z)
{
  double res = 0.0, scale = 1.0;
#define BT_N2(v)                                                              \
  {                                                                           \
    const double ax_ = fabs (v);                                              \
    const int up_ = ax_ > scale;                                              \
    const double val_ = (up_ ? scale : (v)) / (up_ ? (v) : scale);            \
    const double v2_ = val_ * val_;                                           \
    res = up_ ? 1.0 + res * v2_ : res + v2_;                                  \
    scale = up_ ? ax_ : scale;                                                \
  }
  BT_N2 (x) BT_N2 (y) BT_N2 (z)
#undef BT_N2
  return sqrt_nn (res) * scale;
}

/* n angles: alist holds centre, first and second end atom of each (numbers
   from 1), vangl the equilibrium angle c0 and the force constant.  rcov is
   the covalent radius of every atom, atcut the damping parameter.  The
   gradients are added to g and the energies to *esum, term after term
   (egbend and the loop around it in gfnff_eg).  */

ALWAYS_INLINE void
bend_body (int n, cip alist, cdp vangl, cdp xyz, cdp rcov, double atcut,
           double pi, dp g, double *restrict esum)
{
  double xa[BT_MAX], ya[BT_MAX], za[BT_MAX];
  double xb[BT_MAX], yb[BT_MAX], zb[BT_MAX];
  double xc[BT_MAX], yc[BT_MAX], zc[BT_MAX];
  double sab[BT_MAX], scb[BT_MAX], c0[BT_MAX], kf[BT_MAX];
  double cosa[BT_MAX], rp[BT_MAX], th[BT_MAX], cc0[BT_MAX], sth[BT_MAX];
  double dij[BT_MAX], djk[BT_MAX], d2ij[BT_MAX], d2jk[BT_MAX];
  double eo[BT_MAX], go[9][BT_MAX];

  for (int t = 0; t < n; t++)
    {
      const ptrdiff_t ib = alist[3 * t] - 1, ia = alist[3 * t + 1] - 1;
      const ptrdiff_t ic = alist[3 * t + 2] - 1;
      xa[t] = xyz[3 * ia], ya[t] = xyz[3 * ia + 1], za[t] = xyz[3 * ia + 2];
      xb[t] = xyz[3 * ib], yb[t] = xyz[3 * ib + 1], zb[t] = xyz[3 * ib + 2];
      xc[t] = xyz[3 * ic], yc[t] = xyz[3 * ic + 1], zc[t] = xyz[3 * ic + 2];
      sab[t] = rcov[ia] + rcov[ib];
      scb[t] = rcov[ic] + rcov[ib];
      c0[t] = vangl[2 * t];
      kf[t] = vangl[2 * t + 1];
    }

  /* cosine of the angle (impsc), length of the normal, damping */
  SIMD_LOOP
  for (int t = 0; t < n; t++)
    {
      const double vabx = xa[t] - xb[t], vaby = ya[t] - yb[t];
      const double vabz = za[t] - zb[t];
      const double vcbx = xc[t] - xb[t], vcby = yc[t] - yb[t];
      const double vcbz = zc[t] - zb[t];
      const double rab2 = (vabx * vabx + vaby * vaby) + vabz * vabz;
      const double rcb2 = (vcbx * vcbx + vcby * vcby) + vcbz * vcbz;
      BT_CROSS (vcbx, vcby, vcbz, vabx, vaby, vabz, vpx, vpy, vpz)
      const double tot = (vpx * vpx + vpy * vpy) + vpz * vpz;
      const double root = sqrt_nn (tot);
      const double len = tot > 0.0 ? root : 0.0;
      const double rimp = ((0.0 + vabx * vcbx) + vaby * vcby) + vabz * vcbz;
      const double al = bt_norm2 (vabx, vaby, vabz);
      const double bl = bt_norm2 (vcbx, vcby, vcbz);
      double c = (al > 0.0) & (bl > 0.0) ? rimp / (al * bl) : 0.0;
      c = -1.0 > c ? -1.0 : c;
      c = c < 1.0 ? c : 1.0;
      cosa[t] = c;
      rp[t] = len + 1.0e-14;
      BT_DAMP (sab[t], rab2, dij[t], d2ij[t])
      BT_DAMP (scb[t], rcb2, djk[t], d2jk[t])
    }

  for (int t = 0; t < n; t++)
    {
      th[t] = libm_acos (cosa[t]);
      if (pi - c0[t] < 1.0e-6) /* linear: the potential is one of the angle */
        cc0[t] = sth[t] = 0.0;
      else
        {
          cc0[t] = libm_cos (c0[t]);
          sth[t] = libm_sin (th[t]);
        }
    }

  SIMD_LOOP
  for (int t = 0; t < n; t++)
    {
      const double vabx = xa[t] - xb[t], vaby = ya[t] - yb[t];
      const double vabz = za[t] - zb[t];
      const double vcbx = xc[t] - xb[t], vcby = yc[t] - yb[t];
      const double vcbz = zc[t] - zb[t];
      const double rab2 = (vabx * vabx + vaby * vaby) + vabz * vabz;
      const double rcb2 = (vcbx * vcbx + vcby * vcby) + vcbz * vcbz;
      BT_CROSS (vcbx, vcby, vcbz, vabx, vaby, vabz, vpx, vpy, vpz)
      const double kk = kf[t];
      const int lin = pi - c0[t] < 1.0e-6;
      const double dt = th[t] - c0[t];
      const double dc = cosa[t] - cc0[t];
      const double ea = lin ? kk * (dt * dt) : kk * (dc * dc);
      const double deddt
        = lin ? (2.0 * kk) * dt : ((2.0 * kk) * sth[t]) * (cc0[t] - cosa[t]);
      const double damp = dij[t] * djk[t];
      BT_CROSS (vabx, vaby, vabz, vpx, vpy, vpz, ax, ay, az)
      const double rmul1 = -(deddt / (rab2 * rp[t]));
      const double dax = ax * rmul1, day = ay * rmul1, daz = az * rmul1;
      BT_CROSS (vcbx, vcby, vcbz, vpx, vpy, vpz, cx, cy, cz)
      const double rmul2 = deddt / (rcb2 * rp[t]);
      const double dcx = cx * rmul2, dcy = cy * rmul2, dcz = cz * rmul2;
      const double dbx = dax + dcx, dby = day + dcy, dbz = daz + dcz;
      const double t1 = (ea * d2ij[t]) * djk[t];
      const double t2 = (ea * d2jk[t]) * dij[t];
      const double t1x = t1 * vabx, t1y = t1 * vaby, t1z = t1 * vabz;
      const double t2x = t2 * vcbx, t2y = t2 * vcby, t2z = t2 * vcbz;
      eo[t] = ea * damp;
      go[0][t] = (-dbx * damp - t1x) - t2x;
      go[1][t] = (-dby * damp - t1y) - t2y;
      go[2][t] = (-dbz * damp - t1z) - t2z;
      go[3][t] = dax * damp + t1x;
      go[4][t] = day * damp + t1y;
      go[5][t] = daz * damp + t1z;
      go[6][t] = dcx * damp + t2x;
      go[7][t] = dcy * damp + t2y;
      go[8][t] = dcz * damp + t2z;
    }

  double e = *esum;
  for (int t = 0; t < n; t++)
    {
      const ptrdiff_t ib = 3 * (ptrdiff_t) (alist[3 * t] - 1);
      const ptrdiff_t ia = 3 * (ptrdiff_t) (alist[3 * t + 1] - 1);
      const ptrdiff_t ic = 3 * (ptrdiff_t) (alist[3 * t + 2] - 1);
      g[ib] += go[0][t], g[ib + 1] += go[1][t], g[ib + 2] += go[2][t];
      g[ia] += go[3][t], g[ia + 1] += go[4][t], g[ia + 2] += go[5][t];
      g[ic] += go[6][t], g[ic + 1] += go[7][t], g[ic + 2] += go[8][t];
      e += eo[t];
    }
  *esum = e;
}

/* Torsions: tlist holds the atoms i, j, k, l of each term and its kind, vtors
   the angle phi0 and the barrier.  kind > 0: a torsion about j-k with
   periodicity kind (valijklff, dphidr and the first part of egtors).
   Otherwise an out-of-plane term of the atom j with its neighbours i, k, l
   (omega, domegadr and the second part of egtors), kind = 0 with one minimum
   and kind < 0 with two.  The np terms of the first sort (their places in the
   block in idx) leave energy and gradients of the four atoms in eo and go at
   off, off+1, ...  */

ALWAYS_INLINE void
tors_proper (int np, const int *restrict idx, cip tlist, cdp vtors, cdp xyz,
             cdp rcov, double atcut, double pi, int off, dp eo,
             double (*restrict go)[BT_MAX])
{
  double xi[BT_MAX], yi[BT_MAX], zi[BT_MAX], xj[BT_MAX], yj[BT_MAX], zj[BT_MAX];
  double xk[BT_MAX], yk[BT_MAX], zk[BT_MAX], xl[BT_MAX], yl[BT_MAX], zl[BT_MAX];
  double sij[BT_MAX], skj[BT_MAX], skl[BT_MAX];
  double rn[BT_MAX], ph0[BT_MAX], vt[BT_MAX];
  double nanv[BT_MAX], nbnv[BT_MAX], sn[BT_MAX];
  double dmij[BT_MAX], dmjk[BT_MAX], dmkl[BT_MAX];
  double d2ij[BT_MAX], d2jk[BT_MAX], d2kl[BT_MAX];
  double sph[BT_MAX], cph[BT_MAX], x1s[BT_MAX], x1c[BT_MAX];

  for (int u = 0; u < np; u++)
    {
      const ptrdiff_t t = idx[u];
      const int *q = tlist + 5 * t;
      const ptrdiff_t i = q[0] - 1, j = q[1] - 1, k = q[2] - 1, l = q[3] - 1;
      xi[u] = xyz[3 * i], yi[u] = xyz[3 * i + 1], zi[u] = xyz[3 * i + 2];
      xj[u] = xyz[3 * j], yj[u] = xyz[3 * j + 1], zj[u] = xyz[3 * j + 2];
      xk[u] = xyz[3 * k], yk[u] = xyz[3 * k + 1], zk[u] = xyz[3 * k + 2];
      xl[u] = xyz[3 * l], yl[u] = xyz[3 * l + 1], zl[u] = xyz[3 * l + 2];
      sij[u] = rcov[i] + rcov[j];
      skj[u] = rcov[k] + rcov[j];
      skl[u] = rcov[k] + rcov[l];
      rn[u] = (double) q[4];
      ph0[u] = vtors[2 * t];
      vt[u] = vtors[2 * t + 1];
    }

  /* damping, lengths of the two normals, cosine of the torsion angle */
  SIMD_LOOP
  for (int u = 0; u < np; u++)
    {
      const double vabx = xi[u] - xj[u], vaby = yi[u] - yj[u];
      const double vabz = zi[u] - zj[u];
      const double vcbx = xj[u] - xk[u], vcby = yj[u] - yk[u];
      const double vcbz = zj[u] - zk[u];
      const double vdcx = xk[u] - xl[u], vdcy = yk[u] - yl[u];
      const double vdcz = zk[u] - zl[u];
      const double rij = (vabx * vabx + vaby * vaby) + vabz * vabz;
      const double rjk = (vcbx * vcbx + vcby * vcby) + vcbz * vcbz;
      const double rkl = (vdcx * vdcx + vdcy * vdcy) + vdcz * vdcz;
      BT_DAMP (sij[u], rij, dmij[u], d2ij[u])
      BT_DAMP (skj[u], rjk, dmjk[u], d2jk[u])
      BT_DAMP (skl[u], rkl, dmkl[u], d2kl[u])
      const double rax = xj[u] - xi[u], ray = yj[u] - yi[u];
      const double raz = zj[u] - zi[u];
      const double rbx = xk[u] - xj[u], rby = yk[u] - yj[u];
      const double rbz = zk[u] - zj[u];
      const double rcx = xl[u] - xk[u], rcy = yl[u] - yk[u];
      const double rcz = zl[u] - zk[u];
      BT_CROSS (rax, ray, raz, rbx, rby, rbz, nax, nay, naz)
      BT_CROSS (rbx, rby, rbz, rcx, rcy, rcz, nbx, nby, nbz)
      const double lna = sqrt (((0.0 + nax * nax) + nay * nay) + naz * naz);
      const double lnb = sqrt (((0.0 + nbx * nbx) + nby * nby) + nbz * nbz);
      /* normalized, unless too short */
      const int oka = fabs (lna) > 1.0e-14, okb = fabs (lnb) > 1.0e-14;
      const double ora = 1.0 / lna, orb = 1.0 / lnb;
      const double uax = oka ? ora * nax : nax, uay = oka ? ora * nay : nay;
      const double uaz = oka ? ora * naz : naz;
      const double ubx = okb ? orb * nbx : nbx, uby = okb ? orb * nby : nby;
      const double ubz = okb ? orb * nbz : nbz;
      const double s = ((0.0 + uax * ubx) + uay * uby) + uaz * ubz;
      sn[u] = fabs (fabs (s) - 1.0) < 1.0e-14 ? copysign (1.0, s) : s;
      nanv[u] = lna;
      nbnv[u] = lnb;
    }

  for (int u = 0; u < np; u++)
    {
      const double phi = libm_acos (sn[u]);
      BT_SINCOS (phi, &sph[u], &cph[u]);
      const double c1 = rn[u] * (phi - ph0[u]) + pi;
      BT_SINCOS (c1, &x1s[u], &x1c[u]);
    }

  SIMD_LOOP
  for (int u = 0; u < np; u++)
    {
      const double vabx = xi[u] - xj[u], vaby = yi[u] - yj[u];
      const double vabz = zi[u] - zj[u];
      const double vcbx = xj[u] - xk[u], vcby = yj[u] - yk[u];
      const double vcbz = zj[u] - zk[u];
      const double vdcx = xk[u] - xl[u], vdcy = yk[u] - yl[u];
      const double vdcz = zk[u] - zl[u];
      const double rax = xj[u] - xi[u], ray = yj[u] - yi[u];
      const double raz = zj[u] - zi[u];
      const double rbx = xk[u] - xj[u], rby = yk[u] - yj[u];
      const double rbz = zk[u] - zj[u];
      const double rcx = xl[u] - xk[u], rcy = yl[u] - yk[u];
      const double rcz = zl[u] - zk[u];
      const double pbx = rax + rbx, pby = ray + rby, pbz = raz + rbz;
      const double pcx = rbx + rcx, pcy = rby + rcy, pcz = rbz + rcz;
      BT_CROSS (rax, ray, raz, rbx, rby, rbz, nax, nay, naz)
      BT_CROSS (rbx, rby, rbz, rcx, rcy, rcz, nbx, nby, nbz)
      const double lna = nanv[u], lnb = nbnv[u];
      const double cosphi = cph[u];
      const double nn = lna * lnb;
      const double nenner = nn * sph[u];
      const double onenner = 1.0 / (fabs (nenner) < 1.0e-14 ? nn : nenner);
      BT_CROSS (nax, nay, naz, rbx, rby, rbz, rabx, raby, rabz)
      BT_CROSS (nbx, nby, nbz, rax, ray, raz, rbax, rbay, rbaz)
      BT_CROSS (nax, nay, naz, rcx, rcy, rcz, racx, racy, racz)
      BT_CROSS (nbx, nby, nbz, rbx, rby, rbz, rbbx, rbby, rbbz)
      BT_CROSS (nbx, nby, nbz, rcx, rcy, rcz, rbcx, rbcy, rbcz)
      BT_CROSS (nax, nay, naz, rax, ray, raz, raax, raay, raaz)
      BT_CROSS (pbx, pby, pbz, nax, nay, naz, pbax, pbay, pbaz)
      BT_CROSS (pbx, pby, pbz, nbx, nby, nbz, pbbx, pbby, pbbz)
      BT_CROSS (pcx, pcy, pcz, nax, nay, naz, pcax, pcay, pcaz)
      BT_CROSS (pcx, pcy, pcz, nbx, nby, nbz, pcbx, pcby, pcbz)
      const double f1 = (cosphi * lnb) / lna, f2 = lnb / lna;
      const double f3 = lna / lnb, f4 = (cosphi * lna) / lnb;
      const double ddax = onenner * (f1 * rabx - rbbx);
      const double dday = onenner * (f1 * raby - rbby);
      const double ddaz = onenner * (f1 * rabz - rbbz);
      const double ddbx
        = onenner * (cosphi * (f2 * pbax + f3 * rbcx) - (racx + pbbx));
      const double ddby
        = onenner * (cosphi * (f2 * pbay + f3 * rbcy) - (racy + pbby));
      const double ddbz
        = onenner * (cosphi * (f2 * pbaz + f3 * rbcz) - (racz + pbbz));
      const double ddcx
        = onenner * (cosphi * (f2 * raax + f3 * pcbx) - (rbax + pcax));
      const double ddcy
        = onenner * (cosphi * (f2 * raay + f3 * pcby) - (rbay + pcay));
      const double ddcz
        = onenner * (cosphi * (f2 * raaz + f3 * pcbz) - (rbaz + pcaz));
      const double dddx = onenner * (f4 * rbbx - rabx);
      const double dddy = onenner * (f4 * rbby - raby);
      const double dddz = onenner * (f4 * rbbz - rabz);
      const double damp = (dmjk[u] * dmij[u]) * dmkl[u];
      const double et = (1.0 + x1c[u]) * vt[u];
      const double dij = -(((rn[u] * x1s[u]) * vt[u]) * damp);
      const double t1 = ((et * d2ij[u]) * dmjk[u]) * dmkl[u];
      const double t2 = ((et * d2jk[u]) * dmij[u]) * dmkl[u];
      const double t3 = ((et * d2kl[u]) * dmij[u]) * dmjk[u];
      const double t1x = t1 * vabx, t1y = t1 * vaby, t1z = t1 * vabz;
      const double t2x = t2 * vcbx, t2y = t2 * vcby, t2z = t2 * vcbz;
      const double t3x = t3 * vdcx, t3y = t3 * vdcy, t3z = t3 * vdcz;
      eo[off + u] = et * damp;
      go[0][off + u] = dij * ddax + t1x;
      go[1][off + u] = dij * dday + t1y;
      go[2][off + u] = dij * ddaz + t1z;
      go[3][off + u] = (dij * ddbx - t1x) + t2x;
      go[4][off + u] = (dij * ddby - t1y) + t2y;
      go[5][off + u] = (dij * ddbz - t1z) + t2z;
      go[6][off + u] = (dij * ddcx + t3x) - t2x;
      go[7][off + u] = (dij * ddcy + t3y) - t2y;
      go[8][off + u] = (dij * ddcz + t3z) - t2z;
      go[9][off + u] = dij * dddx - t3x;
      go[10][off + u] = dij * dddy - t3y;
      go[11][off + u] = dij * dddz - t3z;
    }
}

/* the nq out-of-plane terms */

ALWAYS_INLINE void
tors_oop (int nq, const int *restrict idx, cip tlist, cdp vtors, cdp xyz,
          cdp rcov, double atcut, double pi, int off, dp eo,
          double (*restrict go)[BT_MAX])
{
  double xi[BT_MAX], yi[BT_MAX], zi[BT_MAX], xj[BT_MAX], yj[BT_MAX], zj[BT_MAX];
  double xk[BT_MAX], yk[BT_MAX], zk[BT_MAX], xl[BT_MAX], yl[BT_MAX], zl[BT_MAX];
  double sij[BT_MAX], skj[BT_MAX], sjl[BT_MAX];
  double one[BT_MAX], ph0[BT_MAX], vt[BT_MAX];
  double rnnv[BT_MAX], rvnv[BT_MAX], rnv[BT_MAX];
  double dmij[BT_MAX], dmjk[BT_MAX], dmjl[BT_MAX];
  double d2ij[BT_MAX], d2jk[BT_MAX], d2jl[BT_MAX];
  double so[BT_MAX], co[BT_MAX], x1s[BT_MAX], x1c[BT_MAX], cp0[BT_MAX];

  for (int u = 0; u < nq; u++)
    {
      const ptrdiff_t t = idx[u];
      const int *q = tlist + 5 * t;
      const ptrdiff_t i = q[0] - 1, j = q[1] - 1, k = q[2] - 1, l = q[3] - 1;
      xi[u] = xyz[3 * i], yi[u] = xyz[3 * i + 1], zi[u] = xyz[3 * i + 2];
      xj[u] = xyz[3 * j], yj[u] = xyz[3 * j + 1], zj[u] = xyz[3 * j + 2];
      xk[u] = xyz[3 * k], yk[u] = xyz[3 * k + 1], zk[u] = xyz[3 * k + 2];
      xl[u] = xyz[3 * l], yl[u] = xyz[3 * l + 1], zl[u] = xyz[3 * l + 2];
      sij[u] = rcov[i] + rcov[j];
      skj[u] = rcov[k] + rcov[j];
      sjl[u] = rcov[j] + rcov[l];
      one[u] = q[4] == 0 ? 1.0 : 0.0; /* one minimum */
      ph0[u] = vtors[2 * t];
      vt[u] = vtors[2 * t + 1];
    }

  /* damping, lengths of the normal of the plane i, j, k and of the vector
     i-l, sine of the angle between them */
  SIMD_LOOP
  for (int u = 0; u < nq; u++)
    {
      const double vabx = xj[u] - xi[u], vaby = yj[u] - yi[u];
      const double vabz = zj[u] - zi[u];
      const double vcbx = xj[u] - xk[u], vcby = yj[u] - yk[u];
      const double vcbz = zj[u] - zk[u];
      const double vdcx = xj[u] - xl[u], vdcy = yj[u] - yl[u];
      const double vdcz = zj[u] - zl[u];
      const double rij = (vabx * vabx + vaby * vaby) + vabz * vabz;
      const double rjk = (vcbx * vcbx + vcby * vcby) + vcbz * vcbz;
      const double rjl = (vdcx * vdcx + vdcy * vdcy) + vdcz * vdcz;
      BT_DAMP (sij[u], rij, dmij[u], d2ij[u])
      BT_DAMP (skj[u], rjk, dmjk[u], d2jk[u])
      BT_DAMP (sjl[u], rjl, dmjl[u], d2jl[u])
      const double rex = xi[u] - xj[u], rey = yi[u] - yj[u];
      const double rez = zi[u] - zj[u];
      const double rdx = xk[u] - xj[u], rdy = yk[u] - yj[u];
      const double rdz = zk[u] - zj[u];
      const double rvx = xl[u] - xi[u], rvy = yl[u] - yi[u];
      const double rvz = zl[u] - zi[u];
      BT_CROSS (rex, rey, rez, rdx, rdy, rdz, rnx, rny, rnz)
      const double rnn = sqrt (((0.0 + rnx * rnx) + rny * rny) + rnz * rnz);
      const double rvn = sqrt (((0.0 + rvx * rvx) + rvy * rvy) + rvz * rvz);
      const int okn = fabs (rnn) > 1.0e-14, okv = fabs (rvn) > 1.0e-14;
      const double orn = 1.0 / rnn, orv = 1.0 / rvn;
      const double unx = okn ? orn * rnx : rnx, uny = okn ? orn * rny : rny;
      const double unz = okn ? orn * rnz : rnz;
      const double uvx = okv ? orv * rvx : rvx, uvy = okv ? orv * rvy : rvy;
      const double uvz = okv ? orv * rvz : rvz;
      rnv[u] = (unx * uvx + uny * uvy) + unz * uvz;
      rnnv[u] = rnn;
      rvnv[u] = rvn;
    }

  for (int u = 0; u < nq; u++)
    {
      const double om = libm_asin (rnv[u]);
      so[u] = libm_sin (om);
      co[u] = libm_cos (om);
      if (one[u] != 0.0)
        {
          const double c1 = (om - ph0[u]) + pi;
          BT_SINCOS (c1, &x1s[u], &x1c[u]);
          cp0[u] = 0.0;
        }
      else
        {
          BT_SINCOS (om, &x1s[u], &x1c[u]);
          cp0[u] = libm_cos (ph0[u]);
        }
    }

  SIMD_LOOP
  for (int u = 0; u < nq; u++)
    {
      const double vabx = xj[u] - xi[u], vaby = yj[u] - yi[u];
      const double vabz = zj[u] - zi[u];
      const double vcbx = xj[u] - xk[u], vcby = yj[u] - yk[u];
      const double vcbz = zj[u] - zk[u];
      const double vdcx = xj[u] - xl[u], vdcy = yj[u] - yl[u];
      const double vdcz = zj[u] - zl[u];
      const double rex = xi[u] - xj[u], rey = yi[u] - yj[u];
      const double rez = zi[u] - zj[u];
      const double rdx = xk[u] - xj[u], rdy = yk[u] - yj[u];
      const double rdz = zk[u] - zj[u];
      const double rvx = xl[u] - xi[u], rvy = yl[u] - yi[u];
      const double rvz = zl[u] - zi[u];
      const double mex = rdx - rex, mey = rdy - rey, mez = rdz - rez;
      BT_CROSS (rex, rey, rez, rdx, rdy, rdz, rnx, rny, rnz)
      const double rnn = rnnv[u], rvn = rvnv[u], sino = so[u];
      BT_CROSS (rvx, rvy, rvz, rex, rey, rez, rvex, rvey, rvez)
      BT_CROSS (rnx, rny, rnz, rex, rey, rez, rnex, rney, rnez)
      BT_CROSS (rdx, rdy, rdz, rvx, rvy, rvz, rdvx, rdvy, rdvz)
      BT_CROSS (rdx, rdy, rdz, rnx, rny, rnz, rdnx, rdny, rdnz)
      BT_CROSS (rvx, rvy, rvz, mex, mey, mez, rvmx, rvmy, rvmz)
      BT_CROSS (rnx, rny, rnz, mex, mey, mez, rnmx, rnmy, rnmz)
      const double nenner = (rnn * rvn) * co[u];
      const int ok = fabs (nenner) > 1.0e-14;
      const double onenner = 1.0 / nenner;
      const double f1 = rvn / rnn, f2 = rnn / rvn;
      const double f3 = (sino * rvn) / rnn, f4 = (sino * rnn) / rvn;
      const double ddax
        = ok ? onenner * ((rdvx - rnx) - sino * (f1 * rdnx - f2 * rvx)) : 0.0;
      const double dday
        = ok ? onenner * ((rdvy - rny) - sino * (f1 * rdny - f2 * rvy)) : 0.0;
      const double ddaz
        = ok ? onenner * ((rdvz - rnz) - sino * (f1 * rdnz - f2 * rvz)) : 0.0;
      const double ddbx = ok ? onenner * (rvmx - f3 * rnmx) : 0.0;
      const double ddby = ok ? onenner * (rvmy - f3 * rnmy) : 0.0;
      const double ddbz = ok ? onenner * (rvmz - f3 * rnmz) : 0.0;
      const double ddcx = ok ? onenner * (rvex - f3 * rnex) : 0.0;
      const double ddcy = ok ? onenner * (rvey - f3 * rney) : 0.0;
      const double ddcz = ok ? onenner * (rvez - f3 * rnez) : 0.0;
      const double dddx = ok ? onenner * (rnx - f4 * rvx) : 0.0;
      const double dddy = ok ? onenner * (rny - f4 * rvy) : 0.0;
      const double dddz = ok ? onenner * (rnz - f4 * rvz) : 0.0;
      const double damp = (dmjk[u] * dmij[u]) * dmjl[u];
      const int k0 = one[u] != 0.0;
      const double dcs = x1c[u] - cp0[u];
      const double et = k0 ? (1.0 + x1c[u]) * vt[u] : vt[u] * (dcs * dcs);
      const double dij
        = k0 ? -((x1s[u] * vt[u]) * damp)
             : (((2.0 * vt[u]) * x1s[u]) * (cp0[u] - x1c[u])) * damp;
      const double t1 = ((et * d2ij[u]) * dmjk[u]) * dmjl[u];
      const double t2 = ((et * d2jk[u]) * dmij[u]) * dmjl[u];
      const double t3 = ((et * d2jl[u]) * dmij[u]) * dmjk[u];
      const double t1x = t1 * vabx, t1y = t1 * vaby, t1z = t1 * vabz;
      const double t2x = t2 * vcbx, t2y = t2 * vcby, t2z = t2 * vcbz;
      const double t3x = t3 * vdcx, t3y = t3 * vdcy, t3z = t3 * vdcz;
      eo[off + u] = et * damp;
      go[0][off + u] = dij * ddax - t1x;
      go[1][off + u] = dij * dday - t1y;
      go[2][off + u] = dij * ddaz - t1z;
      go[3][off + u] = ((dij * ddbx + t1x) + t2x) + t3x;
      go[4][off + u] = ((dij * ddby + t1y) + t2y) + t3y;
      go[5][off + u] = ((dij * ddbz + t1z) + t2z) + t3z;
      go[6][off + u] = dij * ddcx - t2x;
      go[7][off + u] = dij * ddcy - t2y;
      go[8][off + u] = dij * ddcz - t2z;
      go[9][off + u] = dij * dddx - t3x;
      go[10][off + u] = dij * dddy - t3y;
      go[11][off + u] = dij * dddz - t3z;
    }
}

ALWAYS_INLINE void
tors_body (int n, cip tlist, cdp vtors, cdp xyz, cdp rcov, double atcut,
           double pi, dp g, double *restrict esum)
{
  int ip[BT_MAX], iq[BT_MAX], np = 0, nq = 0;
  double eo[BT_MAX], go[12][BT_MAX];

  for (int t = 0; t < n; t++)
    if (tlist[5 * t + 4] > 0)
      ip[np++] = t;
    else
      iq[nq++] = t;
  if (np > 0)
    tors_proper (np, ip, tlist, vtors, xyz, rcov, atcut, pi, 0, eo, go);
  if (nq > 0)
    tors_oop (nq, iq, tlist, vtors, xyz, rcov, atcut, pi, np, eo, go);

  double e = *esum;
  int up = 0, uq = np;
  for (int t = 0; t < n; t++)
    {
      const int *q = tlist + 5 * (ptrdiff_t) t;
      const int u = q[4] > 0 ? up++ : uq++;
      const ptrdiff_t i = 3 * (ptrdiff_t) (q[0] - 1);
      const ptrdiff_t j = 3 * (ptrdiff_t) (q[1] - 1);
      const ptrdiff_t k = 3 * (ptrdiff_t) (q[2] - 1);
      const ptrdiff_t l = 3 * (ptrdiff_t) (q[3] - 1);
      g[i] += go[0][u], g[i + 1] += go[1][u], g[i + 2] += go[2][u];
      g[j] += go[3][u], g[j + 1] += go[4][u], g[j + 2] += go[5][u];
      g[k] += go[6][u], g[k + 1] += go[7][u], g[k + 2] += go[8][u];
      g[l] += go[9][u], g[l + 1] += go[10][u], g[l + 2] += go[11][u];
      e += eo[u];
    }
  *esum = e;
}

/* ------------------------------------------------------------------------- */
/* The solvent accessible surface of the ALPB/GBSA model and its derivatives
   (compute_numsa and compute_w_sp in gbsa/sasa.f90), one atom at a time.

   The Fortran loop: for every grid point p of the atom (its position plus
   rsas times a direction g of the angular grid), the product over the
   neighbours of the list, in list order, of a factor for each neighbour whose
   squared distance s to p is below its outer limit ro2; the point is buried
   (factor 0, nothing added) as soon as one neighbour has s <= ri2.  For a
   point with a product above tolsesp, the product times the grid and radial
   weights is added to the surface, and its derivative terms to the gradient
   column of the atom, neighbour after neighbour.

   Here the same numbers in another order of work:
   - Only neighbours that can come that close to a grid point are kept (in
     list order): the others never pass s < ro2, and the test against the
     distance of the two atoms leaves a wide margin for rounding.
   - The tests s <= ri2 and s < ro2 are first made with an approximate value
     of s - limit that costs three multiplications and additions per point
     and neighbour, k + g.e, in single precision (see numsa_body).  Its
     difference from s - limit as the Fortran loop computes it is below a
     margin Mf; where the approximate value is within Mf of 0 (none such in
     the test molecules), s as the Fortran loop computes it decides.  So
     every decision is the one of the Fortran loop.
   - Whether a point is buried does not depend on the order of the tests: it
     is buried if any neighbour has s <= ri2.  Up to SA_NEAR near neighbours
     are tried first, for all points at once (that settles most buried
     points), then all kept neighbours for the others.  That pass also marks,
     for every point, the neighbours that may come within its outer limit
     (one bit each).
   - For the free points, the marked pairs in the order of the Fortran loop:
     point after point, within a point neighbour after neighbour in list
     order.  For each, s as the Fortran loop computes it; the pairs with
     s < ro2 get their factors and derivative terms, the others the factor 1
     and no terms.  Then the product of every point, factor after factor in
     that order, and the surface and the gradient column, point after point.
   The squared distances, factors and derivative terms are the same
   expressions with the same operations in the same order (no fused
   multiply-add), so every number is the one of the Fortran loop.  The
   approximate values may use fused multiply-adds: they decide nothing by
   themselves.  The AVX2 and AVX-512 versions pick out the points that are
   kept with vector instructions, in the same order.  */

#define SA_NEAR 8  /* near neighbours tried first for every point */
#define SA_R1 3.4  /* near: those within SA_R1 bohr, then within SA_R2 */
#define SA_R2 5.2

/* the arrays of one atom: nno neighbours, ngrid grid points */
ALWAYS_INLINE size_t
numsa_ndouble (int nno, int ngrid)
{
  const size_t c = (size_t) nno + 16, g = (size_t) ngrid + 16;
  const size_t nw = ((size_t) nno + 63) / 64 + 1;
  return 7 * c + 3 * g + (5 * c + 4 * g + 1) / 2 + nw * g;
}

ALWAYS_INLINE size_t
numsa_nint (int nno, int ngrid)
{
  return 2 * ((size_t) nno + 16) + (size_t) ngrid + 16;
}

/* The marked pairs of the free points: buffers of every thread, grown as
   needed and kept.  */
static _Thread_local double *sa_dbuf;
static _Thread_local size_t sa_ndbuf;
static _Thread_local int *sa_ibuf;
static _Thread_local size_t sa_nibuf;

/* The approximate value k + g.e for direction (gx, gy, gz), in single
   precision */
#define SA_T(k, ex, ey, ez, gx, gy, gz)                                       \
  (use_fma ? __builtin_fmaf ((gz), (ez),                                      \
                             __builtin_fmaf ((gy), (ey),                      \
                                             __builtin_fmaf ((gx), (ex), (k)))) \
           : ((k) + (gx) * (ex) + (gy) * (ey) + (gz) * (ez)))

/* What the test of a point by the distances of the Fortran loop needs */
struct sa_atom
{
  double xa, ya, za, rsas;
  const double *gxs, *gys, *gzs, *fx, *fy, *fz, *fri;
  int nf;
};

/* Whether the grid point of direction ip is free, by the squared distances
   of the Fortran loop (for the rare points whose smallest approximate value
   is within Mf of 0) */
ALWAYS_INLINE int
sa_exact_free (const struct sa_atom *a, int ip)
{
  const double px = a->xa + a->rsas * a->gxs[ip];
  const double py = a->ya + a->rsas * a->gys[ip];
  const double pz = a->za + a->rsas * a->gzs[ip];
  for (int i = 0; i < a->nf; i++)
    if (sqdist (px - a->fx[i], py - a->fy[i], pz - a->fz[i]) <= a->fri[i])
      return 0;
  return 1;
}

/* The neighbours of an atom in single precision for the second pass: k for
   the inner limit, e, and the threshold of the outer limit */
struct sa_nbr
{
  const float *kb, *ex, *ey, *ez, *th;
  int nf;
};

#if K_MULTI
#include <immintrin.h>

/* Compaction tables of the AVX2 versions: for a mask of 4 lanes, the 32-bit
   indices (vpermd) that move the kept 64-bit lanes to the front, and the
   bytes (pshufb) that do so for 32-bit lanes.  */
static const int sa_lut64[16][8] __attribute__ ((aligned (32))) = {
  { 0, 0, 0, 0, 0, 0, 0, 0 }, { 0, 1, 0, 0, 0, 0, 0, 0 },
  { 2, 3, 0, 0, 0, 0, 0, 0 }, { 0, 1, 2, 3, 0, 0, 0, 0 },
  { 4, 5, 0, 0, 0, 0, 0, 0 }, { 0, 1, 4, 5, 0, 0, 0, 0 },
  { 2, 3, 4, 5, 0, 0, 0, 0 }, { 0, 1, 2, 3, 4, 5, 0, 0 },
  { 6, 7, 0, 0, 0, 0, 0, 0 }, { 0, 1, 6, 7, 0, 0, 0, 0 },
  { 2, 3, 6, 7, 0, 0, 0, 0 }, { 0, 1, 2, 3, 6, 7, 0, 0 },
  { 4, 5, 6, 7, 0, 0, 0, 0 }, { 0, 1, 4, 5, 6, 7, 0, 0 },
  { 2, 3, 4, 5, 6, 7, 0, 0 }, { 0, 1, 2, 3, 4, 5, 6, 7 },
};
#define Z4 0x80, 0x80, 0x80, 0x80
#define L0 0, 1, 2, 3
#define L1 4, 5, 6, 7
#define L2 8, 9, 10, 11
#define L3 12, 13, 14, 15
static const unsigned char sa_lut32[16][16] __attribute__ ((aligned (16))) = {
  { Z4, Z4, Z4, Z4 }, { L0, Z4, Z4, Z4 }, { L1, Z4, Z4, Z4 },
  { L0, L1, Z4, Z4 }, { L2, Z4, Z4, Z4 }, { L0, L2, Z4, Z4 },
  { L1, L2, Z4, Z4 }, { L0, L1, L2, Z4 }, { L3, Z4, Z4, Z4 },
  { L0, L3, Z4, Z4 }, { L1, L3, Z4, Z4 }, { L0, L1, L3, Z4 },
  { L2, L3, Z4, Z4 }, { L0, L2, L3, Z4 }, { L1, L2, L3, Z4 },
  { L0, L1, L2, L3 },
};
#undef Z4
#undef L0
#undef L1
#undef L2
#undef L3

/* The vector stores below write whole vectors: up to 15 elements past the
   last one kept (the arrays have room for that).  */

/* The points left after the near neighbours (smallest approximate value not
   below lim), in order: their numbers and directions.  */
K_AVX512_FMA static int
sa_keep1_avx512 (int ngrid, const float *restrict mb, float lim,
                 const float *restrict gx, const float *restrict gy,
                 const float *restrict gz, int *restrict rem,
                 float *restrict qx, float *restrict qy, float *restrict qz)
{
  const __m512 vl = _mm512_set1_ps (lim);
  const __m512i iota = _mm512_setr_epi32 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                          11, 12, 13, 14, 15);
  int nr = 0;
  for (int ip = 0; ip < ngrid; ip += 16)
    {
      const __mmask16 valid = ngrid - ip >= 16
                                ? 0xffff
                                : (__mmask16) ((1u << (ngrid - ip)) - 1);
      const __mmask16 keep = _mm512_mask_cmp_ps_mask (
        valid, _mm512_loadu_ps (mb + ip), vl, _CMP_NLT_UQ);
      const __m512i idx = _mm512_add_epi32 (_mm512_set1_epi32 (ip), iota);
      _mm512_storeu_si512 (rem + nr, _mm512_maskz_compress_epi32 (keep, idx));
      _mm512_storeu_ps (qx + nr, _mm512_maskz_compress_ps (
                                   keep, _mm512_loadu_ps (gx + ip)));
      _mm512_storeu_ps (qy + nr, _mm512_maskz_compress_ps (
                                   keep, _mm512_loadu_ps (gy + ip)));
      _mm512_storeu_ps (qz + nr, _mm512_maskz_compress_ps (
                                   keep, _mm512_loadu_ps (gz + ip)));
      nr += __builtin_popcount (keep);
    }
  return nr;
}

K_AVX2_FMA static int
sa_keep1_avx2 (int ngrid, const float *restrict mb, float lim,
               const float *restrict gx, const float *restrict gy,
               const float *restrict gz, int *restrict rem,
               float *restrict qx, float *restrict qy, float *restrict qz)
{
  const __m128 vl = _mm_set1_ps (lim);
  const __m128i iota = _mm_setr_epi32 (0, 1, 2, 3);
  int nr = 0;
  for (int ip = 0; ip < ngrid; ip += 4)
    {
      const int valid = ngrid - ip >= 4 ? 15 : (1 << (ngrid - ip)) - 1;
      const int keep = _mm_movemask_ps (_mm_cmp_ps (_mm_loadu_ps (mb + ip), vl,
                                                    _CMP_NLT_UQ))
                       & valid;
      const __m128i p = _mm_load_si128 ((const __m128i *) sa_lut32[keep]);
      const __m128i idx = _mm_add_epi32 (_mm_set1_epi32 (ip), iota);
      _mm_storeu_si128 ((__m128i *) (rem + nr), _mm_shuffle_epi8 (idx, p));
      _mm_storeu_si128 ((__m128i *) (qx + nr), _mm_shuffle_epi8 (
                          _mm_castps_si128 (_mm_loadu_ps (gx + ip)), p));
      _mm_storeu_si128 ((__m128i *) (qy + nr), _mm_shuffle_epi8 (
                          _mm_castps_si128 (_mm_loadu_ps (gy + ip)), p));
      _mm_storeu_si128 ((__m128i *) (qz + nr), _mm_shuffle_epi8 (
                          _mm_castps_si128 (_mm_loadu_ps (gz + ip)), p));
      nr += __builtin_popcount (keep);
    }
  return nr;
}

/* The second pass for the nrp points left (a multiple of 16): the smallest
   approximate value of all neighbours (mb), and the bits of the neighbours
   with a value below their threshold, 64 neighbours a word (cand, word w of
   point r at cand[w * nrp + r]).  */
K_AVX512_FMA static void
sa_pass2_avx512 (int nrp, const float *restrict qx, const float *restrict qy,
                 const float *restrict qz, const struct sa_nbr *b,
                 float *restrict mb, uint64_t *restrict cand)
{
  const int nf = b->nf, nw = (nf + 63) >> 6;
  for (int r = 0; r < nrp; r += 16)
    {
      const __m512 gx = _mm512_loadu_ps (qx + r);
      const __m512 gy = _mm512_loadu_ps (qy + r);
      const __m512 gz = _mm512_loadu_ps (qz + r);
      __m512 m = _mm512_set1_ps (INFINITY);
      for (int w = 0; w < nw; w++)
        {
          __m512i c0 = _mm512_setzero_si512 (), c1 = _mm512_setzero_si512 ();
          const int i1 = 64 * w + 64 < nf ? 64 * w + 64 : nf;
          for (int i = 64 * w; i < i1; i++)
            {
              const __m512 t = _mm512_fmadd_ps (
                gz, _mm512_set1_ps (b->ez[i]),
                _mm512_fmadd_ps (gy, _mm512_set1_ps (b->ey[i]),
                                 _mm512_fmadd_ps (gx, _mm512_set1_ps (b->ex[i]),
                                                  _mm512_set1_ps (b->kb[i]))));
              m = _mm512_min_ps (t, m); /* t < m ? t : m */
              const __mmask16 in = _mm512_cmp_ps_mask (
                t, _mm512_set1_ps (b->th[i]), _CMP_LT_OQ);
              const __m512i bit
                = _mm512_set1_epi64 ((long long) (1ull << (i & 63)));
              c0 = _mm512_mask_or_epi64 (c0, (__mmask8) in, c0, bit);
              c1 = _mm512_mask_or_epi64 (c1, (__mmask8) (in >> 8), c1, bit);
            }
          _mm512_storeu_si512 (cand + (ptrdiff_t) w * nrp + r, c0);
          _mm512_storeu_si512 (cand + (ptrdiff_t) w * nrp + r + 8, c1);
        }
      _mm512_storeu_ps (mb + r, m);
    }
}

K_AVX2_FMA static void
sa_pass2_avx2 (int nrp, const float *restrict qx, const float *restrict qy,
               const float *restrict qz, const struct sa_nbr *b,
               float *restrict mb, uint64_t *restrict cand)
{
  const int nf = b->nf, nw = (nf + 63) >> 6;
  for (int r = 0; r < nrp; r += 8)
    {
      const __m256 gx = _mm256_loadu_ps (qx + r);
      const __m256 gy = _mm256_loadu_ps (qy + r);
      const __m256 gz = _mm256_loadu_ps (qz + r);
      __m256 m = _mm256_set1_ps (INFINITY);
      for (int w = 0; w < nw; w++)
        {
          __m256i c0 = _mm256_setzero_si256 (), c1 = _mm256_setzero_si256 ();
          const int i1 = 64 * w + 64 < nf ? 64 * w + 64 : nf;
          for (int i = 64 * w; i < i1; i++)
            {
              const __m256 t = _mm256_fmadd_ps (
                gz, _mm256_set1_ps (b->ez[i]),
                _mm256_fmadd_ps (gy, _mm256_set1_ps (b->ey[i]),
                                 _mm256_fmadd_ps (gx, _mm256_set1_ps (b->ex[i]),
                                                  _mm256_set1_ps (b->kb[i]))));
              m = _mm256_min_ps (t, m); /* t < m ? t : m */
              const __m256i in = _mm256_castps_si256 (
                _mm256_cmp_ps (t, _mm256_set1_ps (b->th[i]), _CMP_LT_OQ));
              const __m256i bit
                = _mm256_set1_epi64x ((long long) (1ull << (i & 63)));
              c0 = _mm256_or_si256 (
                c0, _mm256_and_si256 (bit, _mm256_cvtepi32_epi64 (
                                             _mm256_castsi256_si128 (in))));
              c1 = _mm256_or_si256 (
                c1, _mm256_and_si256 (bit, _mm256_cvtepi32_epi64 (
                                             _mm256_extracti128_si256 (in, 1))));
            }
          _mm256_storeu_si256 ((__m256i *) (cand + (ptrdiff_t) w * nrp + r), c0);
          _mm256_storeu_si256 ((__m256i *) (cand + (ptrdiff_t) w * nrp + r + 4),
                               c1);
        }
      _mm256_storeu_ps (mb + r, m);
    }
}

/* Of the nr points left, the free ones (smallest approximate value above
   lim; within lim of 0: the distances decide), in order, in place, with the
   words of their bits (nw words, nrp apart).  */
K_AVX512_FMA static int
sa_keep2_avx512 (int nr, int nrp, int nw, const float *restrict mb, float lim,
                 int *restrict rem, uint64_t *restrict cand,
                 const struct sa_atom *a)
{
  const __m512 vp = _mm512_set1_ps (lim), vm = _mm512_set1_ps (-lim);
  int nfree = 0;
  for (int r = 0; r < nr; r += 16)
    {
      const __mmask16 valid = nr - r >= 16
                                ? 0xffff
                                : (__mmask16) ((1u << (nr - r)) - 1);
      const __m512 m = _mm512_loadu_ps (mb + r);
      __mmask16 fr = _mm512_mask_cmp_ps_mask (valid, m, vp, _CMP_GT_OQ);
      const __mmask16 unc
        = valid & ~fr & ~_mm512_cmp_ps_mask (m, vm, _CMP_LT_OQ);
      if (__builtin_expect (unc != 0, 0))
        for (int l = 0; l < 16; l++)
          if (unc >> l & 1)
            fr |= (__mmask16) (sa_exact_free (a, rem[r + l]) << l);
      const __m512i ri = _mm512_loadu_si512 (rem + r);
      _mm512_storeu_si512 (rem + nfree, _mm512_maskz_compress_epi32 (fr, ri));
      const int plo = __builtin_popcount (fr & 0xff);
      for (int w = 0; w < nw; w++)
        {
          uint64_t *cw = cand + (ptrdiff_t) w * nrp;
          const __m512i c0 = _mm512_loadu_si512 (cw + r);
          const __m512i c1 = _mm512_loadu_si512 (cw + r + 8);
          _mm512_storeu_si512 (cw + nfree,
                               _mm512_maskz_compress_epi64 ((__mmask8) fr, c0));
          _mm512_storeu_si512 (cw + nfree + plo, _mm512_maskz_compress_epi64 (
                                                   (__mmask8) (fr >> 8), c1));
        }
      nfree += __builtin_popcount (fr);
    }
  return nfree;
}

K_AVX2_FMA static int
sa_keep2_avx2 (int nr, int nrp, int nw, const float *restrict mb, float lim,
               int *restrict rem, uint64_t *restrict cand,
               const struct sa_atom *a)
{
  const __m128 vp = _mm_set1_ps (lim), vm = _mm_set1_ps (-lim);
  int nfree = 0;
  for (int r = 0; r < nr; r += 4)
    {
      const int valid = nr - r >= 4 ? 15 : (1 << (nr - r)) - 1;
      const __m128 m = _mm_loadu_ps (mb + r);
      int fr = _mm_movemask_ps (_mm_cmp_ps (m, vp, _CMP_GT_OQ)) & valid;
      const int unc = valid & ~fr
                      & ~_mm_movemask_ps (_mm_cmp_ps (m, vm, _CMP_LT_OQ));
      if (__builtin_expect (unc != 0, 0))
        for (int l = 0; l < 4; l++)
          if (unc >> l & 1)
            fr |= sa_exact_free (a, rem[r + l]) << l;
      const __m128i p32 = _mm_load_si128 ((const __m128i *) sa_lut32[fr]);
      const __m256i p64 = _mm256_load_si256 ((const __m256i *) sa_lut64[fr]);
      const __m128i ri = _mm_loadu_si128 ((const __m128i *) (rem + r));
      _mm_storeu_si128 ((__m128i *) (rem + nfree), _mm_shuffle_epi8 (ri, p32));
      for (int w = 0; w < nw; w++)
        {
          uint64_t *cw = cand + (ptrdiff_t) w * nrp;
          const __m256i c = _mm256_loadu_si256 ((const __m256i *) (cw + r));
          _mm256_storeu_si256 ((__m256i *) (cw + nfree),
                               _mm256_permutevar8x32_epi32 (c, p64));
        }
      nfree += __builtin_popcount (fr);
    }
  return nfree;
}
#endif

/* Atom iat (from 0) with neighbours nnl[0..nno-1] (atom numbers from 1).
   rout, rin: sqrt of the two limits trj2 of every atom; gxs, gys, gzs: the
   directions of the grid, and gxf, gyf, gzf the same in single precision,
   both padded with numbers that are not a number up to a multiple of 16;
   gmax the largest length of one, gdev the largest deviation of its square
   from 1; dw and iw: work arrays of numsa_ndouble and numsa_nint elements;
   level: 0 plain, 1 AVX2, 2 AVX-512 (a constant; the approximate values use
   fused multiply-adds with 1 and 2).  Returns the surface of the atom;
   grads, the gradient column of the atom, is overwritten: with compact 0 all
   of it (3*nat), with compact 1 only the atom and its neighbours, in that
   order (3*(nno + 1) numbers: the atom, then nnl[0], nnl[1], ...).  */
ALWAYS_INLINE double
numsa_body (int iat, int nat, int nno, cip nnl, cdp xyz, cdp vdwsa, cdp trj2,
            cdp rout, cdp rin, double wr, int ngrid, cdp gxs, cdp gys,
            cdp gzs, const float *restrict gxf, const float *restrict gyf,
            const float *restrict gzf, cdp angw, double gmax, double gdev,
            double ah0, double ah1, double ah3, double tolsesp, dp dw,
            int *restrict iw, dp grads, int compact, const int level)
{
  const int use_fma = level > 0;
  const double xa = xyz[3 * (ptrdiff_t) iat];
  const double ya = xyz[3 * (ptrdiff_t) iat + 1];
  const double za = xyz[3 * (ptrdiff_t) iat + 2];
  const double rsas = vdwsa[iat];
  const double rg = rsas * gmax, rs2 = rsas * rsas, rs2x = 2.0 * rsas;
  const ptrdiff_t c = nno + 16, gp = ngrid + 16;
  double *restrict fx = dw, *restrict fy = fx + c, *restrict fz = fy + c;
  double *restrict fro = fz + c, *restrict fri = fro + c;
  double *restrict fvd = fri + c, *restrict fbd = fvd + c;
  double *restrict ppx = fbd + c, *restrict ppy = ppx + gp;
  double *restrict ppz = ppy + gp;
  float *restrict kbf = (float *) (ppz + gp), *restrict exf = kbf + c;
  float *restrict eyf = exf + c, *restrict ezf = eyf + c;
  float *restrict thf = ezf + c;
  float *restrict qgx = thf + c, *restrict qgy = qgx + gp;
  float *restrict qgz = qgy + gp, *restrict mbf = qgz + gp;
  uint64_t *restrict cand
    = (uint64_t *) (ppz + gp + (5 * c + 4 * gp + 1) / 2);
  int *restrict fid = iw, *restrict rem = fid + c, *restrict fps = rem + gp;

  /* The margin M of the approximate values in double precision.  Their
     difference from s - limit of the Fortran loop comes from the rounding
     of the coordinates of the point and of the differences (a few hundred
     units in the last place of the largest coordinate, times the
     distances), and from |g|^2 - 1; M is some thousand times that.  */
  const double L = fabs (xa) + fabs (ya) + fabs (za) + 2.0 * rg + 30.0;
  const double M = 1e-12 * L * L + rs2 * gdev;

  /* the neighbours that can reach a grid point, in list order (every one is
     written, only those are counted); fbd < 0: it can also bury one */
  int nf = 0;
  for (int i = 0; i < nno; i++)
    {
      const int ia = nnl[i] - 1;
      const double *p = xyz + 3 * (ptrdiff_t) ia;
      const double d2 = sqdist (xa - p[0], ya - p[1], za - p[2]);
      const double reach = rg + rout[ia], bury = rg + rin[ia];
      fx[nf] = p[0], fy[nf] = p[1], fz[nf] = p[2];
      fro[nf] = trj2[2 * (ptrdiff_t) ia + 1];
      fri[nf] = trj2[2 * (ptrdiff_t) ia];
      fvd[nf] = vdwsa[ia], fid[nf] = ia, fps[nf] = compact ? i + 1 : ia;
      fbd[nf] = d2 - (bury * bury * (1.0 + 1e-10) + 1e-20);
      nf += d2 < reach * reach * (1.0 + 1e-10) + 1e-20;
    }
  /* With d = a - x (a the atom, x the neighbour): s = |d + rsas g|^2 =
     |d|^2 + rsas^2 |g|^2 + 2 rsas g.d, so s - limit is about k + g.e with
     e = 2 rsas d and k = |d|^2 + rsas^2 - limit (kb for ri2, ko for ro2).
     Here k for ri2 and e in single precision, and S, the largest
     |k| + gmax |e|_1.  key: |d|^2 of a neighbour that can bury a point, else
     infinity.  */
  double *restrict key = fbd;
  double smax = 0.0;
  SIMD_LOOP_MAX (smax)
  for (int i = 0; i < nf; i++)
    {
      const double dx = xa - fx[i], dy = ya - fy[i], dz = za - fz[i];
      const double d2 = sqdist (dx, dy, dz);
      const double ex = rs2x * dx, ey = rs2x * dy, ez = rs2x * dz;
      const double kb = d2 + rs2 - fri[i], ko = d2 + rs2 - fro[i];
      exf[i] = (float) ex, eyf[i] = (float) ey, ezf[i] = (float) ez;
      kbf[i] = (float) kb;
      key[i] = fbd[i] < 0.0 ? d2 : INFINITY;
      const double ak = fabs (kb) > fabs (ko) ? fabs (kb) : fabs (ko);
      const double s = ak + gmax * (fabs (ex) + fabs (ey) + fabs (ez));
      smax = s > smax ? s : smax;
    }
  /* The margin Mf of the approximate values in single precision.  k, e and
     g rounded to single precision (relative error at most u = 2^-24 each)
     and three roundings of the sums (six without fused multiply-adds) put
     them less than 7 u S from k + g.e, so Mf = M + 10 u S.  Mf and the
     thresholds of the outer limits, (ro2 - ri2) + Mf for the value with
     ri2 (the same g.e), are rounded up (the factor 1 + 2^-20 before the
     conversion).  */
  const double Mf = M + 10.0 * 0x1p-24 * smax;
  const float mfu = (float) (Mf * (1.0 + 0x1p-20));
  SIMD_LOOP
  for (int i = 0; i < nf; i++)
    thf[i] = (float) (((fro[i] - fri[i]) + Mf) * (1.0 + 0x1p-20));
  /* Up to SA_NEAR near ones that can bury a point (which ones does not
     matter for the result): those within SA_R1 of the atom, then those
     within SA_R2, in list order.  The rest of the set buries nothing.  */
  float bex[SA_NEAR], bey[SA_NEAR], bez[SA_NEAR], bkb[SA_NEAR];
  int sel[SA_NEAR + 1];
  int nb = 0;
  for (int i = 0; i < nf && nb < SA_NEAR; i++)
    {
      sel[nb] = i;
      nb += key[i] < SA_R1 * SA_R1;
    }
  for (int i = 0; i < nf && nb < SA_NEAR; i++)
    {
      sel[nb] = i;
      nb += key[i] >= SA_R1 * SA_R1 && key[i] < SA_R2 * SA_R2;
    }
  for (int k = 0; k < nb; k++)
    {
      const int i = sel[k];
      bex[k] = exf[i], bey[k] = eyf[i], bez[k] = ezf[i], bkb[k] = kbf[i];
    }
  for (int k = nb; k < SA_NEAR; k++)
    bex[k] = bey[k] = bez[k] = 0.0f, bkb[k] = 3e38f;

  /* Buried by a near one for sure (approximate value below -Mf)?  The
     padding directions give values that are not a number, which pass no
     comparison (here and below).  */
  const int ngp = (ngrid + 15) & ~15;
  SIMD_LOOP
  for (int ip = 0; ip < ngp; ip++)
    {
      const float gx = gxf[ip], gy = gyf[ip], gz = gzf[ip];
      float m = 3e38f;
      for (int k = 0; k < SA_NEAR; k++)
        {
          const float t = SA_T (bkb[k], bex[k], bey[k], bez[k], gx, gy, gz);
          m = t < m ? t : m;
        }
      mbf[ip] = m;
    }
  /* the other points, padded to a multiple of 16 */
  int nr;
#if K_MULTI
  if (level == 2)
    nr = sa_keep1_avx512 (ngrid, mbf, -mfu, gxf, gyf, gzf, rem, qgx, qgy,
                          qgz);
  else if (level == 1)
    nr = sa_keep1_avx2 (ngrid, mbf, -mfu, gxf, gyf, gzf, rem, qgx, qgy, qgz);
  else
#endif
    {
      nr = 0;
      for (int ip = 0; ip < ngrid; ip++)
        {
          rem[nr] = ip, qgx[nr] = gxf[ip], qgy[nr] = gyf[ip];
          qgz[nr] = gzf[ip];
          nr += !(mbf[ip] < -mfu);
        }
    }
  const int nrp = (nr + 15) & ~15;
  for (int r = nr; r < nrp; r++)
    qgx[r] = qgy[r] = qgz[r] = NAN;
  /* For them the smallest approximate value of all neighbours, and the
     neighbours that may come within the outer limit: a pair with s < ro2
     has a value below (ro2 - ri2) + Mf; one at or above that has s >= ro2.
     64 neighbours a word (nw words, nrp apart).  */
  const int nw = (nf + 63) >> 6;
  const struct sa_nbr nbr = { kbf, exf, eyf, ezf, thf, nf };
#if K_MULTI
  if (level == 2)
    sa_pass2_avx512 (nrp, qgx, qgy, qgz, &nbr, mbf, cand);
  else if (level == 1)
    sa_pass2_avx2 (nrp, qgx, qgy, qgz, &nbr, mbf, cand);
  else
#endif
    for (int r = 0; r < nrp; r++)
      {
        const float gx = qgx[r], gy = qgy[r], gz = qgz[r];
        float m = INFINITY;
        for (int w = 0; w < nw; w++)
          {
            uint64_t cw = 0;
            const int i1 = 64 * w + 64 < nf ? 64 * w + 64 : nf;
            for (int i = 64 * w; i < i1; i++)
              {
                const float t
                  = SA_T (kbf[i], exf[i], eyf[i], ezf[i], gx, gy, gz);
                m = t < m ? t : m;
                cw |= t < thf[i] ? 1ull << (i & 63) : 0;
              }
            cand[(ptrdiff_t) w * nrp + r] = cw;
          }
        mbf[r] = m;
      }
  /* free for sure (above Mf), buried for sure (below -Mf); else the
     distances of the Fortran loop decide */
  const struct sa_atom at = { xa, ya, za, rsas, gxs, gys, gzs,
                              fx, fy, fz, fri, nf };
#if K_MULTI
  if (level == 2)
    nr = sa_keep2_avx512 (nr, nrp, nw, mbf, mfu, rem, cand, &at);
  else if (level == 1)
    nr = sa_keep2_avx2 (nr, nrp, nw, mbf, mfu, rem, cand, &at);
  else
#endif
    {
      int nfree = 0;
      for (int r = 0; r < nr; r++)
        {
          const float m = mbf[r];
          int fr = m > mfu;
          if (!fr && !(m < -mfu))
            fr = sa_exact_free (&at, rem[r]);
          rem[nfree] = rem[r];
          for (int w = 0; w < nw; w++)
            cand[(ptrdiff_t) w * nrp + nfree] = cand[(ptrdiff_t) w * nrp + r];
          nfree += fr;
        }
      nr = nfree;
    }

  /* The marked pairs of the free points (and room for one number per
     point) */
  int nh = 0;
  for (int w = 0; w < nw; w++)
    for (int r = 0; r < nr; r++)
      nh += __builtin_popcountll (cand[(ptrdiff_t) w * nrp + r]);
  const size_t mxh = (size_t) (nh > nr ? nh : nr) + 16;
  if (10 * mxh > sa_ndbuf)
    {
      free (sa_dbuf);
      sa_ndbuf = 10 * mxh > 2 * sa_ndbuf ? 10 * mxh : 2 * sa_ndbuf;
      sa_dbuf = malloc (sa_ndbuf * sizeof (double));
      if (!sa_dbuf)
        abort ();
    }
  if (2 * mxh > sa_nibuf)
    {
      free (sa_ibuf);
      sa_nibuf = 2 * mxh > 2 * sa_nibuf ? 2 * mxh : 2 * sa_nibuf;
      sa_ibuf = malloc (sa_nibuf * sizeof (int));
      if (!sa_ibuf)
        abort ();
    }
  double *restrict htx = sa_dbuf, *restrict hty = htx + mxh;
  double *restrict htz = hty + mxh, *restrict ht2 = htz + mxh;
  double *restrict hvd = ht2 + mxh, *restrict hsa = hvd + mxh;
  double *restrict hgx = hsa + mxh, *restrict hgy = hgx + mxh;
  double *restrict hgz = hgy + mxh;
  uint64_t *restrict hin = (uint64_t *) (hgz + mxh);
  int *restrict hk = sa_ibuf, *restrict hr = hk + mxh;

  /* The marked pairs in order: point after point, within a point bit after
     bit (list order).  The first two bits of a word are taken without a
     branch: a step without a bit writes into the next free place and is not
     counted.  */
  int nc = 0;
  for (int r = 0; r < nr; r++)
    for (int w = 0; w < nw; w++)
      {
        uint64_t m = cand[(ptrdiff_t) w * nrp + r];
        const int base = 64 * w;
        hk[nc] = base + __builtin_ctzll (m | (1ull << 63)), hr[nc] = r;
        nc += m != 0;
        m &= m - 1;
        hk[nc] = base + __builtin_ctzll (m | (1ull << 63)), hr[nc] = r;
        nc += m != 0;
        m &= m - 1;
        while (m)
          {
            hk[nc] = base + __builtin_ctzll (m), hr[nc] = r;
            nc++;
            m &= m - 1;
          }
      }
  /* Their difference vectors and squared distances as the Fortran loop
     computes them (with the grid point it forms), whether within the outer
     limit, radii, places in the gradient column.  */
  for (int r = 0; r < nr; r++)
    {
      const int ip = rem[r];
      ppx[r] = xa + rsas * gxs[ip];
      ppy[r] = ya + rsas * gys[ip];
      ppz[r] = za + rsas * gzs[ip];
    }
  for (int h = 0; h < nh; h++)
    {
      const int i = hk[h], r = hr[h];
      const double tx = ppx[r] - fx[i], ty = ppy[r] - fy[i];
      const double tz = ppz[r] - fz[i];
      const double t2 = sqdist (tx, ty, tz);
      htx[h] = tx, hty[h] = ty, htz[h] = tz, ht2[h] = t2;
      hvd[h] = fvd[i];
      hin[h] = t2 < fro[i] ? ~(uint64_t) 0 : 0;
      hk[h] = 3 * fps[i];
    }
  /* their factors and derivative terms (the expressions of the Fortran
     loop); the factor 1 for those not within the outer limit */
  SIMD_LOOP
  for (int h = 0; h < nh; h++)
    {
      const double sqtj = sqrt_nn (ht2[h]);
      const double uj = sqtj - hvd[h];
      const double ah3uj2 = ah3 * uj * uj;
      double dsasaij = ah1 + 3.0 * ah3uj2;
      const double sasaij = ah0 + (ah1 + ah3uj2) * uj;
      dsasaij = dsasaij / (sasaij * sqtj);
      hsa[h] = hin[h] ? sasaij : 1.0;
      hgx[h] = dsasaij * htx[h], hgy[h] = dsasaij * hty[h];
      hgz[h] = dsasaij * htz[h];
    }
  /* The product of every point, factor after factor in that order; its
     weight; whether it counts (product above tolsesp).  A point that does
     not count, and a pair not within the outer limit, add +0.0 to every sum
     below, which changes none of them (a sum that starts at +0.0 is never
     -0.0).  */
  double *sp = htx, *wz = hty; /* (free again) */
  uint64_t *okm = (uint64_t *) htz;
  for (int r = 0; r < nr; r++)
    sp[r] = 1.0;
  for (int h = 0; h < nh; h++)
    sp[hr[h]] = sp[hr[h]] * hsa[h];
  for (int r = 0; r < nr; r++)
    {
      wz[r] = angw[rem[r]] * wr * sp[r];
      okm[r] = sp[r] > tolsesp ? ~(uint64_t) 0 : 0;
    }
  /* The surface (a sum over the points) and the gradient column (sums over
     the pairs) as the Fortran loop forms them, in one loop so that the two
     chains of additions overlap.  The column of the atom itself is summed in
     registers (no neighbour is the atom itself).  */
  memset (grads, 0, 3 * (size_t) (compact ? nno + 1 : nat) * sizeof (double));
  double sasai = 0.0, ga0 = 0.0, ga1 = 0.0, ga2 = 0.0;
  const int nboth = nh < nr ? nh : nr;
#define SA_SUM(r_)                                                            \
  do                                                                          \
    {                                                                         \
      uint64_t u_;                                                            \
      double w_;                                                              \
      memcpy (&u_, &wz[r_], 8);                                               \
      u_ &= okm[r_];                                                          \
      memcpy (&w_, &u_, 8);                                                   \
      sasai = sasai + w_;                                                     \
    }                                                                         \
  while (0)
#define SA_GRAD(h_)                                                           \
  do                                                                          \
    {                                                                         \
      const int r_ = hr[h_];                                                  \
      const double w_ = wz[r_];                                               \
      const uint64_t m_ = okm[r_] & hin[h_];                                  \
      double drx_ = w_ * hgx[h_], dry_ = w_ * hgy[h_], drz_ = w_ * hgz[h_];   \
      uint64_t ux_, uy_, uz_;                                                 \
      memcpy (&ux_, &drx_, 8), memcpy (&uy_, &dry_, 8);                       \
      memcpy (&uz_, &drz_, 8);                                                \
      ux_ &= m_, uy_ &= m_, uz_ &= m_;                                        \
      memcpy (&drx_, &ux_, 8), memcpy (&dry_, &uy_, 8);                       \
      memcpy (&drz_, &uz_, 8);                                                \
      const ptrdiff_t j_ = hk[h_];                                            \
      ga0 += drx_, ga1 += dry_, ga2 += drz_;                                  \
      grads[j_] -= drx_, grads[j_ + 1] -= dry_, grads[j_ + 2] -= drz_;        \
    }                                                                         \
  while (0)
  for (int h = 0; h < nboth; h++)
    {
      SA_SUM (h);
      SA_GRAD (h);
    }
  for (int r = nboth; r < nr; r++)
    SA_SUM (r);
  for (int h = nboth; h < nh; h++)
    SA_GRAD (h);
#undef SA_SUM
#undef SA_GRAD
  const ptrdiff_t self = compact ? 0 : 3 * (ptrdiff_t) iat;
  grads[self] = ga0;
  grads[self + 1] = ga1;
  grads[self + 2] = ga2;
  return sasai;
}

/* ------------------------------------------------------------------------- */
/* The Born part of the ALPB/GBSA model with the P16 kernel and no salt
   (gbsa/gbsa.f90, gbsa/born.f90, gbsa/kernel.f90): the neighbour lists of the
   surface, the Born radii and their derivatives, the Born matrix, and the
   gradients of the Born energy and of the hydrogen-bond term.

   The Fortran loops go over the pairs (i, j), j < i, of the pair list ppind,
   which gbsa.f90 makes in this order: row i of pairs (i, 1), ..., (i, i - 1)
   after row i - 1.  Here the pairs are taken in the same order, one row at a
   time: the terms of a row are vector code, and every sum is then formed in
   the order of the Fortran loop.  The difference vector of a pair and its
   length are computed as update_nnlist_gbsa computes them (the Fortran loops
   read them from ddpair, which holds the same numbers).  */

/* first pair of row i */
#define GB_ROW(i) ((size_t) (i) * (size_t) ((i) - 1) / 2)

/* The neighbours of every atom within the cutoff of the surface (and of the
   Born radii), nnlists(1:nnsas(a), a), and the number of pairs within the
   cutoff of the Born radii.  update_nnlist_gbsa_sequential appends j to the
   list of i and i to that of j while it goes through the pairs (i, j) in
   order, which gives every list in ascending order: that is how it is made
   here, one atom at a time.  The square of a distance does not depend on the
   order of the two atoms.  The rest of nnlists, and nnlistr and ddpair, are
   not written (only the Fortran loops read them).  */
ALWAYS_INLINE int
gbnn_body (int nat, cdp xs, cdp ys, cdp zs, double lrcut2, double srcut2,
           int *restrict nnsas, int *restrict nnlists, dp d2)
{
  int nrad = 0;
  for (int a = 0; a < nat; a++)
    {
      const double xa = xs[a], ya = ys[a], za = zs[a];
      SIMD_LOOP
      for (int b = 0; b < nat; b++)
        {
          const double dx = xa - xs[b], dy = ya - ys[b], dz = za - zs[b];
          d2[b] = dx * dx + dy * dy + dz * dz;
        }
      int *restrict l = nnlists + (size_t) a * nat;
      int n = 0, nr = 0;
      for (int b = 0; b < nat; b++)
        {
          const int in = d2[b] < lrcut2 && b != a;
          l[n] = b + 1;
          n += in && d2[b] < srcut2;
          nr += in && b < a;
        }
      nnsas[a] = n;
      nrad += nr;
    }
  return nrad;
}

/* Work of gbpsi_body, in numbers of doubles (with G not NULL: g 1) */
static size_t
gbpsi_ndouble (int nat, int g)
{
  return g ? 17 * (size_t) nat : 16 * (size_t) nat + 2 * GB_ROW (nat);
}

/* The Born radii brad and their derivatives brdr(3, nat, nat), as
   compute_bornr with compute_psi.  psi(i) and dpsitr(:, i) are sums over the
   pairs within the cutoff in the order of the pair list; brdr(:, j, i) is
   (0 - dg*dr)*dpsi(i), (0 + dg*dr)*dpsi(i) or, where no pair term writes it,
   0*dpsi(i); the diagonal is dpsitr(:, i)*dpsi(i).  The terms of a pair use
   log of the C library, as the Fortran loop.  Where the spheres overlap one
   way only and the ij term is skipped (case 1 of compute_psi), the ji term
   uses r1 of an earlier pair: that is reproduced too.  If no earlier pair
   has set r1, the Fortran reads it undefined: then 1 is returned (else 0),
   and the caller is to use the Fortran routine instead.
   With G not NULL brdr is not written, but what makes it: G(nat, nat) the
   factors dg, column j (of brad(j)) and row i holding the dg of
   brdr(:, i, j) (G(j, j) = 0), diag(3, nat) the diagonal
   dpsitr(:, i)*dpsi(i) and dpo(nat) the factors dpsi.  Then for i /= j
   brdr(:, i, j) = (0 - G(i, j)*(x(:, j) - x(:, i)))*dpo(j), the same
   numbers as above: for i > j the term above is
   (0 + dg*(x(:, i) - x(:, j)))*dpsi(j), and x(:, i) - x(:, j) is
   -(x(:, j) - x(:, i)) exactly, so dg times it the negative of dg times the
   other; where the two coordinates are equal both differences are +0, and
   0 plus or minus dg*(+0) is +0 either way.  */
ALWAYS_INLINE int
gbpsi_body (int nat, cdp xs, cdp ys, cdp zs, double lrcut2, cdp rho, cdp vdwr,
            cdp svdw, double c1, double alp, double bet, double gam, dp brad,
            dp brdr, dp w, dp G, dp diag, dp dpo)
{
  const size_t np = GB_ROW (nat);
  dp psi = w, dpx = psi + nat, dpy = dpx + nat, dpz = dpy + nat;
  dp dpsi = dpz + nat, rh1 = dpsi + nat;
  dp rr = rh1 + nat, r1b = rr + nat, kd = r1b + nat, st = kd + nat;
  dp ai = st + nat, aj = ai + nat, li = aj + nat, lj = li + nat;
  dp gi = lj + nat, gj = gi + nat;
  /* the dg of the pairs (i, j < i): of the terms of i in row i of dgi, of
     those of j in row i of dgj; with G, straight in G (column i, rows j < i)
     and in dgjt, then put in G (row i, columns j < i) */
  dp dgi = G ? NULL : gj + nat, dgj = G ? NULL : dgi + np;
  dp dgjt = G ? gj + nat : NULL;
  for (int a = 0; a < nat; a++)
    {
      psi[a] = 0.0;
      dpx[a] = 0.0;
      dpy[a] = 0.0;
      dpz[a] = 0.0;
      rh1[a] = 1.0 / vdwr[a];
    }
  double r1last = 0.0; /* r1 of the Fortran loop */
  int r1set = 0, undef = 0;
  for (int i = 1; i < nat; i++)
    {
      const double xi = xs[i], yi = ys[i], zi = zs[i];
      const double rhoi = rho[i], rvi = vdwr[i], rh1i = rh1[i];
      double *dgir = G ? G + (size_t) nat * i : dgi + GB_ROW (i);
      double *dgjr = G ? dgjt : dgj + GB_ROW (i);
      /* distances, and the arguments of the logarithms; kd: 0 beyond the
         cutoff, 1 two logarithms, 2 one (case 0 with equal radii) */
      SIMD_LOOP
      for (int j = 0; j < i; j++)
        {
          const double dx = xi - xs[j], dy = yi - ys[j], dz = zi - zs[j];
          const double dr2 = dx * dx + dy * dy + dz * dz;
          const double r = sqrt_nn (dr2);
          const double rhoj = rho[j], rvj = vdwr[j];
          const int ovij = !(r >= rvi + rhoj), ovji = !(r >= rhoi + rvj);
          const int eq = fabs (rhoi - rhoj) < 1.0e-8;
          const double api = r + rhoj, ami = r - rhoj;
          const double apj = r + rhoi, amj = r - rhoi;
          rr[j] = r;
          kd[j] = dr2 < lrcut2 ? (!ovij && !ovji && eq ? 2.0 : 1.0) : 0.0;
          ai[j] = ovij ? api * rh1i : ami / api;
          aj[j] = ovji ? apj * rh1[j] : amj / apj;
        }
      /* the logarithms, of every pair: those that the Fortran loop does not
         take (kd 0, and lj for kd 2) are not used below (their terms are
         replaced by 0 or by those of i) */
      gfnff_vlog (i, ai, li);
      gfnff_vlog (i, aj, lj);
      /* the terms of every pair: g and dg for i (rhoj, rvdwi) and for j
         (rhoi, rvdwj), 0 where the Fortran loop has none; st: 1 the pair
         sets r1, 2 its ji term uses r1 of an earlier pair */
      SIMD_LOOP
      for (int j = 0; j < i; j++)
        {
          const double r = rr[j];
          const double rhoj = rho[j], rvj = vdwr[j], rh1j = rh1[j];
          const int in = kd[j] != 0.0;
          const int ovij = !(r >= rvi + rhoj), ovji = !(r >= rhoi + rvj);
          const int same = kd[j] == 2.0;
          const double r1 = 1.0 / r;
          const double r12 = 0.5 * r1;
          const double r24 = r12 * r12;
          /* term of i, spheres apart */
          const double api = r + rhoj, ami = r - rhoj;
          const double abi = api * ami, rhabi = rhoj / abi;
          const double lnabi = 0.5 * li[j] * r1;
          const double gin = rhabi + lnabi;
          const double dgin = -2.0 * rhabi / abi + (rhabi - lnabi) * r1 * r1;
          /* term of i, spheres overlap */
          const double rhr1i = 1.0 / api, aprh1i = api * rh1i;
          const double gio
            = rh1i - rhr1i + r12 * (0.5 * ami * (rhr1i - rh1i * aprh1i) - li[j]);
          const double dgio
            = (rhr1i * rhr1i * (1.0 - 0.25 * ami * r1 * (1.0 + aprh1i * aprh1i))
               + rhoj * r24 * (rhr1i - rh1i * aprh1i)
               + r12 * (r1 * li[j] - rhr1i))
              * r1;
          /* term of j, spheres apart */
          const double apj = r + rhoi, amj = r - rhoi;
          const double abj = apj * amj, rhabj = rhoi / abj;
          const double lnabj = 0.5 * lj[j] * r1;
          const double gjn = rhabj + lnabj;
          const double dgjn = -2.0 * rhabj / abj + (rhabj - lnabj) * r1 * r1;
          /* term of j, spheres overlap */
          const double rhr1j = 1.0 / apj, aprh1j = apj * rh1j;
          const double gjo
            = rh1j - rhr1j + r12 * (0.5 * amj * (rhr1j - rh1j * aprh1j) - lj[j]);
          const double dgjo
            = (rhr1j * rhr1j * (1.0 - 0.25 * amj * r1 * (1.0 + aprh1j * aprh1j))
               + rhoi * r24 * (rhr1j - rh1j * aprh1j)
               + r12 * (r1 * lj[j] - rhr1j))
              * r1;
          const int condi = api > rvi, condj = apj > rvj;
          const int hasi = in && (!ovij || condi);
          const int hasj = in && (!ovji || condj);
          gi[j] = hasi ? (ovij ? gio : gin) : 0.0;
          dgir[j] = hasi ? (ovij ? dgio : dgin) : 0.0;
          gj[j] = hasj ? (same ? gin : (ovji ? gjo : gjn)) : 0.0;
          dgjr[j] = hasj ? (same ? dgin : (ovji ? dgjo : dgjn)) : 0.0;
          r1b[j] = r1;
          st[j] = !in ? 0.0
                  : (!ovij || condi || (ovji && condj)) ? 1.0
                  : (!ovji ? 2.0 : 0.0);
        }
      /* r1 of the Fortran loop, and the ji terms that use an earlier one */
      double stmax = 0.0;
      SIMD_LOOP_MAX (stmax)
      for (int j = 0; j < i; j++)
        stmax = stmax > st[j] ? stmax : st[j];
      if (stmax == 2.0)
        {
          for (int j = 0; j < i; j++)
            if (st[j] == 1.0)
              {
                r1last = r1b[j];
                r1set = 1;
              }
            else if (st[j] == 2.0)
              {
                undef |= !r1set;
                const double r = rr[j];
                const double ap = r + rhoi, am = r - rhoi;
                const double ab = ap * am, rhab = rhoi / ab;
                const double lnab = 0.5 * lj[j] * r1last;
                gj[j] = rhab + lnab;
                dgjr[j] = -2.0 * rhab / ab + (rhab - lnab) * r1last * r1last;
              }
        }
      else
        for (int j = i - 1; j >= 0; j--)
          if (st[j] == 1.0)
            {
              r1last = r1b[j];
              r1set = 1;
              break;
            }
      /* psi and dpsitr: the terms of i in order, then those of the atoms j
         (one each) */
      double acc = psi[i], ax = dpx[i], ay = dpy[i], az = dpz[i];
      for (int j = 0; j < i; j++)
        {
          const double dg = dgir[j];
          acc = acc + gi[j];
          ax = ax + dg * (xi - xs[j]);
          ay = ay + dg * (yi - ys[j]);
          az = az + dg * (zi - zs[j]);
        }
      psi[i] = acc;
      dpx[i] = ax;
      dpy[i] = ay;
      dpz[i] = az;
      SIMD_LOOP
      for (int j = 0; j < i; j++)
        {
          const double dg = dgjr[j];
          psi[j] = psi[j] + gj[j];
          dpx[j] = dpx[j] - dg * (xi - xs[j]);
          dpy[j] = dpy[j] - dg * (yi - ys[j]);
          dpz[j] = dpz[j] - dg * (zi - zs[j]);
        }
      if (G)
        for (int j = 0; j < i; j++)
          G[(size_t) nat * j + i] = dgjr[j];
    }
  /* Born radii, and the factors of the columns of brdr (compute_bornr) */
  for (int a = 0; a < nat; a++)
    {
      double br = psi[a];
      const double svdwi = svdw[a], vdwri = vdwr[a];
      const double s1 = 1.0 / svdwi, v1 = 1.0 / vdwri, s2 = 0.5 * svdwi;
      br = br * s2;
      double arg2 = br * (gam * br - bet);
      const double arg = br * (alp + arg2);
      arg2 = 2.0 * arg2 + alp + gam * br * br;
      const double th = tanh (arg), ch = cosh (arg);
      br = 1.0 / (s1 - v1 * th);
      br = c1 * br;
      double dps = ch * (s1 - v1 * th);
      dps = s2 * v1 * arg2 / (dps * dps);
      dps = c1 * dps;
      brad[a] = br;
      dpsi[a] = dps;
    }
  if (G)
    {
      for (int i = 0; i < nat; i++)
        {
          G[(size_t) nat * i + i] = 0.0;
          diag[3 * i] = dpx[i] * dpsi[i];
          diag[3 * i + 1] = dpy[i] * dpsi[i];
          diag[3 * i + 2] = dpz[i] * dpsi[i];
          dpo[i] = dpsi[i];
        }
      return undef;
    }
  /* brdr, every element once: in row i of pairs, column i above the
     diagonal, the diagonal, and row i of the columns j < i */
  const size_t m = 3 * (size_t) nat;
  for (int i = 0; i < nat; i++)
    {
      const double xi = xs[i], yi = ys[i], zi = zs[i], dpi = dpsi[i];
      cdp dgir = dgi + GB_ROW (i), dgjr = dgj + GB_ROW (i);
      dp col = brdr + m * i;
      SIMD_LOOP
      for (int j = 0; j < i; j++)
        {
          const double dg = dgir[j];
          col[3 * j] = (0.0 - dg * (xi - xs[j])) * dpi;
          col[3 * j + 1] = (0.0 - dg * (yi - ys[j])) * dpi;
          col[3 * j + 2] = (0.0 - dg * (zi - zs[j])) * dpi;
        }
      col[3 * i] = dpx[i] * dpi;
      col[3 * i + 1] = dpy[i] * dpi;
      col[3 * i + 2] = dpz[i] * dpi;
      for (int j = 0; j < i; j++)
        {
          const double dg = dgjr[j], dpj = dpsi[j];
          dp e = brdr + m * j + 3 * (size_t) i;
          e[0] = (0.0 + dg * (xi - xs[j])) * dpj;
          e[1] = (0.0 + dg * (yi - ys[j])) * dpj;
          e[2] = (0.0 + dg * (zi - zs[j])) * dpj;
        }
    }
  return undef;
}

/* The Born matrix of the P16 kernel as update makes it, but only its upper
   triangle with the diagonal, the part that is read (dsymv with 'u', and
   the EEQ matrix: goed_gfnff adds the upper triangle, or with full the
   upper triangle mirrored, the same numbers since the matrix that update
   makes is symmetric bit for bit).  From zero, addBornMatP16 makes
   Amat(i, j) = keps*dfgb + 0 and 0 + keps/brad(i) on the diagonal; then
   update adds 2*hbw(i) to the diagonal (lhb not 0) and the constant c of
   ALPB to every element (addc not 0), in that order.  The lower triangle
   is not written.  */
ALWAYS_INLINE void
gbmat_body (int nat, cdp xs, cdp ys, cdp zs, double keps, cdp brad,
            double zo16, int lhb, cdp hbw, double c, int addc, dp amat)
{
  for (int i = 1; i < nat; i++)
    {
      const double xi = xs[i], yi = ys[i], zi = zs[i], bi = brad[i];
      dp coli = amat + (size_t) i * nat;
      SIMD_LOOP
      for (int j = 0; j < i; j++)
        {
          const double dx = xi - xs[j], dy = yi - ys[j], dz = zi - zs[j];
          const double r1 = sqrt_nn (dx * dx + dy * dy + dz * dz);
          const double ab = sqrt_nn (bi * brad[j]);
          double arg = ab / (ab + zo16 * r1);
          arg = arg * arg;
          arg = arg * arg;
          arg = arg * arg;
          arg = arg * arg;
          const double fgb = r1 + ab * arg;
          const double dfgb = 1.0 / fgb;
          const double e = keps * dfgb + 0.0;
          coli[j] = addc ? e + c : e;
        }
    }
  for (int i = 0; i < nat; i++)
    {
      const double bp = 1.0 / brad[i];
      double d = 0.0 + keps * bp;
      if (lhb)
        d = d + 2.0 * hbw[i];
      if (addc)
        d = d + c;
      amat[(size_t) i * nat + i] = d;
    }
}

/* The Born energy of the P16 kernel and its gradient without the term of
   the derivatives of the Born radii (addGradientP16 before its gemv):
   adds to grad(3, nat), writes dEdbr, returns the energy.  */
ALWAYS_INLINE double
gbgrad_body (int nat, cdp xs, cdp ys, cdp zs, cdp q, double keps, cdp brad,
             double zeta, double zo16, dp grad, dp dedbr, dp w)
{
  dp e = w, gx = e + nat, gy = gx + nat, gz = gy + nat;
  dp di = gz + nat, dj = di + nat;
  double egb = 0.0;
  for (int a = 0; a < nat; a++)
    dedbr[a] = 0.0;
  for (int i = 1; i < nat; i++)
    {
      const double xi = xs[i], yi = ys[i], zi = zs[i];
      const double qi = q[i], bi = brad[i];
      SIMD_LOOP
      for (int j = 0; j < i; j++)
        {
          const double dx = xi - xs[j], dy = yi - ys[j], dz = zi - zs[j];
          const double r1 = sqrt_nn (dx * dx + dy * dy + dz * dz);
          const double qq = qi * q[j];
          const double ab = sqrt_nn (bi * brad[j]);
          const double arg1 = ab / (ab + zo16 * r1);
          double arg16 = arg1 * arg1;
          arg16 = arg16 * arg16;
          arg16 = arg16 * arg16;
          arg16 = arg16 * arg16;
          const double fgb = r1 + ab * arg16;
          const double dfgb = 1.0 / fgb;
          const double dfgb2 = dfgb * dfgb;
          e[j] = qq * keps * dfgb;
          const double ap = (1.0 - zeta * arg1 * arg16) * dfgb2;
          gx[j] = ap * dx * keps / r1 * qq;
          gy[j] = ap * dy * keps / r1 * qq;
          gz[j] = ap * dz * keps / r1 * qq;
          const double bp
            = -0.5 * (r1 * zeta / ab * arg1 + 1.0) / ab * arg16 * dfgb2;
          di[j] = brad[j] * bp * keps * qq;
          dj[j] = bi * bp * keps * qq;
        }
      double gxi = grad[3 * i], gyi = grad[3 * i + 1], gzi = grad[3 * i + 2];
      double dei = dedbr[i];
      for (int j = 0; j < i; j++)
        {
          egb = egb + e[j];
          gxi = gxi - gx[j];
          gyi = gyi - gy[j];
          gzi = gzi - gz[j];
          dei = dei + di[j];
        }
      grad[3 * i] = gxi;
      grad[3 * i + 1] = gyi;
      grad[3 * i + 2] = gzi;
      dedbr[i] = dei;
      SIMD_LOOP
      for (int j = 0; j < i; j++)
        {
          grad[3 * j] = grad[3 * j] + gx[j];
          grad[3 * j + 1] = grad[3 * j + 1] + gy[j];
          grad[3 * j + 2] = grad[3 * j + 2] + gz[j];
          dedbr[j] = dedbr[j] + dj[j];
        }
    }
  for (int a = 0; a < nat; a++)
    {
      const double bp = 1.0 / brad[a];
      const double qq = q[a] * bp;
      egb = egb + 0.5 * q[a] * qq * keps;
      const double dedbri = -0.5 * keps * qq * bp;
      dedbr[a] = dedbr[a] + dedbri * q[a];
    }
  return egb;
}

/* The hydrogen-bond energy, and its gradient added to grad(3, nat)
   (addGradientHBond): the column of atom i of dsdrt(3, nat, nat) times
   dhbdw(i)*q(i)*q(i), for i in order.  */
ALWAYS_INLINE double
gbhb_body (int nat, cdp q, cdp hbw, cdp dhbdw, cdp dsdrt, dp grad)
{
  double ghb = 0.0;
  for (int i = 0; i < nat; i++)
    ghb = ghb + hbw[i] * (q[i] * q[i]);
  const size_t m = 3 * (size_t) nat;
  for (int i = 0; i < nat; i++)
    {
      double d = dhbdw[i];
      if (fabs (d) <= 0.0)
        continue;
      d = d * q[i] * q[i];
      cdp col = dsdrt + m * i;
      SIMD_LOOP
      for (size_t k = 0; k < m; k++)
        grad[k] = grad[k] + col[k] * d;
    }
  return ghb;
}

/* ------------------------------------------------------------------------- */
/* The products dsdr = dsdrt . gamsasa (update) and grad = grad + brdr . dEdbr
   (addGradient) without the dense arrays dsdrt(3, nat, nat) and
   brdr(3, nat, nat).  The Fortran forms them with dgemv of the linked BLAS;
   written and read every call, the two arrays are what eight runs at once
   cannot keep in the shared cache from about 150 atoms on.  Here dsdrt comes
   in compact columns (the atom and its neighbours, from numsa_body with
   compact 1) and brdr as its factors (gbpsi_body with G, a third of its
   size, read once for the three components), and the products are formed
   with the arithmetic of OpenBLAS 0.3.34's dgemv_n for one thread and
   alpha 1.  There the rows r < m - m%4 (m = 3 nat) get the columns in
   blocks of four (then one of two and one of one, for n mod 4), the result
   of each block added to y(r) in turn; a block of four is
     variant 0 (Skylake-X):   t = a1 x1, t = fma (a0, x0, t),
                              t = fma (a2, x2, t), t = fma (a3, x3, t),
                              y = fma (t, 1, y)
     variant 1 (Haswell, Zen): p = a0 x0, q = a1 x1, p = fma (a2, x2, p),
                              q = fma (a3, x3, q), y = fma (1, p + q, y)
   a block of two t = a1 x1, t = fma (a0, x0, t), y = fma (t, 1, y) (0) or
   y = fma (1, a0 x0 + a1 x1, y) (1), a single column y = y + a0 (x0 1).
   The last m%4 rows (compiled C there, with other roundings) are left to
   dgemv itself, called for a copy of those rows (see GBV_LDT).  Which
   variant the linked BLAS has, if either, is found once by comparing with
   dgemv (gfnff_k_gbcompact); if neither, below GBV_MINNAT atoms (where the
   dense arrays are faster) and above GBV_MAXNAT (where OpenBLAS may share
   the rows out among threads, which changes their roundings), the caller
   uses the dense arrays and dgemv.  */

extern void dgemv_ (const char *, const int *, const int *, const double *,
                    const double *, const int *, const double *, const int *,
                    const double *, double *, const int *, size_t);

/* rows 0..mk-1 of y: a block of four columns a0..a3 with x0..x3 */
ALWAYS_INLINE void
gbv_blk4 (int v, int mk, cdp a0, cdp a1, cdp a2, cdp a3, double x0,
          double x1, double x2, double x3, dp y)
{
  if (v == 0)
    {
      SIMD_LOOP
      for (int r = 0; r < mk; r++)
        {
          double t = a1[r] * x1;
          t = __builtin_fma (a0[r], x0, t);
          t = __builtin_fma (a2[r], x2, t);
          t = __builtin_fma (a3[r], x3, t);
          y[r] = __builtin_fma (t, 1.0, y[r]);
        }
    }
  else
    {
      SIMD_LOOP
      for (int r = 0; r < mk; r++)
        {
          double p = a0[r] * x0, q = a1[r] * x1;
          p = __builtin_fma (a2[r], x2, p);
          q = __builtin_fma (a3[r], x3, q);
          y[r] = __builtin_fma (1.0, p + q, y[r]);
        }
    }
}

/* a block of two columns */
ALWAYS_INLINE void
gbv_blk2 (int v, int mk, cdp a0, cdp a1, double x0, double x1, dp y)
{
  if (v == 0)
    {
      SIMD_LOOP
      for (int r = 0; r < mk; r++)
        {
          double t = a1[r] * x1;
          t = __builtin_fma (a0[r], x0, t);
          y[r] = __builtin_fma (t, 1.0, y[r]);
        }
    }
  else
    {
      SIMD_LOOP
      for (int r = 0; r < mk; r++)
        y[r] = __builtin_fma (1.0, a0[r] * x0 + a1[r] * x1, y[r]);
    }
}

/* a single column */
ALWAYS_INLINE void
gbv_blk1 (int mk, cdp a0, double x0, dp y)
{
  const double xa = x0 * 1.0;
  SIMD_LOOP
  for (int r = 0; r < mk; r++)
    y[r] = y[r] + a0[r] * xa;
}

/* Column c of dsdrt from its compact form into col (zeros elsewhere), or
   (clear 1) those places back to 0.  dsoff[c]: where its numbers start in
   dsdrc; nnsas, nnlists: the neighbour lists (atom numbers from 1).  */
ALWAYS_INLINE void
gbv_scatter (int c, int nat, cip nnsas, cip nnlists, cip dsoff, cdp dsdrc,
             dp col, int clear)
{
  cdp v = dsdrc + dsoff[c];
  cip l = nnlists + (size_t) nat * c;
  const int nn = nnsas[c];
  col[3 * c] = clear ? 0.0 : v[0];
  col[3 * c + 1] = clear ? 0.0 : v[1];
  col[3 * c + 2] = clear ? 0.0 : v[2];
  for (int s = 0; s < nn; s++)
    {
      dp e = col + 3 * (ptrdiff_t) (l[s] - 1);
      e[0] = clear ? 0.0 : v[3 * s + 3];
      e[1] = clear ? 0.0 : v[3 * s + 4];
      e[2] = clear ? 0.0 : v[3 * s + 5];
    }
}

/* Rows 0..mk-1 of dsdr = dsdrt . gam (beta 0: they start at +0, as the
   scaling of dgemv makes them); buf: 4 m zeros, left so.  */
ALWAYS_INLINE void
gbv_dsdr_body (int v, int nat, cip nnsas, cip nnlists, cip dsoff, cdp dsdrc,
               cdp gam, dp dsdr, dp buf)
{
  const int m = 3 * nat, mk = m - (m & 3);
  for (int r = 0; r < mk; r++)
    dsdr[r] = 0.0;
  dp b0 = buf, b1 = b0 + m, b2 = b1 + m, b3 = b2 + m;
  int c = 0;
  for (; c + 4 <= nat; c += 4)
    {
      for (int j = 0; j < 4; j++)
        gbv_scatter (c + j, nat, nnsas, nnlists, dsoff, dsdrc, buf + m * j, 0);
      gbv_blk4 (v, mk, b0, b1, b2, b3, gam[c], gam[c + 1], gam[c + 2],
                gam[c + 3], dsdr);
      for (int j = 0; j < 4; j++)
        gbv_scatter (c + j, nat, nnsas, nnlists, dsoff, dsdrc, buf + m * j, 1);
    }
  if (nat & 2)
    {
      for (int j = 0; j < 2; j++)
        gbv_scatter (c + j, nat, nnsas, nnlists, dsoff, dsdrc, buf + m * j, 0);
      gbv_blk2 (v, mk, b0, b1, gam[c], gam[c + 1], dsdr);
      for (int j = 0; j < 2; j++)
        gbv_scatter (c + j, nat, nnsas, nnlists, dsoff, dsdrc, buf + m * j, 1);
      c += 2;
    }
  if (nat & 1)
    {
      gbv_scatter (c, nat, nnsas, nnlists, dsoff, dsdrc, b0, 0);
      gbv_blk1 (mk, b0, gam[c], dsdr);
      gbv_scatter (c, nat, nnsas, nnlists, dsoff, dsdrc, b0, 1);
    }
}

/* The element of brdr in column c (of brad(c)), row of atom a, component
   with coordinates X (see gbpsi_body with G) */
#define GBV_BRDR_E(a, c, X, g, xc, p, d)                                      \
  ((a) == (c) ? (d) : (0.0 - (g)[a] * ((xc) - (X)[a])) * (p))

/* The same off the diagonal */
#define GBV_BRDR_O(ga, xc, xa, p) ((0.0 - (ga) * ((xc) - (xa))) * (p))

/* The chain of a block of four columns into y (see gbv_blk4) */
#define GBV_CHAIN4(v, e0, e1, e2, e3, w0, w1, w2, w3, y)                      \
  do                                                                          \
    {                                                                         \
      if ((v) == 0)                                                           \
        {                                                                     \
          double t_ = (e1) * (w1);                                            \
          t_ = __builtin_fma ((e0), (w0), t_);                                \
          t_ = __builtin_fma ((e2), (w2), t_);                                \
          t_ = __builtin_fma ((e3), (w3), t_);                                \
          (y) = __builtin_fma (t_, 1.0, (y));                                 \
        }                                                                     \
      else                                                                    \
        {                                                                     \
          double p_ = (e0) * (w0), q_ = (e1) * (w1);                          \
          p_ = __builtin_fma ((e2), (w2), p_);                                \
          q_ = __builtin_fma ((e3), (w3), q_);                                \
          (y) = __builtin_fma (1.0, p_ + q_, (y));                            \
        }                                                                     \
    }                                                                         \
  while (0)

/* ... of two columns, and of one */
#define GBV_CHAIN2(v, e0, e1, w0, w1, y)                                      \
  do                                                                          \
    {                                                                         \
      if ((v) == 0)                                                           \
        {                                                                     \
          double t_ = (e1) * (w1);                                            \
          t_ = __builtin_fma ((e0), (w0), t_);                                \
          (y) = __builtin_fma (t_, 1.0, (y));                                 \
        }                                                                     \
      else                                                                    \
        (y) = __builtin_fma (1.0, (e0) * (w0) + (e1) * (w1), (y));            \
    }                                                                         \
  while (0)
#define GBV_CHAIN1(e0, w0, y) ((y) = (y) + (e0) * (w0))

/* Rows a0..a1-1 of y (as yx, yy, yz) += the block of four columns c..c+3 of
   brdr times x, the three components in one pass over G; sel: whether the
   rows may include the diagonal of the block.  */
ALWAYS_INLINE void
gbv_brdr_rows4 (int v, int sel, int a0, int a1, int c, int nat, cdp xs,
                cdp ys, cdp zs, cdp G, cdp diag, cdp dpo, cdp x, dp yx,
                dp yy, dp yz)
{
  cdp g0 = G + (size_t) nat * c, g1 = g0 + nat, g2 = g1 + nat, g3 = g2 + nat;
  const double p0 = dpo[c], p1 = dpo[c + 1], p2 = dpo[c + 2], p3 = dpo[c + 3];
  const double w0 = x[c], w1 = x[c + 1], w2 = x[c + 2], w3 = x[c + 3];
  const double X0 = xs[c], X1 = xs[c + 1], X2 = xs[c + 2], X3 = xs[c + 3];
  const double Y0 = ys[c], Y1 = ys[c + 1], Y2 = ys[c + 2], Y3 = ys[c + 3];
  const double Z0 = zs[c], Z1 = zs[c + 1], Z2 = zs[c + 2], Z3 = zs[c + 3];
  cdp d0 = diag + 3 * c, d1 = d0 + 3, d2 = d1 + 3, d3 = d2 + 3;
  SIMD_LOOP
  for (int a = a0; a < a1; a++)
    {
      const double ga0 = g0[a], ga1 = g1[a], ga2 = g2[a], ga3 = g3[a];
      const double xa = xs[a], ya = ys[a], za = zs[a];
      double ex0 = GBV_BRDR_O (ga0, X0, xa, p0);
      double ex1 = GBV_BRDR_O (ga1, X1, xa, p1);
      double ex2 = GBV_BRDR_O (ga2, X2, xa, p2);
      double ex3 = GBV_BRDR_O (ga3, X3, xa, p3);
      double ey0 = GBV_BRDR_O (ga0, Y0, ya, p0);
      double ey1 = GBV_BRDR_O (ga1, Y1, ya, p1);
      double ey2 = GBV_BRDR_O (ga2, Y2, ya, p2);
      double ey3 = GBV_BRDR_O (ga3, Y3, ya, p3);
      double ez0 = GBV_BRDR_O (ga0, Z0, za, p0);
      double ez1 = GBV_BRDR_O (ga1, Z1, za, p1);
      double ez2 = GBV_BRDR_O (ga2, Z2, za, p2);
      double ez3 = GBV_BRDR_O (ga3, Z3, za, p3);
      if (sel)
        {
          ex0 = a == c ? d0[0] : ex0, ey0 = a == c ? d0[1] : ey0;
          ez0 = a == c ? d0[2] : ez0;
          ex1 = a == c + 1 ? d1[0] : ex1, ey1 = a == c + 1 ? d1[1] : ey1;
          ez1 = a == c + 1 ? d1[2] : ez1;
          ex2 = a == c + 2 ? d2[0] : ex2, ey2 = a == c + 2 ? d2[1] : ey2;
          ez2 = a == c + 2 ? d2[2] : ez2;
          ex3 = a == c + 3 ? d3[0] : ex3, ey3 = a == c + 3 ? d3[1] : ey3;
          ez3 = a == c + 3 ? d3[2] : ez3;
        }
      GBV_CHAIN4 (v, ex0, ex1, ex2, ex3, w0, w1, w2, w3, yx[a]);
      GBV_CHAIN4 (v, ey0, ey1, ey2, ey3, w0, w1, w2, w3, yy[a]);
      GBV_CHAIN4 (v, ez0, ez1, ez2, ez3, w0, w1, w2, w3, yz[a]);
    }
}

/* ... a block of two columns c, c+1 */
ALWAYS_INLINE void
gbv_brdr_rows2 (int v, int sel, int a0, int a1, int c, int nat, cdp xs,
                cdp ys, cdp zs, cdp G, cdp diag, cdp dpo, cdp x, dp yx,
                dp yy, dp yz)
{
  cdp g0 = G + (size_t) nat * c, g1 = g0 + nat;
  const double p0 = dpo[c], p1 = dpo[c + 1], w0 = x[c], w1 = x[c + 1];
  const double X0 = xs[c], X1 = xs[c + 1], Y0 = ys[c], Y1 = ys[c + 1];
  const double Z0 = zs[c], Z1 = zs[c + 1];
  cdp d0 = diag + 3 * c, d1 = d0 + 3;
  SIMD_LOOP
  for (int a = a0; a < a1; a++)
    {
      const double ga0 = g0[a], ga1 = g1[a];
      const double xa = xs[a], ya = ys[a], za = zs[a];
      double ex0 = GBV_BRDR_O (ga0, X0, xa, p0);
      double ex1 = GBV_BRDR_O (ga1, X1, xa, p1);
      double ey0 = GBV_BRDR_O (ga0, Y0, ya, p0);
      double ey1 = GBV_BRDR_O (ga1, Y1, ya, p1);
      double ez0 = GBV_BRDR_O (ga0, Z0, za, p0);
      double ez1 = GBV_BRDR_O (ga1, Z1, za, p1);
      if (sel)
        {
          ex0 = a == c ? d0[0] : ex0, ey0 = a == c ? d0[1] : ey0;
          ez0 = a == c ? d0[2] : ez0;
          ex1 = a == c + 1 ? d1[0] : ex1, ey1 = a == c + 1 ? d1[1] : ey1;
          ez1 = a == c + 1 ? d1[2] : ez1;
        }
      GBV_CHAIN2 (v, ex0, ex1, w0, w1, yx[a]);
      GBV_CHAIN2 (v, ey0, ey1, w0, w1, yy[a]);
      GBV_CHAIN2 (v, ez0, ez1, w0, w1, yz[a]);
    }
}

/* ... a single column c */
ALWAYS_INLINE void
gbv_brdr_rows1 (int sel, int a0, int a1, int c, int nat, cdp xs, cdp ys,
                cdp zs, cdp G, cdp diag, cdp dpo, cdp x, dp yx, dp yy, dp yz)
{
  cdp g0 = G + (size_t) nat * c;
  const double p0 = dpo[c], w0 = x[c] * 1.0;
  const double X0 = xs[c], Y0 = ys[c], Z0 = zs[c];
  cdp d0 = diag + 3 * c;
  SIMD_LOOP
  for (int a = a0; a < a1; a++)
    {
      const double ga0 = g0[a];
      double ex0 = GBV_BRDR_O (ga0, X0, xs[a], p0);
      double ey0 = GBV_BRDR_O (ga0, Y0, ys[a], p0);
      double ez0 = GBV_BRDR_O (ga0, Z0, zs[a], p0);
      if (sel)
        {
          ex0 = a == c ? d0[0] : ex0, ey0 = a == c ? d0[1] : ey0;
          ez0 = a == c ? d0[2] : ez0;
        }
      GBV_CHAIN1 (ex0, w0, yx[a]);
      GBV_CHAIN1 (ey0, w0, yy[a]);
      GBV_CHAIN1 (ez0, w0, yz[a]);
    }
}

/* All rows of y(nat, 3) (y as three arrays: y(a, k) is row 3 a + k of the
   gradient) += brdr . x, the elements of brdr made from G, diag and dpo as
   they are needed: for every block of columns, the rows before its
   diagonal, those of its diagonal, the rows after it.  */
#define GBV_BRDR_ARGS nat, xs, ys, zs, G, diag, dpo, x, yx, yy, yz
ALWAYS_INLINE void
gbv_brdr_vbody (int v, int nat, cdp xs, cdp ys, cdp zs, cdp G, cdp diag,
                cdp dpo, cdp x, dp yall)
{
  dp yx = yall, yy = yx + nat, yz = yy + nat;
  int c = 0;
  for (; c + 4 <= nat; c += 4)
    {
      gbv_brdr_rows4 (v, 0, 0, c, c, GBV_BRDR_ARGS);
      gbv_brdr_rows4 (v, 1, c, c + 4, c, GBV_BRDR_ARGS);
      gbv_brdr_rows4 (v, 0, c + 4, nat, c, GBV_BRDR_ARGS);
    }
  if (nat & 2)
    {
      gbv_brdr_rows2 (v, 0, 0, c, c, GBV_BRDR_ARGS);
      gbv_brdr_rows2 (v, 1, c, c + 2, c, GBV_BRDR_ARGS);
      gbv_brdr_rows2 (v, 0, c + 2, nat, c, GBV_BRDR_ARGS);
      c += 2;
    }
  if (nat & 1)
    {
      gbv_brdr_rows1 (0, 0, c, c, GBV_BRDR_ARGS);
      gbv_brdr_rows1 (1, c, c + 1, c, GBV_BRDR_ARGS);
      gbv_brdr_rows1 (0, c + 1, nat, c, GBV_BRDR_ARGS);
    }
}
#undef GBV_BRDR_ARGS

ALWAYS_INLINE void
gbv_brdr_body (int v, int nat, cdp xs, cdp ys, cdp zs, cdp G, cdp diag,
               cdp dpo, cdp x, dp yall)
{
  if (v == 0)
    gbv_brdr_vbody (0, nat, xs, ys, zs, G, diag, dpo, x, yall);
  else
    gbv_brdr_vbody (1, nat, xs, ys, zs, G, diag, dpo, x, yall);
}

/* ------------------------------------------------------------------------- */
/* Hydrogen-bond terms A-H...B of the first list (abhgfnff_eg1 in
   gfnff_engrad.F90), HB1_MAX entries at most per call: hbl holds A, B and H
   of each entry (numbers from 1), rad the radius of every element, srab the
   distances of all pairs (packed lower triangle), q the charge factors of
   every atom (as H, then as A or B), hbbas and hbaci the basicity and
   acidity of every atom.  The gradients are added to g and the energies to
   *ehb, entry after entry, as the loop in gfnff_eg adds what the routine
   returns.
   Most entries leave that routine at its first test (the out-of-line
   damping, expo > 15) with zero energy and gradient; here they add nothing,
   which is the same where the sums cannot be -0 (in gfnff_eg they are the
   copies of an OpenMP reduction, which start at +0).  The terms of the
   others are computed side by side, every value with the operations of the
   routine in its order and without fused multiply-adds, so it is the same
   number; the exponentials are those of gfnff_vexp, the values of exp().
   For hbalp = 6, GFN-FF's value (hbpow is then three multiplications).
   Returns the number of entries that passed the test.  */

#define HB1_MAX 256
/* the terms of the entries that pass are computed HB1_CH at a time */
#define HB1_CH 32

/* lin(i,j) of the packed lower triangle, from 0, for atom numbers from 1 */
ALWAYS_INLINE ptrdiff_t
hb_lina (ptrdiff_t i, ptrdiff_t j)
{
  const ptrdiff_t mx = i > j ? i : j, mn = i > j ? j : i;
  return mn - 1 + (mx * (mx - 1)) / 2;
}

#if K_MULTI
/* The test of hb1_body for 8 entries at a time (the last ones masked): the
   numbers of the entries that pass and their rab, rah, rbh, radab and expo,
   one after the other.  The vector stores write whole vectors: up to 7
   elements past the last one kept (the arrays have room for that).  */
K_AVX512 static int
hb1_test_avx512 (int n, cip hbl, cip at, cdp rad, cdp srab, double hbacut,
                 int *restrict idx, dp prab, dp prah, dp prbh, dp pradab,
                 dp pex)
{
  /* A, B and H of 8 entries from 24 numbers: z holds the first 16, y the
     last 8 (as elements 16..23 of the pair) */
  const __m512i pab = _mm512_setr_epi32 (0, 3, 6, 9, 12, 15, 18, 21, 1, 4, 7,
                                         10, 13, 16, 19, 22);
  const __m512i ph = _mm512_setr_epi32 (2, 5, 8, 11, 14, 17, 20, 23, 0, 0, 0,
                                        0, 0, 0, 0, 0);
  const __m256i iota = _mm256_setr_epi32 (1, 2, 3, 4, 5, 6, 7, 8);
  const __m256i one = _mm256_set1_epi32 (1);
  const __m512d vcut = _mm512_set1_pd (hbacut);
  const __m512d tiny = _mm512_set1_pd (1.0e-12), v1 = _mm512_set1_pd (1.0);
  const __m512d v15 = _mm512_set1_pd (15.0);
  int m = 0;
  for (int t = 0; t < n; t += 8)
    {
      const int k = n - t < 8 ? n - t : 8;
      const __mmask8 valid = (__mmask8) ((1u << k) - 1);
      const int nz = 3 * k < 16 ? 3 * k : 16, ny = 3 * k - nz;
      const __m512i z = _mm512_maskz_loadu_epi32 (
        (__mmask16) ((1u << nz) - 1), hbl + 3 * (ptrdiff_t) t);
      const __m512i y = _mm512_castsi256_si512 (_mm256_maskz_loadu_epi32 (
        (__mmask8) ((1u << ny) - 1), hbl + 3 * (ptrdiff_t) t + 16));
      const __m512i ab = _mm512_permutex2var_epi32 (z, pab, y);
      const __m256i a = _mm512_castsi512_si256 (ab);
      const __m256i b = _mm512_extracti64x4_epi64 (ab, 1);
      const __m256i h = _mm512_castsi512_si256 (_mm512_permutex2var_epi32 (z, ph, y));
#define HB_LINA8(i, j)                                                        \
  _mm256_add_epi32 (                                                          \
    _mm256_sub_epi32 (_mm256_min_epi32 (i, j), one),                          \
    _mm256_srli_epi32 (                                                       \
      _mm256_mullo_epi32 (_mm256_max_epi32 (i, j),                            \
                          _mm256_sub_epi32 (_mm256_max_epi32 (i, j), one)),   \
      1))
      const __m512d zero = _mm512_setzero_pd ();
      const __m512d rab = _mm512_mask_i32gather_pd (zero, valid, HB_LINA8 (a, b), srab, 8);
      const __m512d rah = _mm512_mask_i32gather_pd (zero, valid, HB_LINA8 (a, h), srab, 8);
      const __m512d rbh = _mm512_mask_i32gather_pd (zero, valid, HB_LINA8 (b, h), srab, 8);
#undef HB_LINA8
      const __m256i ea = _mm256_mmask_i32gather_epi32 (_mm256_setzero_si256 (), valid,
                                                       _mm256_sub_epi32 (a, one), at, 4);
      const __m256i eb = _mm256_mmask_i32gather_epi32 (_mm256_setzero_si256 (), valid,
                                                       _mm256_sub_epi32 (b, one), at, 4);
      const __m512d radab = _mm512_add_pd (
        _mm512_mask_i32gather_pd (zero, valid, _mm256_sub_epi32 (ea, one), rad, 8),
        _mm512_mask_i32gather_pd (zero, valid, _mm256_sub_epi32 (eb, one), rad, 8));
      const __m512d rahprbh = _mm512_add_pd (_mm512_add_pd (rah, rbh), tiny);
      const __m512d expo = _mm512_mul_pd (
        _mm512_div_pd (vcut, radab),
        _mm512_sub_pd (_mm512_div_pd (rahprbh, rab), v1));
      /* expo > 15 leaves (a NaN does not) */
      const __mmask8 keep = _mm512_mask_cmp_pd_mask (valid, expo, v15, _CMP_NGT_UQ);
      _mm256_storeu_si256 ((__m256i *) (idx + m),
                           _mm256_maskz_compress_epi32 (
                             keep, _mm256_add_epi32 (_mm256_set1_epi32 (t), iota)));
      _mm512_storeu_pd (prab + m, _mm512_maskz_compress_pd (keep, rab));
      _mm512_storeu_pd (prah + m, _mm512_maskz_compress_pd (keep, rah));
      _mm512_storeu_pd (prbh + m, _mm512_maskz_compress_pd (keep, rbh));
      _mm512_storeu_pd (pradab + m, _mm512_maskz_compress_pd (keep, radab));
      _mm512_storeu_pd (pex + m, _mm512_maskz_compress_pd (keep, expo));
      m += __builtin_popcount (keep);
    }
  return m;
}
#endif

ALWAYS_INLINE int
hb1_body (int n, cip hbl, cip at, cdp rad, cdp srab, cdp xyz, cdp q,
          cdp hbbas, cdp hbaci, double hbacut, double hblongcut,
          double hbscut, dp g, double *restrict ehb, int v)
{
  /* the entries that pass the test, and their rab, rah, rbh, radab, expo
     (room for 8 more: see hb1_test_avx512) */
  double prab[HB1_MAX + 8], prah[HB1_MAX + 8], prbh[HB1_MAX + 8];
  double pradab[HB1_MAX + 8], pex[HB1_MAX + 8];
  int pidx[HB1_MAX + 8];
  int m = 0;
#if K_MULTI
  if (v == 2)
    m = hb1_test_avx512 (n, hbl, at, rad, srab, hbacut, pidx, prab, prah,
                         prbh, pradab, pex);
  else
#endif
    {
      double rab[HB1_MAX], rah[HB1_MAX], rbh[HB1_MAX], radab[HB1_MAX];
      double ex[HB1_MAX];
      /* the three distances and the sum of the radii (scalar loads: faster
         than vector gathers here) */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14
#pragma GCC novector
#endif
      for (int t = 0; t < n; t++)
        {
          const ptrdiff_t a = hbl[3 * t], b = hbl[3 * t + 1];
          const ptrdiff_t h = hbl[3 * t + 2];
          rab[t] = srab[hb_lina (a, b)];
          rah[t] = srab[hb_lina (a, h)];
          rbh[t] = srab[hb_lina (b, h)];
          radab[t] = rad[at[a - 1] - 1] + rad[at[b - 1] - 1];
        }
      SIMD_LOOP
      for (int t = 0; t < n; t++)
        {
          const double rahprbh = (rah[t] + rbh[t]) + 1.0e-12;
          ex[t] = (hbacut / radab[t]) * (rahprbh / rab[t] - 1.0);
        }
      /* the entries that pass (a NaN passes, as there), in their order */
      for (int t = 0; t < n; t++)
        {
          pidx[m] = t + 1;
          m += !(ex[t] > 15.0);
        }
      for (int p = 0; p < m; p++)
        {
          const int t = pidx[p] - 1;
          prab[p] = rab[t], prah[p] = rah[t], prbh[p] = rbh[t];
          pradab[p] = radab[t], pex[p] = ex[t];
        }
    }

  double esum = *ehb;
  for (int o = 0; o < m; o += HB1_CH)
    {
      const int c = m - o < HB1_CH ? m - o : HB1_CH;
      double er[HB1_CH];
      double xa[HB1_CH], ya[HB1_CH], za[HB1_CH];
      double xb[HB1_CH], yb[HB1_CH], zb[HB1_CH];
      double xh[HB1_CH], yh[HB1_CH], zh[HB1_CH];
      double qh[HB1_CH], qa[HB1_CH], qb[HB1_CH];
      double ca1[HB1_CH], cb1[HB1_CH], ca2[HB1_CH], cb2[HB1_CH];
      /* what the terms need, side by side */
      for (int p = 0; p < c; p++)
        {
          const int t = pidx[o + p] - 1;
          const ptrdiff_t a = hbl[3 * t] - 1, b = hbl[3 * t + 1] - 1;
          const ptrdiff_t h = hbl[3 * t + 2] - 1;
          er[p] = pex[o + p];
          xa[p] = xyz[3 * a], ya[p] = xyz[3 * a + 1], za[p] = xyz[3 * a + 2];
          xb[p] = xyz[3 * b], yb[p] = xyz[3 * b + 1], zb[p] = xyz[3 * b + 2];
          xh[p] = xyz[3 * h], yh[p] = xyz[3 * h + 1], zh[p] = xyz[3 * h + 2];
          qh[p] = q[2 * h], qa[p] = q[2 * a + 1], qb[p] = q[2 * b + 1];
          ca1[p] = hbbas[a], cb1[p] = hbbas[b];
          ca2[p] = hbaci[a], cb2[p] = hbaci[b];
        }
      gfnff_vexp (c, er);
      cdp rab = prab + o, rah = prah + o, rbh = prbh + o;
      cdp radab = pradab + o, ex = pex + o;
      double eo[HB1_CH], go[9][HB1_CH];
      SIMD_LOOP
      for (int p = 0; p < c; p++)
        {
          const double rabp = rab[p], rahp = rah[p], rbhp = rbh[p];
          const double rahprbh = (rahp + rbhp) + 1.0e-12;
          const double expo = ex[p], ratio2 = er[p];
          const double drabx = xa[p] - xb[p], draby = ya[p] - yb[p];
          const double drabz = za[p] - zb[p];
          const double rab2 = sqdist (drabx, draby, drabz);
          const double drahx = xa[p] - xh[p], drahy = ya[p] - yh[p];
          const double drahz = za[p] - zh[p];
          const double rah2 = sqdist (drahx, drahy, drahz);
          const double drbhx = xb[p] - xh[p], drbhy = yb[p] - yh[p];
          const double drbhz = zb[p] - zh[p];
          const double rbh2 = sqdist (drbhx, drbhy, drbhz);
          /* out-of-line, long and short damping */
          const double outl = 2.0 / (1.0 + ratio2);
          const double x1 = rab2 / hblongcut, y1 = x1 * x1;
          const double ratio1 = (y1 * y1) * y1;
          const double dampl = 1.0 / (1.0 + ratio1);
          const double shortcut = hbscut * radab[p];
          const double x3 = shortcut / rab2, y3 = x3 * x3;
          const double ratio3 = (y3 * y3) * y3;
          const double damps = 1.0 / (1.0 + ratio3);
          const double damp = damps * dampl;
          const double rdamp = (damp / rab2) / rabp;
          /* donor-acceptor term */
          const double rah4 = rah2 * rah2, rbh4 = rbh2 * rbh2;
          const double denom = 1.0 / (rah4 + rbh4);
          const double caa = qa[p] * ca1[p], cbb = qb[p] * cb1[p];
          const double qhoutl = qh[p] * outl;
          const double bas = ((caa * rah4) + (cbb * rbh4)) * denom;
          const double aci = ((cb2[p] * rah4) + (ca2[p] * rbh4)) * denom;
          const double rterm = -((aci * rdamp) * qhoutl);
          const double aterm = -(((aci * bas) * rdamp) * qh[p]);
          const double sterm = -((rdamp * bas) * qhoutl);
          const double dterm = -((aci * bas) * qhoutl);
          const double tmp = (denom * denom) * 4.0;
          const double dd24a = (rah2 * rbh4) * tmp;
          const double dd24b = (rbh2 * rah4) * tmp;
          /* donor-acceptor part: bas */
          double gi = ((caa - cbb) * dd24a) * rterm;
          double gax = gi * drahx, gay = gi * drahy, gaz = gi * drahz;
          gi = ((cbb - caa) * dd24b) * rterm;
          double gbx = gi * drbhx, gby = gi * drbhy, gbz = gi * drbhz;
          double ghx = -gax - gbx, ghy = -gay - gby, ghz = -gaz - gbz;
          /* donor-acceptor part: aci */
          gi = (cb2[p] - ca2[p]) * dd24a;
          double dgax = (gi * drahx) * sterm, dgay = (gi * drahy) * sterm;
          double dgaz = (gi * drahz) * sterm;
          gax = gax + dgax, gay = gay + dgay, gaz = gaz + dgaz;
          gi = (ca2[p] - cb2[p]) * dd24b;
          double dgbx = (gi * drbhx) * sterm, dgby = (gi * drbhy) * sterm;
          double dgbz = (gi * drbhz) * sterm;
          gbx = gbx + dgbx, gby = gby + dgby, gbz = gbz + dgbz;
          ghx = ghx + (-dgax - dgbx), ghy = ghy + (-dgay - dgby);
          ghz = ghz + (-dgaz - dgbz);
          /* damping part rab (2*hbalp = 12) */
          gi = (rdamp
                * ((-((12.0 * ratio1) / (1.0 + ratio1))
                    + ((12.0 * ratio3) / (1.0 + ratio3)))
                   - 3.0))
               / rab2;
          double dgx = (gi * drabx) * dterm, dgy = (gi * draby) * dterm;
          double dgz = (gi * drabz) * dterm;
          gax = gax + dgx, gay = gay + dgy, gaz = gaz + dgz;
          gbx = gbx - dgx, gby = gby - dgy, gbz = gbz - dgz;
          /* out-of-line term: rab */
          const double opr = 1.0 + ratio2;
          gi = (((((((aterm * 2.0) * ratio2) * expo) * rahprbh) / (opr * opr))
                 / (rahprbh - rabp))
                / rab2);
          dgx = gi * drabx, dgy = gi * draby, dgz = gi * drabz;
          gax = gax + dgx, gay = gay + dgy, gaz = gaz + dgz;
          gbx = gbx - dgx, gby = gby - dgy, gbz = gbz - dgz;
          /* out-of-line term: rah, rbh */
          const double t2
            = -(((((2.0 * aterm) * ratio2) * expo) / (opr * opr)) / (rahprbh - rabp));
          dgax = (drahx * t2) / rahp, dgay = (drahy * t2) / rahp;
          dgaz = (drahz * t2) / rahp;
          gax = gax + dgax, gay = gay + dgay, gaz = gaz + dgaz;
          dgbx = (drbhx * t2) / rbhp, dgby = (drbhy * t2) / rbhp;
          dgbz = (drbhz * t2) / rbhp;
          gbx = gbx + dgbx, gby = gby + dgby, gbz = gbz + dgbz;
          ghx = ghx + (-dgax - dgbx), ghy = ghy + (-dgay - dgby);
          ghz = ghz + (-dgaz - dgbz);
          eo[p] = bas * rterm;
          go[0][p] = gax, go[1][p] = gay, go[2][p] = gaz;
          go[3][p] = gbx, go[4][p] = gby, go[5][p] = gbz;
          go[6][p] = ghx, go[7][p] = ghy, go[8][p] = ghz;
        }
      /* added term after term, in the order of the entries (as the loop in
         gfnff_eg adds what abhgfnff_eg1 returns) */
      for (int p = 0; p < c; p++)
        {
          const int t = pidx[o + p] - 1;
          const ptrdiff_t a = 3 * (ptrdiff_t) (hbl[3 * t] - 1);
          const ptrdiff_t b = 3 * (ptrdiff_t) (hbl[3 * t + 1] - 1);
          const ptrdiff_t h = 3 * (ptrdiff_t) (hbl[3 * t + 2] - 1);
          g[a] = g[a] + go[0][p], g[a + 1] = g[a + 1] + go[1][p];
          g[a + 2] = g[a + 2] + go[2][p];
          g[b] = g[b] + go[3][p], g[b + 1] = g[b + 1] + go[4][p];
          g[b + 2] = g[b + 2] + go[5][p];
          g[h] = g[h] + go[6][p], g[h + 1] = g[h + 1] + go[7][p];
          g[h + 2] = g[h + 2] + go[8][p];
          esum = esum + eo[p];
        }
    }
  *ehb = esum;
  return m;
}

/* ------------------------------------------------------------------------- */
/* Hydrogen-bond terms of the second list (the loop over nlist%hblist2 in
   gfnff_eg): hbl holds A, B and H of n entries (numbers from 1), nb the
   neighbour lists of the atoms (20 numbers per atom, the last one their
   number).  The default term of that loop (abhgfnff_eg2new: not a carbonyl
   or nitro oxygen and not an aromatic nitrogen with two neighbours as B) is
   computed here for the entries whose B has at most HB2_NBMAX neighbours:
   st(i) = 1 for those that leave the routine at its first test (expo > 15:
   no energy and gradient), st(i) = 2 for the others, with the energy in
   e(i) and in g(:,i) the gradient of A, B, H and of the neighbours of B in
   their order (x, y, z each, HB2_LD numbers per entry), as the routine
   forms them (every value with its operations in its order, no fused
   multiply-adds).  st(i) = 0: the entry is left to the loop, also every
   entry whose B has nbb neighbours with bit nbb of nbok not set.  For
   hbalp = 6.

   The exponentials are those the routine gets from the default build
   (gfortran -O2 without -march, with glibc's math-vector-fortran.h, which
   gfortran reads by default): exp(expo) from exp() (here gfnff_vexp, the
   same values), and the loop over the neighbours of B is vector code that
   takes exp(-expo_nb) of the neighbours two at a time from glibc's vector
   exponential _ZGVbN2v_exp (whose last bit can differ from exp()) and that
   of the last one of an odd number from exp().  The values of
   _ZGVbN2v_exp do not depend on which numbers share a call (no lane uses
   another; a lane outside its range is recomputed by exp()), so here the
   numbers of one neighbour of two entries share one.  Other builds (other
   flags or compilers) can form these values otherwise: the loop in
   gfnff_engrad.F90 therefore compares the results of each number of
   neighbours with those of the routine once before it uses them.  Without
   glibc on x86-64 st(i) = 0 for all entries.  */

#define HB2_NBMAX 4
#define HB2_LD (3 * (3 + HB2_NBMAX))
#define HB2_CH 32

#if K_MULTI && defined(__GLIBC__)
#define HB2_ON 1
extern __m128d _ZGVbN2v_exp (__m128d);

/* x[0..m) = _ZGVbN2v_exp of x, two numbers at a time (x[m] = 0 is added
   for an odd m; x has room for it).  */
static void
hb2_mvexp (int m, double *x)
{
  if (m & 1)
    x[m++] = 0.0;
  for (int p = 0; p < m; p += 2)
    _mm_storeu_pd (x + p, _ZGVbN2v_exp (_mm_loadu_pd (x + p)));
}
#else
#define HB2_ON 0
#endif

/* The terms of c entries (ent) whose B has K neighbours (see hb2_body).
   Every step is a loop over the entries, the steps of the neighbours one
   loop per neighbour, each entry with the operations of the routine in its
   order.  */
ALWAYS_INLINE void
hb2_terms (const int K, int c, const int *restrict ent, cip hbl, cip at,
           cdp rad, cdp srab, cdp xyz, cdp q, cdp hbbas, cdp hbaci, cip nb,
           double hbacut, double hblongcut, double hbscut, double hbnbcut,
           double hbabmix, double xhaci, dp e, dp g)
{
  double xa[HB2_CH], ya[HB2_CH], za[HB2_CH], xb[HB2_CH], yb[HB2_CH];
  double zb[HB2_CH], xh[HB2_CH], yh[HB2_CH], zh[HB2_CH];
  double xn[HB2_NBMAX][HB2_CH], yn[HB2_NBMAX][HB2_CH], zn[HB2_NBMAX][HB2_CH];
  double qh[HB2_CH], qa[HB2_CH], qb[HB2_CH], ca2[HB2_CH], cb1[HB2_CH];
  double cut[HB2_CH], vrab[HB2_CH], vrah[HB2_CH], vrbh[HB2_CH];
  double vradab[HB2_CH], vex[HB2_CH], er[HB2_CH];
  double ranb[HB2_NBMAX][HB2_CH], rbnb[HB2_NBMAX][HB2_CH];
  double rnb[HB2_NBMAX][HB2_CH], exnb[HB2_NBMAX][HB2_CH];
  double ernb[HB2_NBMAX][HB2_CH + 1], onb[HB2_NBMAX][HB2_CH];
  double pnb[HB2_NBMAX][HB2_CH], t2[HB2_NBMAX][HB2_CH], otot[HB2_CH];
  double vrab2[HB2_CH], nbt[HB2_CH], drx[HB2_CH], dry[HB2_CH], drz[HB2_CH];
  double eo[HB2_CH], go[HB2_LD][HB2_CH];
  const double p_bh = 1.0 + hbabmix, p_ab = -hbabmix;

  for (int p = 0; p < c; p++)
    {
      const int t = ent[p];
      const ptrdiff_t a1 = hbl[3 * t], b1 = hbl[3 * t + 1];
      const ptrdiff_t h1 = hbl[3 * t + 2];
      const ptrdiff_t a = a1 - 1, b = b1 - 1, h = h1 - 1;
      xa[p] = xyz[3 * a], ya[p] = xyz[3 * a + 1], za[p] = xyz[3 * a + 2];
      xb[p] = xyz[3 * b], yb[p] = xyz[3 * b + 1], zb[p] = xyz[3 * b + 2];
      xh[p] = xyz[3 * h], yh[p] = xyz[3 * h + 1], zh[p] = xyz[3 * h + 2];
      for (int s = 0; s < K; s++)
        {
          const ptrdiff_t m = nb[20 * b + s] - 1;
          xn[s][p] = xyz[3 * m], yn[s][p] = xyz[3 * m + 1];
          zn[s][p] = xyz[3 * m + 2];
        }
      qh[p] = q[2 * h], qa[p] = q[2 * a + 1], qb[p] = q[2 * b + 1];
      ca2[p] = hbaci[a], cb1[p] = hbbas[b];
      /* out-of-line damping A...nb(B)-B: 2 for a nitrogen with one
         neighbour (a nitrile) */
      cut[p] = at[b] == 7 && nb[20 * b + 19] == 1 ? 2.0 : hbnbcut;
      vrab[p] = srab[hb_lina (a1, b1)], vrah[p] = srab[hb_lina (a1, h1)];
      vrbh[p] = srab[hb_lina (b1, h1)];
      vradab[p] = rad[at[a] - 1] + rad[at[b] - 1];
    }
  /* the argument of the out-of-line damping A-H...B (as in the test) */
  SIMD_LOOP
  for (int p = 0; p < c; p++)
    {
      const double rahprbh = (vrah[p] + vrbh[p]) + 1.0e-12;
      vex[p] = (hbacut / vradab[p]) * (rahprbh / vrab[p] - 1.0);
      er[p] = vex[p];
    }
  /* the distances to the neighbours of B and the arguments of their
     exponentials */
  for (int s = 0; s < K; s++)
    {
      SIMD_LOOP
      for (int p = 0; p < c; p++)
        {
          const double dax = xa[p] - xn[s][p], day = ya[p] - yn[s][p];
          const double daz = za[p] - zn[s][p];
          const double dbx = xb[p] - xn[s][p], dby = yb[p] - yn[s][p];
          const double dbz = zb[p] - zn[s][p];
          const double ra = sqrt_nn (sqdist (dax, day, daz));
          const double rb = sqrt_nn (sqdist (dbx, dby, dbz));
          ranb[s][p] = ra, rbnb[s][p] = rb;
          const double r = (ra + rb) + 1.0e-12;
          rnb[s][p] = r;
          exnb[s][p] = (cut[p] / vradab[p]) * (r / vrab[p] - 1.0);
          ernb[s][p] = -exnb[s][p];
        }
    }
  /* exp(expo) as exp(); exp(-expo_nb) as the vector loop of the routine
     (see above): the neighbours below the last even number by
     _ZGVbN2v_exp, the last one of an odd number by exp() */
  gfnff_vexp (c, er);
#if HB2_ON
  for (int s = 0; s < K - (K & 1); s++)
    hb2_mvexp (c, ernb[s]);
#endif
  if (K & 1)
    gfnff_vexp (c, ernb[K - 1]);
  /* outl_nb, their product and the products without one of them, each
     from 1 in the order of the neighbours (as product() forms them) */
  for (int s = 0; s < K; s++)
    {
      SIMD_LOOP
      for (int p = 0; p < c; p++)
        onb[s][p] = (2.0 / (1.0 + ernb[s][p])) - 1.0;
    }
  SIMD_LOOP
  for (int p = 0; p < c; p++)
    otot[p] = 1.0;
  for (int s = 0; s < K; s++)
    {
      SIMD_LOOP
      for (int p = 0; p < c; p++)
        otot[p] = otot[p] * onb[s][p];
    }
  for (int s = 0; s < K; s++)
    {
      SIMD_LOOP
      for (int p = 0; p < c; p++)
        pnb[s][p] = 1.0;
      for (int u = 0; u < K; u++)
        {
          if (u == s)
            continue;
          SIMD_LOOP
          for (int p = 0; p < c; p++)
            pnb[s][p] = pnb[s][p] * onb[u][p];
        }
    }

  SIMD_LOOP
  for (int p = 0; p < c; p++)
    {
      const double rab = vrab[p], rah = vrah[p], rbh = vrbh[p];
      const double rahprbh = (rah + rbh) + 1.0e-12;
      const double radab = vradab[p], expo = vex[p], ratio2 = er[p];
      const double drabx = xa[p] - xb[p], draby = ya[p] - yb[p];
      const double drabz = za[p] - zb[p];
      const double rab2 = sqdist (drabx, draby, drabz);
      const double drahx = xa[p] - xh[p], drahy = ya[p] - yh[p];
      const double drahz = za[p] - zh[p];
      const double drbhx = xb[p] - xh[p], drbhy = yb[p] - yh[p];
      const double drbhz = zb[p] - zh[p];
      const double rbh2 = sqdist (drbhx, drbhy, drbhz);
      const double outl = 2.0 / (1.0 + ratio2);
      const double outl_nb_tot = otot[p];
      /* long and short damping */
      const double x1 = rab2 / hblongcut, y1 = x1 * x1;
      const double ratio1 = (y1 * y1) * y1;
      const double dampl = 1.0 / (1.0 + ratio1);
      const double shortcut = hbscut * radab;
      const double x3 = shortcut / rab2, y3 = x3 * x3;
      const double ratio3 = (y3 * y3) * y3;
      const double damps = 1.0 / (1.0 + ratio3);
      const double damp = damps * dampl;
      const double ddamp = (-((12.0 * ratio1) / (1.0 + ratio1)))
                           + ((12.0 * ratio3) / (1.0 + ratio3));
      const double rbhdamp = damp * ((p_bh / rbh2) / rbh);
      const double rabdamp = damp * ((p_ab / rab2) / rab);
      const double rdamp = rbhdamp + rabdamp;
      const double qhoutl = (qh[p] * outl) * outl_nb_tot;
      const double cnst = (((ca2[p] * qa[p]) * cb1[p]) * qb[p]) * xhaci;
      const double aterm = -(((rdamp * qh[p]) * outl_nb_tot) * cnst);
      const double nbterm = -(((rdamp * qh[p]) * outl) * cnst);
      const double dterm = -(qhoutl * cnst);
      /* damping part: rab */
      double gi = (((rabdamp + rbhdamp) * ddamp) - (3.0 * rabdamp)) / rab2;
      gi = gi * dterm;
      double gax = gi * drabx, gay = gi * draby, gaz = gi * drabz;
      double gbx = -gax, gby = -gay, gbz = -gaz;
      /* damping part: rbh */
      gi = -((3.0 * rbhdamp) / rbh2);
      gi = gi * dterm;
      double dgx = gi * drbhx, dgy = gi * drbhy, dgz = gi * drbhz;
      gbx = gbx + dgx, gby = gby + dgy, gbz = gbz + dgz;
      double ghx = -dgx, ghy = -dgy, ghz = -dgz;
      /* out-of-line term A-H...B: rab */
      const double opr = 1.0 + ratio2;
      const double tmp1
        = -(((((2.0 * aterm) * ratio2) * expo) / (opr * opr)) / (rahprbh - rab));
      gi = -((tmp1 * rahprbh) / rab2);
      dgx = gi * drabx, dgy = gi * draby, dgz = gi * drabz;
      gax = gax + dgx, gay = gay + dgy, gaz = gaz + dgz;
      gbx = gbx - dgx, gby = gby - dgy, gbz = gbz - dgz;
      /* rah, rbh */
      gi = tmp1 / rah;
      const double dgax = gi * drahx, dgay = gi * drahy, dgaz = gi * drahz;
      gax = gax + dgax, gay = gay + dgay, gaz = gaz + dgaz;
      gi = tmp1 / rbh;
      const double dgbx = gi * drbhx, dgby = gi * drbhy, dgbz = gi * drbhz;
      gbx = gbx + dgbx, gby = gby + dgby, gbz = gbz + dgbz;
      ghx = ghx + (-dgax - dgbx), ghy = ghy + (-dgay - dgby);
      ghz = ghz + (-dgaz - dgbz);
      vrab2[p] = rab2, nbt[p] = nbterm;
      drx[p] = drabx, dry[p] = draby, drz[p] = drabz;
      eo[p] = -((rdamp * qhoutl) * cnst);
      go[0][p] = gax, go[1][p] = gay, go[2][p] = gaz;
      go[3][p] = gbx, go[4][p] = gby, go[5][p] = gbz;
      go[6][p] = ghx, go[7][p] = ghy, go[8][p] = ghz;
    }
  /* out-of-line terms A...nb(B)-B: rab, neighbour after neighbour */
  for (int s = 0; s < K; s++)
    {
      SIMD_LOOP
      for (int p = 0; p < c; p++)
        {
          const double r2nb = ernb[s][p], opn = 1.0 + r2nb;
          const double tmp2
            = (((((2.0 * nbt[p]) * pnb[s][p]) * r2nb) * exnb[s][p])
               / (opn * opn))
              / (rnb[s][p] - vrab[p]);
          t2[s][p] = tmp2;
          const double gi = -((tmp2 * rnb[s][p]) / vrab2[p]);
          const double dgx = gi * drx[p], dgy = gi * dry[p];
          const double dgz = gi * drz[p];
          go[0][p] = go[0][p] + dgx, go[1][p] = go[1][p] + dgy;
          go[2][p] = go[2][p] + dgz;
          go[3][p] = go[3][p] - dgx, go[4][p] = go[4][p] - dgy;
          go[5][p] = go[5][p] - dgz;
        }
    }
  /* ranb, rbnb */
  for (int s = 0; s < K; s++)
    {
      SIMD_LOOP
      for (int p = 0; p < c; p++)
        {
          double gi = t2[s][p] / ranb[s][p];
          const double ax = gi * (xa[p] - xn[s][p]);
          const double ay = gi * (ya[p] - yn[s][p]);
          const double az = gi * (za[p] - zn[s][p]);
          go[0][p] = go[0][p] + ax, go[1][p] = go[1][p] + ay;
          go[2][p] = go[2][p] + az;
          gi = t2[s][p] / rbnb[s][p];
          const double bx = gi * (xb[p] - xn[s][p]);
          const double by = gi * (yb[p] - yn[s][p]);
          const double bz = gi * (zb[p] - zn[s][p]);
          go[3][p] = go[3][p] + bx, go[4][p] = go[4][p] + by;
          go[5][p] = go[5][p] + bz;
          go[9 + 3 * s][p] = -ax - bx, go[10 + 3 * s][p] = -ay - by;
          go[11 + 3 * s][p] = -az - bz;
        }
    }

  for (int p = 0; p < c; p++)
    {
      const ptrdiff_t t = ent[p];
      e[t] = eo[p];
      for (int r = 0; r < 9 + 3 * K; r++)
        g[HB2_LD * t + r] = go[r][p];
    }
}

/* The entries with K neighbours of B in lst (cnt of them), HB2_CH at a
   time; one place per K that calls hb2_terms.  */
ALWAYS_INLINE void
hb2_list (const int K, int cnt, const int *restrict lst, cip hbl, cip at,
          cdp rad, cdp srab, cdp xyz, cdp q, cdp hbbas, cdp hbaci, cip nb,
          double hbacut, double hblongcut, double hbscut, double hbnbcut,
          double hbabmix, double xhaci, dp e, dp g)
{
  for (int o = 0; o < cnt; o += HB2_CH)
    hb2_terms (K, cnt - o < HB2_CH ? cnt - o : HB2_CH, lst + o, hbl, at, rad,
               srab, xyz, q, hbbas, hbaci, nb, hbacut, hblongcut, hbscut,
               hbnbcut, hbabmix, xhaci, e, g);
}

/* n entries (any number): the kind of each and the test, HB2_BLK entries
   at a time, then the terms of those that pass, by the number of
   neighbours of B.  */
#define HB2_BLK 256
ALWAYS_INLINE void
hb2_body (int n, cip hbl, cip at, cdp rad, cdp srab, cdp xyz, cdp q,
          cdp hbbas, cdp hbaci, cip nb, double hbacut, double hblongcut,
          double hbscut, double hbnbcut, double hbabmix, double xhaci,
          int nbok, int *restrict st, dp e, dp g)
{
  if (!HB2_ON)
    {
      for (int t = 0; t < n; t++)
        st[t] = 0;
      return;
    }
  for (int o = 0; o < n; o += HB2_BLK)
    {
      const int m = n - o < HB2_BLK ? n - o : HB2_BLK;
      int lst[HB2_NBMAX + 1][HB2_BLK], cnt[HB2_NBMAX + 1] = { 0 };
      for (int t = o; t < o + m; t++)
        {
          const ptrdiff_t a = hbl[3 * t], b = hbl[3 * t + 1];
          const ptrdiff_t h = hbl[3 * t + 2];
          const int atb = at[b - 1], nbb = nb[20 * (b - 1) + 19];
          st[t] = 0;
          /* the carbonyl/nitro oxygens and the aromatic nitrogens with two
             neighbours have their own routines; so has a B with more
             neighbours than here */
          if (atb == 8 && nbb == 1)
            {
              const int atc = at[nb[20 * (b - 1)] - 1];
              if (atc == 6 || atc == 7)
                continue;
            }
          if ((atb == 7 && nbb == 2) || nbb > HB2_NBMAX
              || !((nbok >> nbb) & 1))
            continue;
          const double rab = srab[hb_lina (a, b)], rah = srab[hb_lina (a, h)];
          const double rbh = srab[hb_lina (b, h)];
          const double radab = rad[at[a - 1] - 1] + rad[atb - 1];
          const double rahprbh = (rah + rbh) + 1.0e-12;
          const double expo = (hbacut / radab) * (rahprbh / rab - 1.0);
          if (expo > 15.0)
            {
              st[t] = 1;
              continue;
            }
          st[t] = 2;
          lst[nbb][cnt[nbb]++] = t;
        }
#define HB2_LIST(K)                                                           \
  hb2_list (K, cnt[K], lst[K], hbl, at, rad, srab, xyz, q, hbbas, hbaci, nb,  \
            hbacut, hblongcut, hbscut, hbnbcut, hbabmix, xhaci, e, g);
      HB2_LIST (0) HB2_LIST (1) HB2_LIST (2) HB2_LIST (3) HB2_LIST (4)
#undef HB2_LIST
    }
}

/* ------------------------------------------------------------------------- */
/* The versions and the choice between them.  */

#define P_DIST                                                                \
  (int m, double xi, double yi, double zi, cdp x, cdp y, cdp z, double thr,   \
   double thr2, dp r, int *restrict nle)
#define A_DIST (m, xi, yi, zi, x, y, z, thr, thr2, r, nle)
#define P_HBP                                                                 \
  (int nab, cip ab, int nh, cip h, cdp xyz, cip bpair, double thr1,           \
   double thr2, int *restrict row, dp r2, dp b, int fill, int *restrict l1,   \
   int *restrict l2, int *restrict n1, int *restrict n2)
#define A_HBP                                                                 \
  (nab, ab, nh, h, xyz, bpair, thr1, thr2, row, r2, b, fill, l1, l2, n1, n2)
#define P_HB1                                                                 \
  (int n, cip hbl, cip at, cdp rad, cdp srab, cdp xyz, cdp q, cdp hbbas,      \
   cdp hbaci, double hbacut, double hblongcut, double hbscut, dp g,           \
   double *restrict ehb)
#define A_HB1                                                                 \
  (n, hbl, at, rad, srab, xyz, q, hbbas, hbaci, hbacut, hblongcut, hbscut, g, \
   ehb)
#define A_HB1V(v)                                                             \
  (n, hbl, at, rad, srab, xyz, q, hbbas, hbaci, hbacut, hblongcut, hbscut, g, \
   ehb, v)
#define P_HB2                                                                 \
  (int n, cip hbl, cip at, cdp rad, cdp srab, cdp xyz, cdp q, cdp hbbas,      \
   cdp hbaci, cip nb, double hbacut, double hblongcut, double hbscut,         \
   double hbnbcut, double hbabmix, double xhaci, int nbok, int *restrict st,  \
   dp e, dp g)
#define A_HB2                                                                 \
  (n, hbl, at, rad, srab, xyz, q, hbbas, hbaci, nb, hbacut, hblongcut,        \
   hbscut, hbnbcut, hbabmix, xhaci, nbok, st, e, g)
#define P_REPD                                                                \
  (int m, double xi, double yi, double zi, double zi_rep, double repscal,     \
   cdp xj, cdp yj, cdp zj, cdp rab, cdp alp, cdp zj_rep, cip bp, double thr,  \
   dp ex, dp e, dp r3x, dp r3y, dp r3z, dp gsx, dp gsy, dp gsz, dp erep,      \
   dp gacc)
#define A_REPD                                                                \
  (m, xi, yi, zi, zi_rep, repscal, xj, yj, zj, rab, alp, zj_rep, bp, thr, ex, \
   e, r3x, r3y, r3z, gsx, gsy, gsz, erep, gacc)
#define P_REPL                                                                \
  (int m, double xi, double yi, double zi, double zi_rep, double repscal,     \
   cdp xj, cdp yj, cdp zj, cdp rab, cdp alp, cdp zj_rep, dp ex, dp e, dp r3x, \
   dp r3y, dp r3z)
#define A_REPL                                                                \
  (m, xi, yi, zi, zi_rep, repscal, xj, yj, zj, rab, alp, zj_rep, ex, e, r3x,  \
   r3y, r3z)
#define P_ES                                                                  \
  (int m, double xi, double yi, double zi, double qi, cdp xj, cdp yj, cdp zj, \
   cdp qj, cdp rab, cdp gam, cdp ef, dp ex, dp r3x, dp r3y, dp r3z, dp gsx,   \
   dp gsy, dp gsz, dp gacc)
#define A_ES                                                                  \
  (m, xi, yi, zi, qi, xj, yj, zj, qj, rab, gam, ef, ex, r3x, r3y, r3z, gsx,   \
   gsy, gsz, gacc)
#define P_EEQ (int m, cdp gam, cdp r, dp ef, dp acol)
#define A_EEQ (m, gam, r, ef, acol)
#define P_D3                                                                  \
  (int m, double xi, double yi, double zi, cdp xj, cdp yj, cdp zj, cip tj,    \
   cdp r03c, cdp r04c, cdp rrc, cdp c6, cdp dci, cdp dcj, double zetai,       \
   cdp zeta, double dispscale, dp ev, dp di, dp dj, dp gx, dp gy, dp gz)
#define A_D3                                                                  \
  (m, xi, yi, zi, xj, yj, zj, tj, r03c, r04c, rrc, c6, dci, dcj, zetai, zeta, \
   dispscale, ev, di, dj, gx, gy, gz)
#define P_D3D                                                                 \
  (int m, double xi, double yi, double zi, cdp xj, cdp yj, cdp zj, cip tj,    \
   cdp r03c, cdp r04c, cdp rrc, cdp c6, cdp dci, cdp dcj, double zetai,       \
   cdp zeta, double dispscale, dp ev, dp di, dp dj, dp gx, dp gy, dp gz,      \
   dp energies, dp dEdcn, dp gsx, dp gsy, dp gsz)
#define A_D3D                                                                 \
  (m, xi, yi, zi, xj, yj, zj, tj, r03c, r04c, rrc, c6, dci, dcj, zetai, zeta, \
   dispscale, ev, di, dj, gx, gy, gz, energies, dEdcn, gsx, gsy, gsz)
#define P_C6                                                                  \
  (int m, int nr, cdp gw, cdp dgw, cdp u, cdp ud, int ld, dp c6, dp dci,      \
   dp dcj)
#define A_C6 (m, nr, gw, dgw, u, ud, ld, c6, dci, dcj)
#define P_BATM (int n, int ld, dp in, dp out)
#define A_BATM (n, ld, in, out)
#define P_BEND                                                                \
  (int n, cip alist, cdp vangl, cdp xyz, cdp rcov, double atcut, double pi,   \
   dp g, double *restrict esum)
#define A_BEND (n, alist, vangl, xyz, rcov, atcut, pi, g, esum)
#define P_TORS                                                                \
  (int n, cip tlist, cdp vtors, cdp xyz, cdp rcov, double atcut, double pi,   \
   dp g, double *restrict esum)
#define A_TORS (n, tlist, vtors, xyz, rcov, atcut, pi, g, esum)
#define P_CNG                                                                 \
  (int m, double xi, double yi, double zi, cdp xj, cdp yj, cdp zj, cdp r,     \
   cdp r0, cdp f, dp ex, dp px, dp py, dp pz)
#define A_CNG (m, xi, yi, zi, xj, yj, zj, r, r0, f, ex, px, py, pz)
#define P_NUMSA                                                               \
  (int iat, int nat, int nno, cip nnl, cdp xyz, cdp vdwsa, cdp trj2,          \
   cdp rout, cdp rin, double wr, int ngrid, cdp gxs, cdp gys, cdp gzs,        \
   const float *restrict gxf, const float *restrict gyf,                      \
   const float *restrict gzf, cdp angw, double gmax, double gdev, double ah0, \
   double ah1, double ah3, double tolsesp, dp dw, int *restrict iw, dp grads, \
   int compact)
#define A_NUMSA(f)                                                            \
  (iat, nat, nno, nnl, xyz, vdwsa, trj2, rout, rin, wr, ngrid, gxs, gys, gzs, \
   gxf, gyf, gzf, angw, gmax, gdev, ah0, ah1, ah3, tolsesp, dw, iw, grads,    \
   compact, f)
#define P_GBNN                                                                \
  (int nat, cdp xs, cdp ys, cdp zs, double lrcut2, double srcut2,             \
   int *restrict nnsas, int *restrict nnlists, dp d2)
#define A_GBNN (nat, xs, ys, zs, lrcut2, srcut2, nnsas, nnlists, d2)
#define P_GBPSI                                                               \
  (int nat, cdp xs, cdp ys, cdp zs, double lrcut2, cdp rho, cdp vdwr,         \
   cdp svdw, double c1, double alp, double bet, double gam, dp brad,          \
   dp brdr, dp w, dp G, dp diag, dp dpo)
#define A_GBPSI                                                               \
  (nat, xs, ys, zs, lrcut2, rho, vdwr, svdw, c1, alp, bet, gam, brad, brdr, w, \
   G, diag, dpo)
#define P_GBMAT                                                               \
  (int nat, cdp xs, cdp ys, cdp zs, double keps, cdp brad, double zo16,       \
   int lhb, cdp hbw, double c, int addc, dp amat)
#define A_GBMAT (nat, xs, ys, zs, keps, brad, zo16, lhb, hbw, c, addc, amat)
#define P_GBGRAD                                                              \
  (int nat, cdp xs, cdp ys, cdp zs, cdp q, double keps, cdp brad,             \
   double zeta, double zo16, dp grad, dp dedbr, dp w)
#define A_GBGRAD (nat, xs, ys, zs, q, keps, brad, zeta, zo16, grad, dedbr, w)
#define P_GBHB (int nat, cdp q, cdp hbw, cdp dhbdw, cdp dsdrt, dp grad)
#define A_GBHB (nat, q, hbw, dhbdw, dsdrt, grad)

/* one version of every kernel: SFX is the suffix of the names, ATTR the
   instruction set */
#define K_VERSION(SFX, ATTR)                                                  \
  ATTR static int dist_row##SFX P_DIST { return dist_row_body A_DIST; }       \
  ATTR static void rep_dense##SFX P_REPD { rep_dense_body A_REPD; }           \
  ATTR static void rep_list##SFX P_REPL { rep_list_body A_REPL; }             \
  ATTR static void es_row##SFX P_ES { es_row_body A_ES; }                     \
  ATTR static void eeq_row##SFX P_EEQ { eeq_row_body A_EEQ; }                 \
  ATTR static void d3_row##SFX P_D3 { d3_row_body A_D3; }                     \
  ATTR static void d3_dense##SFX P_D3D { d3_dense_body A_D3D; }               \
  ATTR static void c6_row##SFX P_C6 { c6_row_body A_C6; }                     \
  ATTR static void cn_grad_row##SFX P_CNG { cn_grad_row_body A_CNG; }         \
  ATTR static void batm##SFX P_BATM { batm_body A_BATM; }                     \
  ATTR static void bend##SFX P_BEND { bend_body A_BEND; }                     \
  ATTR static void tors##SFX P_TORS { tors_body A_TORS; }                     \
  ATTR static void hb_pairs##SFX P_HBP { hb_pairs_body A_HBP; }               \
  ATTR static int gbnn##SFX P_GBNN { return gbnn_body A_GBNN; }               \
  ATTR static int gbpsi##SFX P_GBPSI { return gbpsi_body A_GBPSI; }                 \
  ATTR static void gbmat##SFX P_GBMAT { gbmat_body A_GBMAT; }                 \
  ATTR static double gbgrad##SFX P_GBGRAD { return gbgrad_body A_GBGRAD; }    \
  ATTR static double gbhb##SFX P_GBHB { return gbhb_body A_GBHB; }            \
  ATTR static void hb2##SFX P_HB2 { hb2_body A_HB2; }                        \
  static const struct kernels kernels##SFX                                    \
    = { dist_row##SFX, rep_dense##SFX,   rep_list##SFX, es_row##SFX,          \
        eeq_row##SFX,  d3_row##SFX,      d3_dense##SFX, c6_row##SFX,          \
        cn_grad_row##SFX, batm##SFX,     bend##SFX,     tors##SFX,            \
        hb_pairs##SFX, numsa##SFX,       gbnn##SFX,     gbpsi##SFX,           \
        gbmat##SFX,    gbgrad##SFX,      gbhb##SFX,     hb1##SFX,             \
        hb2##SFX };

struct kernels
{
  int (*dist_row) P_DIST;
  void (*rep_dense) P_REPD;
  void (*rep_list) P_REPL;
  void (*es_row) P_ES;
  void (*eeq_row) P_EEQ;
  void (*d3_row) P_D3;
  void (*d3_dense) P_D3D;
  void (*c6_row) P_C6;
  void (*cn_grad_row) P_CNG;
  void (*batm) P_BATM;
  void (*bend) P_BEND;
  void (*tors) P_TORS;
  void (*hb_pairs) P_HBP;
  double (*numsa) P_NUMSA;
  int (*gbnn) P_GBNN;
  int (*gbpsi) P_GBPSI;
  void (*gbmat) P_GBMAT;
  double (*gbgrad) P_GBGRAD;
  double (*gbhb) P_GBHB;
  int (*hb1) P_HB1;
  void (*hb2) P_HB2;
};

/* The surface kernel by itself: its approximate values may use fused
   multiply-adds (the other kernels are compiled without them), and its
   vector versions pick out what they keep with vector instructions.  */
static double numsa_base P_NUMSA { return numsa_body A_NUMSA (0); }
#if K_MULTI
K_AVX2_FMA static double numsa_avx2 P_NUMSA { return numsa_body A_NUMSA (1); }
K_AVX512_FMA static double
numsa_avx512 P_NUMSA
{
  return numsa_body A_NUMSA (2);
}
#endif

/* The hydrogen-bond kernel by itself: its vector version picks out the
   entries it keeps with vector instructions.  */
static int hb1_base P_HB1 { return hb1_body A_HB1V (0); }
#if K_MULTI
K_AVX2 static int hb1_avx2 P_HB1 { return hb1_body A_HB1V (1); }
K_AVX512 static int hb1_avx512 P_HB1 { return hb1_body A_HB1V (2); }
#endif

K_VERSION (_base, )
#if K_MULTI
K_VERSION (_avx2, K_AVX2)
K_VERSION (_avx512, K_AVX512)
#endif

/* The products without the dense arrays (gbv_*): with fused multiply-adds,
   so only in the vector versions (the plain one keeps the dense arrays) */
#if K_MULTI
#define P_GBVD                                                                \
  (int v, int nat, cip nnsas, cip nnlists, cip dsoff, cdp dsdrc, cdp gam,     \
   dp dsdr, dp buf)
#define A_GBVD (v, nat, nnsas, nnlists, dsoff, dsdrc, gam, dsdr, buf)
#define P_GBVB                                                                \
  (int v, int nat, cdp xs, cdp ys, cdp zs, cdp G, cdp diag, cdp dpo, cdp x,   \
   dp yall)
#define A_GBVB (v, nat, xs, ys, zs, G, diag, dpo, x, yall)
K_AVX2_FMA static void gbv_dsdr_avx2 P_GBVD { gbv_dsdr_body A_GBVD; }
K_AVX512_FMA static void gbv_dsdr_avx512 P_GBVD { gbv_dsdr_body A_GBVD; }
K_AVX2_FMA static void gbv_brdr_avx2 P_GBVB { gbv_brdr_body A_GBVB; }
K_AVX512_FMA static void gbv_brdr_avx512 P_GBVB { gbv_brdr_body A_GBVB; }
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
  if (!__builtin_cpu_supports ("fma"))
    max = 0; /* (every processor with AVX2 known has it) */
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

/* The two lists of hydrogen bonds of n atoms (see hb_pairs_body): their
   numbers of entries, and with fill != 0 the entries.  The work arrays are
   taken from the stack if they are small.  */

void
gfnff_k_hb_lists (int n, int nab, cip ab, int nh, cip h, cdp xyz, cip bpair,
                  double thr1, double thr2, int fill, int *restrict l1,
                  int *restrict l2, int *restrict n1, int *restrict n2)
{
  enum { NROW = 512, NWORK = 2048 };
  int rowbuf[NROW];
  double workbuf[2 * NWORK];
  *n1 = 0;
  *n2 = 0;
  if (nab <= 0 || nh <= 0 || n <= 0)
    return;
  int *row = n <= NROW ? rowbuf : malloc ((size_t) n * sizeof (int));
  if (!row)
    abort ();
  memset (row, 0, (size_t) n * sizeof (int));
  /* a row for every atom of the pairs; negative: not filled yet */
  int nrow = 0;
  for (int p = 0; p < 2 * nab; p++)
    if (row[ab[p] - 1] == 0)
      row[ab[p] - 1] = -(++nrow);
  /* rows of nh numbers, rounded up to whole blocks (see hb_rows) */
  const size_t len
    = (size_t) nrow * (((size_t) nh + HB_BLOCK - 1) / HB_BLOCK * HB_BLOCK);
  double *work = len <= NWORK ? workbuf : malloc (2 * len * sizeof (double));
  if (!work)
    abort ();
  K->hb_pairs (nab, ab, nh, h, xyz, bpair, thr1, thr2, row, work, work + len,
               fill, l1, l2, n1, n2);
  if (work != workbuf)
    free (work);
  if (row != rowbuf)
    free (row);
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

/* The hydrogen-bond terms of the first list (see hb1_body), any number of
   entries, HB1_MAX at a time.  Returns the number of entries that passed the
   test.  */
int
gfnff_k_hb1 P_HB1
{
  int m = 0;
  for (int o = 0; o < n; o += HB1_MAX)
    m += K->hb1 (n - o < HB1_MAX ? n - o : HB1_MAX, hbl + 3 * (ptrdiff_t) o,
                 at, rad, srab, xyz, q, hbbas, hbaci, hbacut, hblongcut,
                 hbscut, g, ehb);
  return m;
}

/* The default terms of the second hydrogen-bond list (see hb2_body).  */
void
gfnff_k_hb2 P_HB2
{
  K->hb2 A_HB2;
}

/* The number of numbers per entry of the gradients of gfnff_k_hb2.  */
int
gfnff_k_hb2_ld (void)
{
  return HB2_LD;
}

/* 1: the hydrogen-bond terms by gfnff_k_hb1 and gfnff_k_hb2; 0 (with
   GFNFF_HB=fortran in the environment): by the loops over the entries in
   gfnff_engrad.F90, for comparisons.  */
int
gfnff_k_hbterms (void)
{
  static int on = -1;
  if (on < 0)
    {
      const char *s = getenv ("GFNFF_HB");
      on = !(s != NULL && strcmp (s, "fortran") == 0);
    }
  return on;
}

/* Any number of terms: BT_MAX at a time, in their order.  */

void
gfnff_k_bend P_BEND
{
  for (ptrdiff_t o = 0; o < n; o += BT_MAX)
    K->bend (n - o < BT_MAX ? (int) (n - o) : BT_MAX, alist + 3 * o,
             vangl + 2 * o, xyz, rcov, atcut, pi, g, esum);
}

void
gfnff_k_tors P_TORS
{
  for (ptrdiff_t o = 0; o < n; o += BT_MAX)
    K->tors (n - o < BT_MAX ? (int) (n - o) : BT_MAX, tlist + 5 * o,
             vtors + 2 * o, xyz, rcov, atcut, pi, g, esum);
}

/* The number of terms the kernels work on at a time: the block length for a
   caller that distributes blocks of terms over threads.  */
int
gfnff_k_bonded_block (void)
{
  return BT_MAX;
}

/* 1: the angle and torsion terms by gfnff_k_bend and gfnff_k_tors; 0 (with
   GFNFF_BONDED=fortran in the environment): by the loops over terms in
   gfnff_engrad.F90, for comparisons.  */
int
gfnff_k_bonded (void)
{
  static int on = -1;
  if (on < 0)
    {
      const char *s = getenv ("GFNFF_BONDED");
      on = !(s != NULL && strcmp (s, "fortran") == 0);
    }
  return on;
}

/* The surface of atom iat (from 1) of the ALPB/GBSA model and its gradient
   column (see numsa_body); the work arrays are taken from the stack if they
   are small.  */
double
gfnff_k_numsa (int iat, int nat, int nno, cip nnl, cdp xyz, cdp vdwsa,
               cdp trj2, cdp rout, cdp rin, double wr, int ngrid, cdp gxs,
               cdp gys, cdp gzs, const float *restrict gxf,
               const float *restrict gyf, const float *restrict gzf,
               cdp angw, double gmax, double gdev, double ah0, double ah1,
               double ah3, double tolsesp, dp grads, int compact)
{
  enum { ND = 6144, NI = 1536 };
  double dbuf[ND];
  int ibuf[NI];
  const size_t nd = numsa_ndouble (nno, ngrid), ni = numsa_nint (nno, ngrid);
  double *dw = nd <= ND ? dbuf : malloc (nd * sizeof (double));
  int *iw = ni <= NI ? ibuf : malloc (ni * sizeof (int));
  if (!dw || !iw)
    abort ();
  const double s
    = K->numsa (iat - 1, nat, nno, nnl, xyz, vdwsa, trj2, rout, rin, wr,
                ngrid, gxs, gys, gzs, gxf, gyf, gzf, angw, gmax, gdev, ah0,
                ah1, ah3, tolsesp, dw, iw, grads, compact);
  if (dw != dbuf)
    free (dw);
  if (iw != ibuf)
    free (iw);
  return s;
}

/* 1: the solvation model uses the kernels of this file (gfnff_k_numsa and
   gfnff_k_gb*); 0, with GFNFF_SOLV=fortran in the environment: its Fortran
   loops, for comparisons.  */
int
gfnff_k_solv (void)
{
  static int on = -1;
  if (on < 0)
    {
      const char *s = getenv ("GFNFF_SOLV");
      on = !(s != NULL && strcmp (s, "fortran") == 0);
    }
  return on;
}

/* The coordinates xyz(3, nat) as three arrays, followed by room for extra
   more numbers.  */
static double *
gb_soa (int nat, cdp xyz, size_t extra)
{
  double *w = malloc ((3 * (size_t) nat + extra) * sizeof (double));
  if (!w)
    abort ();
  for (int a = 0; a < nat; a++)
    {
      w[a] = xyz[3 * a];
      w[nat + a] = xyz[3 * a + 1];
      w[2 * nat + a] = xyz[3 * a + 2];
    }
  return w;
}

/* The Born part of the ALPB/GBSA model (see gbnn_body and what follows it):
   the neighbour lists of the surface, returning the number of pairs within
   the cutoff of the Born radii.  */
int
gfnff_k_gbnn (int nat, cdp xyz, double lrcut, double srcut, int *nnsas,
              int *nnlists)
{
  double *w = gb_soa (nat, xyz, nat);
  const int n = K->gbnn (nat, w, w + nat, w + 2 * nat, lrcut * lrcut,
                         srcut * srcut, nnsas, nnlists, w + 3 * nat);
  free (w);
  return n;
}

/* The Born radii and their derivatives brdr(3, nat, nat); returns 1 if the
   Fortran routine would read r1 undefined (see gbpsi_body), else 0 */
int
gfnff_k_gbpsi (int nat, cdp xyz, double lrcut, cdp rho, cdp vdwr, cdp svdw,
               double c1, double alp, double bet, double gam, dp brad,
               dp brdr)
{
  double *w = gb_soa (nat, xyz, gbpsi_ndouble (nat, 0));
  const int undef
    = K->gbpsi (nat, w, w + nat, w + 2 * nat, lrcut * lrcut, rho, vdwr, svdw,
                c1, alp, bet, gam, brad, brdr, w + 3 * nat, NULL, NULL, NULL);
  free (w);
  return undef;
}

/* The same, but instead of brdr what makes it: G(nat, nat), diag(3, nat) and
   dpo(nat) (see gbpsi_body), for gfnff_k_brgemv */
int
gfnff_k_gbpsi_c (int nat, cdp xyz, double lrcut, cdp rho, cdp vdwr, cdp svdw,
                 double c1, double alp, double bet, double gam, dp brad, dp G,
                 dp diag, dp dpo)
{
  double *w = gb_soa (nat, xyz, gbpsi_ndouble (nat, 1));
  const int undef
    = K->gbpsi (nat, w, w + nat, w + 2 * nat, lrcut * lrcut, rho, vdwr, svdw,
                c1, alp, bet, gam, brad, NULL, w + 3 * nat, G, diag, dpo);
  free (w);
  return undef;
}

/* The Born matrix amat(nat, nat) of the P16 kernel as update makes it (with
   2*hbw on the diagonal if lhb, the constant c everywhere if addc): its
   upper triangle with the diagonal, see gbmat_body */
void
gfnff_k_gbmat (int nat, cdp xyz, double keps, cdp brad, double zo16, int lhb,
               cdp hbw, double c, int addc, dp amat)
{
  double *w = gb_soa (nat, xyz, 0);
  K->gbmat (nat, w, w + nat, w + 2 * nat, keps, brad, zo16, lhb, hbw, c,
            addc, amat);
  free (w);
}

/* The Born energy of the P16 kernel (returned), its gradient without the
   derivatives of the Born radii (added to grad(3, nat)), and dEdbr */
double
gfnff_k_gbgrad (int nat, cdp xyz, cdp q, double keps, cdp brad, double zeta,
                double zo16, dp grad, dp dedbr)
{
  double *w = gb_soa (nat, xyz, 6 * (size_t) nat);
  const double e = K->gbgrad (nat, w, w + nat, w + 2 * nat, q, keps, brad,
                              zeta, zo16, grad, dedbr, w + 3 * nat);
  free (w);
  return e;
}

/* The hydrogen-bond energy (returned) and its gradient (added to grad) */
double
gfnff_k_gbhb (int nat, cdp q, cdp hbw, cdp dhbdw, cdp dsdrt, dp grad)
{
  return K->gbhb (nat, q, hbw, dhbdw, dsdrt, grad);
}

/* ------------------------------------------------------------------------- */
/* The surface and Born derivatives without the dense arrays (see gbv_blk4):
   dsdrt in compact columns, dsdrc(dsoff(i)+1:dsoff(i+1)) holding the atom i
   and then its neighbours nnlists(1:nnsas(i), i), three numbers each, and
   brdr as G, diag and dpo (gfnff_k_gbpsi_c).  The last m%4 rows are left to
   dgemv, on a copy of them with GBV_LDT numbers a column: the C code of
   dgemv_n for them does the same arithmetic for any leading dimension but
   m%4 itself (which it never is in the dense array, except with one atom,
   where the whole array is copied).  */

#define GBV_LDT(m) ((m) < 4 ? (m) : 4)

/* Rows mk..m-1 (the last atom's) of dsdrt from the compact columns, into
   tb(GBV_LDT (m), nat) */
static void
gbv_dsdr_tail (int nat, cip nnsas, cip nnlists, cip dsoff, cdp dsdrc,
               dp tb)
{
  const int m = 3 * nat, m3 = m & 3, last = nat - 1, ldt = GBV_LDT (m);
  for (int c = 0; c < nat; c++)
    {
      cdp v = dsdrc + dsoff[c], src = NULL;
      if (c == last)
        src = v;
      else
        {
          cip l = nnlists + (size_t) nat * c;
          for (int s = 0; s < nnsas[c]; s++)
            if (l[s] == nat)
              {
                src = v + 3 * (s + 1);
                break;
              }
        }
      dp e = tb + (size_t) ldt * c - (3 - m3);
      for (int k = 3 - m3; k < 3; k++)
        e[k] = src ? src[k] : 0.0;
    }
}

/* Rows mk..m-1 of brdr from G, diag and dpo, into tb(GBV_LDT (m), nat); xs,
   ys, zs: the coordinates */
static void
gbv_brdr_tail (int nat, cdp xs, cdp ys, cdp zs, cdp G, cdp diag, cdp dpo,
               dp tb)
{
  const int m = 3 * nat, m3 = m & 3, last = nat - 1, ldt = GBV_LDT (m);
  for (int c = 0; c < nat; c++)
    {
      dp e = tb + (size_t) ldt * c - (3 - m3);
      cdp g = G + (size_t) nat * c;
      for (int k = 3 - m3; k < 3; k++)
        {
          cdp X = k == 0 ? xs : (k == 1 ? ys : zs);
          e[k] = GBV_BRDR_E (last, c, X, g, X[c], dpo[c], diag[3 * c + k]);
        }
    }
}

/* dsdr = dsdrt . gam as dgemv with beta 0 (variant v) */
static void
gbv_dsdr_run (int v, int nat, cip nnsas, cip nnlists, cip dsoff, cdp dsdrc,
              cdp gam, dp dsdr)
{
#if K_MULTI
  const int m = 3 * nat, m3 = m & 3, mk = m - m3, inc = 1, ldt = GBV_LDT (m);
  const double one = 1.0, zero = 0.0;
  double *buf = calloc (4 * (size_t) m + (size_t) ldt * nat, sizeof (double));
  if (!buf)
    abort ();
  if (k_level >= 2)
    gbv_dsdr_avx512 (v, nat, nnsas, nnlists, dsoff, dsdrc, gam, dsdr, buf);
  else
    gbv_dsdr_avx2 (v, nat, nnsas, nnlists, dsoff, dsdrc, gam, dsdr, buf);
  if (m3)
    {
      dp tb = buf + 4 * (size_t) m;
      gbv_dsdr_tail (nat, nnsas, nnlists, dsoff, dsdrc, tb);
      dgemv_ ("N", &m3, &nat, &one, tb, &ldt, gam, &inc, &zero, dsdr + mk,
              &inc, 1);
    }
  free (buf);
#else
  (void) v, (void) nat, (void) nnsas, (void) nnlists, (void) dsoff;
  (void) dsdrc, (void) gam, (void) dsdr;
  abort ();
#endif
}

/* grad = grad + brdr . x as dgemv with beta 1 (variant v) */
static void
gbv_brdr_run (int v, int nat, cdp xyz, cdp G, cdp diag, cdp dpo, cdp x,
              dp grad)
{
#if K_MULTI
  const int m = 3 * nat, m3 = m & 3, mk = m - m3, inc = 1, ldt = GBV_LDT (m);
  const double one = 1.0;
  double *w = gb_soa (nat, xyz, 3 * (size_t) nat + (size_t) ldt * nat);
  cdp xs = w, ys = w + nat, zs = w + 2 * nat;
  dp y = w + 3 * nat;
  for (int a = 0; a < nat; a++)
    {
      y[a] = grad[3 * a];
      y[nat + a] = grad[3 * a + 1];
      y[2 * nat + a] = grad[3 * a + 2];
    }
  if (k_level >= 2)
    gbv_brdr_avx512 (v, nat, xs, ys, zs, G, diag, dpo, x, y);
  else
    gbv_brdr_avx2 (v, nat, xs, ys, zs, G, diag, dpo, x, y);
  for (int r = 0; r < mk; r++)
    grad[r] = y[(size_t) nat * (r % 3) + r / 3];
  if (m3)
    {
      dp tb = w + 6 * (size_t) nat;
      gbv_brdr_tail (nat, xs, ys, zs, G, diag, dpo, tb);
      dgemv_ ("N", &m3, &nat, &one, tb, &ldt, x, &inc, &one, grad + mk, &inc,
              1);
    }
  free (w);
#else
  (void) v, (void) nat, (void) xyz, (void) G, (void) diag, (void) dpo;
  (void) x, (void) grad;
  abort ();
#endif
}

/* The comparison with dgemv: random numbers of varied size and sign, a
   share of them zeros of either sign */
static uint64_t
gbt_rnd (uint64_t *s)
{
  *s ^= *s << 13;
  *s ^= *s >> 7;
  *s ^= *s << 17;
  return *s;
}

static double
gbt_val (uint64_t *s, int zpct)
{
  const uint64_t u = gbt_rnd (s);
  if ((int) (u % 100) < zpct)
    return (u >> 8) & 1 ? 0.0 : -0.0;
  return ((double) (u >> 11) / 9007199254740992.0 - 0.5)
         * ldexp (1.0, (int) (gbt_rnd (s) % 40) - 20);
}

/* For nat atoms: bit 0 set if variant 0 gives the numbers of dgemv in both
   products, bit 1 if variant 1 does */
static int
gbv_compare (int nat, uint64_t *s)
{
  const int m = 3 * nat, inc = 1;
  const size_t mm = (size_t) m * nat, nn = (size_t) nat * nat;
  const double one = 1.0, zero = 0.0;
  int *nnsas = malloc ((size_t) nat * sizeof (int));
  int *nnl = malloc (nn * sizeof (int));
  int *dsoff = malloc (((size_t) nat + 1) * sizeof (int));
  double *dense = calloc (mm, sizeof (double)); /* dsdrt, then brdr */
  double *gam = malloc ((size_t) nat * sizeof (double));
  double *y0 = malloc ((size_t) m * sizeof (double));
  double *y1 = malloc ((size_t) m * sizeof (double));
  double *y2 = malloc ((size_t) m * sizeof (double));
  double *xyz = malloc ((size_t) m * sizeof (double));
  double *G = malloc (nn * sizeof (double));
  double *diag = malloc ((size_t) m * sizeof (double));
  double *dpo = malloc ((size_t) nat * sizeof (double));
  if (!nnsas || !nnl || !dsoff || !dense || !gam || !y0 || !y1
      || !y2 || !xyz || !G || !diag || !dpo)
    abort ();
  /* neighbour lists in ascending order, about a third of the atoms */
  dsoff[0] = 0;
  for (int c = 0; c < nat; c++)
    {
      int n = 0;
      for (int b = 0; b < nat; b++)
        if (b != c && gbt_rnd (s) % 3 == 0)
          nnl[(size_t) nat * c + n++] = b + 1;
      nnsas[c] = n;
      dsoff[c + 1] = dsoff[c] + 3 * (n + 1);
    }
  double *dsdrc = malloc ((size_t) dsoff[nat] * sizeof (double));
  if (!dsdrc)
    abort ();
  for (int k = 0; k < dsoff[nat]; k++)
    dsdrc[k] = gbt_val (s, 10);
  for (int c = 0; c < nat; c++)
    {
      gam[c] = gbt_val (s, 10);
      gbv_scatter (c, nat, nnsas, nnl, dsoff, dsdrc, dense + (size_t) m * c,
                   0);
    }
  int ok = 3;
  for (int r = 0; r < m; r++)
    y0[r] = gbt_val (s, 20);
  memcpy (y1, y0, (size_t) m * sizeof (double));
  dgemv_ ("N", &m, &nat, &one, dense, &m, gam, &inc, &zero, y1, &inc, 1);
  for (int v = 0; v < 2; v++)
    {
      memcpy (y2, y0, (size_t) m * sizeof (double));
      gbv_dsdr_run (v, nat, nnsas, nnl, dsoff, dsdrc, gam, y2);
      if (memcmp (y1, y2, (size_t) m * sizeof (double)) != 0)
        ok &= ~(1 << v);
    }
  /* brdr; some coordinates equal */
  for (int r = 0; r < m; r++)
    xyz[r] = gbt_rnd (s) % 8 == 0 ? 0.5 * (double) (r % 3)
                                  : 10.0 * gbt_val (s, 0) * 1048576.0;
  for (size_t k = 0; k < nn; k++)
    G[k] = gbt_val (s, 10);
  for (int c = 0; c < nat; c++)
    {
      G[(size_t) nat * c + c] = 0.0;
      dpo[c] = gbt_val (s, 5);
      gam[c] = gbt_val (s, 10); /* (x) */
    }
  for (int r = 0; r < m; r++)
    diag[r] = gbt_val (s, 10);
  for (int c = 0; c < nat; c++)
    for (int a = 0; a < nat; a++)
      for (int k = 0; k < 3; k++)
        {
          const double Xa = xyz[3 * a + k], Xc = xyz[3 * c + k];
          dense[(size_t) m * c + 3 * a + k]
            = a == c ? diag[3 * c + k]
                     : (0.0 - G[(size_t) nat * c + a] * (Xc - Xa)) * dpo[c];
        }
  for (int r = 0; r < m; r++)
    y0[r] = gbt_val (s, 20);
  memcpy (y1, y0, (size_t) m * sizeof (double));
  dgemv_ ("N", &m, &nat, &one, dense, &m, gam, &inc, &one, y1, &inc, 1);
  for (int v = 0; v < 2; v++)
    {
      memcpy (y2, y0, (size_t) m * sizeof (double));
      gbv_brdr_run (v, nat, xyz, G, diag, dpo, gam, y2);
      if (memcmp (y1, y2, (size_t) m * sizeof (double)) != 0)
        ok &= ~(1 << v);
    }
  free (dsdrc), free (nnsas), free (nnl), free (dsoff), free (dense);
  free (gam), free (y0), free (y1), free (y2), free (xyz);
  free (G), free (diag), free (dpo);
  return ok;
}

/* The largest number of atoms for which OpenBLAS 0.3.34 computes the
   products on one thread (m n at most 460799) */
#define GBV_MAXNAT 391

/* Which variant the linked dgemv computes, for every number of atoms tried
   (all four of nat mod 4, and up to GBV_MAXNAT), or -1 */
static int
gbv_selftest (void)
{
  static const int nats[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                              29, 64, 131, 196, 255, GBV_MAXNAT };
  uint64_t s = 88172645463325252ull;
  int ok = 3;
  for (size_t t = 0; t < sizeof nats / sizeof nats[0] && ok; t++)
    ok &= gbv_compare (nats[t], &s);
  return ok & 1 ? 0 : (ok & 2 ? 1 : -1);
}

/* The smallest number of atoms for which the products are formed without
   the dense arrays: with fewer, the dense arrays stay in the cache of a
   core even with eight runs at once, and dgemv is faster.  */
#define GBV_MINNAT 100

static int gb_var = -2; /* -2: not known yet */

/* 1: update and addGradient can do without the dense arrays (the kernels
   have fused multiply-adds, GBV_MINNAT to GBV_MAXNAT atoms, and the linked
   dgemv computes as one of the variants); 0: they are to use the dense
   arrays and dgemv.  GFNFF_GBDENSE=1 in the environment: always 0;
   GFNFF_GBDENSE=0: from one atom on (for comparisons).  */
int
gfnff_k_gbcompact (int nat)
{
  static int min = -1; /* the smallest number of atoms, or 0: never */
  if (min < 0)
    {
      const char *e = getenv ("GFNFF_GBDENSE");
      min = GBV_MINNAT;
      if (e != NULL && strcmp (e, "1") == 0)
        min = 0;
      else if (e != NULL && strcmp (e, "0") == 0)
        min = 1;
    }
  if (k_level < 1 || min == 0 || nat < min || nat > GBV_MAXNAT)
    return 0;
  int v = __atomic_load_n (&gb_var, __ATOMIC_ACQUIRE);
  if (v == -2)
    {
      v = gbv_selftest ();
      __atomic_store_n (&gb_var, v, __ATOMIC_RELEASE);
    }
  return v >= 0;
}

/* dsdr(3, nat) = dsdrt . gam (the gemv of update) from the compact columns */
void
gfnff_k_dsdr (int nat, cip nnsas, cip nnlists, cip dsoff, cdp dsdrc, cdp gam,
              dp dsdr)
{
  gbv_dsdr_run (gb_var, nat, nnsas, nnlists, dsoff, dsdrc, gam, dsdr);
}

/* grad(3, nat) = grad + brdr . dedbr (the gemv of addGradient) from G, diag
   and dpo; xyz: the coordinates of update */
void
gfnff_k_brgemv (int nat, cdp xyz, cdp G, cdp diag, cdp dpo, cdp dedbr,
                dp grad)
{
  gbv_brdr_run (gb_var, nat, xyz, G, diag, dpo, dedbr, grad);
}

/* The whole of dsdrt from the compact columns */
void
gfnff_k_gbexpand (int nat, cip nnsas, cip nnlists, cip dsoff, cdp dsdrc,
                  dp dsdrt)
{
  const size_t m = 3 * (size_t) nat;
  memset (dsdrt, 0, m * (size_t) nat * sizeof (double));
  for (int c = 0; c < nat; c++)
    gbv_scatter (c, nat, nnsas, nnlists, dsoff, dsdrc, dsdrt + m * c, 0);
}

/* gfnff_k_gbhb from the compact columns.  The dense loop adds
   col(k)*d to every grad(k); where col(k) is +0 (not the atom or one of its
   neighbours) that changes nothing, unless grad(k) is -0 or d is not finite:
   then the dense loop is run (on dsdrt, made whole).  A sum of two numbers
   is never -0 unless both are, so no grad(k) becomes -0 on the way.  */
double
gfnff_k_gbhb_c (int nat, cdp q, cdp hbw, cdp dhbdw, cip nnsas, cip nnlists,
                cip dsoff, cdp dsdrc, dp dsdrt, dp grad)
{
  const size_t m = 3 * (size_t) nat;
  int dense = 0;
  for (size_t k = 0; k < m; k++)
    dense |= grad[k] == 0.0 && signbit (grad[k]);
  for (int i = 0; i < nat; i++)
    {
      double d = dhbdw[i];
      if (fabs (d) <= 0.0)
        continue;
      d = d * q[i] * q[i];
      dense |= !isfinite (d);
    }
  if (dense)
    {
      gfnff_k_gbexpand (nat, nnsas, nnlists, dsoff, dsdrc, dsdrt);
      return K->gbhb (nat, q, hbw, dhbdw, dsdrt, grad);
    }
  double ghb = 0.0;
  for (int i = 0; i < nat; i++)
    ghb = ghb + hbw[i] * (q[i] * q[i]);
  for (int i = 0; i < nat; i++)
    {
      double d = dhbdw[i];
      if (fabs (d) <= 0.0)
        continue;
      d = d * q[i] * q[i];
      cdp v = dsdrc + dsoff[i];
      cip l = nnlists + (size_t) nat * i;
      dp g = grad + 3 * (size_t) i;
      g[0] = g[0] + v[0] * d;
      g[1] = g[1] + v[1] * d;
      g[2] = g[2] + v[2] * d;
      for (int s = 0; s < nnsas[i]; s++)
        {
          g = grad + 3 * (ptrdiff_t) (l[s] - 1);
          g[0] = g[0] + v[3 * s + 3] * d;
          g[1] = g[1] + v[3 * s + 4] * d;
          g[2] = g[2] + v[3 * s + 5] * d;
        }
    }
  return ghb;
}

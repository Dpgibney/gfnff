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
#define SIMD_LOOP_SUM2(v, w) _Pragma (K_STR (omp simd reduction (+ : v, w)))
#elif defined(__GNUC__) && !defined(__clang__)
#define SIMD_LOOP _Pragma ("GCC ivdep")
#define SIMD_LOOP_SUM(v) _Pragma ("GCC ivdep")
#define SIMD_LOOP_SUM2(v, w) _Pragma ("GCC ivdep")
#else
#define SIMD_LOOP
#define SIMD_LOOP_SUM(v)
#define SIMD_LOOP_SUM2(v, w)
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
  static const struct kernels kernels##SFX                                    \
    = { dist_row##SFX, rep_dense##SFX,   rep_list##SFX, es_row##SFX,          \
        eeq_row##SFX,  d3_row##SFX,      d3_dense##SFX, c6_row##SFX,          \
        cn_grad_row##SFX, batm##SFX,     bend##SFX,     tors##SFX,            \
        hb_pairs##SFX };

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

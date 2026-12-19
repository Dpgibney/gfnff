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
 * The linear equations of the EEQ charges, A q = x, with the results of
 * LAPACK and less of its time:
 *
 *   gfnff_sytrf (n, a, lda, ipiv, info, lib)   A = U D U^T  like DSYTRF ('U')
 *   gfnff_sytrs (n, a, lda, ipiv, b, info)     the solution like DSYTRS ('U'),
 *                                              one right-hand side
 *
 * A is symmetric and indefinite (the Coulomb-like block of the atoms and the
 * rows of the charge constraints). GFN-FF sets it up and solves it in every
 * energy call; with DSYTRF and DSYTRS of the library that was a fifth of the
 * time of a call for 200 atoms. Most of that time is not arithmetic. LAPACK
 * reaches the BLAS through thousands of calls on short vectors (a few n for
 * the factorization, 4 n for the solve), each of which checks its arguments
 * and finds its kernel anew, and the kernels handle four numbers per step.
 *
 * Here are the same three algorithms in C, statement for statement: DLASYF
 * (the blocked part of DSYTRF: 64 columns at a time), DSYTF2 (the unblocked
 * part: the last 64 columns, or all of a matrix up to that size) and DSYTRS.
 * The level 1 and 2 BLAS they call are written out in line as vector code.
 * Results must not change, so every element goes through exactly the
 * operations that the library performs on it, in the same order, with the
 * same products merged into fused multiply-adds (fma) and the same sums
 * formed first. These rules were read from OpenBLAS 0.3.x for x86-64 (its
 * kernels in source and as compiled). With alpha = -1 everywhere:
 *
 *   DGEMV 'N', y := y - A x (DLASYF), by row of y:
 *     rows 0 .. (m & ~3) - 1: the columns in groups of four, a0..a3, x0..x3:
 *       S:  t = a1 x1;  t = fma (a0, x0, t);  t = fma (a2, x2, t);
 *           t = fma (a3, x3, t);  y = y - t
 *       H:  u = a0 x0;  v = a1 x1;  u = fma (a2, x2, u);  v = fma (a3, x3, v);
 *           y = y - (v + u)
 *       then the n & 3 columns that are left, one at a time:  y = y - a x
 *     the last m & 3 rows: t = 0, then over all columns in order
 *       S:  t = fma (a, x, t)      H:  t = t + a x
 *       and y = y - t
 *   DAXPY, y := y + c x, as DGER (DSYTRS) and DSYR (DSYTF2) use it:
 *     elements 0 .. (n & ~15) - 1:  y = fma (c, x, y)
 *     the others:  S: the same      H:  y = y + c x
 *   DGEMV 'T' with a single column (DSYTRS: y := y - sum of a_i b_i, i < m):
 *     the first m & ~3 terms: four sums, each over every fourth product,
 *     s0..s3, then y = y - ((s0 + s2) + (s1 + s3)); the last m & 3 terms p, q, r:
 *       one:    y = fma (b_p, -a_p, y)
 *       two:    t = b_q (-a_q);  t = fma (b_p, -a_p, t);  y = y + t
 *       three:  the same and  t = fma (b_r, -a_r, t)  before the addition
 *   DSCAL: one product per element. IDAMAX: the first element of largest
 *   magnitude.
 *
 * "a x" without fma is a product that is rounded before it is added. S are
 * the kernels OpenBLAS uses on CPUs with AVX-512 (SKYLAKEX, COOPERLAKE,
 * SAPPHIRERAPIDS), H those for AVX2 (HASWELL, ZEN). DGEMM, which DLASYF needs
 * once per 64 columns, is called from the library, and so is everything in
 * the situations listed below.
 *
 * Nothing of this is taken on trust at run time. The first call factorizes
 * and solves six test matrices (64 to 146 rows: like the EEQ matrix, with a
 * zero diagonal so that 2-by-2 pivots and interchanges occur, random) with
 * the library and with the code below, in both variants, and only a variant
 * that reproduces the library bit for bit - factor, pivots, info, solution -
 * is used afterwards, separately for the blocked part, the unblocked part
 * and the solve. Otherwise LAPACK is called as before. So with another
 * BLAS, another version with other kernels, or another block size the
 * results stay those of that library; they are just not obtained faster.
 *
 * LAPACK itself is also called
 *   - on other machines than x86-64 with AVX2 and FMA, and with other
 *     compilers than GCC (the code is then not even compiled);
 *   - if the vector code of the library is switched off (GFNFF_KERNELS=base,
 *     see gfnff_kernels.c);
 *   - if the library is not OpenBLAS running with one thread
 *     (openblas_get_num_threads () == 1, asked at every call): with more
 *     threads its DGEMV divides the rows among them and the rule for the
 *     last rows applies to each part;
 *   - by the solve for more than 2048 equations (DGEMV 'T' then forms its sum
 *     in parts);
 *   - for GFNFF_SYTRF=lapack (factorization) and GFNFF_SYTRS=lapack (solve)
 *     in the environment;
 *   - when a number that is not finite turns up where a pivot is chosen, or
 *     a pivot has no finite inverse. What the library does then (IDAMAX with
 *     NaN, DSCAL by infinity) is not reproduced but left to it. The unblocked
 *     part and the solve hand over on their own. The blocked part cannot: it
 *     has changed the matrix by then. gfnff_sytrf then returns 1 instead of
 *     0; a and ipiv hold nothing of use, and the caller has to set up the
 *     matrix again and call with lib != 0, which is DSYTRF and nothing else.
 *
 * gfnff_sytrf_kind () and gfnff_sytrs_kind () tell what is in use: 1 for
 * LAPACK, else 100 L + 10 P + U for the factorization and 100 L + V for the
 * solve, with L = 1 for AVX2 code and 2 for AVX-512 code, and P (blocked
 * part), U (unblocked part), V (solve) = 0 for the library, 1 for the
 * arithmetic S, 2 for H.
 *
 * Time for the EEQ matrix of cyclosporin (197 rows) with OpenBLAS 0.3.34, on
 * a Core i7-11700K (AVX-512 code, S): factorization 122 us with DSYTRF, 56 us
 * here; solve 14.3 and 3.8 us. On a Ryzen 5 4500 (AVX2 code, H): 190 and
 * 113 us, 25.5 and 8.0 us. For matrices of 17 to 64 rows both take 40 to 50%
 * of the time of the library on the first machine. The matrix should lie on
 * a 64 byte boundary with a leading dimension that is a multiple of 8, so
 * that every column starts on one (as GFN-FF passes it; any matrix is
 * handled). DSYTRF alone gains from that as well: 103 us instead of 122.
 *
 * DLASYF, DSYTF2, DSYTRF and DSYTRS are part of LAPACK (version 3.12 was
 * translated). Its license covers lasyf_upper, sytf2_upper, sytrf_upper and
 * sytrs_upper below:
 *
 *   Copyright (c) 1992-2023 The University of Tennessee and The University
 *                           of Tennessee Research Foundation.  All rights
 *                           reserved.
 *   Copyright (c) 2000-2023 The University of California Berkeley. All
 *                           rights reserved.
 *   Copyright (c) 2006-2023 The University of Colorado Denver.  All rights
 *                           reserved.
 *
 *   Redistribution and use in source and binary forms, with or without
 *   modification, are permitted provided that the following conditions are
 *   met:
 *
 *   - Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *
 *   - Redistributions in binary form must reproduce the above copyright
 *     notice, this list of conditions and the following disclaimer listed
 *     in this license in the documentation and/or other materials
 *     provided with the distribution.
 *
 *   - Neither the name of the copyright holders nor the names of its
 *     contributors may be used to endorse or promote products derived from
 *     this software without specific prior written permission.
 *
 *   The copyright holders provide no reassurances that the source code
 *   provided does not infringe any patent, copyright, or any other
 *   intellectual property rights of third parties.  The copyright holders
 *   disclaim any liability to any recipient for claims brought against
 *   recipient by any third party for infringement of that parties
 *   intellectual property rights.
 *
 *   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 *   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 *   OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 *   SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 *   LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 *   DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 *   THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 *   (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 *   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int gfnff_sytrf (int n, double *a, int lda, int *ipiv, int *info, int lib);
void gfnff_sytrs (int n, const double *a, int lda, const int *ipiv, double *b,
		  int *info);
int gfnff_sytrf_kind (void);
int gfnff_sytrs_kind (void);

/* gfnff_kernels.c: 0 = no vector code, 1 = AVX2, 2 = AVX-512 */
int gfnff_kernel_level (void);

/* LAPACK and BLAS (Fortran: the last arguments are the lengths of the strings) */
extern void dsytrf_ (const char *uplo, const int *n, double *a, const int *lda,
		     int *ipiv, double *work, const int *lwork, int *info,
		     size_t);
extern void dsytf2_ (const char *uplo, const int *n, double *a, const int *lda,
		     int *ipiv, int *info, size_t);
extern void dsytrs_ (const char *uplo, const int *n, const int *nrhs,
		     const double *a, const int *lda, const int *ipiv, double *b,
		     const int *ldb, int *info, size_t);
extern void dgemm_ (const char *transa, const char *transb, const int *m,
		    const int *n, const int *k, const double *alpha,
		    const double *a, const int *lda, const double *b,
		    const int *ldb, const double *beta, double *c, const int *ldc,
		    size_t, size_t);

/* DSYTRF as it was called before (gfnff_math_wrapper.f90): the size of the
   work space is asked for, then the factorization follows.  */
static void
lapack_sytrf (int n, double *a, int lda, int *ipiv, int *info)
{
  double query = 0.0;
  int lwork = -1;
  dsytrf_ ("U", &n, a, &lda, ipiv, &query, &lwork, info, 1);
  if (*info != 0)
    return;
  lwork = (int) lround (query);
  double *work = malloc ((size_t) (lwork > 1 ? lwork : 1) * sizeof (double));
  if (work == NULL)
    {
      *info = -1000;
      return;
    }
  dsytrf_ ("U", &n, a, &lda, ipiv, work, &lwork, info, 1);
  free (work);
}

static void
lapack_sytrs (int n, const double *a, int lda, const int *ipiv, double *b,
	      int *info)
{
  const int one = 1, ldb = n > 1 ? n : 1;
  dsytrs_ ("U", &n, &one, a, &lda, ipiv, b, &ldb, info, 1);
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)           \
  && !defined(__INTEL_COMPILER)
#define GFNFF_SYTRF_X86 1
#include <immintrin.h>

/* No product is merged with an addition unless fma is written.  */
#pragma GCC optimize ("fp-contract=off")

/* in the library only if it is OpenBLAS */
extern int openblas_get_num_threads (void) __attribute__ ((weak));

#define NBLK 64 /* columns per block of DSYTRF (ILAENV) */

#define VAR_S 1 /* the arithmetic of the OpenBLAS kernels SKYLAKEX */
#define VAR_H 2 /* ... HASWELL and ZEN */

#define ALWAYS_INLINE static inline __attribute__ ((always_inline))
#define K_AVX2 __attribute__ ((target ("avx2,fma")))
#define K_AVX512 __attribute__ ((target ("avx512f,avx512vl,avx2,fma")))

/* The value has to exist in a register here, so a product that passes
   through cannot be merged with the addition that follows (a second line of
   defence behind the pragma above).  */
#define NO_CONTRACT(v) __asm__ volatile ("" : "+x" (v))

#define FINITE(v) (fabs (v) <= DBL_MAX)

ALWAYS_INLINE double
mul_nc (double a, double b)
{
  double p = a * b;
  NO_CONTRACT (p);
  return p;
}

/* the first nc of four numbers, for the masked loads of AVX2 */
static const long long lane_mask[4][4] = { { 0, 0, 0, 0 },
					   { -1, 0, 0, 0 },
					   { -1, -1, 0, 0 },
					   { -1, -1, -1, 0 } };

/* What differs between the kinds of code.  */

struct panel_ops /* by vector width and by the arithmetic of DGEMV 'N' */
{
  /* yout := yin - A x, A m by n; yout may be yin */
  void (*gemv) (int m, int n, const double *a, size_t lda, const double *x,
		size_t incx, const double *yin, double *yout);
  /* The upper triangle of a diagonal block cb (jb by jb), as jb calls of
     gemv with 1 to jb rows: column c of cb minus (the first c + 1 rows of
     ab, which has nk columns) times (row c of wb).  */
  void (*update) (int jb, int nk, const double *ab, size_t lda,
		  const double *wb, size_t ldw, double *cb);
};

struct col_ops /* by vector width and by the arithmetic of DAXPY */
{
  /* y := y + c x for y on a 64 byte boundary with room up to a multiple of
     16 numbers */
  void (*baxpy) (int n, double c, const double *x, double *y);
  /* DSYR and DSCAL of DSYTF2: the upper triangle of a (m by m) minus
     r1 x x^T, column by column, then x := r1 x */
  void (*syr) (int m, double r1, double *x, double *a, size_t lda);
};

struct lvl_ops /* by vector width */
{
  /* Number (from 1) of the first element of largest magnitude, n >= 1, and
     that magnitude; xmax is not finite if an element is not.  */
  int (*idamax) (int n, const double *x, double *xmax);
  /* y := r x; y may be x */
  void (*scal) (int n, double r, const double *x, double *y);
};

/* ------------------------------------------------------------------------- */
/* DGEMV 'N': the rows it handles one by one (the last m mod 4).  Each is a
   sum over all columns in order, then one subtraction.  */

/* jn more columns of these sums: t[i] for row i of a, i < m3 */

K_AVX2 static void
chain_s (int m3, int jn, const double *a, size_t lda, const double *x,
	 size_t incx, double *t)
{
  if (m3 == 1)
    {
      double t0 = t[0];
      for (int j = 0; j < jn; j++, a += lda, x += incx)
	t0 = __builtin_fma (a[0], x[0], t0);
      t[0] = t0;
    }
  else if (m3 == 2)
    {
      double t0 = t[0], t1 = t[1];
      for (int j = 0; j < jn; j++, a += lda, x += incx)
	{
	  const double xj = x[0];
	  t0 = __builtin_fma (a[0], xj, t0);
	  t1 = __builtin_fma (a[1], xj, t1);
	}
      t[0] = t0;
      t[1] = t1;
    }
  else
    {
      double t0 = t[0], t1 = t[1], t2 = t[2];
      for (int j = 0; j < jn; j++, a += lda, x += incx)
	{
	  const double xj = x[0];
	  t0 = __builtin_fma (a[0], xj, t0);
	  t1 = __builtin_fma (a[1], xj, t1);
	  t2 = __builtin_fma (a[2], xj, t2);
	}
      t[0] = t0;
      t[1] = t1;
      t[2] = t2;
    }
}

K_AVX2 static void
chain_h (int m3, int jn, const double *a, size_t lda, const double *x,
	 size_t incx, double *t)
{
  double t0 = t[0], t1 = t[1], t2 = t[2];
  if (m3 == 1)
    for (int j = 0; j < jn; j++, a += lda, x += incx)
      t0 = t0 + mul_nc (a[0], x[0]);
  else if (m3 == 2)
    for (int j = 0; j < jn; j++, a += lda, x += incx)
      {
	const double xj = x[0];
	const double p0 = mul_nc (a[0], xj), p1 = mul_nc (a[1], xj);
	t0 = t0 + p0;
	t1 = t1 + p1;
      }
  else
    for (int j = 0; j < jn; j++, a += lda, x += incx)
      {
	const double xj = x[0];
	const double p0 = mul_nc (a[0], xj), p1 = mul_nc (a[1], xj),
		     p2 = mul_nc (a[2], xj);
	t0 = t0 + p0;
	t1 = t1 + p1;
	t2 = t2 + p2;
      }
  t[0] = t0;
  t[1] = t1;
  t[2] = t2;
}

/* The same sums for the columns of a diagonal block (update in struct
   panel_ops).  Column c has c mod 4 + 1 rows of this kind unless c mod 4 is
   3: the rows q to c with q = c - c mod 4.  Four numbers at a time are the
   sums of one row for the columns q to q + 3.  */

K_AVX2 ALWAYS_INLINE __m256d
dstep (const int var, __m256d s, const double *a, __m256d x)
{
  const __m256d av = _mm256_broadcast_sd (a);
  if (var == VAR_S)
    return _mm256_fmadd_pd (av, x, s);
  __m256d p = _mm256_mul_pd (av, x);
  NO_CONTRACT (p);
  return _mm256_add_pd (s, p);
}

/* nc columns from q on: the sums are taken off the block */
K_AVX2 ALWAYS_INLINE void
dstore (int q, int nc, __m256d s0, __m256d s1, __m256d s2, double *cb,
	size_t lda)
{
  double v[3][4];
  _mm256_storeu_pd (v[0], s0);
  _mm256_storeu_pd (v[1], s1);
  _mm256_storeu_pd (v[2], s2);
  for (int l = 0; l < nc; l++)
    for (int i = 0; i <= l; i++)
      cb[(size_t) (q + i) + (size_t) (q + l) * lda] -= v[i][l];
}

K_AVX2 ALWAYS_INLINE void
diag_chains (const int var, int jb, int nk, const double *ab, size_t lda,
	     const double *wb, size_t ldw, double *cb)
{
  const __m256i m3 = _mm256_loadu_si256 ((const __m256i *) lane_mask[3]);
  int q = 0;
  /* two groups of three columns side by side */
  for (; q + 7 <= jb; q += 8)
    {
      __m256d s00 = _mm256_setzero_pd (), s01 = s00, s02 = s00, s10 = s00,
	      s11 = s00, s12 = s00;
      const double *ap = ab + q, *wp = wb + q;
      for (int j = 0; j < nk; j++, ap += lda, wp += ldw)
	{
	  const __m256d x0 = _mm256_maskload_pd (wp, m3);
	  const __m256d x1 = _mm256_maskload_pd (wp + 4, m3);
	  s00 = dstep (var, s00, ap, x0);
	  s01 = dstep (var, s01, ap + 1, x0);
	  s02 = dstep (var, s02, ap + 2, x0);
	  s10 = dstep (var, s10, ap + 4, x1);
	  s11 = dstep (var, s11, ap + 5, x1);
	  s12 = dstep (var, s12, ap + 6, x1);
	}
      dstore (q, 3, s00, s01, s02, cb, lda);
      dstore (q + 4, 3, s10, s11, s12, cb, lda);
    }
  /* what is left: one group of up to three columns at a time, and only the
     rows that belong to the block */
  for (; q < jb; q += 4)
    {
      const int nc = jb - q < 3 ? jb - q : 3;
      const __m256i mk = _mm256_loadu_si256 ((const __m256i *) lane_mask[nc]);
      __m256d s0 = _mm256_setzero_pd (), s1 = s0, s2 = s0;
      const double *ap = ab + q, *wp = wb + q;
      for (int j = 0; j < nk; j++, ap += lda, wp += ldw)
	{
	  const __m256d x0 = _mm256_maskload_pd (wp, mk);
	  s0 = dstep (var, s0, ap, x0);
	  if (nc > 1)
	    s1 = dstep (var, s1, ap + 1, x0);
	  if (nc > 2)
	    s2 = dstep (var, s2, ap + 2, x0);
	}
      dstore (q, nc, s0, s1, s2, cb, lda);
    }
}

K_AVX2 static void
diag_chains_s (int jb, int nk, const double *ab, size_t lda, const double *wb,
	       size_t ldw, double *cb)
{
  diag_chains (VAR_S, jb, nk, ab, lda, wb, ldw, cb);
}

K_AVX2 static void
diag_chains_h (int jb, int nk, const double *ab, size_t lda, const double *wb,
	       size_t ldw, double *cb)
{
  diag_chains (VAR_H, jb, nk, ab, lda, wb, ldw, cb);
}

/* ------------------------------------------------------------------------- */
/* DGEMV 'N', the other rows, with AVX2: R vectors of four rows; the columns
   in groups of four, then one by one.  */

K_AVX2 ALWAYS_INLINE void
rows256 (const int var, const int R, int n1, int n2, const double *a,
	 size_t lda, const double *x, size_t incx, const double *yin,
	 double *yout)
{
  /* the sums are single variables: an array of them would live in memory */
  __m256d y0 = _mm256_setzero_pd (), y1 = y0, y2 = y0, y3 = y0;
#define ALL4(X) X (0) X (1) X (2) X (3)
#define INIT(r)                                                                \
  if (r < R)                                                                   \
    y##r = _mm256_loadu_pd (yin + 4 * r);
  ALL4 (INIT)
#undef INIT
  const double *a0 = a;
  for (int g = 0; g < n1; g++, a0 += 4 * lda, x += 4 * incx)
    {
      const double *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
      const __m256d x0 = _mm256_broadcast_sd (x),
		    x1 = _mm256_broadcast_sd (x + incx);
      const __m256d x2 = _mm256_broadcast_sd (x + 2 * incx),
		    x3 = _mm256_broadcast_sd (x + 3 * incx);
#define GROUP(r)                                                               \
  if (r < R)                                                                   \
    {                                                                          \
      __m256d t;                                                               \
      if (var == VAR_S)                                                        \
	{                                                                      \
	  t = _mm256_mul_pd (_mm256_loadu_pd (a1 + 4 * r), x1);                \
	  t = _mm256_fmadd_pd (_mm256_loadu_pd (a0 + 4 * r), x0, t);           \
	  t = _mm256_fmadd_pd (_mm256_loadu_pd (a2 + 4 * r), x2, t);           \
	  t = _mm256_fmadd_pd (_mm256_loadu_pd (a3 + 4 * r), x3, t);           \
	}                                                                      \
      else                                                                     \
	{                                                                      \
	  __m256d t4 = _mm256_mul_pd (_mm256_loadu_pd (a0 + 4 * r), x0);       \
	  __m256d t5 = _mm256_mul_pd (_mm256_loadu_pd (a1 + 4 * r), x1);       \
	  t4 = _mm256_fmadd_pd (_mm256_loadu_pd (a2 + 4 * r), x2, t4);         \
	  t5 = _mm256_fmadd_pd (_mm256_loadu_pd (a3 + 4 * r), x3, t5);         \
	  t = _mm256_add_pd (t5, t4);                                          \
	}                                                                      \
      y##r = _mm256_sub_pd (y##r, t);                                          \
    }
      ALL4 (GROUP)
#undef GROUP
    }
  for (int j = 0; j < n2; j++, a0 += lda, x += incx)
    {
      const __m256d xv = _mm256_broadcast_sd (x);
#define SINGLE(r)                                                              \
  if (r < R)                                                                   \
    {                                                                          \
      __m256d p = _mm256_mul_pd (_mm256_loadu_pd (a0 + 4 * r), xv);            \
      NO_CONTRACT (p);                                                         \
      y##r = _mm256_sub_pd (y##r, p);                                          \
    }
      ALL4 (SINGLE)
#undef SINGLE
    }
#define STORE(r)                                                               \
  if (r < R)                                                                   \
    _mm256_storeu_pd (yout + 4 * r, y##r);
  ALL4 (STORE)
#undef STORE
#undef ALL4
}

#define ROWS256(V, R)                                                          \
  K_AVX2 static __attribute__ ((noinline)) void rows256_##V##_##R (            \
    int n1, int n2, const double *a, size_t lda, const double *x, size_t incx, \
    const double *yin, double *yout)                                           \
  {                                                                            \
    rows256 (V, R, n1, n2, a, lda, x, incx, yin, yout);                        \
  }
ROWS256 (1, 1) ROWS256 (1, 2) ROWS256 (1, 3) ROWS256 (1, 4)
ROWS256 (2, 1) ROWS256 (2, 2) ROWS256 (2, 3) ROWS256 (2, 4)

typedef void (*rows256_fn) (int, int, const double *, size_t, const double *,
			    size_t, const double *, double *);
static const rows256_fn rows256_tab[2][4] = {
  { rows256_1_1, rows256_1_2, rows256_1_3, rows256_1_4 },
  { rows256_2_1, rows256_2_2, rows256_2_3, rows256_2_4 }
};

K_AVX2 ALWAYS_INLINE void
gemv256 (const int var, int m, int n, const double *a, size_t lda,
	 const double *x, size_t incx, const double *yin, double *yout)
{
  const int mv = m & ~3, m3 = m & 3, n1 = n >> 2, n2 = n & 3;
  const rows256_fn *tab = rows256_tab[var - 1];
  /* The sums of the last m3 rows are chains of n operations each.  They are
     advanced in pieces before the calls of the row kernel, which then runs
     while a piece is still under way.  */
  double t[3] = { 0.0, 0.0, 0.0 };
  const double *ar = a + mv, *xr = x;
  const int nch = (mv + 15) >> 4;
  const int piece = nch ? (n + nch - 1) / nch : n;
  int jdone = 0;
  for (int i = 0; i < mv; i += 16)
    {
      if (m3 && jdone < n)
	{
	  const int jn = n - jdone < piece ? n - jdone : piece;
	  if (var == VAR_S)
	    chain_s (m3, jn, ar, lda, xr, incx, t);
	  else
	    chain_h (m3, jn, ar, lda, xr, incx, t);
	  ar += (size_t) jn * lda, xr += (size_t) jn * incx, jdone += jn;
	}
      const int rest = mv - i;
      tab[rest >= 16 ? 3 : (rest >> 2) - 1](n1, n2, a + i, lda, x, incx,
					     yin + i, yout + i);
    }
  if (m3)
    {
      if (jdone < n)
	{
	  if (var == VAR_S)
	    chain_s (m3, n - jdone, ar, lda, xr, incx, t);
	  else
	    chain_h (m3, n - jdone, ar, lda, xr, incx, t);
	}
      for (int i = 0; i < m3; i++)
	yout[mv + i] = yin[mv + i] - t[i];
    }
}

K_AVX2 ALWAYS_INLINE void
update256 (const int var, int jb, int nk, const double *ab, size_t lda,
	   const double *wb, size_t ldw, double *cb)
{
  const int n1 = nk >> 2, n2 = nk & 3;
  const rows256_fn *tab = rows256_tab[var - 1];
  if (var == VAR_S)
    diag_chains_s (jb, nk, ab, lda, wb, ldw, cb);
  else
    diag_chains_h (jb, nk, ab, lda, wb, ldw, cb);
  for (int c = 3; c < jb; c++)
    {
      const int mv = (c + 1) & ~3;
      double *y = cb + (size_t) c * lda;
      for (int i = 0; i < mv; i += 16)
	{
	  const int rest = mv - i;
	  tab[rest >= 16 ? 3 : (rest >> 2) - 1](n1, n2, ab + i, lda, wb + c,
						 ldw, y + i, y + i);
	}
    }
}

K_AVX2 static void
gemv256_s (int m, int n, const double *a, size_t lda, const double *x,
	   size_t incx, const double *yin, double *yout)
{
  gemv256 (VAR_S, m, n, a, lda, x, incx, yin, yout);
}

K_AVX2 static void
gemv256_h (int m, int n, const double *a, size_t lda, const double *x,
	   size_t incx, const double *yin, double *yout)
{
  gemv256 (VAR_H, m, n, a, lda, x, incx, yin, yout);
}

K_AVX2 static void
update256_s (int jb, int nk, const double *ab, size_t lda, const double *wb,
	     size_t ldw, double *cb)
{
  update256 (VAR_S, jb, nk, ab, lda, wb, ldw, cb);
}

K_AVX2 static void
update256_h (int jb, int nk, const double *ab, size_t lda, const double *wb,
	     size_t ldw, double *cb)
{
  update256 (VAR_H, jb, nk, ab, lda, wb, ldw, cb);
}

/* ------------------------------------------------------------------------- */
/* The same with AVX-512: R vectors of eight rows, of which the last one may
   hold four rows only.  */

K_AVX512 ALWAYS_INLINE void
rows512 (const int var, const int R, __mmask8 mlast, int n1, int n2,
	 const double *a, size_t lda, const double *x, size_t incx,
	 const double *yin, double *yout)
{
  __m512d y0 = _mm512_setzero_pd (), y1 = y0, y2 = y0, y3 = y0, y4 = y0,
	  y5 = y0, y6 = y0, y7 = y0;
#define ALL8(X) X (0) X (1) X (2) X (3) X (4) X (5) X (6) X (7)
#define LD(r, p)                                                               \
  (r < R - 1 ? _mm512_loadu_pd ((p) + 8 * r)                                   \
	     : _mm512_maskz_loadu_pd (mlast, (p) + 8 * r))
#define INIT(r)                                                                \
  if (r < R)                                                                   \
    y##r = LD (r, yin);
  ALL8 (INIT)
#undef INIT
  const double *a0 = a;
  for (int g = 0; g < n1; g++, a0 += 4 * lda, x += 4 * incx)
    {
      const double *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
      const __m512d x0 = _mm512_set1_pd (x[0]), x1 = _mm512_set1_pd (x[incx]);
      const __m512d x2 = _mm512_set1_pd (x[2 * incx]),
		    x3 = _mm512_set1_pd (x[3 * incx]);
#define GROUP(r)                                                               \
  if (r < R)                                                                   \
    {                                                                          \
      __m512d t;                                                               \
      if (var == VAR_S)                                                        \
	{                                                                      \
	  t = _mm512_mul_pd (LD (r, a1), x1);                                  \
	  t = _mm512_fmadd_pd (LD (r, a0), x0, t);                             \
	  t = _mm512_fmadd_pd (LD (r, a2), x2, t);                             \
	  t = _mm512_fmadd_pd (LD (r, a3), x3, t);                             \
	}                                                                      \
      else                                                                     \
	{                                                                      \
	  __m512d t4 = _mm512_mul_pd (LD (r, a0), x0);                         \
	  __m512d t5 = _mm512_mul_pd (LD (r, a1), x1);                         \
	  t4 = _mm512_fmadd_pd (LD (r, a2), x2, t4);                           \
	  t5 = _mm512_fmadd_pd (LD (r, a3), x3, t5);                           \
	  t = _mm512_add_pd (t5, t4);                                          \
	}                                                                      \
      y##r = _mm512_sub_pd (y##r, t);                                          \
    }
      ALL8 (GROUP)
#undef GROUP
    }
  for (int j = 0; j < n2; j++, a0 += lda, x += incx)
    {
      const __m512d xv = _mm512_set1_pd (x[0]);
#define SINGLE(r)                                                              \
  if (r < R)                                                                   \
    {                                                                          \
      __m512d p = _mm512_mul_pd (LD (r, a0), xv);                              \
      NO_CONTRACT (p);                                                         \
      y##r = _mm512_sub_pd (y##r, p);                                          \
    }
      ALL8 (SINGLE)
#undef SINGLE
    }
#define STORE(r)                                                               \
  if (r < R - 1)                                                               \
    _mm512_storeu_pd (yout + 8 * r, y##r);                                     \
  else if (r == R - 1)                                                         \
    _mm512_mask_storeu_pd (yout + 8 * r, mlast, y##r);
  ALL8 (STORE)
#undef STORE
#undef LD
#undef ALL8
}

typedef void (*rows512_fn) (__mmask8, int, int, const double *, size_t,
			    const double *, size_t, const double *, double *);
#define ROWS512(V, R)                                                          \
  K_AVX512 static __attribute__ ((noinline)) void rows512_##V##_##R (          \
    __mmask8 mlast, int n1, int n2, const double *a, size_t lda,               \
    const double *x, size_t incx, const double *yin, double *yout)             \
  {                                                                            \
    rows512 (V, R, mlast, n1, n2, a, lda, x, incx, yin, yout);                 \
  }
ROWS512 (1, 1) ROWS512 (1, 2) ROWS512 (1, 3) ROWS512 (1, 4)
ROWS512 (1, 5) ROWS512 (1, 6) ROWS512 (1, 7) ROWS512 (1, 8)
ROWS512 (2, 1) ROWS512 (2, 2) ROWS512 (2, 3) ROWS512 (2, 4)
ROWS512 (2, 5) ROWS512 (2, 6) ROWS512 (2, 7) ROWS512 (2, 8)

static const rows512_fn rows512_tab[2][8] = {
  { rows512_1_1, rows512_1_2, rows512_1_3, rows512_1_4, rows512_1_5,
    rows512_1_6, rows512_1_7, rows512_1_8 },
  { rows512_2_1, rows512_2_2, rows512_2_3, rows512_2_4, rows512_2_5,
    rows512_2_6, rows512_2_7, rows512_2_8 }
};

K_AVX512 ALWAYS_INLINE void
gemv512 (const int var, int m, int n, const double *a, size_t lda,
	 const double *x, size_t incx, const double *yin, double *yout)
{
  const int mv = m & ~3, m3 = m & 3, n1 = n >> 2, n2 = n & 3;
  const rows512_fn *tab = rows512_tab[var - 1];
  double t[3] = { 0.0, 0.0, 0.0 };
  const double *ar = a + mv, *xr = x;
  const int nch = (mv + 63) >> 6;
  const int piece = nch ? (n + nch - 1) / nch : n;
  int jdone = 0;
  for (int i = 0; i < mv; i += 64)
    {
      if (m3 && jdone < n)
	{
	  const int jn = n - jdone < piece ? n - jdone : piece;
	  if (var == VAR_S)
	    chain_s (m3, jn, ar, lda, xr, incx, t);
	  else
	    chain_h (m3, jn, ar, lda, xr, incx, t);
	  ar += (size_t) jn * lda, xr += (size_t) jn * incx, jdone += jn;
	}
      const int rest = mv - i;
      if (rest >= 64)
	tab[7](0xff, n1, n2, a + i, lda, x, incx, yin + i, yout + i);
      else
	tab[((rest + 7) >> 3) - 1]((rest & 4) ? 0x0f : 0xff, n1, n2, a + i,
				   lda, x, incx, yin + i, yout + i);
    }
  if (m3)
    {
      if (jdone < n)
	{
	  if (var == VAR_S)
	    chain_s (m3, n - jdone, ar, lda, xr, incx, t);
	  else
	    chain_h (m3, n - jdone, ar, lda, xr, incx, t);
	}
      for (int i = 0; i < m3; i++)
	yout[mv + i] = yin[mv + i] - t[i];
    }
}

K_AVX512 ALWAYS_INLINE void
update512 (const int var, int jb, int nk, const double *ab, size_t lda,
	   const double *wb, size_t ldw, double *cb)
{
  const int n1 = nk >> 2, n2 = nk & 3;
  const rows512_fn *tab = rows512_tab[var - 1];
  if (var == VAR_S)
    diag_chains_s (jb, nk, ab, lda, wb, ldw, cb);
  else
    diag_chains_h (jb, nk, ab, lda, wb, ldw, cb);
  for (int c = 3; c < jb; c++)
    {
      const int mv = (c + 1) & ~3;
      double *y = cb + (size_t) c * lda;
      for (int i = 0; i < mv; i += 64)
	{
	  const int rest = mv - i;
	  if (rest >= 64)
	    tab[7](0xff, n1, n2, ab + i, lda, wb + c, ldw, y + i, y + i);
	  else
	    tab[((rest + 7) >> 3) - 1]((rest & 4) ? 0x0f : 0xff, n1, n2,
				       ab + i, lda, wb + c, ldw, y + i, y + i);
	}
    }
}

K_AVX512 static void
gemv512_s (int m, int n, const double *a, size_t lda, const double *x,
	   size_t incx, const double *yin, double *yout)
{
  gemv512 (VAR_S, m, n, a, lda, x, incx, yin, yout);
}

K_AVX512 static void
gemv512_h (int m, int n, const double *a, size_t lda, const double *x,
	   size_t incx, const double *yin, double *yout)
{
  gemv512 (VAR_H, m, n, a, lda, x, incx, yin, yout);
}

K_AVX512 static void
update512_s (int jb, int nk, const double *ab, size_t lda, const double *wb,
	     size_t ldw, double *cb)
{
  update512 (VAR_S, jb, nk, ab, lda, wb, ldw, cb);
}

K_AVX512 static void
update512_h (int jb, int nk, const double *ab, size_t lda, const double *wb,
	     size_t ldw, double *cb)
{
  update512 (VAR_H, jb, nk, ab, lda, wb, ldw, cb);
}

/* ------------------------------------------------------------------------- */
/* IDAMAX and DSCAL */

K_AVX2 static int
idamax256 (int n, const double *x, double *xmax)
{
  const __m256d absmask
    = _mm256_castsi256_pd (_mm256_set1_epi64x (0x7fffffffffffffffLL));
  const __m256d zero = _mm256_setzero_pd ();
  /* nf stays zero as long as every element is finite: 0 times infinity or
     NaN is NaN, and that does not go away */
  __m256d vm = zero, nf = zero;
  int i = 0;
  for (; i + 4 <= n; i += 4)
    {
      const __m256d v = _mm256_and_pd (_mm256_loadu_pd (x + i), absmask);
      vm = _mm256_max_pd (vm, v);
      nf = _mm256_fmadd_pd (v, zero, nf);
    }
  if (i < n)
    {
      const __m256i mk
	= _mm256_loadu_si256 ((const __m256i *) lane_mask[n - i]);
      const __m256d v = _mm256_and_pd (_mm256_maskload_pd (x + i, mk), absmask);
      vm = _mm256_max_pd (vm, v);
      nf = _mm256_fmadd_pd (v, zero, nf);
    }
  if (_mm256_movemask_pd (_mm256_cmp_pd (nf, nf, _CMP_UNORD_Q)))
    {
      *xmax = INFINITY;
      return 1;
    }
  __m128d m2 = _mm_max_pd (_mm256_castpd256_pd128 (vm),
			   _mm256_extractf128_pd (vm, 1));
  m2 = _mm_max_sd (m2, _mm_unpackhi_pd (m2, m2));
  const double smax = _mm_cvtsd_f64 (m2);
  *xmax = smax;
  const __m256d vs = _mm256_set1_pd (smax);
  for (i = 0; i + 4 <= n; i += 4)
    {
      const __m256d v = _mm256_and_pd (_mm256_loadu_pd (x + i), absmask);
      const int k = _mm256_movemask_pd (_mm256_cmp_pd (v, vs, _CMP_EQ_OQ));
      if (k)
	return i + __builtin_ctz (k) + 1;
    }
  for (; i < n; i++)
    if (fabs (x[i]) == smax)
      return i + 1;
  return 1;
}

/* The magnitudes are compared as integers: for numbers without sign that
   is the same order, with infinity and NaN above every finite number.  */
K_AVX512 static int
idamax512 (int n, const double *x, double *xmax)
{
  const __m512i absmask = _mm512_set1_epi64 (0x7fffffffffffffffLL);
  uint64_t mb;
  if (n <= 8)
    {
      const __mmask8 mk = (__mmask8) ((1u << n) - 1);
      const __m512i v
	= _mm512_and_si512 (_mm512_maskz_loadu_epi64 (mk, x), absmask);
      mb = _mm512_reduce_max_epu64 (v);
      memcpy (xmax, &mb, sizeof mb);
      if (mb >= 0x7ff0000000000000ull)
	return 1;
      return __builtin_ctz (_mm512_cmpeq_epi64_mask (v, _mm512_set1_epi64 (
							  (long long) mb))) + 1;
    }
  __m512i vm = _mm512_setzero_si512 ();
  int i = 0;
  for (; i + 8 <= n; i += 8)
    vm = _mm512_max_epu64 (
      vm, _mm512_and_si512 (_mm512_loadu_si512 ((const void *) (x + i)),
			    absmask));
  const __mmask8 mk = (__mmask8) ((1u << (n - i)) - 1); /* 0 if none is left */
  vm = _mm512_max_epu64 (
    vm, _mm512_and_si512 (_mm512_maskz_loadu_epi64 (mk, x + i), absmask));
  mb = _mm512_reduce_max_epu64 (vm);
  memcpy (xmax, &mb, sizeof mb);
  if (mb >= 0x7ff0000000000000ull)
    return 1;
  const __m512i vs = _mm512_set1_epi64 ((long long) mb);
  for (i = 0; i + 8 <= n; i += 8)
    {
      const __mmask8 k = _mm512_cmpeq_epi64_mask (
	_mm512_and_si512 (_mm512_loadu_si512 ((const void *) (x + i)), absmask),
	vs);
      if (k)
	return i + __builtin_ctz (k) + 1;
    }
  const __mmask8 k = _mm512_mask_cmpeq_epi64_mask (
    mk, _mm512_and_si512 (_mm512_maskz_loadu_epi64 (mk, x + i), absmask), vs);
  return k ? i + __builtin_ctz (k) + 1 : 1;
}

/* the same for elements incx apart (a row of the matrix) */
static int
idamax_strided (int n, const double *x, size_t incx, double *xmax)
{
  double smax = fabs (x[0]);
  int imax = 1, finite = FINITE (smax);
  for (int i = 1; i < n; i++)
    {
      const double v = fabs (x[(size_t) i * incx]);
      finite &= FINITE (v);
      if (v > smax)
	{
	  smax = v;
	  imax = i + 1;
	}
    }
  *xmax = finite ? smax : INFINITY;
  return imax;
}

K_AVX2 static void
scal256 (int n, double r, const double *x, double *y)
{
  const __m256d rv = _mm256_set1_pd (r);
  int i = 0;
  for (; i + 4 <= n; i += 4)
    _mm256_storeu_pd (y + i, _mm256_mul_pd (rv, _mm256_loadu_pd (x + i)));
  for (; i < n; i++)
    y[i] = r * x[i];
}

K_AVX512 static void
scal512 (int n, double r, const double *x, double *y)
{
  const __m512d rv = _mm512_set1_pd (r);
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm512_storeu_pd (y + i, _mm512_mul_pd (rv, _mm512_loadu_pd (x + i)));
  if (i < n)
    {
      const __mmask8 mk = (__mmask8) ((1u << (n - i)) - 1);
      _mm512_mask_storeu_pd (
	y + i, mk, _mm512_mul_pd (rv, _mm512_maskz_loadu_pd (mk, x + i)));
    }
}

/* ------------------------------------------------------------------------- */
/* DAXPY and what DSYTF2 does with it */

K_AVX2 ALWAYS_INLINE void
axpy256 (const int var, int n, double c, const double *x, double *y)
{
  const __m256d cv = _mm256_set1_pd (c);
  const int nf = var == VAR_S ? n : (n & ~15);
  int i = 0;
  for (; i + 4 <= nf; i += 4)
    _mm256_storeu_pd (y + i, _mm256_fmadd_pd (cv, _mm256_loadu_pd (x + i),
					      _mm256_loadu_pd (y + i)));
  if (var == VAR_S)
    for (; i < n; i++)
      y[i] = __builtin_fma (c, x[i], y[i]);
  else
    {
      for (; i + 4 <= n; i += 4)
	{
	  __m256d p = _mm256_mul_pd (cv, _mm256_loadu_pd (x + i));
	  NO_CONTRACT (p);
	  _mm256_storeu_pd (y + i, _mm256_add_pd (_mm256_loadu_pd (y + i), p));
	}
      for (; i < n; i++)
	y[i] = y[i] + mul_nc (c, x[i]);
    }
}

K_AVX512 ALWAYS_INLINE void
axpy512 (const int var, int n, double c, const double *x, double *y)
{
  const __m512d cv = _mm512_set1_pd (c);
  const int nf = var == VAR_S ? n : (n & ~15);
  int i = 0;
  for (; i + 8 <= nf; i += 8)
    _mm512_storeu_pd (y + i, _mm512_fmadd_pd (cv, _mm512_loadu_pd (x + i),
					      _mm512_loadu_pd (y + i)));
  if (var == VAR_S)
    {
      if (i < n)
	{
	  const __mmask8 mk = (__mmask8) ((1u << (n - i)) - 1);
	  const __m512d yv
	    = _mm512_fmadd_pd (cv, _mm512_maskz_loadu_pd (mk, x + i),
			       _mm512_maskz_loadu_pd (mk, y + i));
	  _mm512_mask_storeu_pd (y + i, mk, yv);
	}
    }
  else
    for (; i < n; i += 8)
      {
	const int rest = n - i;
	const __mmask8 mk = rest >= 8 ? 0xff : (__mmask8) ((1u << rest) - 1);
	__m512d p = _mm512_mul_pd (cv, _mm512_maskz_loadu_pd (mk, x + i));
	NO_CONTRACT (p);
	_mm512_mask_storeu_pd (
	  y + i, mk, _mm512_add_pd (_mm512_maskz_loadu_pd (mk, y + i), p));
      }
}

/* The same for y on a 64 byte boundary with room up to a multiple of 16
   numbers, as the solve uses it: it reads each number of y back right after
   it is written, and a load does not have to wait only if what it reads was
   stored whole.  So whole vectors are stored here (no masked stores, no
   stores of single numbers); the numbers of y from n on are stored as they
   were.  x is not read past its n numbers.  */

K_AVX2 ALWAYS_INLINE void
baxpy256 (const int var, int n, double c, const double *x, double *y)
{
  const __m256d cv = _mm256_set1_pd (c);
  const int nf = var == VAR_S ? (n & ~3) : (n & ~15);
  int i = 0;
  for (; i < nf; i += 4)
    _mm256_store_pd (y + i, _mm256_fmadd_pd (cv, _mm256_loadu_pd (x + i),
					      _mm256_load_pd (y + i)));
  for (; i < n; i += 4)
    {
      const int rest = n - i;
      const __m256d yv = _mm256_load_pd (y + i);
      __m256d xv, r;
      if (rest >= 4)
	xv = _mm256_loadu_pd (x + i);
      else
	xv = _mm256_maskload_pd (
	  x + i, _mm256_loadu_si256 ((const __m256i *) lane_mask[rest]));
      if (var == VAR_S)
	r = _mm256_fmadd_pd (cv, xv, yv);
      else
	{
	  __m256d p = _mm256_mul_pd (cv, xv);
	  NO_CONTRACT (p);
	  r = _mm256_add_pd (yv, p);
	}
      if (rest < 4)
	r = _mm256_blendv_pd (
	  yv, r,
	  _mm256_castsi256_pd (
	    _mm256_loadu_si256 ((const __m256i *) lane_mask[rest])));
      _mm256_store_pd (y + i, r);
    }
}

K_AVX512 ALWAYS_INLINE void
baxpy512 (const int var, int n, double c, const double *x, double *y)
{
  const __m512d cv = _mm512_set1_pd (c);
  const int nf = var == VAR_S ? (n & ~7) : (n & ~15);
  int i = 0;
  for (; i < nf; i += 8)
    _mm512_store_pd (y + i, _mm512_fmadd_pd (cv, _mm512_loadu_pd (x + i),
					      _mm512_load_pd (y + i)));
  for (; i < n; i += 8)
    {
      const int rest = n - i;
      const __mmask8 mk = rest >= 8 ? 0xff : (__mmask8) ((1u << rest) - 1);
      const __m512d xv = _mm512_maskz_loadu_pd (mk, x + i);
      const __m512d yv = _mm512_load_pd (y + i);
      __m512d r;
      if (var == VAR_S)
	r = _mm512_mask3_fmadd_pd (cv, xv, yv, mk);
      else
	{
	  __m512d p = _mm512_mul_pd (cv, xv);
	  NO_CONTRACT (p);
	  r = _mm512_mask_add_pd (yv, mk, yv, p);
	}
      _mm512_store_pd (y + i, r);
    }
}

/* DSYR (U, m, -r1, x, 1, a, lda) is a DAXPY per column, i + 1 elements for
   column i, which is left out if x[i] is zero; then DSCAL (m, r1, x, 1).  */

K_AVX2 ALWAYS_INLINE void
syr256 (const int var, int m, double r1, double *x, double *a, size_t lda)
{
  const double alpha = -r1;
  for (int i = 0; i < m; i++, a += lda)
    if (x[i] != 0.0)
      axpy256 (var, i + 1, alpha * x[i], x, a);
  scal256 (m, r1, x, x);
}

K_AVX512 ALWAYS_INLINE void
syr512 (const int var, int m, double r1, double *x, double *a, size_t lda)
{
  const double alpha = -r1;
  for (int i = 0; i < m; i++, a += lda)
    if (x[i] != 0.0)
      axpy512 (var, i + 1, alpha * x[i], x, a);
  scal512 (m, r1, x, x);
}

#define COL_OPS(W, T, V, VAR)                                                  \
  T static void baxpy##W##_##V (int n, double c, const double *x, double *y)   \
  {                                                                            \
    baxpy##W (VAR, n, c, x, y);                                                \
  }                                                                            \
  T static void syr##W##_##V (int m, double r1, double *x, double *a,          \
			      size_t lda)                                      \
  {                                                                            \
    syr##W (VAR, m, r1, x, a, lda);                                            \
  }
COL_OPS (256, K_AVX2, s, VAR_S)
COL_OPS (256, K_AVX2, h, VAR_H)
COL_OPS (512, K_AVX512, s, VAR_S)
COL_OPS (512, K_AVX512, h, VAR_H)

/* by vector width (AVX2, AVX-512) and by arithmetic (S, H) */
static const struct panel_ops panel_tab[2][2] = {
  { { gemv256_s, update256_s }, { gemv256_h, update256_h } },
  { { gemv512_s, update512_s }, { gemv512_h, update512_h } }
};
static const struct col_ops col_tab[2][2] = {
  { { baxpy256_s, syr256_s }, { baxpy256_h, syr256_h } },
  { { baxpy512_s, syr512_s }, { baxpy512_h, syr512_h } }
};
static const struct lvl_ops lvl_tab[2] = { { idamax256, scal256 },
					   { idamax512, scal512 } };

/* ------------------------------------------------------------------------- */
/* DLASYF of LAPACK for the upper triangle: the last columns of the n by n
   matrix a become columns of U and D (kb of them, nb or nb - 1) and the
   rest of the matrix is updated.  w has nb columns of n rows.  Returns 1,
   with a and ipiv of no further use, if the library has to do it instead
   (see the top of the file), else 0.  */

static inline void
swap_strided (int n, double *x, size_t incx, double *y, size_t incy)
{
  for (int i = 0; i < n; i++)
    {
      const double t = x[i * incx];
      x[i * incx] = y[i * incy];
      y[i * incy] = t;
    }
}

static const double bk_alpha = 0x1.47e0f66afed07p-1; /* (1 + sqrt (17)) / 8 */

static int
lasyf_upper (const struct panel_ops *po, const struct lvl_ops *lo, int n,
	     int nb, int *kb, double *a, size_t lda, int *ipiv, double *w,
	     size_t ldw, int *info)
{
#define A(i, j) a[(size_t) ((i) - 1) + (size_t) ((j) - 1) * lda]
#define W(i, j) w[(size_t) ((i) - 1) + (size_t) ((j) - 1) * ldw]
  static const double one = 1.0, mone = -1.0;
  const int ilda = (int) lda, ildw = (int) ldw;
  int k = n, kw, imax = 1, kp, kstep, kk, kkw, j, jj, jb, jp;
  double absakk, colmax, rowmax, v;

  *info = 0;
  /* k is the column at work, kw the column of w that belongs to it */
  for (;;)
    {
      kw = nb + k - n;
      if ((k <= n - nb + 1 && nb < n) || k < 1)
	break;
      /* column k, with the columns behind it taken into account, to w */
      if (k < n)
	po->gemv (k, n - k, &A (1, k + 1), lda, &W (k, kw + 1), ldw, &A (1, k),
		  &W (1, kw));
      else
	memcpy (&W (1, kw), &A (1, k), (size_t) k * sizeof (double));
      kstep = 1;
      absakk = fabs (W (k, kw));
      if (k > 1)
	imax = lo->idamax (k - 1, &W (1, kw), &colmax);
      else
	colmax = 0.0;
      if (!FINITE (absakk) || !FINITE (colmax))
	return 1;
      if ((absakk > colmax ? absakk : colmax) == 0.0)
	{
	  /* the column is zero */
	  if (*info == 0)
	    *info = k;
	  kp = k;
	}
      else
	{
	  const double ac = bk_alpha * colmax;
	  if (absakk >= ac)
	    kp = k; /* no interchange, 1-by-1 pivot */
	  else
	    {
	      /* row imax of the matrix (column, then row of the upper
		 triangle) to column kw - 1 of w, and updated */
	      memcpy (&W (1, kw - 1), &A (1, imax),
		      (size_t) imax * sizeof (double));
	      for (int i = 1; i <= k - imax; i++)
		W (imax + i, kw - 1) = A (imax, imax + i);
	      if (k < n)
		po->gemv (k, n - k, &A (1, k + 1), lda, &W (imax, kw + 1), ldw,
			  &W (1, kw - 1), &W (1, kw - 1));
	      /* its largest element off the diagonal */
	      (void) lo->idamax (k - imax, &W (imax + 1, kw - 1), &rowmax);
	      if (!FINITE (rowmax))
		return 1;
	      if (imax > 1)
		{
		  (void) lo->idamax (imax - 1, &W (1, kw - 1), &v);
		  if (!FINITE (v))
		    return 1;
		  rowmax = rowmax > v ? rowmax : v;
		}
	      v = fabs (W (imax, kw - 1));
	      if (!FINITE (v))
		return 1;
	      if (absakk >= (colmax / rowmax) * ac)
		kp = k; /* no interchange, 1-by-1 pivot */
	      else if (v >= bk_alpha * rowmax)
		{
		  /* rows and columns k and imax change places, 1-by-1 pivot */
		  kp = imax;
		  memcpy (&W (1, kw), &W (1, kw - 1),
			  (size_t) k * sizeof (double));
		}
	      else
		{
		  /* k - 1 and imax change places, 2-by-2 pivot */
		  kp = imax;
		  kstep = 2;
		}
	    }
	  kk = k - kstep + 1;
	  kkw = nb + kk - n;
	  if (kp != kk)
	    {
	      /* column kk, as it is in a, to the place of column kp; then
		 the rows kk and kp change places in what is finished */
	      A (kp, kp) = A (kk, kk);
	      for (int i = 1; i <= kk - 1 - kp; i++)
		A (kp, kp + i) = A (kp + i, kk);
	      if (kp > 1)
		memcpy (&A (1, kp), &A (1, kk),
			(size_t) (kp - 1) * sizeof (double));
	      if (k < n)
		swap_strided (n - k, &A (kk, k + 1), lda, &A (kp, k + 1), lda);
	      swap_strided (n - kk + 1, &W (kk, kkw), ldw, &W (kp, kkw), ldw);
	    }
	  if (kstep == 1)
	    {
	      /* column k of U is the column of w over the pivot */
	      const double r1 = 1.0 / W (k, kw);
	      if (!FINITE (r1))
		return 1;
	      lo->scal (k - 1, r1, &W (1, kw), &A (1, k));
	      A (k, k) = W (k, kw);
	    }
	  else
	    {
	      /* columns k - 1 and k of U: the two columns of w times the
		 inverse of the 2-by-2 pivot */
	      if (k > 2)
		{
		  const double d21o = W (k - 1, kw);
		  const double d11 = W (k, kw) / d21o;
		  const double d22 = W (k - 1, kw - 1) / d21o;
		  const double t = 1.0 / (mul_nc (d11, d22) - 1.0);
		  const double d21 = t / d21o;
		  for (j = 1; j <= k - 2; j++)
		    {
		      A (j, k - 1)
			= d21 * (mul_nc (d11, W (j, kw - 1)) - W (j, kw));
		      A (j, k)
			= d21 * (mul_nc (d22, W (j, kw)) - W (j, kw - 1));
		    }
		}
	      A (k - 1, k - 1) = W (k - 1, kw - 1);
	      A (k - 1, k) = W (k - 1, kw);
	      A (k, k) = W (k, kw);
	    }
	}
      if (kstep == 1)
	ipiv[k - 1] = kp;
      else
	{
	  ipiv[k - 1] = -kp;
	  ipiv[k - 2] = -kp;
	}
      k -= kstep;
    }

  /* The rest of the matrix: A11 := A11 - U12 D U12^T = A11 - U12 W^T, in
     blocks of nb columns; of each block on the diagonal the upper triangle.  */
  for (j = ((k - 1) / nb) * nb + 1; j >= 1; j -= nb)
    {
      const int nk = n - k, jm1 = j - 1;
      jb = nb < k - j + 1 ? nb : k - j + 1;
      po->update (jb, nk, &A (j, k + 1), lda, &W (j, kw + 1), ldw, &A (j, j));
      if (jm1 > 0)
	dgemm_ ("N", "T", &jm1, &jb, &nk, &mone, &A (1, k + 1), &ilda,
		&W (j, kw + 1), &ildw, &one, &A (1, j), &ilda, 1, 1);
    }

  /* U12 in its final form: part of the interchanges is undone */
  j = k + 1;
  do
    {
      jj = j;
      jp = ipiv[j - 1];
      if (jp < 0)
	{
	  jp = -jp;
	  j++;
	}
      j++;
      if (jp != jj && j <= n)
	swap_strided (n - j + 1, &A (jp, j), lda, &A (jj, j), lda);
    }
  while (j < n);
  *kb = n - k;
  return 0;
#undef A
#undef W
}

/* ------------------------------------------------------------------------- */
/* DSYTF2 of LAPACK for the upper triangle (n up to 64 here).  The matrix
   is complete after every column, so the library can take over from any
   column on: it does when numbers that are not finite come up.  */

static void
sytf2_upper (const struct col_ops *co, const struct lvl_ops *lo, int n,
	     double *a, size_t lda, int *ipiv, int *info)
{
#define A(i, j) a[(size_t) ((i) - 1) + (size_t) ((j) - 1) * lda]
  int k = n;
  *info = 0;
  while (k >= 1)
    {
      int kstep = 1, kp, kk, imax = 1;
      double colmax, rowmax, v, r1 = 0.0;
      const double absakk = fabs (A (k, k));
      if (k > 1)
	imax = lo->idamax (k - 1, &A (1, k), &colmax);
      else
	colmax = 0.0;
      if (!FINITE (absakk) || !FINITE (colmax))
	break;
      if ((absakk > colmax ? absakk : colmax) == 0.0)
	{
	  /* the column is zero */
	  if (*info == 0)
	    *info = k;
	  kp = k;
	}
      else
	{
	  const double ac = bk_alpha * colmax;
	  if (absakk >= ac)
	    kp = k;
	  else
	    {
	      /* the largest element of row imax off the diagonal */
	      (void) idamax_strided (k - imax, &A (imax, imax + 1), lda,
				     &rowmax);
	      if (!FINITE (rowmax))
		break;
	      if (imax > 1)
		{
		  (void) lo->idamax (imax - 1, &A (1, imax), &v);
		  if (!FINITE (v))
		    break;
		  rowmax = rowmax > v ? rowmax : v;
		}
	      v = fabs (A (imax, imax));
	      if (!FINITE (v))
		break;
	      if (absakk >= (colmax / rowmax) * ac)
		kp = k;
	      else if (v >= bk_alpha * rowmax)
		kp = imax;
	      else
		{
		  kp = imax;
		  kstep = 2;
		}
	    }
	  kk = k - kstep + 1;
	  if (kstep == 1)
	    {
	      /* the inverse of the pivot, before anything is changed */
	      r1 = 1.0 / A (kp, kp);
	      if (!FINITE (r1))
		break;
	    }
	  if (kp != kk)
	    {
	      /* rows and columns kk and kp change places */
	      swap_strided (kp - 1, &A (1, kk), 1, &A (1, kp), 1);
	      swap_strided (kk - kp - 1, &A (kp + 1, kk), 1, &A (kp, kp + 1),
			    lda);
	      double t = A (kk, kk);
	      A (kk, kk) = A (kp, kp);
	      A (kp, kp) = t;
	      if (kstep == 2)
		{
		  t = A (k - 1, k);
		  A (k - 1, k) = A (kp, k);
		  A (kp, k) = t;
		}
	    }
	  if (kstep == 1)
	    {
	      /* A := A - U(k) D(k) U(k)^T, and U(k) to column k */
	      if (k > 1)
		co->syr (k - 1, r1, &A (1, k), a, lda);
	    }
	  else if (k > 2)
	    {
	      /* the same for the 2-by-2 pivot and the columns k - 1, k */
	      const double d12o = A (k - 1, k);
	      const double d22 = A (k - 1, k - 1) / d12o;
	      const double d11 = A (k, k) / d12o;
	      const double t = 1.0 / (mul_nc (d11, d22) - 1.0);
	      const double d12 = t / d12o;
	      for (int j = k - 2; j >= 1; j--)
		{
		  const double wkm1
		    = d12 * (mul_nc (d11, A (j, k - 1)) - A (j, k));
		  const double wk
		    = d12 * (mul_nc (d22, A (j, k)) - A (j, k - 1));
		  for (int i = j; i >= 1; i--)
		    A (i, j) = (A (i, j) - mul_nc (A (i, k), wk))
			       - mul_nc (A (i, k - 1), wkm1);
		  A (j, k) = wk;
		  A (j, k - 1) = wkm1;
		}
	    }
	}
      if (kstep == 1)
	ipiv[k - 1] = kp;
      else
	{
	  ipiv[k - 1] = -kp;
	  ipiv[k - 2] = -kp;
	}
      k -= kstep;
    }
  if (k >= 1)
    {
      /* the columns that are left, by the library */
      const int ilda = (int) lda;
      int iinfo;
      dsytf2_ ("U", &k, a, &ilda, ipiv, &iinfo, 1);
      if (*info == 0 && iinfo > 0)
	*info = iinfo;
    }
#undef A
}

/* DSYTRF for the upper triangle: blocks of NBLK columns from the last one
   on while more than NBLK columns are left, then the unblocked code.  po may
   be null if n <= NBLK, and so w; co null means DSYTF2 of the library.
   Returns what lasyf_upper returns.  */

static int
sytrf_upper (const struct panel_ops *po, const struct col_ops *co,
	     const struct lvl_ops *lo, int n, double *a, size_t lda, int *ipiv,
	     double *w, size_t ldw, int *info)
{
  const int ilda = (int) lda;
  int k = n, kb, iinfo;
  *info = 0;
  while (k >= 1)
    {
      if (k > NBLK)
	{
	  if (lasyf_upper (po, lo, k, NBLK, &kb, a, lda, ipiv, w, ldw, &iinfo))
	    return 1;
	}
      else
	{
	  if (co != NULL)
	    sytf2_upper (co, lo, k, a, lda, ipiv, &iinfo);
	  else
	    dsytf2_ ("U", &k, a, &ilda, ipiv, &iinfo, 1);
	  kb = k;
	}
      if (*info == 0 && iinfo > 0)
	*info = iinfo;
      k -= kb;
    }
  return 0;
}

/* ------------------------------------------------------------------------- */
/* DSYTRS of LAPACK for the upper triangle and one right-hand side.  */

/* The sum of x[i] a[i] over nb elements, nb a multiple of 4, as DGEMV 'T'
   forms it: two numbers of the vector are one register of its kernel.  */

K_AVX2 ALWAYS_INLINE double
tdot_fold (__m256d s)
{
  const __m128d t
    = _mm_add_pd (_mm256_castpd256_pd128 (s), _mm256_extractf128_pd (s, 1));
  return _mm_cvtsd_f64 (_mm_add_sd (t, _mm_unpackhi_pd (t, t)));
}

K_AVX2 static double
tdot1 (int nb, const double *x, const double *a)
{
  __m256d s = _mm256_setzero_pd ();
  for (int i = 0; i < nb; i += 4)
    {
      __m256d p = _mm256_mul_pd (_mm256_loadu_pd (x + i), _mm256_loadu_pd (a + i));
      NO_CONTRACT (p);
      s = _mm256_add_pd (s, p);
    }
  return tdot_fold (s);
}

/* the same for ncol columns next to each other, four of them at once */
K_AVX2 static void
tdot4 (int nb, const double *x, const double *a0, size_t lda, int ncol,
       double *d)
{
  if (ncol < 4)
    {
      for (int c = 0; c < ncol; c++)
	d[c] = tdot1 (nb, x, a0 + (size_t) c * lda);
      return;
    }
  const double *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
  __m256d s0 = _mm256_setzero_pd (), s1 = s0, s2 = s0, s3 = s0;
  for (int i = 0; i < nb; i += 4)
    {
      const __m256d xv = _mm256_loadu_pd (x + i);
      __m256d p0 = _mm256_mul_pd (xv, _mm256_loadu_pd (a0 + i));
      __m256d p1 = _mm256_mul_pd (xv, _mm256_loadu_pd (a1 + i));
      __m256d p2 = _mm256_mul_pd (xv, _mm256_loadu_pd (a2 + i));
      __m256d p3 = _mm256_mul_pd (xv, _mm256_loadu_pd (a3 + i));
      NO_CONTRACT (p0);
      NO_CONTRACT (p1);
      NO_CONTRACT (p2);
      NO_CONTRACT (p3);
      s0 = _mm256_add_pd (s0, p0);
      s1 = _mm256_add_pd (s1, p1);
      s2 = _mm256_add_pd (s2, p2);
      s3 = _mm256_add_pd (s3, p3);
    }
  d[0] = tdot_fold (s0);
  d[1] = tdot_fold (s1);
  d[2] = tdot_fold (s2);
  d[3] = tdot_fold (s3);
}

/* the last m3 terms of that sum taken off y */
K_AVX2 ALWAYS_INLINE double
ttail (int m3, const double *b, const double *a, double y)
{
  if (m3 == 1)
    return __builtin_fma (b[0], -a[0], y);
  if (m3 == 2)
    {
      double t = mul_nc (b[1], -a[1]);
      t = __builtin_fma (b[0], -a[0], t);
      return y + t;
    }
  if (m3 == 3)
    {
      double t = mul_nc (b[1], -a[1]);
      t = __builtin_fma (b[0], -a[0], t);
      t = __builtin_fma (b[2], -a[2], t);
      return y + t;
    }
  return y;
}

/* Rows and columns count from 0 here.  n <= SOLVE_MAX, and every 1-by-1
   pivot has a finite inverse (the caller sees to both).

   The first loop works on a copy w of the right-hand side that starts on a
   64 byte boundary (with vectors that lie across such boundaries it takes
   almost half as long again) and writes each number of its result to b when
   it is complete, not into w: a number stored alone into w would hold up the
   vector that is loaded from there for the next column.  */
#define SOLVE_MAX 2048 /* DGEMV 'T' forms longer sums in parts */

K_AVX2 static void
sytrs_upper (const struct col_ops *co, int n, const double *a, size_t lda,
	     const int *ipiv, double *rhs)
{
#define A(i, j) a[(size_t) (i) + (size_t) (j) * lda]
  double w[SOLVE_MAX] __attribute__ ((aligned (64)));
  double b[SOLVE_MAX] __attribute__ ((aligned (64)));
  memcpy (w, rhs, (size_t) n * sizeof (double));
  for (int i = n; i < ((n + 15) & ~15); i++)
    w[i] = 0.0;

  /* U D x = b, from the last column to the first */
  int k = n - 1;
  while (k >= 0)
    {
      if (ipiv[k] > 0)
	{
	  const int kp = ipiv[k] - 1;
	  double bk = w[k];
	  if (kp != k)
	    {
	      bk = w[kp];
	      w[kp] = w[k];
	    }
	  if (k > 0)
	    co->baxpy (k, -bk, &A (0, k), w);
	  b[k] = bk * (1.0 / A (k, k));
	  k -= 1;
	}
      else
	{
	  const int kp = -ipiv[k] - 1;
	  const double bk0 = w[k];
	  double bkm0 = w[k - 1];
	  if (kp != k - 1)
	    {
	      bkm0 = w[kp];
	      w[kp] = w[k - 1];
	    }
	  if (k > 1)
	    {
	      /* the second one changes nothing the first one uses, and the
		 other way round: row k - 1 is not among their rows */
	      co->baxpy (k - 1, -bk0, &A (0, k), w);
	      co->baxpy (k - 1, -bkm0, &A (0, k - 1), w);
	    }
	  const double akm1k = A (k - 1, k);
	  const double akm1 = A (k - 1, k - 1) / akm1k;
	  const double ak = A (k, k) / akm1k;
	  const double denom = mul_nc (akm1, ak) - 1.0;
	  const double bkm1 = bkm0 / akm1k;
	  const double bk = bk0 / akm1k;
	  b[k - 1] = (mul_nc (ak, bkm1) - bk) / denom;
	  b[k] = (mul_nc (akm1, bk) - bkm1) / denom;
	  k -= 2;
	}
    }

  /* U^T x = b, from the first column to the last.  The sums of the columns
     gb to gb + 3 run over the same rows, all those before gb, and are
     formed together: d holds them, for b as it is (an interchange with one
     of these rows makes them void).  */
  double d[4] = { 0.0, 0.0, 0.0, 0.0 };
  int gb = -1;
  k = 0;
  while (k < n)
    {
      const int nb = k & ~3, m3 = k & 3;
      int kp;
      if (ipiv[k] > 0)
	{
	  double y = b[k];
	  if (nb > 0)
	    {
	      if (gb != nb)
		{
		  tdot4 (nb, b, &A (0, nb), lda, n - nb < 4 ? n - nb : 4, d);
		  gb = nb;
		}
	      y = y - d[m3];
	    }
	  b[k] = ttail (m3, b + nb, &A (nb, k), y);
	  kp = ipiv[k] - 1;
	}
      else
	{
	  /* both columns of a 2-by-2 pivot: the rows before the first one */
	  double y0 = b[k], y1 = b[k + 1];
	  if (nb > 0)
	    {
	      y0 = y0 - tdot1 (nb, b, &A (0, k));
	      y1 = y1 - tdot1 (nb, b, &A (0, k + 1));
	    }
	  b[k] = ttail (m3, b + nb, &A (nb, k), y0);
	  b[k + 1] = ttail (m3, b + nb, &A (nb, k + 1), y1);
	  kp = -ipiv[k] - 1;
	}
      if (kp != k)
	{
	  const double t = b[k];
	  b[k] = b[kp];
	  b[kp] = t;
	  if (kp < gb)
	    gb = -1;
	}
      k += ipiv[k] > 0 ? 1 : 2;
    }
  memcpy (rhs, b, (size_t) n * sizeof (double));
#undef A
}

/* ------------------------------------------------------------------------- */
/* What is used: decided by the first call.  */

/* 0: not decided.  Else CH_SET and four numbers of two bits each: the vector
   width (1 AVX2, 2 AVX-512; 0: LAPACK for everything) and the arithmetic (0:
   LAPACK, VAR_S, VAR_H) of the blocked part, of the unblocked part and of
   the solve.  */
static int choice = 0;
#define CH_SET 0x100
#define CH_LEVEL(c) (((c) >> 6) & 3)
#define CH_PANEL(c) (((c) >> 4) & 3)
#define CH_COL(c) (((c) >> 2) & 3)
#define CH_SOLVE(c) ((c) & 3)

static uint64_t
test_next (uint64_t *s)
{
  *s = *s * 6364136223846793005ull + 1442695040888963407ull;
  return *s >> 11;
}

/* a test matrix (upper triangle): 0 like the EEQ matrix, with two rows of
   constraints; 1 zero diagonal; 2 any numbers */
static void
test_matrix (int type, int n, double *a, size_t lda, uint64_t *s)
{
  for (int j = 0; j < n; j++)
    for (int i = 0; i <= j; i++)
      {
	const double u = (double) test_next (s) * 0x1p-53; /* [0, 1) */
	double v;
	if (type == 0)
	  {
	    if (j >= n - 2)
	      v = (i < n - 2 && (i & 1) == (j & 1)) ? 1.0 : 0.0;
	    else
	      v = i == j ? 1.0 + 0.5 * u : 0.15 + 0.02 * u;
	  }
	else if (type == 1)
	  v = i == j ? 0.0 : u - 0.5;
	else
	  v = u - 0.5;
	a[(size_t) i + (size_t) j * lda] = v;
      }
}

static int
test_same (int n, const double *a, const double *b, size_t lda, const int *pa,
	   const int *pb)
{
  for (int j = 0; j < n; j++)
    if (memcmp (a + (size_t) j * lda, b + (size_t) j * lda,
		(size_t) (j + 1) * sizeof (double))
	!= 0)
      return 0;
  return memcmp (pa, pb, (size_t) n * sizeof (int)) == 0;
}

/* Which arithmetic reproduces the library: for the blocked part of the
   factorization (*pv), the unblocked part (*cv) and the solve (*sv), each 0
   if none does.  */
static void
selftest (int level, int wantf, int wants, int *pv, int *cv, int *sv)
{
  enum { NT = 6, NSMALL = 3, NMAX = 146, LDMAX = 152 };
  static const int tn[NT] = { 64, 47, 61, 146, 141, 135 };
  static const int tt[NT] = { 0, 1, 2, 0, 1, 2 };
  const struct lvl_ops *lo = &lvl_tab[level - 1];
  const size_t msize = (size_t) LDMAX * NMAX * sizeof (double);
  double *a0[NT], *al[NT];
  double *ac = aligned_alloc (64, msize);
  double *w = aligned_alloc (64, (size_t) LDMAX * NBLK * sizeof (double));
  double b0[NMAX], bl[NMAX], bc[NMAX];
  int ipl[NT][NMAX], ipc[NMAX], il[NT], ic, ok = ac != NULL && w != NULL;
  uint64_t s = 0x9e3779b97f4a7c15ull;

  *pv = *cv = *sv = 0;
  for (int t = 0; t < NT; t++)
    {
      a0[t] = aligned_alloc (64, msize);
      al[t] = aligned_alloc (64, msize);
      ok = ok && a0[t] != NULL && al[t] != NULL;
    }
  if (ok)
    {
      /* DSYTRF has to work with blocks of NBLK columns */
      double query = 0.0;
      int lwork = -1, n = 100, lda = LDMAX;
      dsytrf_ ("U", &n, ac, &lda, ipc, &query, &lwork, &ic, 1);
      ok = ic == 0 && query == 100.0 * NBLK;
    }
  if (ok)
    for (int t = 0; t < NT; t++)
      {
	const size_t lda = ((size_t) tn[t] + 7) & ~(size_t) 7;
	memset (a0[t], 0, msize);
	test_matrix (tt[t], tn[t], a0[t], lda, &s);
	memcpy (al[t], a0[t], msize);
	lapack_sytrf (tn[t], al[t], (int) lda, ipl[t], &il[t]);
      }
  /* the unblocked part: the matrices up to 64 rows */
  for (int var = VAR_S; ok && wantf && var <= VAR_H && *cv == 0; var++)
    {
      int good = 1;
      for (int t = 0; t < NSMALL && good; t++)
	{
	  const size_t lda = ((size_t) tn[t] + 7) & ~(size_t) 7;
	  memcpy (ac, a0[t], msize);
	  sytf2_upper (&col_tab[level - 1][var - 1], lo, tn[t], ac, lda, ipc,
		       &ic);
	  good = ic == il[t] && test_same (tn[t], ac, al[t], lda, ipc, ipl[t]);
	}
      if (good)
	*cv = var;
    }
  /* the blocked part: the larger ones */
  for (int var = VAR_S; ok && wantf && var <= VAR_H && *pv == 0; var++)
    {
      int good = 1;
      for (int t = NSMALL; t < NT && good; t++)
	{
	  const size_t lda = ((size_t) tn[t] + 7) & ~(size_t) 7;
	  memcpy (ac, a0[t], msize);
	  good = sytrf_upper (&panel_tab[level - 1][var - 1],
			      *cv ? &col_tab[level - 1][*cv - 1] : NULL, lo,
			      tn[t], ac, lda, ipc, w, LDMAX, &ic)
		 == 0;
	  good = good && ic == il[t]
		 && test_same (tn[t], ac, al[t], lda, ipc, ipl[t]);
	}
      if (good)
	*pv = var;
    }
  /* the solve, with the factors of the library */
  for (int var = VAR_S; ok && wants && var <= VAR_H && *sv == 0; var++)
    {
      int good = 1;
      for (int t = 0; t < NT && good; t++)
	{
	  const size_t lda = ((size_t) tn[t] + 7) & ~(size_t) 7;
	  const int n = tn[t];
	  for (int i = 0; i < n; i++)
	    b0[i] = (double) test_next (&s) * 0x1p-53 - 0.5;
	  memcpy (bl, b0, (size_t) n * sizeof (double));
	  memcpy (bc, b0, (size_t) n * sizeof (double));
	  lapack_sytrs (n, al[t], (int) lda, ipl[t], bl, &ic);
	  sytrs_upper (&col_tab[level - 1][var - 1], n, al[t], lda, ipl[t], bc);
	  good = ic == 0 && memcmp (bl, bc, (size_t) n * sizeof (double)) == 0;
	}
      if (good)
	*sv = var;
    }
  for (int t = 0; t < NT; t++)
    {
      free (a0[t]);
      free (al[t]);
    }
  free (ac);
  free (w);
}

static int
decide (void)
{
  int level = 0, pv = 0, cv = 0, sv = 0;
  const char *ef = getenv ("GFNFF_SYTRF"), *es = getenv ("GFNFF_SYTRS");
  const int wantf = !(ef != NULL && strcmp (ef, "lapack") == 0);
  const int wants = !(es != NULL && strcmp (es, "lapack") == 0);
  __builtin_cpu_init ();
  if (__builtin_cpu_supports ("avx2") && __builtin_cpu_supports ("fma"))
    {
      level = gfnff_kernel_level ();
      if (level > 2)
	level = 2;
      if (level == 2
	  && !(__builtin_cpu_supports ("avx512f")
	       && __builtin_cpu_supports ("avx512vl")))
	level = 1;
    }
  if (level >= 1 && (wantf || wants))
    selftest (level, wantf, wants, &pv, &cv, &sv);
  if (pv == 0 && cv == 0 && sv == 0)
    level = 0;
  /* threads that get here together all find the same answer */
  const int c = CH_SET | level << 6 | pv << 4 | cv << 2 | sv;
  __atomic_store_n (&choice, c, __ATOMIC_RELAXED);
  return c;
}

/* The decision, or 0 where the library is to be called without asking:
   the code above stands for OpenBLAS with one thread.  The test matrices
   need that as well, so nothing is decided before it is the case.  */
static inline int
choice_now (void)
{
  if (openblas_get_num_threads == NULL || openblas_get_num_threads () != 1)
    return 0;
  const int c = __atomic_load_n (&choice, __ATOMIC_RELAXED);
  return __builtin_expect (c != 0, 1) ? c : decide ();
}
#endif /* x86-64, GCC */

/* ------------------------------------------------------------------------- */

/* 1: LAPACK; else 100 * (1 AVX2, 2 AVX-512) + 10 * (blocked part) + (unblocked
   part), each 0 for the library, 1 for the arithmetic S, 2 for H */
int
gfnff_sytrf_kind (void)
{
#ifdef GFNFF_SYTRF_X86
  const int c = choice_now ();
  if (CH_PANEL (c) || CH_COL (c))
    return 100 * CH_LEVEL (c) + 10 * CH_PANEL (c) + CH_COL (c);
#endif
  return 1;
}

/* 1: LAPACK; else 100 * (1 AVX2, 2 AVX-512) + (1 for S, 2 for H) */
int
gfnff_sytrs_kind (void)
{
#ifdef GFNFF_SYTRF_X86
  const int c = choice_now ();
  if (CH_SOLVE (c))
    return 100 * CH_LEVEL (c) + CH_SOLVE (c);
#endif
  return 1;
}

/* The factorization of DSYTRF ("U", n, a, lda, ipiv, work, lwork, info) with
   the best lwork.  Returns 0 when that is done.  Returns 1 if it is not: a
   and ipiv then hold nothing of use, and the matrix has to be set up again
   and passed with lib != 0 (see the top of the file).  With lib != 0 DSYTRF
   itself is called and the result is 0.  */
int
gfnff_sytrf (int n, double *a, int lda, int *ipiv, int *info, int lib)
{
#ifdef GFNFF_SYTRF_X86
  if (!lib && n >= 1 && lda >= n)
    {
      const int c = choice_now ();
      const int level = CH_LEVEL (c), pv = CH_PANEL (c), cv = CH_COL (c);
      const struct col_ops *co = cv ? &col_tab[level - 1][cv - 1] : NULL;
      if (n <= NBLK)
	{
	  if (cv)
	    {
	      sytf2_upper (co, &lvl_tab[level - 1], n, a, (size_t) lda, ipiv,
			   info);
	      return 0;
	    }
	}
      else if (pv)
	{
	  /* the columns of w start on 64 byte boundaries */
	  const size_t ldw = ((size_t) n + 7) & ~(size_t) 7;
	  double *w = aligned_alloc (64, ldw * NBLK * sizeof (double));
	  if (w != NULL)
	    {
	      const int again
		= sytrf_upper (&panel_tab[level - 1][pv - 1], co,
			       &lvl_tab[level - 1], n, a, (size_t) lda, ipiv, w,
			       ldw, info);
	      free (w);
	      return again;
	    }
	}
    }
#else
  (void) lib;
#endif
  lapack_sytrf (n, a, lda, ipiv, info);
  return 0;
}

/* The solution of DSYTRS ("U", n, 1, a, lda, ipiv, b, n, info) for a and
   ipiv from gfnff_sytrf or DSYTRF.  */
void
gfnff_sytrs (int n, const double *a, int lda, const int *ipiv, double *b,
	     int *info)
{
#ifdef GFNFF_SYTRF_X86
  if (n >= 1 && n <= SOLVE_MAX && lda >= n)
    {
      const int c = choice_now ();
      if (CH_SOLVE (c))
	{
	  /* DSCAL by the inverse of a pivot: left to the library unless
	     that is an ordinary number */
	  int plain = 1;
	  for (int k = 0; k < n; k++)
	    {
	      const double p = fabs (a[(size_t) k + (size_t) k * (size_t) lda]);
	      plain &= ipiv[k] < 0 || (p >= DBL_MIN && p <= DBL_MAX);
	    }
	  if (plain)
	    {
	      sytrs_upper (&col_tab[CH_LEVEL (c) - 1][CH_SOLVE (c) - 1], n, a,
			   (size_t) lda, ipiv, b);
	      *info = 0;
	      return;
	    }
	}
    }
#endif
  lapack_sytrs (n, a, lda, ipiv, b, info);
}

#if defined(GFNFF_SYTRF_TEST) && defined(GFNFF_SYTRF_X86)
/* For the test program only: the parts above with the kind of code given
   (level 1 AVX2, 2 AVX-512; arithmetic 1 S, 2 H; 0: the library).  */

int
gfnff_sytrf_test (int level, int pv, int cv, int n, double *a, int lda,
		  int *ipiv, int *info)
{
  const struct col_ops *co = cv ? &col_tab[level - 1][cv - 1] : NULL;
  if (level == 0 || (n > NBLK && pv == 0) || (n <= NBLK && cv == 0))
    {
      lapack_sytrf (n, a, lda, ipiv, info);
      return 0;
    }
  if (n <= NBLK)
    {
      sytf2_upper (co, &lvl_tab[level - 1], n, a, (size_t) lda, ipiv, info);
      return 0;
    }
  const size_t ldw = ((size_t) n + 7) & ~(size_t) 7;
  double *w = aligned_alloc (64, ldw * NBLK * sizeof (double));
  const int again = sytrf_upper (&panel_tab[level - 1][pv - 1], co,
				 &lvl_tab[level - 1], n, a, (size_t) lda, ipiv,
				 w, ldw, info);
  free (w);
  return again;
}

void
gfnff_sytrs_test (int level, int sv, int n, const double *a, int lda,
		  const int *ipiv, double *b, int *info)
{
  if (level == 0 || sv == 0 || n > SOLVE_MAX)
    lapack_sytrs (n, a, lda, ipiv, b, info);
  else
    {
      sytrs_upper (&col_tab[level - 1][sv - 1], n, a, (size_t) lda, ipiv, b);
      *info = 0;
    }
}

void
gfnff_sytrf_test_gemv (int level, int pv, int m, int n, const double *a,
		       int lda, const double *x, int incx, const double *yin,
		       double *yout)
{
  panel_tab[level - 1][pv - 1].gemv (m, n, a, (size_t) lda, x, (size_t) incx,
				     yin, yout);
}

/* padded != 0: y is on a 64 byte boundary and has room up to a multiple of
   16 numbers */
K_AVX2 static void
test_axpy256 (int cv, int n, double c, const double *x, double *y)
{
  axpy256 (cv, n, c, x, y);
}

K_AVX512 static void
test_axpy512 (int cv, int n, double c, const double *x, double *y)
{
  axpy512 (cv, n, c, x, y);
}

void
gfnff_sytrf_test_axpy (int level, int cv, int n, double c, const double *x,
		       double *y, int padded)
{
  if (padded)
    col_tab[level - 1][cv - 1].baxpy (n, c, x, y);
  else if (level == 1)
    test_axpy256 (cv, n, c, x, y);
  else
    test_axpy512 (cv, n, c, x, y);
}

int
gfnff_sytrf_test_idamax (int level, int n, const double *x, int incx,
			 double *xmax)
{
  if (incx != 1)
    return idamax_strided (n, x, (size_t) incx, xmax);
  return lvl_tab[level - 1].idamax (n, x, xmax);
}
#endif

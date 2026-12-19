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
 * gfnff_vexp(n, x): x[i] = exp(x[i]) for an array, with the values of the exp()
 * of the C library, several elements at a time.
 *
 * The pair loops of GFN-FF need tens of thousands of exponentials per energy
 * call. The vector functions of the math library (libmvec) are not an option
 * where results must not change: they differ from the scalar exp() in the last
 * bits. The exp() of the GNU C library (2.28 and later) is the one of the Arm
 * Optimized Routines (math/exp.c: table of 2^(k/128), polynomial of degree 5),
 * and on x86-64 CPUs with AVX2 and FMA it runs as a fixed sequence of fused
 * multiply-adds. vexp_avx2() below is that sequence, operation for operation,
 * on four numbers at once, so it returns the same bits. It covers
 * 2^-54 <= |x| < 512 and, with the second part of exp() for results that may be
 * subnormal, -746 < x <= -512; -746 and below gives +0 like exp(). Every other
 * element (zero, tiny, 512 and above, infinities, NaN) is passed to exp() itself.
 *
 * The first call decides what is used from then on: the vector code only if
 * the CPU has AVX2 and FMA and if it reproduces exp() bit for bit on 65536 test
 * values; otherwise a loop over exp(). So on a system whose exp() is another
 * algorithm (another C library, no FMA) the results are still those of that
 * exp(). GFNFF_VEXP=scalar in the environment selects the loop as well.
 *
 * The constants and the table are those of the Arm Optimized Routines
 * (math/exp_data.c, N = 128, EXP_POLY_ORDER = 5; Copyright (c) 2018, Arm
 * Limited; SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception),
 * which the GNU C library uses unchanged.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void gfnff_vexp (int n, double *x);
int gfnff_vexp_kind (void);

/* exp() of the C library, called through a pointer that is read at every
   call.  A direct call is not safe here: in a program that is optimized at
   link time together with Fortran code, the compiler knows the vector
   functions of the C library (libmvec) for exp() from the Fortran side and
   puts them in place of calls in a loop, and those are rounded differently.  */
static double (*volatile libm_exp) (double) = exp;

static void
vexp_scalar (int n, double *x)
{
  for (int i = 0; i < n; i++)
    x[i] = libm_exp (x[i]);
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__INTEL_COMPILER)
#define GFNFF_VEXP_X86 1
#include <immintrin.h>

#define EXP_N 128
/* N/ln2, -ln2/N in two parts, the rounding shift 1.5*2^52 */
#define INVLN2N 0x1.71547652b82fep+7
#define NEGLN2HIN -0x1.62e42fefa0000p-8
#define NEGLN2LON -0x1.cf79abc9e3b3ap-47
#define SHIFT 0x1.8p52
/* exp(r) - 1 - r ~ C2 r^2 + C3 r^3 + C4 r^4 + C5 r^5 for |r| < ln2/256 */
#define C2 0x1.ffffffffffdbdp-2
#define C3 0x1.555555555543cp-3
#define C4 0x1.55555cf172b91p-5
#define C5 0x1.1111167a4d017p-7

/* 2^(k/N) ~ H[k]*(1 + T[k]) for k = 0..N-1:
   tab[2k] = bits of T[k], tab[2k+1] = bits of H[k] - (k << 52)/N
   (also used by gfnff_vpow.c) */
extern const uint64_t gfnff_exptab[2 * EXP_N] __attribute__ ((visibility ("hidden")));
#define exptab gfnff_exptab
const uint64_t gfnff_exptab[2 * EXP_N] __attribute__ ((aligned (64))) = {
  0x0000000000000000ull, 0x3ff0000000000000ull, 0x3c9b3b4f1a88bf6eull, 0x3feff63da9fb3335ull,
  0xbc7160139cd8dc5dull, 0x3fefec9a3e778061ull, 0xbc905e7a108766d1ull, 0x3fefe315e86e7f85ull,
  0x3c8cd2523567f613ull, 0x3fefd9b0d3158574ull, 0xbc8bce8023f98efaull, 0x3fefd06b29ddf6deull,
  0x3c60f74e61e6c861ull, 0x3fefc74518759bc8ull, 0x3c90a3e45b33d399ull, 0x3fefbe3ecac6f383ull,
  0x3c979aa65d837b6dull, 0x3fefb5586cf9890full, 0x3c8eb51a92fdeffcull, 0x3fefac922b7247f7ull,
  0x3c3ebe3d702f9cd1ull, 0x3fefa3ec32d3d1a2ull, 0xbc6a033489906e0bull, 0x3fef9b66affed31bull,
  0xbc9556522a2fbd0eull, 0x3fef9301d0125b51ull, 0xbc5080ef8c4eea55ull, 0x3fef8abdc06c31ccull,
  0xbc91c923b9d5f416ull, 0x3fef829aaea92de0ull, 0x3c80d3e3e95c55afull, 0x3fef7a98c8a58e51ull,
  0xbc801b15eaa59348ull, 0x3fef72b83c7d517bull, 0xbc8f1ff055de323dull, 0x3fef6af9388c8deaull,
  0x3c8b898c3f1353bfull, 0x3fef635beb6fcb75ull, 0xbc96d99c7611eb26ull, 0x3fef5be084045cd4ull,
  0x3c9aecf73e3a2f60ull, 0x3fef54873168b9aaull, 0xbc8fe782cb86389dull, 0x3fef4d5022fcd91dull,
  0x3c8a6f4144a6c38dull, 0x3fef463b88628cd6ull, 0x3c807a05b0e4047dull, 0x3fef3f49917ddc96ull,
  0x3c968efde3a8a894ull, 0x3fef387a6e756238ull, 0x3c875e18f274487dull, 0x3fef31ce4fb2a63full,
  0x3c80472b981fe7f2ull, 0x3fef2b4565e27cddull, 0xbc96b87b3f71085eull, 0x3fef24dfe1f56381ull,
  0x3c82f7e16d09ab31ull, 0x3fef1e9df51fdee1ull, 0xbc3d219b1a6fbffaull, 0x3fef187fd0dad990ull,
  0x3c8b3782720c0ab4ull, 0x3fef1285a6e4030bull, 0x3c6e149289cecb8full, 0x3fef0cafa93e2f56ull,
  0x3c834d754db0abb6ull, 0x3fef06fe0a31b715ull, 0x3c864201e2ac744cull, 0x3fef0170fc4cd831ull,
  0x3c8fdd395dd3f84aull, 0x3feefc08b26416ffull, 0xbc86a3803b8e5b04ull, 0x3feef6c55f929ff1ull,
  0xbc924aedcc4b5068ull, 0x3feef1a7373aa9cbull, 0xbc9907f81b512d8eull, 0x3feeecae6d05d866ull,
  0xbc71d1e83e9436d2ull, 0x3feee7db34e59ff7ull, 0xbc991919b3ce1b15ull, 0x3feee32dc313a8e5ull,
  0x3c859f48a72a4c6dull, 0x3feedea64c123422ull, 0xbc9312607a28698aull, 0x3feeda4504ac801cull,
  0xbc58a78f4817895bull, 0x3feed60a21f72e2aull, 0xbc7c2c9b67499a1bull, 0x3feed1f5d950a897ull,
  0x3c4363ed60c2ac11ull, 0x3feece086061892dull, 0x3c9666093b0664efull, 0x3feeca41ed1d0057ull,
  0x3c6ecce1daa10379ull, 0x3feec6a2b5c13cd0ull, 0x3c93ff8e3f0f1230ull, 0x3feec32af0d7d3deull,
  0x3c7690cebb7aafb0ull, 0x3feebfdad5362a27ull, 0x3c931dbdeb54e077ull, 0x3feebcb299fddd0dull,
  0xbc8f94340071a38eull, 0x3feeb9b2769d2ca7ull, 0xbc87deccdc93a349ull, 0x3feeb6daa2cf6642ull,
  0xbc78dec6bd0f385full, 0x3feeb42b569d4f82ull, 0xbc861246ec7b5cf6ull, 0x3feeb1a4ca5d920full,
  0x3c93350518fdd78eull, 0x3feeaf4736b527daull, 0x3c7b98b72f8a9b05ull, 0x3feead12d497c7fdull,
  0x3c9063e1e21c5409ull, 0x3feeab07dd485429ull, 0x3c34c7855019c6eaull, 0x3feea9268a5946b7ull,
  0x3c9432e62b64c035ull, 0x3feea76f15ad2148ull, 0xbc8ce44a6199769full, 0x3feea5e1b976dc09ull,
  0xbc8c33c53bef4da8ull, 0x3feea47eb03a5585ull, 0xbc845378892be9aeull, 0x3feea34634ccc320ull,
  0xbc93cedd78565858ull, 0x3feea23882552225ull, 0x3c5710aa807e1964ull, 0x3feea155d44ca973ull,
  0xbc93b3efbf5e2228ull, 0x3feea09e667f3bcdull, 0xbc6a12ad8734b982ull, 0x3feea012750bdabfull,
  0xbc6367efb86da9eeull, 0x3fee9fb23c651a2full, 0xbc80dc3d54e08851ull, 0x3fee9f7df9519484ull,
  0xbc781f647e5a3ecfull, 0x3fee9f75e8ec5f74ull, 0xbc86ee4ac08b7db0ull, 0x3fee9f9a48a58174ull,
  0xbc8619321e55e68aull, 0x3fee9feb564267c9ull, 0x3c909ccb5e09d4d3ull, 0x3feea0694fde5d3full,
  0xbc7b32dcb94da51dull, 0x3feea11473eb0187ull, 0x3c94ecfd5467c06bull, 0x3feea1ed0130c132ull,
  0x3c65ebe1abd66c55ull, 0x3feea2f336cf4e62ull, 0xbc88a1c52fb3cf42ull, 0x3feea427543e1a12ull,
  0xbc9369b6f13b3734ull, 0x3feea589994cce13ull, 0xbc805e843a19ff1eull, 0x3feea71a4623c7adull,
  0xbc94d450d872576eull, 0x3feea8d99b4492edull, 0x3c90ad675b0e8a00ull, 0x3feeaac7d98a6699ull,
  0x3c8db72fc1f0eab4ull, 0x3feeace5422aa0dbull, 0xbc65b6609cc5e7ffull, 0x3feeaf3216b5448cull,
  0x3c7bf68359f35f44ull, 0x3feeb1ae99157736ull, 0xbc93091fa71e3d83ull, 0x3feeb45b0b91ffc6ull,
  0xbc5da9b88b6c1e29ull, 0x3feeb737b0cdc5e5ull, 0xbc6c23f97c90b959ull, 0x3feeba44cbc8520full,
  0xbc92434322f4f9aaull, 0x3feebd829fde4e50ull, 0xbc85ca6cd7668e4bull, 0x3feec0f170ca07baull,
  0x3c71affc2b91ce27ull, 0x3feec49182a3f090ull, 0x3c6dd235e10a73bbull, 0x3feec86319e32323ull,
  0xbc87c50422622263ull, 0x3feecc667b5de565ull, 0x3c8b1c86e3e231d5ull, 0x3feed09bec4a2d33ull,
  0xbc91bbd1d3bcbb15ull, 0x3feed503b23e255dull, 0x3c90cc319cee31d2ull, 0x3feed99e1330b358ull,
  0x3c8469846e735ab3ull, 0x3feede6b5579fdbfull, 0xbc82dfcd978e9db4ull, 0x3feee36bbfd3f37aull,
  0x3c8c1a7792cb3387ull, 0x3feee89f995ad3adull, 0xbc907b8f4ad1d9faull, 0x3feeee07298db666ull,
  0xbc55c3d956dcaebaull, 0x3feef3a2b84f15fbull, 0xbc90a40e3da6f640ull, 0x3feef9728de5593aull,
  0xbc68d6f438ad9334ull, 0x3feeff76f2fb5e47ull, 0xbc91eee26b588a35ull, 0x3fef05b030a1064aull,
  0x3c74ffd70a5fddcdull, 0x3fef0c1e904bc1d2ull, 0xbc91bdfbfa9298acull, 0x3fef12c25bd71e09ull,
  0x3c736eae30af0cb3ull, 0x3fef199bdd85529cull, 0x3c8ee3325c9ffd94ull, 0x3fef20ab5fffd07aull,
  0x3c84e08fd10959acull, 0x3fef27f12e57d14bull, 0x3c63cdaf384e1a67ull, 0x3fef2f6d9406e7b5ull,
  0x3c676b2c6c921968ull, 0x3fef3720dcef9069ull, 0xbc808a1883ccb5d2ull, 0x3fef3f0b555dc3faull,
  0xbc8fad5d3ffffa6full, 0x3fef472d4a07897cull, 0xbc900dae3875a949ull, 0x3fef4f87080d89f2ull,
  0x3c74a385a63d07a7ull, 0x3fef5818dcfba487ull, 0xbc82919e2040220full, 0x3fef60e316c98398ull,
  0x3c8e5a50d5c192acull, 0x3fef69e603db3285ull, 0x3c843a59ac016b4bull, 0x3fef7321f301b460ull,
  0xbc82d52107b43e1full, 0x3fef7c97337b9b5full, 0xbc892ab93b470dc9ull, 0x3fef864614f5a129ull,
  0x3c74b604603a88d3ull, 0x3fef902ee78b3ff6ull, 0x3c83c5ec519d7271ull, 0x3fef9a51fbc74c83ull,
  0xbc8ff7128fd391f0ull, 0x3fefa4afa2a490daull, 0xbc8dae98e223747dull, 0x3fefaf482d8e67f1ull,
  0x3c8ec3bc41aa2008ull, 0x3fefba1bee615a27ull, 0x3c842b94c3a9eb32ull, 0x3fefc52b376bba97ull,
  0x3c8a64a931d185eeull, 0x3fefd0765b6e4540ull, 0xbc8e37bae43be3edull, 0x3fefdbfdad9cbe14ull,
  0x3c77893b4d91cd9dull, 0x3fefe7c1819e90d8ull, 0x3c5305c14160cc89ull, 0x3feff3c22b8f71f1ull,
};

/* Hides a value from the compiler, so that a product is not merged with the
   sum it goes into (no instruction results from this). */
#define NO_CONTRACT(v) __asm__ volatile ("" : "+x" (v))

/* Four elements. Returns the values in y and, as a bit mask, the elements that
   are outside 2^-54 <= |x| < 512 (y is meaningless for those; tmp and sbits are
   what the second part of exp() goes on with for 512 <= |x| < 1024). */
__attribute__ ((target ("avx2,fma"), always_inline)) static inline int
vexp4 (__m256d x, __m256d *y, __m256d *tmp_out, __m256i *sbits_out)
{
  const __m256d shift = _mm256_set1_pd (SHIFT);
  /* biased exponent of |x|: in range if 0x3c9 <= e <= 0x407 */
  __m256i ix = _mm256_castpd_si256 (x);
  __m256i e = _mm256_srli_epi64 (_mm256_slli_epi64 (ix, 1), 53);
  __m256i bad = _mm256_or_si256 (_mm256_cmpgt_epi64 (_mm256_set1_epi64x (0x3c9), e),
				 _mm256_cmpgt_epi64 (e, _mm256_set1_epi64x (0x407)));
  /* k = round(x*N/ln2) from the low bits of x*N/ln2 + shift, r = x - k*ln2/N */
  __m256d kd = _mm256_fmadd_pd (x, _mm256_set1_pd (INVLN2N), shift);
  __m256i ki = _mm256_castpd_si256 (kd);
  kd = _mm256_sub_pd (kd, shift);
  __m256d r = _mm256_fmadd_pd (kd, _mm256_set1_pd (NEGLN2HIN), x);
  r = _mm256_fmadd_pd (kd, _mm256_set1_pd (NEGLN2LON), r);
  /* 2^(k/N) = scale*(1 + tail) */
  __m256i idx = _mm256_slli_epi64 (_mm256_and_si256 (ki, _mm256_set1_epi64x (EXP_N - 1)), 1);
  __m256i top = _mm256_slli_epi64 (ki, 52 - 7);
  __m256d tail = _mm256_i64gather_pd ((const double *) exptab, idx, 8);
  __m256i sbits = _mm256_i64gather_epi64 ((const long long *) exptab + 1, idx, 8);
  sbits = _mm256_add_epi64 (sbits, top);
  /* tmp = tail + r + r^2*(C2 + r*C3) + r^4*(C4 + r*C5) */
  __m256d p23 = _mm256_fmadd_pd (r, _mm256_set1_pd (C3), _mm256_set1_pd (C2));
  __m256d t = _mm256_add_pd (r, tail);
  __m256d r2 = _mm256_mul_pd (r, r);
  __m256d p45 = _mm256_fmadd_pd (r, _mm256_set1_pd (C5), _mm256_set1_pd (C4));
  __m256d u = _mm256_fmadd_pd (p23, r2, t);
  __m256d r4 = _mm256_mul_pd (r2, r2);
  __m256d tmp = _mm256_fmadd_pd (r4, p45, u);
  /* scale + scale*tmp */
  __m256d scale = _mm256_castsi256_pd (sbits);
  *y = _mm256_fmadd_pd (scale, tmp, scale);
  *tmp_out = tmp;
  *sbits_out = sbits;
  return _mm256_movemask_pd (_mm256_castsi256_pd (bad));
}

/* The elements of a block of four that the first part does not cover (bit
   mask bad). For -1024 < x <= -512 exp() goes on from tmp and sbits with an
   exponent of the scale that is moved up by 1022, rounds in two steps where
   the result is subnormal and multiplies with 2^-1022: the same operations
   here (the result is +0 from about -745.13 on; -746 and below is set to +0
   directly, which also covers x <= -1024). What is left (zero and tiny
   arguments, 512 and above, infinities, NaN) goes to exp() itself. */
__attribute__ ((target ("avx2,fma"), noinline)) static __m256d
vexp4_special (__m256d x, __m256d y, __m256d tmp, __m256i sbits, int bad)
{
  const __m256d one = _mm256_set1_pd (1.0);
  /* elements with -1024 < x <= -512: sign set and biased exponent 0x408 */
  __m256i top12 = _mm256_srli_epi64 (_mm256_castpd_si256 (x), 52);
  __m256d neg512 = _mm256_castsi256_pd (_mm256_cmpeq_epi64 (top12, _mm256_set1_epi64x (0xc08)));
  __m256d scale = _mm256_castsi256_pd (_mm256_add_epi64 (sbits, _mm256_set1_epi64x (1022ll << 52)));
  __m256d p = _mm256_mul_pd (scale, tmp);
  NO_CONTRACT (p);		/* exp() has this product rounded, in both sums */
  __m256d ys = _mm256_add_pd (scale, p);
  /* y < 1: round to the precision of the subnormal result first */
  __m256d hi = _mm256_add_pd (one, ys);
  __m256d lo = _mm256_add_pd (_mm256_sub_pd (scale, ys), p);
  lo = _mm256_add_pd (_mm256_add_pd (_mm256_sub_pd (one, hi), ys), lo);
  __m256d yr = _mm256_sub_pd (_mm256_add_pd (hi, lo), one);
  yr = _mm256_andnot_pd (_mm256_cmp_pd (yr, _mm256_setzero_pd (), _CMP_EQ_OQ), yr);	/* +0 for -0 */
  ys = _mm256_blendv_pd (ys, yr, _mm256_cmp_pd (ys, one, _CMP_LT_OQ));
  ys = _mm256_mul_pd (_mm256_set1_pd (0x1p-1022), ys);
  y = _mm256_blendv_pd (y, ys, neg512);
  /* x <= -746: +0 (the comparison is false for NaN) */
  __m256d zero = _mm256_cmp_pd (x, _mm256_set1_pd (-746.0), _CMP_LE_OQ);
  y = _mm256_andnot_pd (zero, y);
  int rest = bad & ~_mm256_movemask_pd (_mm256_or_pd (neg512, zero));
  if (rest)
    {
      double xs[4], ys4[4];
      _mm256_storeu_pd (xs, x);
      _mm256_storeu_pd (ys4, y);
      for (int j = 0; j < 4; j++)
	if (rest & (1 << j))
	  ys4[j] = libm_exp (xs[j]);
      y = _mm256_loadu_pd (ys4);
    }
  return y;
}

__attribute__ ((target ("avx2,fma"))) static void
vexp_avx2 (int n, double *x)
{
  int i = 0;
  __m256d y, tmp;
  __m256i sbits;
  for (; i + 4 <= n; i += 4)
    {
      __m256d v = _mm256_loadu_pd (x + i);
      int bad = vexp4 (v, &y, &tmp, &sbits);
      if (__builtin_expect (bad != 0, 0))
	y = vexp4_special (v, y, tmp, sbits, bad);
      _mm256_storeu_pd (x + i, y);
    }
  if (i < n)
    {
      /* the last one to three elements, in a block filled up with -1 */
      double xs[4] = { -1.0, -1.0, -1.0, -1.0 }, ys[4];
      for (int j = 0; i + j < n; j++)
	xs[j] = x[i + j];
      __m256d v = _mm256_loadu_pd (xs);
      int bad = vexp4 (v, &y, &tmp, &sbits);
      if (bad)
	y = vexp4_special (v, y, tmp, sbits, bad);
      _mm256_storeu_pd (ys, y);
      for (int j = 0; i + j < n; j++)
	x[i + j] = ys[j];
    }
}

/* Does vexp_avx2 give the bits of exp() here? Arguments of every size and of
   both signs: the range of the vector code, its limits and what lies beyond. */
__attribute__ ((target ("avx2,fma"))) static int
vexp_selftest (void)
{
  enum { NT = 65536, NB = 256 };
  double a[NB], b[NB];
  uint64_t s = 0x9e3779b97f4a7c15ull;
  for (int done = 0; done < NT; done += NB)
    {
      for (int i = 0; i < NB; i++)
	{
	  s = s * 6364136223846793005ull + 1442695040888963407ull;
	  double u = (double) (s >> 11) * 0x1p-53;	/* [0,1) */
	  s = s * 6364136223846793005ull + 1442695040888963407ull;
	  unsigned kind = (unsigned) (s >> 60);
	  double v;
	  if (kind < 6)
	    v = -700.0 * u;		/* the arguments of the pair loops */
	  else if (kind < 8)
	    v = -512.0 - 234.5 * u;	/* results that may be subnormal */
	  else if (kind < 11)
	    v = 1400.0 * u - 700.0;
	  else if (kind < 13)
	    v = 40.0 * u - 20.0;
	  else if (kind < 15)
	    v = ldexp (u - 0.5, -(int) ((s >> 40) & 63));	/* small ones, down to 2^-64 */
	  else
	    v = 1600.0 * u - 800.0;	/* beyond under- and overflow */
	  a[i] = v;
	  b[i] = v;
	}
      vexp_avx2 (NB, a);
      for (int i = 0; i < NB; i++)
	b[i] = libm_exp (b[i]);
      if (memcmp (a, b, sizeof a) != 0)
	return 0;
    }
  return 1;
}
#endif /* x86-64 */

/* 0: not decided yet, 1: loop over exp(), 2: AVX2/FMA code */
static int vexp_choice = 0;

static int
vexp_decide (void)
{
  int c = 1;
#ifdef GFNFF_VEXP_X86
  const char *env = getenv ("GFNFF_VEXP");
  if (!(env && strcmp (env, "scalar") == 0))
    {
      __builtin_cpu_init ();
      if (__builtin_cpu_supports ("avx2") && __builtin_cpu_supports ("fma")
	  && vexp_selftest ())
	c = 2;
    }
#endif
  /* threads that get here together all find the same answer */
  __atomic_store_n (&vexp_choice, c, __ATOMIC_RELAXED);
  return c;
}

/* which code gfnff_vexp uses (1: loop over exp(), 2: AVX2/FMA) */
int
gfnff_vexp_kind (void)
{
  int c = __atomic_load_n (&vexp_choice, __ATOMIC_RELAXED);
  return c ? c : vexp_decide ();
}

void
gfnff_vexp (int n, double *x)
{
  int c = __atomic_load_n (&vexp_choice, __ATOMIC_RELAXED);
  if (__builtin_expect (c == 0, 0))
    c = vexp_decide ();
#ifdef GFNFF_VEXP_X86
  if (c == 2)
    {
      vexp_avx2 (n, x);
      return;
    }
#endif
  vexp_scalar (n, x);
}

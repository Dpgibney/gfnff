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
 * gfnff_vlog(n, x, y): y[i] = log(x[i]) for an array, with the values of the
 * log() of the C library, several elements at a time.
 *
 * The Born radii of the ALPB and GBSA solvation models need two logarithms
 * for every pair of atoms within 35 Angstrom, at every energy call. As for
 * exp (gfnff_vexp.c), the vector functions of the math library (libmvec) are
 * not an option where results must not change: they differ from the scalar
 * log() in the last bits. The log() of the GNU C library (2.28 and later) is
 * the one of the Arm Optimized Routines (math/log.c: a table of 128
 * intervals and a polynomial of degree 6, and for 0x1.ep-1 <= x < 0x1.109p0
 * a polynomial of degree 12 in x - 1), and on x86-64 CPUs with AVX2 and FMA
 * it runs as a fixed sequence of fused multiply-adds (__log_fma).
 * vlog_avx512() and vlog_avx2() below are that sequence, operation for
 * operation, on eight or four numbers at once, so they return the same bits.
 * They cover the positive normal numbers, 1 included (+0); every other
 * element (zero, subnormal, negative, infinities, NaN) is passed to log()
 * itself.
 *
 * The first call decides what is used from then on: the AVX-512 or the AVX2
 * code only if the CPU has it (and FMA) and if it reproduces log() bit for
 * bit on 65536 test values; otherwise a loop over log(). So where log() is
 * another algorithm or compiled otherwise (another C library, or a CPU
 * without FMA, for which the C library has another variant), the results are
 * still those of that log(). GFNFF_VLOG=scalar or GFNFF_VLOG=avx2 in the
 * environment limits the choice.
 *
 * The constants and the table are __log_data of the GNU C library 2.43
 * (sysdeps/ieee754/dbl-64/e_log_data.c, the part that the variant with FMA
 * reads), which holds the values of the Arm Optimized Routines
 * (math/log_data.c, N = 128, LOG_POLY_ORDER = 6, LOG_POLY1_ORDER = 12;
 * Copyright (c) 2018, Arm Limited; SPDX-License-Identifier: MIT OR
 * Apache-2.0 WITH LLVM-exception). The operations and their order are those
 * of __log_fma in libm-2.43.a (e_log-fma.o), where GCC has merged products
 * and sums of math/log.c into fused multiply-adds.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void gfnff_vlog (int n, const double *x, double *y);
int gfnff_vlog_kind (void);

/* log() of the C library through a pointer that is read at every call (see
   gfnff_vexp.c: no vector variants of the math library in its place).  */
static double (*volatile libm_log) (double) = log;

static void
vlog_scalar (int n, const double *x, double *y)
{
  for (int i = 0; i < n; i++)
    y[i] = libm_log (x[i]);
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__INTEL_COMPILER)
#define GFNFF_VLOG_X86 1
#include <immintrin.h>

/* __log_data: ln2hi, ln2lo, A[5] (main path), B[11] (near 1), then for the
   128 intervals {invc, logc}; as bit patterns */
static const uint64_t logtab[274] __attribute__ ((aligned (64))) = {
  0x3fe62e42fefa3800ull, 0x3d2ef35793c76730ull, 0xbfe0000000000001ull, 0x3fd555555551305bull,
  0xbfcfffffffeb4590ull, 0x3fc999b324f10111ull, 0xbfc55575e506c89full, 0xbfe0000000000000ull,
  0x3fd5555555555577ull, 0xbfcffffffffffdcbull, 0x3fc999999995dd0cull, 0xbfc55555556745a7ull,
  0x3fc24924a344de30ull, 0xbfbfffffa4423d65ull, 0x3fbc7184282ad6caull, 0xbfb999eb43b068ffull,
  0x3fb78182f7afd085ull, 0xbfb5521375d145cdull, 0x3ff734f0c3e0de9full, 0xbfd7cc7f79e69000ull,
  0x3ff713786a2ce91full, 0xbfd76feec20d0000ull, 0x3ff6f26008fab5a0ull, 0xbfd713e31351e000ull,
  0x3ff6d1a61f138c7dull, 0xbfd6b85b38287800ull, 0x3ff6b1490bc5b4d1ull, 0xbfd65d5590807800ull,
  0x3ff69147332f0cbaull, 0xbfd602d076180000ull, 0x3ff6719f18224223ull, 0xbfd5a8ca86909000ull,
  0x3ff6524f99a51ed9ull, 0xbfd54f4356035000ull, 0x3ff63356aa8f24c4ull, 0xbfd4f637c36b4000ull,
  0x3ff614b36b9ddc14ull, 0xbfd49da7fda85000ull, 0x3ff5f66452c65c4cull, 0xbfd445923989a800ull,
  0x3ff5d867b5912c4full, 0xbfd3edf439b0b800ull, 0x3ff5babccb5b90deull, 0xbfd396ce448f7000ull,
  0x3ff59d61f2d91a78ull, 0xbfd3401e17bda000ull, 0x3ff5805612465687ull, 0xbfd2e9e2ef468000ull,
  0x3ff56397cee76bd3ull, 0xbfd2941b3830e000ull, 0x3ff54725e2a77f93ull, 0xbfd23ec58cda8800ull,
  0x3ff52aff42064583ull, 0xbfd1e9e129279000ull, 0x3ff50f22dbb2bddfull, 0xbfd1956d2b48f800ull,
  0x3ff4f38f4734ded7ull, 0xbfd141679ab9f800ull, 0x3ff4d843cfde2840ull, 0xbfd0edd094ef9800ull,
  0x3ff4bd3ec078a3c8ull, 0xbfd09aa518db1000ull, 0x3ff4a27fc3e0258aull, 0xbfd047e65263b800ull,
  0x3ff4880524d48434ull, 0xbfcfeb224586f000ull, 0x3ff46dce1b192d0bull, 0xbfcf474a7517b000ull,
  0x3ff453d9d3391854ull, 0xbfcea4443d103000ull, 0x3ff43a2744b4845aull, 0xbfce020d44e9b000ull,
  0x3ff420b54115f8fbull, 0xbfcd60a22977f000ull, 0x3ff40782da3ef4b1ull, 0xbfccc00104959000ull,
  0x3ff3ee8f5d57fe8full, 0xbfcc202956891000ull, 0x3ff3d5d9a00b4ce9ull, 0xbfcb81178d811000ull,
  0x3ff3bd60c010c12bull, 0xbfcae2c9ccd3d000ull, 0x3ff3a5242b75dab8ull, 0xbfca45402e129000ull,
  0x3ff38d22cd9fd002ull, 0xbfc9a877681df000ull, 0x3ff3755bc5847a1cull, 0xbfc90c6d69483000ull,
  0x3ff35dce49ad36e2ull, 0xbfc87120a645c000ull, 0x3ff34679984dd440ull, 0xbfc7d68fb4143000ull,
  0x3ff32f5cceffcb24ull, 0xbfc73cb83c627000ull, 0x3ff3187775a10d49ull, 0xbfc6a39a9b376000ull,
  0x3ff301c8373e3990ull, 0xbfc60b3154b7a000ull, 0x3ff2eb4ebb95f841ull, 0xbfc5737d76243000ull,
  0x3ff2d50a0219a9d1ull, 0xbfc4dc7b8fc23000ull, 0x3ff2bef9a8b7fd2aull, 0xbfc4462c51d20000ull,
  0x3ff2a91c7a0c1babull, 0xbfc3b08abc830000ull, 0x3ff293726014b530ull, 0xbfc31b996b490000ull,
  0x3ff27dfa5757a1f5ull, 0xbfc2875490a44000ull, 0x3ff268b39b1d3bbfull, 0xbfc1f3b9f879a000ull,
  0x3ff2539d838ff5bdull, 0xbfc160c8252ca000ull, 0x3ff23eb7aac9083bull, 0xbfc0ce7f57f72000ull,
  0x3ff22a012ba940b6ull, 0xbfc03cdc49fea000ull, 0x3ff2157996cc4132ull, 0xbfbf57bdbc4b8000ull,
  0x3ff201201dd2fc9bull, 0xbfbe370896404000ull, 0x3ff1ecf4494d480bull, 0xbfbd17983ef94000ull,
  0x3ff1d8f5528f6569ull, 0xbfbbf9674ed8a000ull, 0x3ff1c52311577e7cull, 0xbfbadc79202f6000ull,
  0x3ff1b17c74cb26e9ull, 0xbfb9c0c3e7288000ull, 0x3ff19e010c2c1ab6ull, 0xbfb8a646b372c000ull,
  0x3ff18ab07bb670bdull, 0xbfb78d01b3ac0000ull, 0x3ff1778a25efbcb6ull, 0xbfb674f145380000ull,
  0x3ff1648d354c31daull, 0xbfb55e0e6d878000ull, 0x3ff151b990275fddull, 0xbfb4485cdea1e000ull,
  0x3ff13f0ea432d24cull, 0xbfb333d94d6aa000ull, 0x3ff12c8b7210f9daull, 0xbfb22079f8c56000ull,
  0x3ff11a3028ecb531ull, 0xbfb10e4698622000ull, 0x3ff107fbda8434afull, 0xbfaffa6c6ad20000ull,
  0x3ff0f5ee0f4e6bb3ull, 0xbfadda8d4a774000ull, 0x3ff0e4065d2a9fceull, 0xbfabbcece4850000ull,
  0x3ff0d244632ca521ull, 0xbfa9a1894012c000ull, 0x3ff0c0a77ce2981aull, 0xbfa788583302c000ull,
  0x3ff0af2f83c636d1ull, 0xbfa5715e67d68000ull, 0x3ff09ddb98a01339ull, 0xbfa35c8a49658000ull,
  0x3ff08cabaf52e7dfull, 0xbfa149e364154000ull, 0x3ff07b9f2f4e28fbull, 0xbf9e72c082eb8000ull,
  0x3ff06ab58c358f19ull, 0xbf9a55f152528000ull, 0x3ff059eea5ecf92cull, 0xbf963d62cf818000ull,
  0x3ff04949cdd12c90ull, 0xbf9228fb8caa0000ull, 0x3ff038c6c6f0ada9ull, 0xbf8c317b20f90000ull,
  0x3ff02865137932a9ull, 0xbf8419355daa0000ull, 0x3ff0182427ea7348ull, 0xbf781203c2ec0000ull,
  0x3ff008040614b195ull, 0xbf60040979240000ull, 0x3fefe01ff726fa1aull, 0x3f6feff384900000ull,
  0x3fefa11cc261ea74ull, 0x3f87dc41353d0000ull, 0x3fef6310b081992eull, 0x3f93cea3c4c28000ull,
  0x3fef25f63ceeadcdull, 0x3f9b9fc114890000ull, 0x3feee9c8039113e7ull, 0x3fa1b0d8ce110000ull,
  0x3feeae8078cbb1abull, 0x3fa58a5bd001c000ull, 0x3fee741aa29d0c9bull, 0x3fa95c8340d88000ull,
  0x3fee3a91830a99b5ull, 0x3fad276aef578000ull, 0x3fee01e009609a56ull, 0x3fb07598e598c000ull,
  0x3fedca01e577bb98ull, 0x3fb253f5e30d2000ull, 0x3fed92f20b7c9103ull, 0x3fb42edd8b380000ull,
  0x3fed5cac66fb5cceull, 0x3fb606598757c000ull, 0x3fed272caa5ede9dull, 0x3fb7da76356a0000ull,
  0x3fecf26e3e6b2ccdull, 0x3fb9ab434e1c6000ull, 0x3fecbe6da2a77902ull, 0x3fbb78c7bb0d6000ull,
  0x3fec8b266d37086dull, 0x3fbd431332e72000ull, 0x3fec5894bd5d5804ull, 0x3fbf0a3171de6000ull,
  0x3fec26b533bb9f8cull, 0x3fc067152b914000ull, 0x3febf583eeece73full, 0x3fc147858292b000ull,
  0x3febc4fd75db96c1ull, 0x3fc2266ecdca3000ull, 0x3feb951e0c864a28ull, 0x3fc303d7a6c55000ull,
  0x3feb65e2c5ef3e2cull, 0x3fc3dfc33c331000ull, 0x3feb374867c9888bull, 0x3fc4ba366b7a8000ull,
  0x3feb094b211d304aull, 0x3fc5933928d1f000ull, 0x3feadbe885f2ef7eull, 0x3fc66acd2418f000ull,
  0x3feaaf1d31603da2ull, 0x3fc740f8ec669000ull, 0x3fea82e63fd358a7ull, 0x3fc815c0f51af000ull,
  0x3fea5740ef09738bull, 0x3fc8e92954f68000ull, 0x3fea2c2a90ab4b27ull, 0x3fc9bb3602f84000ull,
  0x3fea01a01393f2d1ull, 0x3fca8bed1c2c0000ull, 0x3fe9d79f24db3c1bull, 0x3fcb5b515c01d000ull,
  0x3fe9ae2505c7b190ull, 0x3fcc2967ccbcc000ull, 0x3fe9852ef297ce2full, 0x3fccf635d5486000ull,
  0x3fe95cbaeea44b75ull, 0x3fcdc1bd3446c000ull, 0x3fe934c69de74838ull, 0x3fce8c01b8cfe000ull,
  0x3fe90d4f2f6752e6ull, 0x3fcf5509c0179000ull, 0x3fe8e6528effd79dull, 0x3fd00e6c121fb800ull,
  0x3fe8bfce9fcc007cull, 0x3fd071b80e93d000ull, 0x3fe899c0dabec30eull, 0x3fd0d46b9e867000ull,
  0x3fe87427aa2317fbull, 0x3fd13687334bd000ull, 0x3fe84f00acb39a08ull, 0x3fd1980d67234800ull,
  0x3fe82a49e8653e55ull, 0x3fd1f8ffe0cc8000ull, 0x3fe8060195f40260ull, 0x3fd2595fd7636800ull,
  0x3fe7e22563e0a329ull, 0x3fd2b9300914a800ull, 0x3fe7beb377dcb5adull, 0x3fd3187210436000ull,
  0x3fe79baa679725c2ull, 0x3fd377266dec1800ull, 0x3fe77907f2170657ull, 0x3fd3d54ffbaf3000ull,
  0x3fe756cadbd6130cull, 0x3fd432eee32fe000ull,
};
#define LT_A 2
#define LT_B 7
#define LT_T 18

/* entry k of the table as a double */
static inline double
lt (int k)
{
  double d;
  memcpy (&d, &logtab[k], sizeof d);
  return d;
}

/* Elements of a block where the vector code does not apply (bit mask sp):
   log() itself.  */
static void
vlog_fix (const double *x, double *y, unsigned sp)
{
  while (sp != 0)
    {
      const int l = __builtin_ctz (sp);
      y[l] = libm_log (x[l]);
      sp &= sp - 1;
    }
}

/* In the order of __log_fma, for an x with biased exponent of 1 to 0x7fe
   (ix the bits of x, OFF = 0x3fe6000000000000):
     tmp = ix - OFF, i = (tmp >> 45) % 128, k = tmp >> 52 (arithmetic),
     z = x with the exponent moved by -k (ix - (tmp & 0xfff << 52)),
     w = fma(k, ln2hi, logc[i]), r = fma(z, invc[i], -1), p1 = fma(r, A2, A1),
     hi = r + w, r2 = r*r, lo = fma(k, ln2lo, (w - hi) + r), rr2 = r*r2,
     p2 = fma(r, A4, A3), y0 = fma(r2, A0, lo), P = fma(p2, r2, p1),
     log(x) = fma(rr2, P, y0) + hi;
   for 0x1.ep-1 <= x < 0x1.109p0, with r = x - 1 and 2^27 to split r:
     t2 = fma(r, B2, B1), t5 = fma(r, B5, B4), rq = r*r, t8 = fma(r, B8, B7),
     t2 = fma(rq, B3, t2), t5 = fma(rq, B6, t5), r3 = r*rq,
     q = fma(rq, B9, t8), q = fma(r3, B10, q), q = fma(q, r3, t5),
     q = fma(q, r3, t2), rw = fma(r, 2^27, r), rhi = rw - 2^27*r (one fma),
     rh2 = rhi*rhi, rlo = r - rhi, hi1 = fma(rh2, B0, r), d = r - hi1,
     rpr = r + rhi, lo1 = fma(rh2, B0, d), lo1 = fma(B0*rlo, rpr, lo1),
     log(x) = hi1 + fma(q, r3, lo1), and +0 for x = 1.
   No product here is added to anything but through an fma, so the compiler
   cannot merge more than written.  */


/* Eight elements: log in the return value, in *sp the elements that are
   left to log() (biased exponent 0 or 0x7ff, or sign set).  */
__attribute__ ((target ("avx512f,avx512dq,fma"), always_inline)) static inline __m512d
vlog8 (__m512d xv, __mmask8 *sp)
{
  const __m512i ix = _mm512_castpd_si512 (xv);
  const __m512i tmp = _mm512_sub_epi64 (ix, _mm512_set1_epi64 (0x3fe6000000000000LL));
  const __m512i i2 = _mm512_slli_epi64 (_mm512_and_si512 (_mm512_srli_epi64 (tmp, 45),
							  _mm512_set1_epi64 (127)), 1);
  const __m512d kd = _mm512_cvtepi64_pd (_mm512_srai_epi64 (tmp, 52));
  const __m512d z = _mm512_castsi512_pd (_mm512_sub_epi64 (ix, _mm512_and_si512 (tmp, _mm512_set1_epi64 ((long long) 0xfff0000000000000ULL))));
  const __m512d invc = _mm512_i64gather_pd (i2, (const double *) (logtab + LT_T), 8);
  const __m512d logc = _mm512_i64gather_pd (i2, (const double *) (logtab + LT_T + 1), 8);
  const __m512d w = _mm512_fmadd_pd (kd, _mm512_set1_pd (lt (0)), logc);
  const __m512d r = _mm512_fmadd_pd (z, invc, _mm512_set1_pd (-1.0));
  const __m512d p1 = _mm512_fmadd_pd (r, _mm512_set1_pd (lt (LT_A + 2)), _mm512_set1_pd (lt (LT_A + 1)));
  const __m512d hi = _mm512_add_pd (r, w);
  const __m512d r2 = _mm512_mul_pd (r, r);
  const __m512d t = _mm512_add_pd (_mm512_sub_pd (w, hi), r);
  const __m512d lo = _mm512_fmadd_pd (kd, _mm512_set1_pd (lt (1)), t);
  const __m512d rr2 = _mm512_mul_pd (r, r2);
  const __m512d p2 = _mm512_fmadd_pd (r, _mm512_set1_pd (lt (LT_A + 4)), _mm512_set1_pd (lt (LT_A + 3)));
  const __m512d y0 = _mm512_fmadd_pd (r2, _mm512_set1_pd (lt (LT_A + 0)), lo);
  const __m512d P = _mm512_fmadd_pd (p2, r2, p1);
  __m512d res = _mm512_add_pd (_mm512_fmadd_pd (rr2, P, y0), hi);
  /* near 1: ix - bits(0x1.ep-1) < 0x3090000000000 (unsigned) */
  const __mmask8 s1 = _mm512_cmplt_epu64_mask (_mm512_sub_epi64 (ix, _mm512_set1_epi64 (0x3fee000000000000LL)),
					       _mm512_set1_epi64 (0x3090000000000LL));
  /* the rest: (ix >> 48) - 0x10 >= 0x7fe0 (unsigned) */
  *sp = _mm512_cmpge_epu64_mask (_mm512_sub_epi64 (_mm512_srli_epi64 (ix, 48), _mm512_set1_epi64 (0x10)),
				 _mm512_set1_epi64 (0x7fe0));
  if (s1)
    {
      const __m512d b0 = _mm512_set1_pd (lt (LT_B + 0));
      const __m512d p27 = _mm512_set1_pd (0x1p27);
      const __m512d r = _mm512_sub_pd (xv, _mm512_set1_pd (1.0));
      __m512d t2 = _mm512_fmadd_pd (r, _mm512_set1_pd (lt (LT_B + 2)), _mm512_set1_pd (lt (LT_B + 1)));
      __m512d t5 = _mm512_fmadd_pd (r, _mm512_set1_pd (lt (LT_B + 5)), _mm512_set1_pd (lt (LT_B + 4)));
      const __m512d rq = _mm512_mul_pd (r, r);
      const __m512d t8 = _mm512_fmadd_pd (r, _mm512_set1_pd (lt (LT_B + 8)), _mm512_set1_pd (lt (LT_B + 7)));
      t2 = _mm512_fmadd_pd (rq, _mm512_set1_pd (lt (LT_B + 3)), t2);
      t5 = _mm512_fmadd_pd (rq, _mm512_set1_pd (lt (LT_B + 6)), t5);
      const __m512d r3 = _mm512_mul_pd (r, rq);
      __m512d q = _mm512_fmadd_pd (rq, _mm512_set1_pd (lt (LT_B + 9)), t8);
      q = _mm512_fmadd_pd (r3, _mm512_set1_pd (lt (LT_B + 10)), q);
      q = _mm512_fmadd_pd (q, r3, t5);
      q = _mm512_fmadd_pd (q, r3, t2);
      const __m512d rw = _mm512_fmadd_pd (r, p27, r);
      const __m512d rhi = _mm512_fnmadd_pd (p27, r, rw);
      const __m512d rh2 = _mm512_mul_pd (rhi, rhi);
      const __m512d rlo = _mm512_sub_pd (r, rhi);
      const __m512d hi1 = _mm512_fmadd_pd (rh2, b0, r);
      const __m512d d = _mm512_sub_pd (r, hi1);
      const __m512d rpr = _mm512_add_pd (r, rhi);
      __m512d lo1 = _mm512_fmadd_pd (rh2, b0, d);
      lo1 = _mm512_fmadd_pd (_mm512_mul_pd (b0, rlo), rpr, lo1);
      const __m512d y1 = _mm512_add_pd (hi1, _mm512_fmadd_pd (q, r3, lo1));
      res = _mm512_mask_blend_pd (s1, res, y1);
      /* log(1) = +0 */
      const __mmask8 one = _mm512_cmpeq_epi64_mask (ix, _mm512_set1_epi64 (0x3ff0000000000000LL));
      res = _mm512_mask_blend_pd (one, res, _mm512_setzero_pd ());
    }
  return res;
}

__attribute__ ((target ("avx512f,avx512dq,fma"))) static void
vlog_avx512 (int n, const double *x, double *y)
{
  int j = 0;
  __mmask8 sp;
  for (; j + 8 <= n; j += 8)
    {
      _mm512_storeu_pd (y + j, vlog8 (_mm512_loadu_pd (x + j), &sp));
      if (__builtin_expect (sp != 0, 0))
	vlog_fix (x + j, y + j, sp);
    }
  if (j < n)
    {
      /* the last one to seven elements, the block filled up with 2 */
      const __mmask8 m = (__mmask8) ((1u << (n - j)) - 1u);
      const __m512d v = _mm512_mask_loadu_pd (_mm512_set1_pd (2.0), m, x + j);
      _mm512_mask_storeu_pd (y + j, m, vlog8 (v, &sp));
      sp &= m;
      if (sp != 0)
	vlog_fix (x + j, y + j, sp);
    }
}

/* Four elements, the same operations; unsigned comparisons as signed ones of
   the numbers with the sign bit flipped, and k to double through 1.5*2^52
   (k is between -1075 and 1024).  */
__attribute__ ((target ("avx2,fma"), always_inline)) static inline __m256d
vlog4 (__m256d xv, unsigned *sp)
{
  const __m256i sgn = _mm256_set1_epi64x ((long long) 0x8000000000000000ULL);
  const __m256d magic = _mm256_set1_pd (0x1.8p52);
  const __m256i ix = _mm256_castpd_si256 (xv);
  const __m256i tmp = _mm256_sub_epi64 (ix, _mm256_set1_epi64x (0x3fe6000000000000LL));
  const __m256i i2 = _mm256_slli_epi64 (_mm256_and_si256 (_mm256_srli_epi64 (tmp, 45),
							  _mm256_set1_epi64x (127)), 1);
  /* k = tmp >> 52 (arithmetic): the upper half of tmp shifted by 20, with
     its sign extended to 64 bits */
  const __m256i k32 = _mm256_shuffle_epi32 (_mm256_srai_epi32 (tmp, 20), _MM_SHUFFLE (3, 3, 1, 1));
  const __m256i k64 = _mm256_blend_epi32 (k32, _mm256_srai_epi32 (k32, 31), 0xAA);
  const __m256d kd = _mm256_sub_pd (_mm256_castsi256_pd (_mm256_add_epi64 (k64, _mm256_castpd_si256 (magic))), magic);
  const __m256d z = _mm256_castsi256_pd (_mm256_sub_epi64 (ix, _mm256_and_si256 (tmp, _mm256_set1_epi64x ((long long) 0xfff0000000000000ULL))));
  /* {invc, logc} of the four elements as four loads (a gather is slow on
     some CPUs with AVX2) */
  const double *T = (const double *) (logtab + LT_T);
  const __m128i ilo = _mm256_castsi256_si128 (i2), ihi = _mm256_extracti128_si256 (i2, 1);
  const __m128d e0 = _mm_load_pd (T + _mm_cvtsi128_si64 (ilo));
  const __m128d e1 = _mm_load_pd (T + _mm_extract_epi64 (ilo, 1));
  const __m128d e2 = _mm_load_pd (T + _mm_cvtsi128_si64 (ihi));
  const __m128d e3 = _mm_load_pd (T + _mm_extract_epi64 (ihi, 1));
  const __m256d e02 = _mm256_insertf128_pd (_mm256_castpd128_pd256 (e0), e2, 1);
  const __m256d e13 = _mm256_insertf128_pd (_mm256_castpd128_pd256 (e1), e3, 1);
  const __m256d invc = _mm256_unpacklo_pd (e02, e13);
  const __m256d logc = _mm256_unpackhi_pd (e02, e13);
  const __m256d w = _mm256_fmadd_pd (kd, _mm256_set1_pd (lt (0)), logc);
  const __m256d r = _mm256_fmadd_pd (z, invc, _mm256_set1_pd (-1.0));
  const __m256d p1 = _mm256_fmadd_pd (r, _mm256_set1_pd (lt (LT_A + 2)), _mm256_set1_pd (lt (LT_A + 1)));
  const __m256d hi = _mm256_add_pd (r, w);
  const __m256d r2 = _mm256_mul_pd (r, r);
  const __m256d t = _mm256_add_pd (_mm256_sub_pd (w, hi), r);
  const __m256d lo = _mm256_fmadd_pd (kd, _mm256_set1_pd (lt (1)), t);
  const __m256d rr2 = _mm256_mul_pd (r, r2);
  const __m256d p2 = _mm256_fmadd_pd (r, _mm256_set1_pd (lt (LT_A + 4)), _mm256_set1_pd (lt (LT_A + 3)));
  const __m256d y0 = _mm256_fmadd_pd (r2, _mm256_set1_pd (lt (LT_A + 0)), lo);
  const __m256d P = _mm256_fmadd_pd (p2, r2, p1);
  __m256d res = _mm256_add_pd (_mm256_fmadd_pd (rr2, P, y0), hi);
  const __m256i d1 = _mm256_xor_si256 (_mm256_sub_epi64 (ix, _mm256_set1_epi64x (0x3fee000000000000LL)), sgn);
  const __m256i s1 = _mm256_cmpgt_epi64 (_mm256_xor_si256 (_mm256_set1_epi64x (0x3090000000000LL), sgn), d1);
  const __m256i d2 = _mm256_xor_si256 (_mm256_sub_epi64 (_mm256_srli_epi64 (ix, 48), _mm256_set1_epi64x (0x10)), sgn);
  const __m256i s2 = _mm256_cmpgt_epi64 (d2, _mm256_xor_si256 (_mm256_set1_epi64x (0x7fdf), sgn));
  *sp = (unsigned) _mm256_movemask_pd (_mm256_castsi256_pd (s2));
  if (!_mm256_testz_si256 (s1, s1))
    {
      const __m256d b0 = _mm256_set1_pd (lt (LT_B + 0));
      const __m256d p27 = _mm256_set1_pd (0x1p27);
      const __m256d r = _mm256_sub_pd (xv, _mm256_set1_pd (1.0));
      __m256d t2 = _mm256_fmadd_pd (r, _mm256_set1_pd (lt (LT_B + 2)), _mm256_set1_pd (lt (LT_B + 1)));
      __m256d t5 = _mm256_fmadd_pd (r, _mm256_set1_pd (lt (LT_B + 5)), _mm256_set1_pd (lt (LT_B + 4)));
      const __m256d rq = _mm256_mul_pd (r, r);
      const __m256d t8 = _mm256_fmadd_pd (r, _mm256_set1_pd (lt (LT_B + 8)), _mm256_set1_pd (lt (LT_B + 7)));
      t2 = _mm256_fmadd_pd (rq, _mm256_set1_pd (lt (LT_B + 3)), t2);
      t5 = _mm256_fmadd_pd (rq, _mm256_set1_pd (lt (LT_B + 6)), t5);
      const __m256d r3 = _mm256_mul_pd (r, rq);
      __m256d q = _mm256_fmadd_pd (rq, _mm256_set1_pd (lt (LT_B + 9)), t8);
      q = _mm256_fmadd_pd (r3, _mm256_set1_pd (lt (LT_B + 10)), q);
      q = _mm256_fmadd_pd (q, r3, t5);
      q = _mm256_fmadd_pd (q, r3, t2);
      const __m256d rw = _mm256_fmadd_pd (r, p27, r);
      const __m256d rhi = _mm256_fnmadd_pd (p27, r, rw);
      const __m256d rh2 = _mm256_mul_pd (rhi, rhi);
      const __m256d rlo = _mm256_sub_pd (r, rhi);
      const __m256d hi1 = _mm256_fmadd_pd (rh2, b0, r);
      const __m256d d = _mm256_sub_pd (r, hi1);
      const __m256d rpr = _mm256_add_pd (r, rhi);
      __m256d lo1 = _mm256_fmadd_pd (rh2, b0, d);
      lo1 = _mm256_fmadd_pd (_mm256_mul_pd (b0, rlo), rpr, lo1);
      const __m256d y1 = _mm256_add_pd (hi1, _mm256_fmadd_pd (q, r3, lo1));
      res = _mm256_blendv_pd (res, y1, _mm256_castsi256_pd (s1));
      const __m256i one = _mm256_cmpeq_epi64 (ix, _mm256_set1_epi64x (0x3ff0000000000000LL));
      res = _mm256_blendv_pd (res, _mm256_setzero_pd (), _mm256_castsi256_pd (one));
    }
  return res;
}

__attribute__ ((target ("avx2,fma"))) static void
vlog_avx2 (int n, const double *x, double *y)
{
  int j = 0;
  unsigned sp;
  for (; j + 4 <= n; j += 4)
    {
      _mm256_storeu_pd (y + j, vlog4 (_mm256_loadu_pd (x + j), &sp));
      if (__builtin_expect (sp != 0, 0))
	vlog_fix (x + j, y + j, sp);
    }
  if (j < n)
    {
      /* the last one to three elements, in a block filled up with 2 */
      double xs[4] = { 2.0, 2.0, 2.0, 2.0 }, ys[4];
      for (int l = 0; j + l < n; l++)
	xs[l] = x[j + l];
      _mm256_storeu_pd (ys, vlog4 (_mm256_loadu_pd (xs), &sp));
      for (int l = 0; j + l < n; l++)
	y[j + l] = ys[l];
      sp &= (1u << (n - j)) - 1u;
      if (sp != 0)
	vlog_fix (x + j, y + j, sp);
    }
}

/* Does f give the bits of log() here? Arguments of the Born radii, of every
   size, near 1 and at the limits of that range, at the limits of the
   intervals of the table, and those left to log(); blocks of every length
   modulo 8.  */
static int
vlog_selftest (void (*f) (int, const double *, double *))
{
  enum { NT = 65536, NB = 256 };
  double a[NB], b[NB], c[NB];
  uint64_t s = 0x9e3779b97f4a7c15ull;
  int blk = 0;
  for (int done = 0; done < NT; done += NB, blk++)
    {
      for (int i = 0; i < NB; i++)
	{
	  s = s * 6364136223846793005ull + 1442695040888963407ull;
	  const double u = (double) (s >> 11) * 0x1p-53; /* [0,1) */
	  s = s * 6364136223846793005ull + 1442695040888963407ull;
	  const double u2 = (double) (s >> 11) * 0x1p-53;
	  const unsigned kind = (unsigned) (s >> 60);
	  uint64_t bits;
	  double v;
	  if (kind < 4)
	    {
	      /* (r - rho)/(r + rho) and (r + rho)/rvdw of the Born radii */
	      const double r = 1.0 + 70.0 * u, rho = 0.5 + 3.0 * u2;
	      v = r > rho ? (r - rho) / (r + rho) : (r + rho) / (1.0 + 3.0 * u2);
	    }
	  else if (kind < 6)
	    v = ldexp (0.5 + 0.5 * u, (int) (u2 * 61.0) - 30);
	  else if (kind < 8)
	    v = 0.9 + 0.2 * u;			/* both limits of the range near 1 */
	  else if (kind < 9)
	    v = 1.0 + (u2 < 0.5 ? -1.0 : 1.0) * ldexp (u, -(int) (u2 * 104.0) % 52);
	  else if (kind < 11)
	    {
	      /* a few units in the last place around the limits of the range
	         near 1, 1, 0.5, 2 and the smallest normal number */
	      static const uint64_t edge[6] = { 0x3fee000000000000ull, 0x3ff1090000000000ull,
						0x3ff0000000000000ull, 0x3fe0000000000000ull,
						0x4000000000000000ull, 0x0010000000000000ull };
	      bits = edge[(int) (u * 6.0)] + (uint64_t) ((int64_t) (u2 * 2001.0) - 1000);
	      memcpy (&v, &bits, sizeof v);
	    }
	  else if (kind < 13)
	    {
	      /* the limits of the intervals of the table, exponents -4..4 */
	      bits = 0x3fe6000000000000ull + (((s >> 33) & 0x7f) << 45)
		     + ((uint64_t) ((int) (u * 9.0) - 4) << 52)
		     + (uint64_t) ((int64_t) (u2 * 17.0) - 8);
	      memcpy (&v, &bits, sizeof v);
	    }
	  else if (kind < 14)
	    {
	      bits = s >> 1;			/* positive, any exponent */
	      memcpy (&v, &bits, sizeof v);
	    }
	  else if (kind < 15)
	    {
	      static const double spec[8] = { 0.0, -0.0, -1.0, INFINITY, -INFINITY, NAN, 0x1p-1060, 0x1.fffffffffffffp1023 };
	      v = spec[(int) (u * 8.0)];
	    }
	  else
	    v = 0.5 + 1.5 * u;
	  a[i] = v;
	}
      const int n = NB - blk % 8;
      memset (c, 0, sizeof c);
      f (n, a, c);
      for (int i = 0; i < n; i++)
	b[i] = libm_log (a[i]);
      if (memcmp (b, c, (size_t) n * sizeof (double)) != 0)
	return 0;
    }
  return 1;
}
#endif /* x86-64 */

/* 0: not decided yet, 1: loop over log(), 2: AVX2/FMA, 3: AVX-512 */
static int vlog_choice = 0;

static int
vlog_decide (void)
{
  int c = 1;
#ifdef GFNFF_VLOG_X86
  const char *env = getenv ("GFNFF_VLOG");
  const int max = env && strcmp (env, "scalar") == 0 ? 1
		  : env && strcmp (env, "avx2") == 0 ? 2 : 3;
  __builtin_cpu_init ();
  if (max >= 3 && __builtin_cpu_supports ("avx512f") && __builtin_cpu_supports ("avx512dq")
      && __builtin_cpu_supports ("fma") && vlog_selftest (vlog_avx512))
    c = 3;
  else if (max >= 2 && __builtin_cpu_supports ("avx2") && __builtin_cpu_supports ("fma")
	   && vlog_selftest (vlog_avx2))
    c = 2;
#endif
  /* threads that get here together all find the same answer */
  __atomic_store_n (&vlog_choice, c, __ATOMIC_RELAXED);
  return c;
}

/* which code gfnff_vlog uses (1: loop over log(), 2: AVX2/FMA, 3: AVX-512) */
int
gfnff_vlog_kind (void)
{
  int c = __atomic_load_n (&vlog_choice, __ATOMIC_RELAXED);
  return c ? c : vlog_decide ();
}

void
gfnff_vlog (int n, const double *x, double *y)
{
  int c = __atomic_load_n (&vlog_choice, __ATOMIC_RELAXED);
  if (__builtin_expect (c == 0, 0))
    c = vlog_decide ();
#ifdef GFNFF_VLOG_X86
  if (c == 3)
    {
      vlog_avx512 (n, x, y);
      return;
    }
  if (c == 2)
    {
      vlog_avx2 (n, x, y);
      return;
    }
#endif
  vlog_scalar (n, x, y);
}

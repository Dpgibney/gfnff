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
 * gfnff_vpow(n, x, y): x[i] = pow(x[i], y) for an array and one exponent,
 * with the values of the pow() of the C library, several elements at a time.
 *
 * The bonded three-body term needs one pow(r, 1.5) per triple of atoms, a few
 * thousand per energy call. The pow() of the GNU C library (2.28 and later)
 * is the one of the Arm Optimized Routines (math/pow.c): log(x) as a sum of
 * two numbers from a table of 128 intervals and a polynomial of degree 7,
 * then exp(y*log(x)) with the table and the polynomial of exp(). pow() is not
 * correctly rounded, so only the same operations give the same bits. On
 * x86-64 CPUs with AVX2 and FMA the library runs it as a fixed sequence of
 * additions, multiplications and fused multiply-adds (the fused ones are those
 * of sysdeps/ieee754/dbl-64/e_pow.c compiled with -mfma -mavx2: the three it
 * asks for and every product that goes directly into a sum). vpow_body()
 * below is that sequence, written as a loop that the compiler turns into
 * vector code for four (AVX2) or eight (AVX-512) numbers at once: a wider
 * vector does the same operations on more elements, so it returns the same
 * bits. It covers positive normal x with 2^-54 <= |y*log(x)| < 512; every
 * other element (zero, negative, subnormal, infinite, NaN, results near 1 or
 * near over- and underflow) is passed to pow() itself, and so is everything if
 * y is zero, tiny, huge or not finite.
 *
 * The first call decides what is used from then on: the vector code only if
 * the CPU has AVX2 and FMA and if it reproduces pow() bit for bit on 65536
 * test values; otherwise a loop over pow(). So on a system whose pow() is
 * another algorithm (another C library, no FMA) the results are still those
 * of that pow(). GFNFF_VPOW=scalar in the environment selects the loop as
 * well; GFNFF_KERNELS=base or avx2 excludes the AVX-512 version.
 *
 * The constants and the table of the logarithm are those of the Arm Optimized
 * Routines (math/pow_log_data.c, N = 128, POW_LOG_POLY_ORDER = 8; Copyright
 * (c) 2018, Arm Limited; SPDX-License-Identifier: MIT OR Apache-2.0 WITH
 * LLVM-exception), which the GNU C Library uses unchanged
 * (sysdeps/ieee754/dbl-64/e_pow_log_data.c); those of the exponential are in
 * gfnff_vexp.c.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void gfnff_vpow (int n, double *x, double y);
int gfnff_vpow_kind (void);

/* pow() of the C library, called through a pointer that is read at every
   call.  A direct call is not safe here: in a program that is optimized at
   link time together with Fortran code, the compiler knows the vector
   functions of the C library (libmvec) for pow() from the Fortran side and
   puts them in place of calls in a loop, and those are rounded differently.  */
static double (*volatile libm_pow) (double, double) = pow;

static void
vpow_scalar (int n, double *x, double y)
{
  for (int i = 0; i < n; i++)
    x[i] = libm_pow (x[i], y);
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)            \
  && !defined(__INTEL_COMPILER)
#define GFNFF_VPOW_X86 1

/* Only what is written: no product merged with a sum beyond the fma() calls
   below; vector code for the loop; an element may be computed whose result is
   not used.  */
#pragma GCC optimize ("O3", "fp-contract=off", "no-math-errno", "no-trapping-math")

#ifdef _OPENMP
#define VPOW_LOOP _Pragma ("omp simd reduction (| : any)")
#else
#define VPOW_LOOP _Pragma ("GCC ivdep")
#endif

/* the table of exp(): 2^(k/128) as two numbers (gfnff_vexp.c) */
#define EXP_N 128
extern const uint64_t gfnff_exptab[2 * EXP_N] __attribute__ ((visibility ("hidden")));

/* log(x) = k*ln2 + log(c) + log1p(z/c - 1) for x = 2^k*z, z in [OFF, 2*OFF),
   with one c per interval j of z: 1/c, log(c) rounded to 2^-43 and the rest
   of log(c) */
#define POW_N 128
#define POW_OFF 0x3fe6955500000000ull
#define LN2HI 0x1.62e42fefa3800p-1
#define LN2LO 0x1.ef35793c76730p-45
/* log1p(r) ~ r + A0 r^2 + r^3 (A1 + A2 r + A3 r^2 + ...) (scaled for the way
   the terms are put together below) */
#define A0 -0x1p-1
#define A1 -0x1.555555555556p-1
#define A2 0x1.0000000000006p-1
#define A3 0x1.999999959554ep-1
#define A4 -0x1.555555529a47ap-1
#define A5 -0x1.2495b9b4845e9p+0
#define A6 0x1.0002b8b263fc3p+0

static const double pow_invc[POW_N] __attribute__ ((aligned (64))) = {
  0x1.6a00000000000p+0, 0x1.6800000000000p+0, 0x1.6600000000000p+0,
  0x1.6400000000000p+0, 0x1.6200000000000p+0, 0x1.6000000000000p+0,
  0x1.5e00000000000p+0, 0x1.5c00000000000p+0, 0x1.5a00000000000p+0,
  0x1.5800000000000p+0, 0x1.5600000000000p+0, 0x1.5600000000000p+0,
  0x1.5400000000000p+0, 0x1.5200000000000p+0, 0x1.5000000000000p+0,
  0x1.4e00000000000p+0, 0x1.4c00000000000p+0, 0x1.4a00000000000p+0,
  0x1.4a00000000000p+0, 0x1.4800000000000p+0, 0x1.4600000000000p+0,
  0x1.4400000000000p+0, 0x1.4200000000000p+0, 0x1.4000000000000p+0,
  0x1.4000000000000p+0, 0x1.3e00000000000p+0, 0x1.3c00000000000p+0,
  0x1.3a00000000000p+0, 0x1.3a00000000000p+0, 0x1.3800000000000p+0,
  0x1.3600000000000p+0, 0x1.3400000000000p+0, 0x1.3400000000000p+0,
  0x1.3200000000000p+0, 0x1.3000000000000p+0, 0x1.3000000000000p+0,
  0x1.2e00000000000p+0, 0x1.2c00000000000p+0, 0x1.2c00000000000p+0,
  0x1.2a00000000000p+0, 0x1.2800000000000p+0, 0x1.2600000000000p+0,
  0x1.2600000000000p+0, 0x1.2400000000000p+0, 0x1.2400000000000p+0,
  0x1.2200000000000p+0, 0x1.2000000000000p+0, 0x1.2000000000000p+0,
  0x1.1e00000000000p+0, 0x1.1c00000000000p+0, 0x1.1c00000000000p+0,
  0x1.1a00000000000p+0, 0x1.1a00000000000p+0, 0x1.1800000000000p+0,
  0x1.1600000000000p+0, 0x1.1600000000000p+0, 0x1.1400000000000p+0,
  0x1.1400000000000p+0, 0x1.1200000000000p+0, 0x1.1000000000000p+0,
  0x1.1000000000000p+0, 0x1.0e00000000000p+0, 0x1.0e00000000000p+0,
  0x1.0c00000000000p+0, 0x1.0c00000000000p+0, 0x1.0a00000000000p+0,
  0x1.0a00000000000p+0, 0x1.0800000000000p+0, 0x1.0800000000000p+0,
  0x1.0600000000000p+0, 0x1.0400000000000p+0, 0x1.0400000000000p+0,
  0x1.0200000000000p+0, 0x1.0200000000000p+0, 0x1.0000000000000p+0,
  0x1.0000000000000p+0, 0x1.fc00000000000p-1, 0x1.f800000000000p-1,
  0x1.f400000000000p-1, 0x1.f000000000000p-1, 0x1.ec00000000000p-1,
  0x1.e800000000000p-1, 0x1.e400000000000p-1, 0x1.e200000000000p-1,
  0x1.de00000000000p-1, 0x1.da00000000000p-1, 0x1.d600000000000p-1,
  0x1.d400000000000p-1, 0x1.d000000000000p-1, 0x1.cc00000000000p-1,
  0x1.ca00000000000p-1, 0x1.c600000000000p-1, 0x1.c400000000000p-1,
  0x1.c000000000000p-1, 0x1.be00000000000p-1, 0x1.ba00000000000p-1,
  0x1.b800000000000p-1, 0x1.b400000000000p-1, 0x1.b200000000000p-1,
  0x1.ae00000000000p-1, 0x1.ac00000000000p-1, 0x1.aa00000000000p-1,
  0x1.a600000000000p-1, 0x1.a400000000000p-1, 0x1.a000000000000p-1,
  0x1.9e00000000000p-1, 0x1.9c00000000000p-1, 0x1.9a00000000000p-1,
  0x1.9600000000000p-1, 0x1.9400000000000p-1, 0x1.9200000000000p-1,
  0x1.9000000000000p-1, 0x1.8c00000000000p-1, 0x1.8a00000000000p-1,
  0x1.8800000000000p-1, 0x1.8600000000000p-1, 0x1.8400000000000p-1,
  0x1.8200000000000p-1, 0x1.7e00000000000p-1, 0x1.7c00000000000p-1,
  0x1.7a00000000000p-1, 0x1.7800000000000p-1, 0x1.7600000000000p-1,
  0x1.7400000000000p-1, 0x1.7200000000000p-1, 0x1.7000000000000p-1,
  0x1.6e00000000000p-1, 0x1.6c00000000000p-1,
};

static const double pow_logc[POW_N] __attribute__ ((aligned (64))) = {
  -0x1.62c82f2b9c800p-2, -0x1.5d1bdbf580800p-2, -0x1.5767717455800p-2,
  -0x1.51aad872df800p-2, -0x1.4be5f95777800p-2, -0x1.4618bc21c6000p-2,
  -0x1.404308686a800p-2, -0x1.3a64c55694800p-2, -0x1.347dd9a988000p-2,
  -0x1.2e8e2bae12000p-2, -0x1.2895a13de8800p-2, -0x1.2895a13de8800p-2,
  -0x1.22941fbcf7800p-2, -0x1.1c898c1699800p-2, -0x1.1675cababa800p-2,
  -0x1.1058bf9ae4800p-2, -0x1.0a324e2739000p-2, -0x1.0402594b4d000p-2,
  -0x1.0402594b4d000p-2, -0x1.fb9186d5e4000p-3, -0x1.ef0adcbdc6000p-3,
  -0x1.e27076e2af000p-3, -0x1.d5c216b4fc000p-3, -0x1.c8ff7c79aa000p-3,
  -0x1.c8ff7c79aa000p-3, -0x1.bc286742d9000p-3, -0x1.af3c94e80c000p-3,
  -0x1.a23bc1fe2b000p-3, -0x1.a23bc1fe2b000p-3, -0x1.9525a9cf45000p-3,
  -0x1.87fa06520d000p-3, -0x1.7ab890210e000p-3, -0x1.7ab890210e000p-3,
  -0x1.6d60fe719d000p-3, -0x1.5ff3070a79000p-3, -0x1.5ff3070a79000p-3,
  -0x1.526e5e3a1b000p-3, -0x1.44d2b6ccb8000p-3, -0x1.44d2b6ccb8000p-3,
  -0x1.371fc201e9000p-3, -0x1.29552f81ff000p-3, -0x1.1b72ad52f6000p-3,
  -0x1.1b72ad52f6000p-3, -0x1.0d77e7cd09000p-3, -0x1.0d77e7cd09000p-3,
  -0x1.fec9131dbe000p-4, -0x1.e27076e2b0000p-4, -0x1.e27076e2b0000p-4,
  -0x1.c5e548f5bc000p-4, -0x1.a926d3a4ae000p-4, -0x1.a926d3a4ae000p-4,
  -0x1.8c345d631a000p-4, -0x1.8c345d631a000p-4, -0x1.6f0d28ae56000p-4,
  -0x1.51b073f062000p-4, -0x1.51b073f062000p-4, -0x1.341d7961be000p-4,
  -0x1.341d7961be000p-4, -0x1.16536eea38000p-4, -0x1.f0a30c0118000p-5,
  -0x1.f0a30c0118000p-5, -0x1.b42dd71198000p-5, -0x1.b42dd71198000p-5,
  -0x1.77458f632c000p-5, -0x1.77458f632c000p-5, -0x1.39e87b9fec000p-5,
  -0x1.39e87b9fec000p-5, -0x1.f829b0e780000p-6, -0x1.f829b0e780000p-6,
  -0x1.7b91b07d58000p-6, -0x1.fc0a8b0fc0000p-7, -0x1.fc0a8b0fc0000p-7,
  -0x1.fe02a6b100000p-8, -0x1.fe02a6b100000p-8, 0x0.0000000000000p+0,
  0x0.0000000000000p+0, 0x1.0101575890000p-7, 0x1.0205658938000p-6,
  0x1.8492528c90000p-6, 0x1.0415d89e74000p-5, 0x1.466aed42e0000p-5,
  0x1.894aa149fc000p-5, 0x1.ccb73cdddc000p-5, 0x1.eea31c006c000p-5,
  0x1.1973bd1466000p-4, 0x1.3bdf5a7d1e000p-4, 0x1.5e95a4d97a000p-4,
  0x1.700d30aeac000p-4, 0x1.9335e5d594000p-4, 0x1.b6ac88dad6000p-4,
  0x1.c885801bc4000p-4, 0x1.ec739830a2000p-4, 0x1.fe89139dbe000p-4,
  0x1.1178e8227e000p-3, 0x1.1aa2b7e23f000p-3, 0x1.2d1610c868000p-3,
  0x1.365fcb0159000p-3, 0x1.4913d8333b000p-3, 0x1.527e5e4a1b000p-3,
  0x1.6574ebe8c1000p-3, 0x1.6f0128b757000p-3, 0x1.7898d85445000p-3,
  0x1.8beafeb390000p-3, 0x1.95a5adcf70000p-3, 0x1.a93ed3c8ae000p-3,
  0x1.b31d8575bd000p-3, 0x1.bd087383be000p-3, 0x1.c6ffbc6f01000p-3,
  0x1.db13db0d49000p-3, 0x1.e530effe71000p-3, 0x1.ef5ade4dd0000p-3,
  0x1.f991c6cb3b000p-3, 0x1.07138604d5800p-2, 0x1.0c42d67616000p-2,
  0x1.1178e8227e800p-2, 0x1.16b5ccbacf800p-2, 0x1.1bf99635a6800p-2,
  0x1.214456d0eb800p-2, 0x1.2bef07cdc9000p-2, 0x1.314f1e1d36000p-2,
  0x1.36b6776be1000p-2, 0x1.3c25277333000p-2, 0x1.419b423d5e800p-2,
  0x1.4718dc271c800p-2, 0x1.4c9e09e173000p-2, 0x1.522ae0738a000p-2,
  0x1.57bf753c8d000p-2, 0x1.5d5bddf596000p-2,
};

static const double pow_logctail[POW_N] __attribute__ ((aligned (64))) = {
  0x1.ab42428375680p-48, -0x1.ca508d8e0f720p-46, -0x1.362a4d5b6506dp-45,
  -0x1.684e49eb067d5p-49, -0x1.41b6993293ee0p-47, 0x1.3d82f484c84ccp-46,
  0x1.c42f3ed820b3ap-50, 0x1.0b1c686519460p-45, 0x1.5594dd4c58092p-45,
  0x1.67b1e99b72bd8p-45, 0x1.5ca14b6cfb03fp-46, 0x1.5ca14b6cfb03fp-46,
  -0x1.65a242853da76p-46, -0x1.fafbc68e75404p-46, 0x1.f1fc63382a8f0p-46,
  -0x1.6a8c4fd055a66p-45, -0x1.c6bee7ef4030ep-47, -0x1.036b89ef42d7fp-48,
  -0x1.036b89ef42d7fp-48, 0x1.d572aab993c87p-47, 0x1.b26b79c86af24p-45,
  -0x1.72f4f543fff10p-46, 0x1.1ba91bbca681bp-45, 0x1.7794f689f8434p-45,
  0x1.7794f689f8434p-45, 0x1.94eb0318bb78fp-46, 0x1.a4e633fcd9066p-52,
  -0x1.58c64dc46c1eap-45, -0x1.58c64dc46c1eap-45, -0x1.ad1d904c1d4e3p-45,
  0x1.bbdbf7fdbfa09p-45, 0x1.bdb9072534a58p-45, 0x1.bdb9072534a58p-45,
  -0x1.0e46aa3b2e266p-46, -0x1.e9e439f105039p-46, -0x1.e9e439f105039p-46,
  -0x1.0de8b90075b8fp-45, 0x1.70cc16135783cp-46, 0x1.70cc16135783cp-46,
  0x1.178864d27543ap-48, -0x1.48d301771c408p-45, -0x1.e80a41811a396p-45,
  -0x1.e80a41811a396p-45, 0x1.a699688e85bf4p-47, 0x1.a699688e85bf4p-47,
  -0x1.575545ca333f2p-45, 0x1.a342c2af0003cp-45, 0x1.a342c2af0003cp-45,
  -0x1.d0c57585fbe06p-46, 0x1.53935e85baac8p-45, 0x1.53935e85baac8p-45,
  0x1.37c294d2f5668p-46, 0x1.37c294d2f5668p-46, -0x1.69737c93373dap-45,
  0x1.f025b61c65e57p-46, 0x1.f025b61c65e57p-46, 0x1.c5edaccf913dfp-45,
  0x1.c5edaccf913dfp-45, 0x1.47c5e768fa309p-46, 0x1.d599e83368e91p-45,
  0x1.d599e83368e91p-45, 0x1.c827ae5d6704cp-46, 0x1.c827ae5d6704cp-46,
  -0x1.cfc4634f2a1eep-45, -0x1.cfc4634f2a1eep-45, 0x1.502b7f526feaap-48,
  0x1.502b7f526feaap-48, -0x1.980267c7e09e4p-45, -0x1.980267c7e09e4p-45,
  -0x1.88d5493faa639p-45, -0x1.f1e7cf6d3a69cp-50, -0x1.f1e7cf6d3a69cp-50,
  -0x1.9e23f0dda40e4p-46, -0x1.9e23f0dda40e4p-46, 0x0.0000000000000p+0,
  0x0.0000000000000p+0, -0x1.0c76b999d2be8p-46, -0x1.3dc5b06e2f7d2p-45,
  -0x1.aa0ba325a0c34p-45, 0x1.111c05cf1d753p-47, -0x1.c167375bdfd28p-45,
  -0x1.97995d05a267dp-46, -0x1.a68f247d82807p-46, -0x1.e113e4fc93b7bp-47,
  -0x1.5325d560d9e9bp-45, 0x1.cc85ea5db4ed7p-45, -0x1.c69063c5d1d1ep-45,
  0x1.c1e8da99ded32p-49, 0x1.3115c3abd47dap-45, -0x1.390802bf768e5p-46,
  0x1.646d1c65aacd3p-45, -0x1.dc068afe645e0p-45, -0x1.534d64fa10afdp-45,
  0x1.1ef78ce2d07f2p-45, 0x1.ca78e44389934p-45, 0x1.39d6ccb81b4a1p-47,
  0x1.62fa8234b7289p-51, 0x1.5837954fdb678p-45, 0x1.633e8e5697dc7p-45,
  0x1.9cf8b2c3c2e78p-46, -0x1.5118de59c21e1p-45, -0x1.c661070914305p-46,
  -0x1.73d54aae92cd1p-47, 0x1.7f22858a0ff6fp-47, -0x1.8724350562169p-45,
  -0x1.c358d4eace1aap-47, -0x1.d4bc4595412b6p-45, -0x1.1ec72c5962bd2p-48,
  -0x1.aff2af715b035p-45, 0x1.212276041f430p-51, -0x1.a211565bb8e11p-51,
  0x1.bcbecca0cdf30p-46, 0x1.89cdb16ed4e91p-48, 0x1.7188b163ceae9p-45,
  -0x1.c210e63a5f01cp-45, 0x1.b9acdf7a51681p-45, 0x1.ca6ed5147bdb7p-45,
  0x1.a87deba46baeap-47, 0x1.a9cfa4a5004f4p-45, -0x1.8e27ad3213cb8p-45,
  0x1.16ecdb0f177c8p-46, 0x1.83b54b606bd5cp-46, 0x1.8e436ec90e09dp-47,
  -0x1.f27ce0967d675p-45, -0x1.e20891b0ad8a4p-45, 0x1.ebe708164c759p-45,
  0x1.fadedee5d40efp-46, -0x1.a0b2a08a465dcp-47,
};

/* N/ln2, -ln2/N in two parts, the rounding shift 1.5*2^52 and the polynomial
   of exp() (as in gfnff_vexp.c) */
#define INVLN2N 0x1.71547652b82fep+7
#define NEGLN2HIN -0x1.62e42fefa0000p-8
#define NEGLN2LON -0x1.cf79abc9e3b3ap-47
#define SHIFT 0x1.8p52
#define C2 0x1.ffffffffffdbdp-2
#define C3 0x1.555555555543cp-3
#define C4 0x1.55555cf172b91p-5
#define C5 0x1.1111167a4d017p-7

#define ALWAYS_INLINE static inline __attribute__ ((always_inline))
#define FMA(a, b, c) __builtin_fma (a, b, c)

ALWAYS_INLINE uint64_t
asu (double d)
{
  uint64_t u;
  memcpy (&u, &d, sizeof u);
  return u;
}

ALWAYS_INLINE double
asd (uint64_t u)
{
  double d;
  memcpy (&d, &u, sizeof d);
  return d;
}

/* elements between two looks at the flags of the ones left to pow() */
#define VPOW_BLK 64

ALWAYS_INLINE void
vpow_body (int n, double *restrict x, double y)
{
  uint64_t left[VPOW_BLK];
  for (int b = 0; b < n; b += VPOW_BLK)
    {
      int m = n - b < VPOW_BLK ? n - b : VPOW_BLK;
      double *restrict xb = x + b;
      uint64_t any = 0;
      VPOW_LOOP
      for (int i = 0; i < m; i++)
	{
	  /* log(x) = ylog + tail */
	  double xv = xb[i];
	  uint64_t ix = asu (xv);
	  uint64_t tmp = ix - POW_OFF;
	  uint64_t j = (tmp >> 45) & (POW_N - 1);
	  int32_t k = (int32_t) (tmp >> 32) >> 20;	/* exponent, with sign */
	  double z = asd (ix - (tmp & 0xfff0000000000000ull));
	  double kd = (double) k;
	  double r = FMA (z, pow_invc[j], -1.0);	/* exact */
	  double t1 = FMA (kd, LN2HI, pow_logc[j]);
	  double t2 = t1 + r;
	  double lo1 = FMA (kd, LN2LO, pow_logctail[j]);
	  double lo2 = (t1 - t2) + r;
	  double ar = A0 * r;
	  double ar2 = r * ar;
	  double ar3 = r * ar2;
	  double hi = t2 + ar2;
	  double lo3 = FMA (ar, r, -ar2);
	  double lo4 = (t2 - hi) + ar2;
	  double q12 = FMA (r, A2, A1);
	  double q34 = FMA (r, A4, A3);
	  double q56 = FMA (r, A6, A5);
	  double q = FMA (q56, ar2, q34);
	  double p = FMA (ar2, q, q12);
	  double s = ((lo1 + lo2) + lo3) + lo4;
	  double lo = FMA (ar3, p, s);
	  double ylog = hi + lo;
	  double tail = (hi - ylog) + lo;
	  /* y*log(x) = ehi + elo */
	  double ehi = y * ylog;
	  double elo = FMA (y, tail, FMA (ylog, y, -ehi));
	  /* exp(ehi + elo) = 2^(kk/N) * exp(rr) */
	  double kd2 = FMA (ehi, INVLN2N, SHIFT);
	  uint64_t ki = asu (kd2);
	  kd2 = kd2 - SHIFT;
	  double rr = FMA (kd2, NEGLN2HIN, ehi);
	  rr = FMA (kd2, NEGLN2LON, rr);
	  rr = elo + rr;
	  uint64_t idx = 2 * (ki & (EXP_N - 1));
	  double etail = asd (gfnff_exptab[idx]);
	  double scale = asd (gfnff_exptab[idx + 1] + (ki << 45));
	  double p23 = FMA (rr, C3, C2);
	  double t = rr + etail;
	  double r2 = rr * rr;
	  double p45 = FMA (rr, C5, C4);
	  double u = FMA (p23, r2, t);
	  double r4 = r2 * r2;
	  double tm = FMA (p45, r4, u);
	  double res = FMA (scale, tm, scale);
	  /* left to pow(): x is not a positive normal number, or |ehi| is not
	     in [2^-54, 512) (biased exponent 0x3c9 to 0x407) */
	  uint64_t f = (uint64_t) (((ix >> 52) - 1) > 0x7fd)
		       | (uint64_t) ((((asu (ehi) >> 52) & 0x7ff) - 0x3c9) > 0x3e);
	  left[i] = f;
	  any |= f;
	  xb[i] = f ? xv : res;
	}
      if (__builtin_expect (any != 0, 0))
	for (int i = 0; i < m; i++)
	  if (left[i])
	    xb[i] = libm_pow (xb[i], y);
    }
}

__attribute__ ((target ("avx2,fma"))) static void
vpow_avx2 (int n, double *x, double y)
{
  vpow_body (n, x, y);
}

__attribute__ ((target ("avx512f,avx512dq,avx512vl,avx512bw,fma,prefer-vector-width=512")))
static void
vpow_avx512 (int n, double *x, double y)
{
  vpow_body (n, x, y);
}

/* Does the code above give the bits of pow() here? Bases of every size and
   kind, with the exponent of the three-body term and a few others. */
static int
vpow_selftest (void (*vpow) (int, double *, double))
{
  enum { NT = 65536, NB = 256 };
  static const double ys[4] = { 1.5, -1.5, 0.3, 7.0 };
  double a[NB], b[NB];
  uint64_t s = 0x9e3779b97f4a7c15ull;
  for (int done = 0; done < NT; done += NB)
    {
      double y = ys[(done / NB) & 3];
      for (int i = 0; i < NB; i++)
	{
	  s = s * 6364136223846793005ull + 1442695040888963407ull;
	  double u = (double) (s >> 11) * 0x1p-53;	/* [0,1) */
	  s = s * 6364136223846793005ull + 1442695040888963407ull;
	  unsigned kind = (unsigned) (s >> 60);
	  double v;
	  if (kind < 8)
	    v = 1.0 + 1.0e7 * u * u * u;	/* products of three squared distances */
	  else if (kind < 11)
	    v = ldexp (1.0 + u, (int) ((s >> 40) % 2098) - 1074);	/* any size */
	  else if (kind < 13)
	    v = 0.5 + u;
	  else if (kind < 14)
	    v = 1.0 + (u - 0.5) * 0x1p-40;	/* results near 1 */
	  else if (kind < 15)
	    v = ldexp (u, -1060);	/* subnormal */
	  else
	    v = 10.0 - 20.0 * u;	/* negative ones */
	  a[i] = v;
	  b[i] = v;
	}
      vpow (NB, a, y);
      for (int i = 0; i < NB; i++)
	b[i] = libm_pow (b[i], y);
      if (memcmp (a, b, sizeof a) != 0)
	return 0;
    }
  return 1;
}
#endif /* x86-64 */

/* 0: not decided yet, 1: loop over pow(), 2: AVX2/FMA code, 3: AVX-512 code */
static int vpow_choice = 0;

static int
vpow_decide (void)
{
  int c = 1;
#ifdef GFNFF_VPOW_X86
  const char *env = getenv ("GFNFF_VPOW");
  if (!(env && strcmp (env, "scalar") == 0))
    {
      const char *lev = getenv ("GFNFF_KERNELS");
      int wide = !(lev && (strcmp (lev, "base") == 0 || strcmp (lev, "avx2") == 0));
      __builtin_cpu_init ();
      if (__builtin_cpu_supports ("avx2") && __builtin_cpu_supports ("fma"))
	{
	  if (wide && __builtin_cpu_supports ("avx512f")
	      && __builtin_cpu_supports ("avx512dq")
	      && __builtin_cpu_supports ("avx512vl")
	      && __builtin_cpu_supports ("avx512bw") && vpow_selftest (vpow_avx512))
	    c = 3;
	  else if (vpow_selftest (vpow_avx2))
	    c = 2;
	}
    }
#endif
  /* threads that get here together all find the same answer */
  __atomic_store_n (&vpow_choice, c, __ATOMIC_RELAXED);
  return c;
}

/* which code gfnff_vpow uses (1: loop over pow(), 2: AVX2/FMA, 3: AVX-512) */
int
gfnff_vpow_kind (void)
{
  int c = __atomic_load_n (&vpow_choice, __ATOMIC_RELAXED);
  return c ? c : vpow_decide ();
}

void
gfnff_vpow (int n, double *x, double y)
{
  int c = __atomic_load_n (&vpow_choice, __ATOMIC_RELAXED);
  if (__builtin_expect (c == 0, 0))
    c = vpow_decide ();
#ifdef GFNFF_VPOW_X86
  /* y zero, tiny (below 2^-65), huge (2^63 and above) or not finite: pow()
     itself has other code for these */
  if (c > 1 && ((asu (y) >> 52) & 0x7ff) - 0x3be < 0x80)
    {
      if (c == 3)
	vpow_avx512 (n, x, y);
      else
	vpow_avx2 (n, x, y);
      return;
    }
#endif
  vpow_scalar (n, x, y);
}

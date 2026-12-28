# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# Copyright(C) 2026 Philipp Arras

"""Accuracy of ducc0.fft against an independent reference.

The reference is a DFT in long double that uses no FFT library: Cooley-Tukey on
the smallest prime factor, a naive DFT (pairwise summation) for primes up to
1500, Bluestein with power-of-2 transforms for larger primes; all angles are
reduced exactly in integers. The error measure is the relative L2 error, which
must stay below C*log2(N)*(eps of the precision ducc computes in).

ducc chooses its algorithm by rules, so several code paths are reached only at
particular lengths. The lengths below are chosen to reach each of them; vl is
the SIMD width (f64: 2/4/8, f32: 4/8/16 lanes for SSE2/AVX2/AVX-512), so the
lists cover every width.

Complex, single contiguous 1-D transforms (plan with vectorize=true):
  1..13 except 6,10,12     codelet radices 2,3,4,5,7,8,9,11,13 alone
  6, 10, 12, 14            multipass of codelets (below 16: no SoA plan)
  15 105 143 1287 2187 3125 15015
                           odd: planar multipass (codelet passes on re/im planes)
  17 19 23 29 31 37 41 43 47
                           generic odd radix alone
  51 323 2021 (43*47)      planar multipass with the generic odd radix
  327 (3*109) 339 (3*113)  multipass with a Rader pass inside (not planar)
  381 (3*127)              multipass with a Bluestein pass inside (last pass, ido=1)
  12769 (113^2) 15481 (113*137) 16637 (127*131)
                           Rader / Bluestein passes with ido > 1 (not the last factor)
  53 61 73 89 97 101 109 113 1009 7681 65537
                           Rader: whole prime, (p-1)%4==0 and 13-smooth
  59 127 137 1013 4099
                           Bluestein: the other primes (137: 136=8*17)
  16 32 64 ... 2^17, 48 96 768 6144 3*2^15, 100 1000 10^4 10^5, 30030
                           SoA plan cfftp_soa at the widest vl with N%vl==0
                           and N>=max(vl^2,16): the full width from 64 (f64)
                           resp. 256 (f32) on, half / quarter width below
  18 20 30 36 50 72 500 4374 6250
                           SoA plan at half / quarter width (N%vl != 0)
  34 (2*17) 76 (4*19) 184 (8*23)
                           SoA plan whose inner length M is a prime for the
                           generic odd radix (on SIMD data)
  1808 (16*113) 2032 (16*127)
                           the same with a Rader / Bluestein prime
  144 2592 (2^5*3^4)       SoA plan with radix-9 passes next to power-of-two
                           ones (factorize takes 9 also for even lengths)
  2304 6912 (2^8*3^3)      SoA plan in L2 that moves a radix 8 or 4 behind the 9
                           to fuse it with the final step
Four-step plan cfftp_fourstep (make_pass, vectorize, split N=n1*n2 with
16<=n1<=n2; steps via general_axis): on one thread for N>=131072 with
N%16 != 0; on 2 threads for data of more than 2*L2, on 3 and more once the
cost model says so (about 600 KB on 3, 300-400 KB on 4-8 threads; with the
pool's parallel_region_cost_ns()):
  177147 (3^11), 354294    N%16 != 0, one thread (contiguous and strided)
  2^17, 75000              with 4 threads (75000 = 8*3*5^5: below 131072)
  10^6                     with 2 threads
  131221, 65539 (primes)   as the sub-plan of Rader (131220 = 4*3^8*5, N%16 != 0)
                           resp., with threads, of Bluestein (length 131712)
N-D (general_nd):
  (1, 531441) f64, (1, 1594323) f32
                           cfft_multipass split into two nested passes (>8 MB)
  (4096, 256)[:, :32] f64, (4096, 512)[:, :64] f32, nthreads 4
                           four-step along an axis at a critical stride
                           (general_nd, c2c_fourstep)
  (6, 1024) axis 1         contiguous lines on the row-wise SoA path
  (16, 60), (33, 17), (5, 7, 9)
                           SIMD over lines, strided and contiguous axes
  (16, 61), (16, 137) axis 1
                           SIMD over lines of a prime length: Rader, Bluestein
                           ((33, 17): generic odd radix)
  (15, 15) axes (0, 1)     lines left over after the full-width groups at half
                           and quarter width (15 = 8+4+2+1), both kinds of axes
  (8, 72) axes (0, 1)      lines of an even length with a radix-9 pass (72: 8 9)
  Bunches of 16-64 lines (lines_per_bunch) at a critical stride: multiples
  of 4 KB (the four-step cases above, (20, 256) below), multiples of 1 KB only
  in arrays of several MB; on one thread also strides of 4 KB and more in
  arrays larger than the last-level cache (not on Apple M). All take the same
  walk.
  (32, 32, 32), nthreads 2 lines spread over several threads (thread_count's
                           cost model: from about 180 KB on 2 threads)
Real (rfftpass make_pass; 1-D: vectorize=true, N-D lines: false):
  1..13, 6, 10, 12         rfftpR codelets 2,3,4,5,7,9,11,13 and multipass
  32 64 100 128 1024 4096 12288 4374 65536 100000 2^20
                           rfftp_complexify (even, N >= 4*vl)
  17 19 23 31 47 51        generic real radix (prime < 50), alone and inside
  53 127 137 139 411 1009  rfftpblue (larger prime factor)
  323 19043 (137*139)      generic radix / rfftpblue with ido > 1
                           rfftpblue transforms pairs of real sequences for
                           index 0: 411 a pair and a single one (l1=3), N-D
                           lines of 274 (2*137) only a pair (l1=2), else single
  15 105 3125 15015        real multipass
  2^20 78732 118098, nthreads 4
                           1-D r2c/c2r with threads: its complex FFT of length
                           N/2 (2^19, 2*3^9, 3^10) is a four-step plan (78732
                           f32: not), and the pair loops (for_pairs) run on
                           its threads, too
  N-D lines of 14 274 1000 1022 1024 2048 20000
                           real passes (1000, 1024, 2048, 14, 274), complexify
                           without SIMD (1022 has factor 73, 20000 > 10000)
  (2, 20000), (2, 300000) axis 1
                           r2c/c2r, contiguous lines (line_groups, as in
                           general_axis): one at a time on the vectorize=true
                           plan, which is rowwise (rfftp_complexify of a SoA
                           plan); lines whose plan is not rowwise: SIMD over
                           fewer lines if a full group exceeds L2, one at a
                           time if even two do
  (20, 256) axis 0, complex side contiguous along the axis
                           long double (vl=1): bunches of single lines at a
                           critical stride, never repacked in the array
  (512, 128) axis 0, nthreads 2
                           r2c lines spread over several threads (f32: 256 KB)
DCT/DST/Hartley (fft.h; lengths len_r2r, odd and even, with primes 17, 127, 137):
  DCT-1 / DST-1 via a real FFT of length 2(N-1) / 2(N+1), types 2 and 3 via one
  of length N, type 4 via a complex FFT of length N/2 (N even) or a real FFT of
  length N (N odd), Hartley/FHT via a real FFT of length N.
Long double runs everything on the scalar passes (no SIMD).
"""

# NOTE: whenever this code generates integer ranges that are multiplied
# to other integer ranges and could potentially overflow on int32,
# be sure to specify dtype=np.int64!

import ducc0
import ducc0.fft as fft
import math
import numpy as np
import platform
import pytest

pmp = pytest.mark.parametrize

on_windows = ("microsoft" in platform.uname()[3].lower() or
              platform.system() == "Windows")
on_arm = ("arm" in platform.machine().lower())
on_ppc64le = ("ppc64le" in platform.machine().lower())
true_long_double = (np.longdouble != np.float64
                    and not (on_windows or on_arm or on_ppc64le))
dtypes = [np.float32, np.float64]
if true_long_double and ducc0.__wrapper__ != "nanobind":
    dtypes += [np.longdouble]
ctype = {np.float32: np.complex64, np.float64: np.complex128,
         np.longdouble: np.clongdouble}

LD = np.longdouble
PI = LD("3.14159265358979323846264338327950288")
C_BOUND = 2.  # error bound: C_BOUND*log2(N)*eps
NAIVE_MAX = 1500


def _cis(num, den):
    """exp(-2*pi*i*num/den) for integer num in long double"""
    a = 2*PI*(np.asarray(num) % den).astype(LD)/den
    return np.cos(a) - 1j*np.sin(a)


def _dft(x):
    """forward DFT along the last axis of a clongdouble array"""
    n = x.shape[-1]
    p = next((q for q in range(2, math.isqrt(n)+1) if n % q == 0), n)
    if p == n and n <= NAIVE_MAX:  # naive
        return (x[..., None, :]*_cis(np.outer(np.arange(n,dtype=np.int64), np.arange(n,dtype=np.int64)), n)).sum(axis=-1)
    if p == n:  # Bluestein: x[j]*a[j] convolved with conj(a), a[j] = exp(-i*pi*j^2/n)
        L, a = 1 << (2*n-1).bit_length(), _cis(np.arange(n,dtype=np.int64)**2, 2*n)
        u = np.zeros(x.shape[:-1]+(L,), dtype=np.clongdouble)
        v = np.zeros(L, dtype=np.clongdouble)
        u[..., :n], v[:n], v[L-n+1:] = x*a, np.conj(a), np.conj(a[:0:-1])
        return a*np.conj(_dft(np.conj(_dft(u)*_dft(v))))[..., :n]/L
    # Cooley-Tukey, n = p*m: DFT_m of x[r::p], twiddles, DFT_p over r
    m = n//p
    sub = _dft(x.reshape(x.shape[:-1]+(m, p)).swapaxes(-1, -2))
    sub = sub*_cis(np.outer(np.arange(p,dtype=np.int64), np.arange(m,dtype=np.int64)), n)
    return (_cis(np.outer(np.arange(p,dtype=np.int64), np.arange(p,dtype=np.int64)), p) @ sub).reshape(x.shape)


def ref_dft(x, forward):
    """unnormalised DFT along the last axis in long double"""
    x = np.asarray(x).astype(np.clongdouble)
    return _dft(x) if forward else np.conj(_dft(np.conj(x)))


def ref_nd(x, axes, forward):
    """N-D DFT in long double along the given axes"""
    res = np.asarray(x).astype(np.clongdouble)
    for ax in axes:
        res = np.moveaxis(ref_dft(np.moveaxis(res, ax, -1), forward), -1, ax)
    return res


def check(res, ref, dtype, n, what, cbound=C_BOUND):
    res = np.asarray(res).astype(np.clongdouble if np.iscomplexobj(res) else LD)
    err = np.sqrt(np.sum(np.abs(res-ref)**2)/np.sum(np.abs(ref)**2))
    bound = cbound*max(1., np.log2(n))*np.finfo(dtype).eps
    assert err <= bound, f"{what}: rel. L2 error {float(err):.3g} > {float(bound):.3g}"


def scale(inorm, n):
    return LD(1) if inorm == 0 else 1/np.sqrt(LD(n)) if inorm == 1 else 1/LD(n)


def along(shape, axis, dtype):
    """zeros of the given shape, contiguous along axis"""
    return np.moveaxis(np.zeros(shape[:axis]+shape[axis+1:]+(shape[axis],), dtype), -1, axis)


def crand(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    return (rng.random(shape)-0.5 + 1j*(rng.random(shape)-0.5)).astype(ctype[dtype])


len_c1d = ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
           + [15, 105, 143, 1287, 2187, 3125, 15015]
           + [17, 19, 23, 29, 31, 37, 41, 43, 47]
           + [51, 323, 2021, 327, 339, 381, 12769, 15481, 16637]
           + [53, 61, 73, 89, 97, 101, 109, 113, 1009, 7681, 65537]
           + [59, 127, 137, 1013, 4099]
           + [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 2**17]
           + [48, 96, 768, 6144, 3*2**15, 100, 1000, 10**4, 10**5, 30030]
           + [18, 20, 30, 36, 50, 72, 500, 4374, 6250]
           + [34, 76, 184, 1808, 2032]
           + [144, 2592, 2304, 6912])


@pmp("n", len_c1d)
@pmp("dtype", dtypes)
def test_c2c_1d(n, dtype):
    x = crand(n, dtype, n)
    reff, refb = ref_dft(x, True), ref_dft(x, False)
    inorm = n % 3
    check(fft.c2c(x, forward=True, inorm=inorm), reff*scale(inorm, n), dtype, n, f"c2c fwd {n}")
    check(fft.c2c(x, forward=False, inorm=2-inorm), refb*scale(2-inorm, n), dtype, n, f"c2c bwd {n}")
    tmp = x.copy()
    fft.c2c(tmp, forward=True, out=tmp)
    check(tmp, reff, dtype, n, f"c2c in place {n}")
    big = np.zeros(2*n, dtype=x.dtype)
    big[::2] = x
    out = np.zeros(3*n, dtype=x.dtype)[::3]
    fft.c2c(big[::2], forward=False, out=out)
    check(out, refb, dtype, n, f"c2c strided {n}")


@pmp("n, nthreads", [(177147, 1), (354294, 1), (2**17, 4), (75000, 4), (10**6, 2),
                     (131221, 1), (131221, 4), (65539, 4)])
@pmp("dtype", [np.float32, np.float64])
def test_c2c_1d_fourstep(n, nthreads, dtype):
    x = crand(n, dtype, n)
    reff = ref_dft(x, True)
    check(fft.c2c(x, forward=True, nthreads=nthreads), reff, dtype, n, f"four-step fwd {n}")
    check(fft.c2c(x, forward=False, inorm=2, nthreads=nthreads), ref_dft(x, False)/n,
          dtype, n, f"four-step bwd {n}")
    big = np.zeros(2*n, dtype=x.dtype)
    big[::2] = x
    fft.c2c(big[::2], forward=True, out=big[::2], nthreads=nthreads)
    check(big[::2], reff, dtype, n, f"four-step strided {n}")


@pmp("dtype", [np.float32, np.float64])
def test_c2c_nested_multipass(dtype):
    n = 531441 if dtype == np.float64 else 1594323  # 3^12, 3^13: more than 8 MB
    x = crand((1, n), dtype, 7)
    check(fft.c2c(x, axes=(1,), forward=True), ref_dft(x[0], True)[None, :], dtype, n, f"nested {n}")


@pmp("dtype", [np.float32, np.float64])
@pmp("axes", [(0,), (0, 1)])
def test_c2c_fourstep(dtype, axes):
    width = 4096//np.dtype(ctype[dtype]).itemsize  # rows 4 KB apart
    base = crand((4096, width), dtype, 3)
    x = base[:, :width//8]
    ref = ref_nd(x, axes, True)
    check(fft.c2c(x, axes=axes, forward=True, nthreads=4), ref, dtype, 4096, f"four-step {axes}")
    out = np.zeros_like(base)
    fft.c2c(x, axes=axes, forward=True, nthreads=4, out=out[:, :width//8])
    check(out[:, :width//8], ref, dtype, 4096, f"four-step out {axes}")


@pmp("shape, axes", [((6, 1024), (1,)), ((6, 1024), (0, 1)), ((16, 60), (0,)),
                     ((16, 60), (1, 0)), ((33, 17), (0, 1)), ((16, 61), (1,)),
                     ((16, 137), (1,)), ((5, 7, 9), (0, 2)),
                     ((5, 7, 9), (2, 1, 0)), ((15, 15), (0, 1)),
                     ((8, 72), (0, 1)),
                     ((32, 32, 32), (0, 1, 2))])
@pmp("dtype", dtypes)
def test_c2c_nd(shape, axes, dtype):
    x = crand(shape, dtype, 11)
    n = np.prod([shape[a] for a in axes])
    ref = ref_nd(x, axes, True)
    check(fft.c2c(x, axes=axes, forward=True, nthreads=2), ref, dtype, n, f"c2c {shape} {axes}")
    tmp = x.copy()
    fft.c2c(tmp, axes=axes, forward=False, inorm=2, out=tmp)
    check(tmp, ref_nd(x, axes, False)/n, dtype, n, f"c2c in place {shape} {axes}")
    check(fft.c2c(np.asfortranarray(x), axes=axes, forward=True), ref, dtype, n,
          f"c2c Fortran order {shape} {axes}")


len_r1d = ([1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13]
           + [32, 64, 100, 128, 1024, 4096, 12288, 4374, 65536, 100000, 2**20]
           + [17, 19, 23, 31, 47, 51]
           + [53, 127, 137, 139, 411, 1009, 323, 19043]
           + [15, 105, 3125, 15015])


def ref_r2c(x):
    return ref_dft(x, True)[:x.size//2+1]


def ref_c2r(c, n):
    """inverse of r2c, unnormalised: Hermitian extension, backward DFT"""
    full = np.zeros(n, dtype=np.clongdouble)
    full[:c.size] = c
    full[0] = full[0].real
    if n % 2 == 0:
        full[n//2] = full[n//2].real
    m = (n-1)//2
    full[n-m:] = np.conj(c[1:m+1][::-1])
    return ref_dft(full, False).real


@pmp("n", len_r1d)
@pmp("dtype", dtypes)
def test_r2c_c2r_1d(n, dtype):
    rng = np.random.default_rng(n)
    x = (rng.random(n)-0.5).astype(dtype)
    inorm = n % 3
    ref = ref_r2c(x)
    check(fft.r2c(x, forward=True, inorm=inorm), ref*scale(inorm, n), dtype, n, f"r2c {n}")
    out = np.zeros(2*(n//2+1), dtype=ctype[dtype])[::2]
    fft.r2c(np.repeat(x, 2)[::2], forward=False, out=out)
    check(out, np.conj(ref), dtype, n, f"r2c bwd strided {n}")
    c = crand(n//2+1, dtype, n+1)
    refr = ref_c2r(c, n)
    check(fft.c2r(c, lastsize=n, forward=False, inorm=2-inorm), refr*scale(2-inorm, n),
          dtype, n, f"c2r {n}")
    outr = np.zeros(2*n, dtype=dtype)[::2]
    fft.c2r(c, lastsize=n, forward=False, out=outr)
    check(outr, refr, dtype, n, f"c2r strided {n}")


@pmp("dtype", dtypes)
@pmp("n", [2**20, 78732, 118098])
def test_r2c_c2r_1d_threads(dtype, n):
    rng = np.random.default_rng(n)
    x = (rng.random(n)-0.5).astype(dtype)
    check(fft.r2c(x, forward=True, nthreads=4), ref_r2c(x), dtype, n, f"r2c threads {n}")
    c = crand(n//2+1, dtype, n+1)
    check(fft.c2r(c, lastsize=n, forward=False, nthreads=4), ref_c2r(c, n), dtype, n,
          f"c2r threads {n}")


@pmp("shape, axis", [((3, 14), 1), ((5, 274), 1), ((3, 1000), 1), ((3, 1022), 1), ((3, 1024), 1),
                     ((3, 2048), 1), ((2, 20000), 1), ((2, 300000), 1), ((1000, 3), 0), ((17, 5), 0),
                     ((20, 256), 0), ((512, 128), 0)])
@pmp("dtype", dtypes)
def test_r2c_c2r_nd(shape, axis, dtype):
    rng = np.random.default_rng(5)
    x = (rng.random(shape)-0.5).astype(dtype)
    n = shape[axis]
    ref = np.apply_along_axis(ref_r2c, axis, x)
    check(fft.r2c(x, axes=(axis,), forward=True, nthreads=2), ref, dtype, n, f"r2c {shape} {axis}")
    out = along(ref.shape, axis, ctype[dtype])
    fft.r2c(x, axes=(axis,), forward=True, out=out)
    check(out, ref, dtype, n, f"r2c out contiguous along the axis {shape} {axis}")
    c = crand(ref.shape, dtype, 9)
    refr = np.apply_along_axis(ref_c2r, axis, c, n)
    check(fft.c2r(c, axes=(axis,), lastsize=n, forward=False, inorm=2), refr/n,
          dtype, n, f"c2r {shape} {axis}")
    c2 = along(c.shape, axis, c.dtype)
    c2[...] = c
    check(fft.c2r(c2, axes=(axis,), lastsize=n, forward=False, inorm=2), refr/n,
          dtype, n, f"c2r in contiguous along the axis {shape} {axis}")


len_r2r = [2, 3, 4, 5, 8, 9, 16, 17, 30, 64, 100, 127, 128, 137, 255, 256, 1000]


def ref_dcst(x, kind, typ):
    """unnormalised DCT/DST of types 1-4 (FFTW conventions) in long double"""
    x = np.asarray(x).astype(LD)
    n = x.size
    k, j = np.arange(n,dtype=np.int64)[:, None], np.arange(n,dtype=np.int64)[None, :]
    trig = np.cos if kind == "dct" else np.sin
    den = {1: n-1 if kind == "dct" else n+1}.get(typ, 2*n if typ in (2, 3) else 4*n)
    num = {("dct", 1): k*j, ("dct", 2): k*(2*j+1), ("dct", 3): (2*k+1)*j,
           ("dct", 4): (2*k+1)*(2*j+1), ("dst", 1): (k+1)*(j+1),
           ("dst", 2): (k+1)*(2*j+1), ("dst", 3): (2*k+1)*(j+1),
           ("dst", 4): (2*k+1)*(2*j+1)}[(kind, typ)]
    m = trig(PI*(num % (2*den)).astype(LD)/den)
    if (kind, typ) == ("dct", 1):
        m[:, 1:-1] *= 2
    elif (kind, typ) == ("dct", 3):
        m[:, 1:] *= 2
    elif (kind, typ) == ("dst", 3):
        m[:, :-1] *= 2
    else:
        m *= 2
    return (m*x[None, :]).sum(axis=1)


@pmp("n", len_r2r)
@pmp("kind", ["dct", "dst"])
@pmp("typ", [1, 2, 3, 4])
@pmp("dtype", dtypes)
def test_dcst(n, kind, typ, dtype):
    rng = np.random.default_rng(n)
    x = (rng.random(n)-0.5).astype(dtype)
    func = fft.dct if kind == "dct" else fft.dst
    check(func(x, type=typ), ref_dcst(x, kind, typ), dtype, n, f"{kind}{typ} {n}")


@pmp("n", len_r2r)
@pmp("dtype", dtypes)
def test_hartley(n, dtype):
    rng = np.random.default_rng(n)
    x = (rng.random(n)-0.5).astype(dtype)
    ref = ref_dft(x, True)
    check(fft.genuine_fht(x), ref.real-ref.imag, dtype, n, f"fht {n}")
    check(fft.genuine_hartley(x), ref.real+ref.imag, dtype, n, f"hartley {n}")
    check(fft.separable_fht(x), ref.real-ref.imag, dtype, n, f"separable fht {n}")

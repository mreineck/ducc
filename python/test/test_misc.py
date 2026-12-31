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
# Copyright(C) 2025 Max-Planck-Society
# Copyright(C) 2025 Philipp Arras


import ducc0
import numpy as np
import pytest
from ducc0.misc import special_add_at
from numpy.testing import assert_allclose

pmp = pytest.mark.parametrize

@pmp("shape", [(6,), (2, 3)])
@pmp("dtype", [np.float32, np.float64, np.complex64, np.complex128]
     + ([np.longdouble, np.clongdouble] if ducc0.__wrapper__ != "nanobind" else []))
@pmp("nthreads", [0, 1, 2])
def test_empty_noncritical(shape, dtype, nthreads):
    out = ducc0.misc.empty_noncritical(shape, dtype, nthreads=nthreads)
    assert out.shape == shape
    assert out.dtype == dtype
    # Page-in writes a byte marker; zero initialization would erase it.
    # This checks a deliberate write, independent of allocator contents.
    assert out.view(np.uint8).flat[0] == 1


@pmp("shape", ([43], [654, 23], [32, 3, 11]))
@pmp("dtype_cov", (np.float32, np.float64))
@pmp("cplx", (False, True))
@pmp("broadcast", (False, True))
@pmp("nthreads", (1, 2))
def test_gaussenergy(shape, dtype_cov, cplx, broadcast, nthreads):
    rng = np.random.default_rng(42)

    a = rng.uniform(-.5, .5, shape).astype(dtype_cov)
    b = rng.uniform(-.5, .5, shape).astype(dtype_cov)
    c = rng.uniform(-.5, .5, shape).astype(dtype_cov)
    if cplx:
        a = a + 1j*rng.uniform(-.5, .5, shape).astype(dtype_cov)
        b = b + 1j*rng.uniform(-.5, .5, shape).astype(dtype_cov)
    if broadcast:
        a = np.broadcast_to(a[2:3], b.shape)
    res = ducc0.misc.experimental.LogUnnormalizedGaussProbability(a, b, c, nthreads)
    ref = 0.5*ducc0.misc.vdot((a-b)*c, a-b).real
    rtol = 1e-5 if dtype_cov == np.float32 else 1e-12
    assert_allclose(res, ref, rtol=rtol)

    res, deriv = ducc0.misc.experimental.LogUnnormalizedGaussProbabilityWithDeriv(a, b, c, nthreads=nthreads)
    assert_allclose(res, ref, rtol=rtol)
    assert_allclose(deriv, (a-b)*c, rtol=rtol)


@pmp("a_shape, axis, index, b, expected",
     [
        # Repeated index: accumulate at same position
        ((3,), 0, np.array([1, 1, 1]), np.array([1.0, 2.0, 3.0]), np.array([0.0, 6.0, 0.0])),
        # Index in reversed order
        ((3,), 0, np.array([2, 1, 0]), np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])),
        # All zeros in index (accumulate to one bin)
        ((3,), 0, np.array([0, 0, 0]), np.array([1.0, 2.0, 3.0]), np.array([6.0, 0.0, 0.0])),
        # All same index in 2D along axis 0
        ((3, 2), 0, np.array([1, 1, 1]), np.array([[1, 2], [3, 4], [5, 6]]), np.array([[0, 0], [9, 12], [0, 0]])),
        # Mixed and repeated index in 2D
        ((4, 2), 0, np.array([1, 0, 1]), np.array([[10, 20], [30, 40], [50, 60]]), np.array([[30, 40], [60, 80], [0, 0], [0, 0]])),
        # Index skipping bins
        ((5,), 0, np.array([0, 2, 4]), np.array([5.0, 10.0, 15.0]), np.array([5.0, 0.0, 10.0, 0.0, 15.0])),
        # Broadcasting pattern in axis 1
        ((2, 4), 1, np.array([1, 1, 2]), np.array([[1, 2, 3], [4, 5, 6]]), np.array([[0, 3, 3, 0], [0, 9, 6, 0]])),
        # Using every bin more than once (with overlaps)
        ((4,), 0, np.array([1, 2, 1, 3]), np.array([2.0, 4.0, 6.0, 8.0]), np.array([0.0, 8.0, 4.0, 8.0])),
     ]
)
@pmp("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_special_add_at_creative(a_shape, axis, index, b, expected, dtype):
    b, expected = b.astype(dtype), expected.astype(dtype)
    a = np.zeros(a_shape, dtype=b.dtype)
    out = special_add_at(a, axis=axis, index=index, b=b)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_special_add_at_complex(dtype):
    a = np.zeros((3,), dtype=dtype)
    b = np.array([1+2j, 3+4j, 5+6j], dtype=dtype)

    index = np.array([0, 1, 2], dtype=np.int32)
    expected = np.array([1+2j, 3+4j, 5+6j], dtype=dtype)
    out = special_add_at(a.copy(), axis=0, index=index, b=b)
    np.testing.assert_array_almost_equal(out, expected)

    index = np.array([0, 1, 1], dtype=np.int32)
    expected = np.array([1+2j, 3+4j + 5+6j, 0], dtype=dtype)
    out = special_add_at(a.copy(), axis=0, index=index, b=b)
    np.testing.assert_array_almost_equal(out, expected)


@pmp("a, b, expected", [(0., 0., 0.), (0j, 0j, 0.), (0., 0j, 0.),
                       (3., 4., 0.25), (0., 2., 1.),
                       (1+2j, 3+4j, np.sqrt(8)/5), (0j, 1+2j, 1.)])
def test_l2error_scalar(a, b, expected):
    assert_allclose(ducc0.misc.l2error(a, b), expected)
    assert_allclose(ducc0.misc.l2error(np.array([a]), np.array([b])), expected)


def test_vdot_unaligned_singleton_and_empty_strides():
    singleton = np.lib.stride_tricks.as_strided(
        np.array([2.]), shape=(1,), strides=(1,))
    assert ducc0.misc.vdot(singleton, singleton) == 4.

    empty = np.lib.stride_tricks.as_strided(
        np.array([2.]), shape=(2, 0), strides=(1, 1))
    assert ducc0.misc.vdot(empty, empty) == 0.


def test_vdot_scalars_match_zero_dimensional_arrays():
    cases = ((2., 3.), (2., 3.+4.j), (1.+2.j, 3.+4.j),
             (np.float32(2.), np.float32(3.)),
             (np.complex64(1.+2.j), np.complex64(3.+4.j)))
    for a, b in cases:
        assert ducc0.misc.vdot(a, b) == ducc0.misc.vdot(np.array(a), np.array(b))


def _mcm_explicit(spec, op, l1, l2):
    # explicit summation over Wigner 3j symbols
    def w3j(m):
        l3min, res = ducc0.misc.wigner3j_int(l1, l2, m, -m)
        out = np.zeros(l1+l2+1)
        out[l3min:l3min+len(res)] = res
        return out

    if min(l1, l2) < (0, 2, 2, 2)[op]:
        return 0.
    a = w3j(0 if op < 2 else 2)
    b = w3j(0 if op == 0 else 2)
    l3 = np.arange(l1+l2+1)
    parity = (l1+l2+l3) % 2 == (1 if op == 3 else 0)
    s = np.zeros(l1+l2+1)
    n = min(len(s), len(spec))
    s[:n] = spec[:n]
    return np.sum((s*(2*l3+1)/(4*np.pi)*a*b)[parity])


def _mcmfunc(use_lewis):
    return ducc0.misc.experimental.coupling_matrix_rect_lewis if use_lewis \
        else ducc0.misc.experimental.coupling_matrix_rect


def _mcm(spec, optype, shape, dtype=np.float64, nthreads=1, toeplitz=(-1, -1, -1), use_lewis=False):
    nmat = sum(2 if op == 4 else 1 for op in optype)
    res = np.full((nmat,)+shape, np.nan, dtype=dtype)
    return _mcmfunc(use_lewis)(
        spec, optype=optype, res=res, nthreads=nthreads, l_exact=toeplitz[0],
        l_toeplitz=toeplitz[1], dl_band=toeplitz[2])


@pmp("shape", [(1, 1), (2, 3), (3, 2), (1, 40), (40, 3), (41, 41), (50, 21), (12, 57)])
@pmp("lmax_spec", (0, 1, 7, 60, 150))
@pmp("dtype", (np.float32, np.float64))
@pmp("use_lewis", (False, True))
@pmp("nthreads", (1, 2))
def test_coupling_matrix(shape, lmax_spec, dtype, use_lewis, nthreads):
    rng = np.random.default_rng(42)
    optype = (4, 0, 3, 1, 2, 0)
    spec = rng.uniform(0., 1., (len(optype), lmax_spec+1))
    res = _mcm(spec, optype, shape, dtype, nthreads, use_lewis=use_lewis)
    imat = 0
    for sp, op in zip(spec, optype):
        for op2 in ((2, 3) if op == 4 else (op,)):
            ref = np.array([[_mcm_explicit(sp, op2, l1, l2) for l2 in range(shape[1])]
                            for l1 in range(shape[0])])
            assert_allclose(res[imat], ref, rtol=0,
                            atol=1e-6 if dtype == np.float32 else 1e-12)
            imat += 1


@pmp("red", (False, True))
@pmp("use_lewis", (False, True))
def test_coupling_matrix_large(red, use_lewis):
    lmax = 1200
    rng = np.random.default_rng(42)
    spec = rng.uniform(0., 1., (3, 2*lmax+1))
    if red:
        spec /= (1+np.arange(2*lmax+1)/10)**3
    res = _mcm(spec, (0, 1, 4), (lmax+1, lmax+1), nthreads=2, use_lewis=use_lewis)
    for l1 in (2, 3, 37, 149, 150, 151, 600, 1199, 1200):
        for l2 in (2, 36, 38, 150, 151, 590, 1200):
            for imat, (isp, op) in enumerate(((0, 0), (1, 1), (2, 2), (2, 3))):
                ref = _mcm_explicit(spec[isp], op, l1, l2)
                scale = np.sqrt(_mcm_explicit(spec[isp], min(op, 2), l1, l1)
                                * _mcm_explicit(spec[isp], min(op, 2), l2, l2)) \
                    if op != 1 else np.sqrt(_mcm_explicit(spec[isp], 0, l1, l1)
                                            * _mcm_explicit(spec[isp], 2, l2, l2))
                assert_allclose(res[imat, l1, l2], ref, rtol=0, atol=1e-10*scale)


@pmp("shape", [(61, 61), (81, 61), (61, 81)])
@pmp("use_lewis", (False, True))
def test_coupling_matrix_toeplitz(shape, use_lewis):
    l_exact, l_toeplitz, dl_band = 20, 40, 10
    spec = 1./(1+np.arange(2*max(shape)))[None]**2
    exact = _mcm(spec, (0,), shape, use_lewis=use_lewis)[0]
    res = _mcm(spec, (0,), shape, toeplitz=(l_exact, l_toeplitz, dl_band), use_lewis=use_lewis)[0]
    # unchanged below l_exact, and for the diagonal
    assert_allclose(res[:l_exact+1], exact[:l_exact+1], rtol=1e-12)
    assert_allclose(res[:, :l_exact+1], exact[:, :l_exact+1], rtol=1e-12)
    assert_allclose(np.diag(res), np.diag(exact), rtol=1e-12)
    # constant correlation coefficient for l>l_toeplitz
    n = min(shape)
    d = np.sqrt(np.diag(exact))
    corr = res[:n, :n]/np.outer(d, d)
    for i in range(l_toeplitz, n-3):
        assert_allclose(corr[i, i+3], corr[l_toeplitz, l_toeplitz+3], rtol=1e-12)


@pmp("lmax_spec", (5, 700))
@pmp("nthreads", (1, 3))
@pmp("use_lewis", (False, True))
def test_coupling_matrix_strides(lmax_spec, nthreads, use_lewis):
    # large enough for several blocks of columns; for the small lmax_spec, many
    # of them are zero
    shape = (300, 900)
    spec = np.random.default_rng(42).uniform(0., 1., (3, lmax_spec+1))
    ref = _mcm(spec, (0, 1, 4), shape, use_lewis=use_lewis)
    for l1, l2 in ((2, 2), (2, 7), (5, 899), (64, 69), (299, 304), (299, 299), (280, 899)):
        for imat, (isp, op) in enumerate(((0, 0), (1, 1), (2, 2), (2, 3))):
            assert_allclose(ref[imat, l1, l2], _mcm_explicit(spec[isp], op, l1, l2),
                            rtol=0, atol=1e-10)
    assert_allclose(ref[:, :, :300], ref[:, :, :300].transpose((0, 2, 1)), rtol=0, atol=0)

    for res in (np.full((4,)+shape, np.nan, order="F"),
                np.full((4, 600, 1800), np.nan)[:, ::-2, ::-2]):
        _mcmfunc(use_lewis)(
            spec, optype=(0, 1, 4), res=res, nthreads=nthreads)
        assert_allclose(res, ref, rtol=0, atol=1e-12)
    res = _mcm(spec, (0, 1, 4), shape[::-1], nthreads=nthreads, use_lewis=use_lewis)
    assert_allclose(res.transpose((0, 2, 1)), ref, rtol=0, atol=1e-12)


@pmp("use_lewis", (False, True))
def test_coupling_matrix_bad_arguments(use_lewis):
    spec = np.ones((1, 10))
    with pytest.raises(RuntimeError):
        _mcm(spec, (5,), (5, 5), use_lewis=use_lewis)
    with pytest.raises(RuntimeError):
        _mcm(spec, (0, 0), (5, 5), use_lewis=use_lewis)
    with pytest.raises(RuntimeError):
        _mcm(spec, (0,), (5, 5), toeplitz=(2, -1, 2), use_lewis=use_lewis)
    with pytest.raises(RuntimeError):
        _mcm(spec, (0,), (5, 5), toeplitz=(2, 5, 2), use_lewis=use_lewis)
    with pytest.raises(RuntimeError):
        _mcmfunc(use_lewis)(spec, optype=(4,), res=np.zeros((1, 5, 5)))

import numpy as np
import tempfile
import os
from ultranest.utils import vectorize, is_affine_transform, normalised_kendall_tau_distance, make_run_dir, verify_gradient
from ultranest.utils import distributed_work_chunk_size, resample_equal
from numpy.testing import assert_allclose
import pytest

def test_vectorize():
    
    def myfunc(x):
        return (x**2).sum()

    myvfunc = vectorize(myfunc)
    
    a = np.array([1.2, 2.3, 3.4])
    
    assert_allclose(np.array([myfunc(a)]), myvfunc([a]))
    b = np.array([[1.2, 2.3, 3.4], [1.2, 2.3, 3.4]])
    assert_allclose(np.array([myfunc(b[0]), myfunc(b[1])]), myvfunc(b))
    
    class FuncClass(object):
        def __call__(self, x):
            return (x**2).sum()
        def foo(self, x):
            return x
    
    mycaller = FuncClass()
    vectorize(mycaller)
    vectorize(mycaller.foo)


@pytest.mark.parametrize("n", [2000, 4096, 9000])
def test_resample_equal_uniform_float16(n):
    samples = np.arange(n)
    weights = np.full(len(samples), 1.0 / len(samples), dtype=np.float16)
    result = resample_equal(samples, weights, np.random.RandomState(0))
    np.testing.assert_array_equal(np.sort(result), samples)


def test_resample_equal_small_float32_weights():
    # Together the small weights occupy almost one sampling interval.
    weights = np.full(8192, 2.0**-26, dtype=np.float32)
    weights[:16] = (1.0 - weights[16:].sum()) / 16
    samples = np.arange(len(weights))
    result = resample_equal(samples, weights, np.random.RandomState(0))
    assert np.count_nonzero(result >= 16) == 1


def test_resample_equal_offset_near_one():
    class HighOffset(np.random.RandomState):
        def random(self):
            return np.nextafter(1.0, 0.0)

    # Adding this offset to the final bin index rounds up to N.
    samples = np.arange(4)
    weights = np.array([0.5, 0.0, 0.5, 0.0])
    result = resample_equal(samples, weights, HighOffset(0))
    np.testing.assert_array_equal(np.sort(result), [0, 0, 2, 2])


def test_is_affine_transform():
    na = 2**np.random.randint(1, 10)
    d = 2**np.random.randint(1, 3)
    a = np.random.uniform(-1, 1, size=(na, d))
    
    assert is_affine_transform(a, a)
    assert is_affine_transform(a, a * 2.0)
    assert is_affine_transform(a, a - 1)
    assert is_affine_transform(a, a * 10000 - 5000.)
    assert not is_affine_transform(a, a**2)

def test_tau():
    
    assert normalised_kendall_tau_distance(np.arange(400), np.arange(400)) == 0
    assert normalised_kendall_tau_distance(np.arange(2000), np.arange(2000)) == 0
    a = np.array([1, 2, 3, 4, 5])
    b = np.array([3, 4, 1, 2, 5])
    assert normalised_kendall_tau_distance(a, b) == 0.4
    i, j = np.meshgrid(np.arange(len(a)), np.arange(len(b)))
    assert normalised_kendall_tau_distance(a, b, i, j) == 0.4
    assert normalised_kendall_tau_distance(a, a, i, j) == 0
    
    try:
        normalised_kendall_tau_distance(np.arange(5), np.arange(10))
        raise Exception("expect error")
    except AssertionError:
        pass


def test_verify_gradient():
    ndim = 4
    sigma = 0.01
    sigma = np.logspace(-1, np.log10(sigma), ndim)
    width = 1 - 5 * sigma
    width[width < 1e-20] = 1e-20
    centers = (np.sin(np.arange(ndim)/2.) * width + 1.) / 2.

    def loglike(theta):
        return -0.5 * (((theta - centers)/sigma)**2).sum(axis=1) - 0.5 * np.log(2 * np.pi * sigma**2).sum()

    def transform(x):
        return x

    def transform_loglike_gradient(u):
        theta = u
        like = -0.5 * (((theta - centers)/sigma)**2).sum() - 0.5 * np.log(2 * np.pi * sigma**2).sum()
        grad = (theta - centers) / sigma
        return u, like, grad

    def gradient(theta):
        return (theta - centers) / sigma

    def wrong_gradient(theta):
        return -1000 * (theta - centers) / sigma

    verify_gradient(ndim, transform, loglike, transform_loglike_gradient, combination=True, verbose=True)
    verify_gradient(ndim, transform, loglike, gradient, verbose=True)
    failed = False
    try:
        verify_gradient(ndim, transform, loglike, wrong_gradient, verbose=True)
    except AssertionError:
        failed = True
    assert failed


def test_make_log_dirs():
    import shutil
    try:
        filepath = tempfile.mkdtemp()
        make_run_dir(filepath, max_run_num=3)
        assert os.path.exists(os.path.join(filepath, 'run1'))
        make_run_dir(filepath, max_run_num=3)
        assert os.path.exists(os.path.join(filepath, 'run2'))
        try:
            make_run_dir(filepath, max_run_num=3)
            assert False
        except ValueError:
            pass
    finally:
        shutil.rmtree(filepath)

@pytest.mark.parametrize("mpi_size", [1, 4, 10, 37, 53, 100, 1000, 513])
@pytest.mark.parametrize("num_live_points_missing", [0, 1, 4, 10, 17, 31, 100, 1000, 513])
def test_distributed_work_chunk_size(mpi_size, num_live_points_missing):
    processes = range(mpi_size)
    todo = [distributed_work_chunk_size(num_live_points_missing, rank, mpi_size) for rank in processes]
    assert sum(todo) == num_live_points_missing
    assert max(todo) - min(todo) in {0, 1}

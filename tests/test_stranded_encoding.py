"""Unit tests for zk_monet/stranded_encoding.py.

The module imports ``pysnark`` at import time, so every test here is skipped
when pysnark is not installed. ``encode_dot_products`` returns pysnark
``PrivVal`` objects and is not covered; the packed sums it would produce are
computed by hand below so that ``extract_dot_products`` can be checked.
"""
import random

import pytest


def _pack(vectors, phi, delta):
    """x_i = sum_j v_j[i] * delta**phi[j] — the stranded encoding, done by hand."""
    n = len(vectors[0])
    return [sum(v[i] * delta ** p for v, p in zip(vectors, phi)) for i in range(n)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


# --- compute_stranding_function -------------------------------------------------

@pytest.mark.parametrize("s, expected", [(0, []), (-3, []), (1, [2]), (2, [1, 4]), (3, [1, 2, 6])])
def test_stranding_function_known_values(stranded, s, expected):
    """phi(j) = j for j < s and phi(s) = 2s; s < 1 gives an empty list."""
    assert stranded.compute_stranding_function(s) == expected


def test_stranding_function_is_strictly_increasing(stranded):
    for s in range(1, 10):
        phi = stranded.compute_stranding_function(s)
        assert len(phi) == s
        assert all(a < b for a, b in zip(phi, phi[1:]))


# --- extract_dot_products: round trip ---------------------------------------------

@pytest.mark.parametrize("s", [1, 2, 3])
@pytest.mark.parametrize("n", [1, 4, 8])
def test_extract_recovers_dot_products(stranded, s, n):
    """The core property: pack s vector pairs, multiply, sum, and extract each
    A_j . B_j back out. Values are small and non-negative so no carries occur."""
    rng = random.Random(1000 * s + n)
    a = [[rng.randint(0, 15) for _ in range(n)] for _ in range(s)]
    b = [[rng.randint(0, 15) for _ in range(n)] for _ in range(s)]
    phi = stranded.compute_stranding_function(s)
    delta = 2 ** 16
    x, y = _pack(a, phi, delta), _pack(b, phi, delta)
    product_sum = sum(xi * yi for xi, yi in zip(x, y))
    assert stranded.extract_dot_products(product_sum, phi, delta, s) == [_dot(a[j], b[j]) for j in range(s)]


@pytest.mark.xfail(strict=True, reason="BUG: for s >= 4, phi = [1, 2, 3, 2s] has a cross term "
                   "phi(1)+phi(3) = 4 = 2*phi(2), so the A_1.B_3 and A_3.B_1 products land in the "
                   "slot of A_2.B_2 and corrupt it (the docstring's disjointness claim fails)")
def test_extract_recovers_dot_products_for_batch_of_four(stranded):
    rng = random.Random(4)
    s, n = 4, 3
    a = [[rng.randint(1, 9) for _ in range(n)] for _ in range(s)]
    b = [[rng.randint(1, 9) for _ in range(n)] for _ in range(s)]
    phi = stranded.compute_stranding_function(s)
    delta = 2 ** 16
    x, y = _pack(a, phi, delta), _pack(b, phi, delta)
    product_sum = sum(xi * yi for xi, yi in zip(x, y))
    assert stranded.extract_dot_products(product_sum, phi, delta, s) == [_dot(a[j], b[j]) for j in range(s)]


# --- calc_max_vector_length / apply_stranded_encoding -----------------------------

def test_max_vector_length_matches_bound_formula(stranded):
    """n_max = 2**(wout/(2*phi(s)+1) - 2*win), from (2phi(s)+1)(2win+log2 n) <= wout."""
    assert stranded.calc_max_vector_length(1, 8, 254) == int(2 ** (254 / 5 - 16))
    assert stranded.calc_max_vector_length(2, 8, 254) == int(2 ** (254 / 9 - 16))


def test_max_vector_length_shrinks_as_batch_grows(stranded):
    lengths = [stranded.calc_max_vector_length(s, 8, 254) for s in range(1, 5)]
    assert all(a >= b for a, b in zip(lengths, lengths[1:]))


def test_max_vector_length_is_zero_when_no_room(stranded):
    """With phi(s) large, the exponent goes negative and no vector fits."""
    assert stranded.calc_max_vector_length(10, 8, 254) == 0


def test_apply_encoding_leaves_count_unchanged_when_n_too_large(stranded):
    n_max = stranded.calc_max_vector_length(2, 8, 254)
    assert stranded.apply_stranded_encoding(1000, 2, n_max + 1) == 1000


def test_apply_encoding_reduction_factor_is_clamped(stranded):
    """Factor = clamp(wout/(s*n), 1.2, 3.4): tiny n hits the 3.4 ceiling."""
    assert stranded.apply_stranded_encoding(1000, 2, 4) == int(1000 / 3.4)
    assert stranded.apply_stranded_encoding(1000, 2, 100) == int(1000 / 1.27)


# --- safe_int -------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    (3.6, 4), (-3.6, -4), (2.5, 2), ("7", 7), (10 ** 20, 2 ** 31 - 1), (-(10 ** 20), -2 ** 31),
])
def test_safe_int_rounds_and_clamps_to_int32(stranded, value, expected):
    """Floats round (half to even), numeric strings parse, and anything outside
    int32 clamps — note that clamping silently changes large coefficients."""
    assert stranded.safe_int(value) == expected


def test_safe_int_accepts_numpy_scalars(stranded):
    import numpy as np
    assert stranded.safe_int(np.float32(1.4)) == 1
    assert stranded.safe_int(np.array(5.0)) == 5


@pytest.mark.xfail(strict=True, reason="BUG: None (and NaN) silently become 2**31 - 1: the "
                   "numpy fallback turns None into NaN, and NaN passes the min/max clamp "
                   "until min() returns the int32 maximum")
@pytest.mark.parametrize("value", [None, float("nan")])
def test_safe_int_rejects_non_numeric_input(stranded, value):
    """A missing or NaN coefficient should be an error, not the largest int32."""
    with pytest.raises((TypeError, ValueError)):
        stranded.safe_int(value)

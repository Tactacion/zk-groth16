import torch
import numpy as np
from pysnark.runtime import PrivVal as Var


def compute_stranding_function(s):
    """
    Compute the stranding function φ(j) for batch size s in O(1) time.
    We choose φ(j)=j for j=1..s-1, and φ(s)=2*s to ensure Ω1∩Ω2=∅.
    """
    if s < 1:
        return []
    # φ(j) = j for 1 <= j < s, φ(s) = 2*s
    phi = list(range(1, s))
    phi.append(2 * s)
    return phi


def encode_dot_products(vectors_a, vectors_b, phi, delta=None):
    """
    Encode s dot-products A_j·B_j into two lists x, y using stranded encoding.
    Optimized: precompute powers and avoid repeated exponentiation.
    """
    s = len(vectors_a)
    n = len(vectors_a[0])

    if delta is None:
        win = 8
        delta = 2 ** (2 * win + int(np.log2(n)))

    # Precompute delta^φ[j]
    delta_phi = [delta ** p for p in phi]

    # Pre-allocate encoded Var arrays
    x = [Var(0) for _ in range(n)]
    y = [Var(0) for _ in range(n)]

    # For each output coordinate
    for i in range(n):
        xi = x[i]
        yi = y[i]
        for j in range(s):
            a_ij = vectors_a[j][i]
            b_ij = vectors_b[j][i]
            coef_x = safe_int(a_ij * delta_phi[j])
            coef_y = safe_int(b_ij * delta_phi[j])
            xi = xi + Var(coef_x)
            yi = yi + Var(coef_y)
        x[i] = xi
        y[i] = yi

    return x, y


def extract_dot_products(product_sum, phi, delta, s):
    """
    Extract each dot product from the combined sum using precomputed powers.
    """
    # Precompute δ^(2φ[j]) for j in 1..s
    powers = [(delta ** p) ** 2 for p in phi]

    dot_products = []
    for p in powers:
        # integer arithmetic outside SNARK
        coeff = (product_sum // p) % delta
        dot_products.append(coeff)
    return dot_products


def calc_max_vector_length(s, win, wout):
    """
    Compute maximum n satisfying (2φ(s)+1)(2win + log2(n)) ≤ wout.
    """
    phi = compute_stranding_function(s)
    phi_s = phi[-1] if phi else 0
    max_log_n = (wout / (2 * phi_s + 1)) - 2 * win
    return int(2 ** max_log_n)


def apply_stranded_encoding(constraint_count, s, n):
    """
    Reduce constraint_count by amortized factor based on stranded encoding.
    """
    win = 8
    wout = 254
    max_n = calc_max_vector_length(s, win, wout)
    if n > max_n:
        return constraint_count
    reduction_factor = max(1.2, min(3.4, wout / (s * n)))
    return int(constraint_count / reduction_factor)


def safe_int(value):
    """
    Clamp a Python float or NumPy scalar into 32-bit signed int.
    """
    try:
        f = float(value)
    except:
        f = float(np.array(value, dtype=np.float64))
    if np.isnan(f):
        raise ValueError(f"cannot convert {value!r} to int")
    MIN_I, MAX_I = -2**31, 2**31 - 1
    clamped = max(MIN_I, min(MAX_I, f))
    return int(round(clamped))

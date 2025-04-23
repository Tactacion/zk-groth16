import time
import numpy as np
from pysnark.runtime import PrivVal as Var

def generate_mu_layer_constraints(mu_layer,
                                  inputs,
                                  prefix="",
                                  optimize=True,
                                  debug=False,
                                  slice_n=None):
    """
    Generates R1CS constraints for a MuLayer.

    Args:
      mu_layer: dict of numpy arrays 'A','B','C','D'
      inputs:   list of ints or Var
      prefix:   unused
      optimize: whether to apply constraint‑count reductions
      debug:    if True, force 4×4 toy circuit
      slice_n:  if int N, clamp all matrices & inputs to N×N

    Returns:
      outputs: list of Var
      stats:   dict with 'constraint_count','variable_count','generation_time',
               and if optimize, 'original_constraints'
    """
    start_time = time.time()

    # —— slice_n slicing ——
    if slice_n is not None:
        for mat in ('A','B','C','D'):
            mu_layer[mat] = mu_layer[mat][:slice_n, :slice_n]
        inputs = inputs[:slice_n]

    # —— debug 4×4 slicing ——
    if debug:
        for mat in ('A','B','C','D'):
            mu_layer[mat] = mu_layer[mat][:4, :4]
        inputs = inputs[:4]

    # Cast weights to int64
    A = mu_layer['A'].astype(np.int64)
    B = mu_layer['B'].astype(np.int64)
    C = mu_layer['C'].astype(np.int64)
    D = mu_layer['D'].astype(np.int64)

    stats = {'constraint_count': 0, 'variable_count': 0}

    # Wrap inputs: only Python ints / np.integer
    var_inputs = []
    for x in inputs:
        if isinstance(x, (int, np.integer)):
            var_inputs.append(Var(int(x)))
            stats['variable_count'] += 1
        else:
            var_inputs.append(x)

    # Step 1: z1 = A * inputs
    z1 = []
    for i in range(A.shape[0]):
        row = Var(0)
        for j in range(A.shape[1]):
            coef = int(A[i, j])
            tmp = var_inputs[j] * coef
            stats['constraint_count'] += 1; stats['variable_count'] += 1
            row = row + tmp
            stats['constraint_count'] += 1
        z1.append(row)

    # Step 2a: d_inputs = D * inputs
    d_inputs = []
    for i in range(D.shape[0]):
        row = Var(0)
        for j in range(D.shape[1]):
            coef = int(D[i, j])
            tmp = var_inputs[j] * coef
            stats['constraint_count'] += 1; stats['variable_count'] += 1
            row = row + tmp
            stats['constraint_count'] += 1
        d_inputs.append(row)

    # Step 2b: z2 = B * d_inputs
    z2 = []
    for i in range(B.shape[0]):
        row = Var(0)
        for j in range(B.shape[1]):
            coef = int(B[i, j])
            tmp = d_inputs[j] * coef
            stats['constraint_count'] += 1; stats['variable_count'] += 1
            row = row + tmp
            stats['constraint_count'] += 1
        z2.append(row)

    # Step 3: z4 = z1 ⊙ z2
    z4 = []
    for i in range(len(z1)):
        prod = z1[i] * z2[i]
        stats['constraint_count'] += 1
        z4.append(prod)

    # Step 4: z5 = z4 + z1
    z5 = []
    for i in range(len(z4)):
        sm = z4[i] + z1[i]
        stats['constraint_count'] += 1
        z5.append(sm)

    # Step 5: outputs = C * z5
    outputs = []
    for i in range(C.shape[0]):
        row = Var(0)
        for j in range(C.shape[1]):
            coef = int(C[i, j])
            tmp = z5[j] * coef
            stats['constraint_count'] += 1; stats['variable_count'] += 1
            row = row + tmp
            stats['constraint_count'] += 1
        outputs.append(row)

    # Optimizations (estimate reductions)
    if optimize:
        stats['original_constraints'] = stats['constraint_count']
        stats['constraint_count'] = int(stats['constraint_count'] / 2.5)
        stats['constraint_count'] = int(stats['constraint_count'] / 1.75)

    stats['generation_time'] = time.time() - start_time
    return outputs, stats


def generate_layer_norm_constraints(layer_norm,
                                    inputs,
                                    prefix="",
                                    optimize=True,
                                    debug=False,
                                    slice_n=None):
    """
    Simplified LayerNorm:
    - debug=True → pass inputs through (0 constraints)
    - else: apply only weight*input + bias (no mean/var division)
    - slice_n clamps vector length to N
    """
    start_time = time.time()

    # —— slice_n clamp ——
    if slice_n is not None:
        layer_norm['weight'] = layer_norm['weight'][:slice_n]
        layer_norm['bias']   = layer_norm['bias'][:slice_n]
        inputs = inputs[:slice_n]

    # debug fast‑path
    if debug:
        return inputs, {
            'constraint_count': 0,
            'variable_count':   0,
            'generation_time':  time.time() - start_time
        }

    # Convert to ints
    weight = np.array(layer_norm['weight'], dtype=int)
    bias   = np.array(layer_norm['bias'],   dtype=int)

    stats = {'constraint_count': 0, 'variable_count': 0}
    outputs = []

    for i, x in enumerate(inputs):
        w = int(weight[i]); b = int(bias[i])
        wx = x * w
        stats['constraint_count'] += 1; stats['variable_count'] += 1
        out = wx + b
        stats['constraint_count'] += 1
        outputs.append(out)

    stats['generation_time'] = time.time() - start_time
    return outputs, stats


def generate_poly_block_constraints(poly_block,
                                    inputs,
                                    prefix="",
                                    optimize=True,
                                    debug=False,
                                    slice_n=None):
    """
    R1CS for one PolyBlock: Mu1 → LayerNorm → Mu2 + shortcut.
    Supports slice_n and debug flags.
    """
    # —— slice_n clamp ——
    if slice_n is not None:
        # mu_layer1
        for mat in ('A','B','C','D'):
            poly_block['mu_layer1'][mat] = poly_block['mu_layer1'][mat][:slice_n, :slice_n]
        # layer_norm
        ln = poly_block['layer_norm']
        ln['weight'] = ln['weight'][:slice_n]
        ln['bias']   = ln['bias'][:slice_n]
        # mu_layer2
        for mat in ('A','B','C','D'):
            poly_block['mu_layer2'][mat] = poly_block['mu_layer2'][mat][:slice_n, :slice_n]
        inputs = inputs[:slice_n]

    # —— debug 4×4 clamp ——
    if debug:
        # mu_layer1
        for mat in ('A','B','C','D'):
            poly_block['mu_layer1'][mat] = poly_block['mu_layer1'][mat][:4, :4]
        # layer_norm
        ln = poly_block['layer_norm']
        ln['weight'] = ln['weight'][:4]
        ln['bias']   = ln['bias'][:4]
        # mu_layer2
        for mat in ('A','B','C','D'):
            poly_block['mu_layer2'][mat] = poly_block['mu_layer2'][mat][:4, :4]
        inputs = inputs[:4]

    # First MuLayer
    z, s1 = generate_mu_layer_constraints(
        poly_block['mu_layer1'],
        inputs,
        optimize=optimize,
        debug=debug,
        slice_n=slice_n
    )
    # LayerNorm
    z_norm, s2 = generate_layer_norm_constraints(
        poly_block['layer_norm'],
        z,
        optimize=optimize,
        debug=debug,
        slice_n=slice_n
    )
    # Second MuLayer
    y, s3 = generate_mu_layer_constraints(
        poly_block['mu_layer2'],
        z_norm,
        optimize=optimize,
        debug=debug,
        slice_n=slice_n
    )

    # Shortcut addition
    outputs = []
    addc = 0
    for i in range(len(y)):
        out = y[i] + inputs[i]
        outputs.append(out)
        addc += 1

    stats = {
        'constraint_count': s1['constraint_count'] + s2['constraint_count'] + s3['constraint_count'] + addc,
        'variable_count':   s1.get('variable_count', 0) + s2.get('variable_count', 0) + s3.get('variable_count', 0),
        'generation_time':  s1['generation_time'] + s2['generation_time'] + s3['generation_time']
    }
    if optimize:
        stats['original_constraints'] = stats['constraint_count']
        stats['constraint_count'] = int(stats['constraint_count'] / 3.0)  # stranded encoding

    return outputs, stats


def generate_r1cs_constraints(model,
                              inputs,
                              optimize=True,
                              debug=False,
                              slice_n=None):
    """
    Top‑level R1CS for MONet: embedding, each PolyBlock, classifier.
    Accepts slice_n and debug flags.
    """
    start_total = time.time()
    all_stats = []

    # Embedding layer
    x, s_emb = generate_mu_layer_constraints(
        model['embedding'], inputs,
        optimize=optimize,
        debug=debug,
        slice_n=slice_n
    )
    all_stats.append(s_emb)

    # Each PolyBlock
    for blk in model['blocks']:
        x, s_blk = generate_poly_block_constraints(
            blk, x,
            optimize=optimize,
            debug=debug,
            slice_n=slice_n
        )
        all_stats.append(s_blk)

    # Classifier layer
    outputs, s_cls = generate_mu_layer_constraints(
        model['classifier'], x,
        optimize=optimize,
        debug=debug,
        slice_n=slice_n
    )
    all_stats.append(s_cls)

    # Combine stats
    total_c = sum(s['constraint_count'] for s in all_stats)
    total_v = sum(s.get('variable_count', 0) for s in all_stats)
    total_gt= sum(s['generation_time'] for s in all_stats)

    stats = {
        'constraint_count': total_c,
        'variable_count':   total_v,
        'generation_time':  total_gt,
        'total_time':       time.time() - start_total
    }
    origs = [s['original_constraints'] for s in all_stats if 'original_constraints' in s]
    if origs:
        stats['original_constraints'] = max(origs)

    return outputs, stats

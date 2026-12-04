# ZK-Groth16

## Running the tests

```bash
pip install torch numpy pytest      # quantization tests
pip install pysnark                 # also needed for the stranded-encoding tests
python -m pytest tests
```

**Covered**
- `quantization.py`: `QuantizedParameter` reconstruction error (≤ scale/2), 4-bit vs 8-bit error, unsigned range, zero and
  constant tensors; `QuantizedModel.optimize_bit_width` (widths in range, weights restored, accuracy within `max_error`);
  `quantize_model`; `sign_remainder_grouping` quotient/remainder identity.
- `stranded_encoding.py` (skipped unless `pysnark` is installed): `compute_stranding_function`, the pack → multiply →
  `extract_dot_products` round trip for batch sizes 1–3, `calc_max_vector_length`, `apply_stranded_encoding`, `safe_int`.

**Known bugs, pinned as strict `xfail` tests**
- Constant tensors use `scale = 1.0`, so 0.5 dequantizes to 0.0 and 300.0 to 255.0.
- `optimize_bit_width` fails on nested parameter names (e.g. `nn.Sequential`'s `0.weight`).
- For batch size s ≥ 4, φ = [1, 2, 3, 2s] has the cross term 1 + 3 = 2·2, so extracted dot products are corrupted.
- `safe_int(None)` and `safe_int(nan)` return 2³¹ − 1 instead of raising.

**Not covered**
- `encode_dot_products` (returns pysnark `PrivVal` objects; the packing is reproduced by hand in the round-trip tests).
- `models.py`, `r1cs_generator.py`, `benchmark.py`, and the existing `quick_test.py` / `test_import.py` smoke scripts.

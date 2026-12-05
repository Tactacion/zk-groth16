# Audit serialized R1CS and witness artifacts

The generator's `constraint_count` is an operation estimate, and its
`optimize=True` branch scales this estimate by fixed factors. Neither is a
measurement of the serialized circuit. The offline auditor reads the actual
R1CS header and independently checks every serialized constraint against the
provided witness, using Python's exact integer arithmetic modulo BN254's
scalar-field prime.

From the repository root, with Python 3.10+ and no external dependencies:

```sh
python3 tools/audit_r1cs.py circuit.r1cs witness.wtns
python3 -m unittest discover -s tests -p test_r1cs_audit.py -v
```

The JSON report includes wire and public/private input counts, serialized
constraint count, number of unsatisfied constraints and the first failing
zero-based constraint index. It never prints witness values. Exit codes:
0 = all constraints satisfied, 1 = at least one unsatisfied, 2 = invalid or
unsupported artifact / I/O failure.

Supports standard little-endian R1CS v1 and WTNS v2 with the BN254 scalar
field (32-byte canonical elements). Header/data section lengths, duplicate
section IDs, witness length, constant wire and wire indices are checked.
Optional wire-to-label section length is checked, but not its label values;
unknown sections are not interpreted. Constraints are streamed, and up to
2 million witness wires and 10 million constraints are supported. Use only
trusted local files; limits do not guarantee low runtime for huge circuits.

The synthetic fixture tests include a valid multiplication circuit, a
modified output, signed coefficients represented in the field, malformed
formats and multiple constraints. The original circuit, witness, model,
generator and benchmark are not changed. The checked-in pair can be tested
locally; a failure should be investigated rather than suppressed or treated
as a successful proof.

A satisfying witness is not a verified Groth16 proof. It does not establish
that the circuit implements the intended neural network, binds the intended
public inputs, is free of underconstraints, or uses a trusted setup correctly.
Use the actual proving and verification toolchain for cryptographic claims.
No benchmark speedup or proof-validity claim is made by this audit.

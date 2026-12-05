"""Offline check of snarkjs R1CS v1 and WTNS v2 artifacts (BN254 only)."""
import argparse
import json
import os
import struct
import sys

PRIME = 21888242871839275222246405745257275088548364400416034343698204186575808495617
MAX_WIRES = 2_000_000
MAX_CONSTRAINTS = 10_000_000


class FormatError(ValueError):
    pass


class Reader:
    def __init__(self, file, length):
        self.file = file
        self.remaining = length

    def read(self, n):
        if n < 0 or n > self.remaining:
            raise FormatError("truncated section or invalid length")
        data = self.file.read(n)
        if len(data) != n:
            raise FormatError("truncated file")
        self.remaining -= n
        return data

    def u32(self):
        return struct.unpack('<I', self.read(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.read(8))[0]

    def field(self):
        n = int.from_bytes(self.read(32), 'little')
        if n >= PRIME:
            raise FormatError("noncanonical field element")
        return n

    def finish(self):
        if self.remaining:
            raise FormatError("unexpected bytes at end of section")


def sections(file, magic, version):
    size = os.fstat(file.fileno()).st_size
    r = Reader(file, size)
    if r.read(4) != magic or r.u32() != version:
        raise FormatError("unsupported magic or version")
    count = r.u32()
    if count > 64:
        raise FormatError("too many sections")
    found = {}
    for _ in range(count):
        kind, length = r.u32(), r.u64()
        if kind in found or length > r.remaining:
            raise FormatError("duplicate section or invalid size")
        found[kind] = (file.tell(), length)
        file.seek(length, os.SEEK_CUR)
        r.remaining -= length
    r.finish()
    if not {1, 2} <= found.keys():
        raise FormatError("missing header or data section")
    return found


def section(file, index, kind):
    offset, length = index[kind]
    file.seek(offset)
    return Reader(file, length)


def check_field(r):
    if r.u32() != 32 or int.from_bytes(r.read(32), 'little') != PRIME:
        raise FormatError("only the BN254 scalar field is supported")


def read_witness(file, wires):
    index = sections(file, b'wtns', 2)
    header = section(file, index, 1)
    check_field(header)
    count = header.u32()
    header.finish()
    if count != wires:
        raise FormatError("witness length does not match circuit")
    data = section(file, index, 2)
    if data.remaining != 32 * count:
        raise FormatError("invalid witness section length")
    values = [data.field() for _ in range(count)]
    if values[0] != 1:
        raise FormatError("constant wire must equal one")
    return values


def linear_combination(r, values):
    count = r.u32()
    if count > r.remaining // 36:
        raise FormatError("invalid linear combination length")
    total = 0
    for _ in range(count):
        wire = r.u32()
        if wire >= len(values):
            raise FormatError("wire index out of bounds")
        total = (total + values[wire] * r.field()) % PRIME
    return total


def audit(circuit_path, witness_path):
    with open(circuit_path, 'rb') as circuit, open(witness_path, 'rb') as witness:
        index = sections(circuit, b'r1cs', 1)
        header = section(circuit, index, 1)
        check_field(header)
        wires, public_outputs, public_inputs, private_inputs = (header.u32() for _ in range(4))
        labels, constraints = header.u64(), header.u32()
        header.finish()
        if not 1 <= wires <= MAX_WIRES or constraints > MAX_CONSTRAINTS:
            raise FormatError("circuit exceeds supported resource limits")
        if 1 + public_outputs + public_inputs + private_inputs > wires:
            raise FormatError("input/output counts exceed wire count")
        if 3 in index and index[3][1] != wires * 8:
            raise FormatError("invalid wire-to-label section length")
        values = read_witness(witness, wires)
        data = section(circuit, index, 2)
        if constraints > data.remaining // 12:
            raise FormatError("constraint count exceeds data section")
        failures = 0
        first_failure = None
        for i in range(constraints):
            a = linear_combination(data, values)
            b = linear_combination(data, values)
            c = linear_combination(data, values)
            if (a * b - c) % PRIME != 0:
                failures += 1
                if first_failure is None:
                    first_failure = i
        data.finish()
        return {"format": "r1cs-v1/wtns-v2", "field": "BN254 scalar",
                "wires": wires, "labels": labels, "public_outputs": public_outputs,
                "public_inputs": public_inputs, "private_inputs": private_inputs,
                "constraints": constraints, "unsatisfied_constraints": failures,
                "first_unsatisfied_constraint": first_failure,
                "witness_satisfies_constraints": failures == 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('circuit')
    parser.add_argument('witness')
    args = parser.parse_args(argv)
    try:
        result = audit(args.circuit, args.witness)
    except (OSError, FormatError) as exc:
        print(f"Artifact audit failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result['witness_satisfies_constraints'] else 1


if __name__ == '__main__':
    sys.exit(main())

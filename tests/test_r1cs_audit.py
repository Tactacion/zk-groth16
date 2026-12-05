import contextlib
import io
from pathlib import Path
import struct
import tempfile
import unittest

from tools.audit_r1cs import audit, FormatError, PRIME, main


def u32(n): return struct.pack('<I', n)
def u64(n): return struct.pack('<Q', n)
def field(n): return n.to_bytes(32, 'little')
def lc(*terms): return u32(len(terms)) + b''.join(u32(i) + field(v) for i, v in terms)
def artifact(magic, version, sections):
    return magic + u32(version) + u32(len(sections)) + b''.join(
        u32(t) + u64(len(data)) + data for t, data in sections)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.circuit = Path(self.tmp.name) / 'circuit.r1cs'
        self.witness = Path(self.tmp.name) / 'witness.wtns'
        # public output wire 1; private inputs wires 2,3: x*y = out
        self.constraint = lc((2, 1)) + lc((3, 1)) + lc((1, 1))
        self.make()

    def make(self, values=(1, 21, 3, 7), data=None, prime=PRIME, count=1,
             wires=4, output=1, extra=(), witness_prime=PRIME):
        header = u32(32) + field(prime) + u32(wires) + u32(output) + u32(0) + u32(2) + u64(4) + u32(count)
        self.circuit.write_bytes(artifact(b'r1cs', 1, [(1, header), (2, self.constraint if data is None else data), *extra]))
        self.witness.write_bytes(artifact(b'wtns', 2, [(1, u32(32) + field(witness_prime) + u32(len(values))), (2, b''.join(field(x) for x in values))]))

    def audit(self): return audit(self.circuit, self.witness)

    def test_valid(self):
        r = self.audit()
        self.assertTrue(r['witness_satisfies_constraints'])
        self.assertEqual(r['constraints'], 1)
        self.assertEqual(r['public_outputs'], 1)
        self.assertIsNone(r['first_unsatisfied_constraint'])

    def test_tampered_output(self):
        self.make(values=(1, 22, 3, 7))
        r = self.audit()
        self.assertFalse(r['witness_satisfies_constraints'])
        self.assertEqual(r['first_unsatisfied_constraint'], 0)

    def test_modular_negative_coefficient(self):
        self.make(values=(1, PRIME-21, 3, 7), data=lc((2, PRIME-1)) + lc((3, 1)) + lc((1, 1)))
        self.assertTrue(self.audit()['witness_satisfies_constraints'])

    def test_multiple_constraints(self):
        self.make(data=self.constraint + lc((0, 1)) + lc((1, 1)) + lc((0, 1)), count=2)
        r = self.audit()
        self.assertEqual(r['constraints'], 2)
        self.assertEqual(r['unsatisfied_constraints'], 1)
        self.assertEqual(r['first_unsatisfied_constraint'], 1)

    def test_wrong_field(self):
        self.make(witness_prime=PRIME-2)
        with self.assertRaises(FormatError): self.audit()

    def test_bad_constant(self):
        self.make(values=(0, 21, 3, 7))
        with self.assertRaises(FormatError): self.audit()

    def test_wrong_witness_count(self):
        self.make(values=(1, 21, 3))
        with self.assertRaises(FormatError): self.audit()

    def test_noncanonical(self):
        self.make(values=(1, PRIME, 3, 7))
        with self.assertRaises(FormatError): self.audit()

    def test_wire_out_of_bounds(self):
        self.make(data=lc((4, 1)) + lc((3, 1)) + lc((1, 1)))
        with self.assertRaises(FormatError): self.audit()

    def test_truncated(self):
        self.circuit.write_bytes(self.circuit.read_bytes()[:-1])
        with self.assertRaises(FormatError): self.audit()

    def test_duplicate_section(self):
        self.make(extra=((2, b''),))
        with self.assertRaises(FormatError): self.audit()

    def test_extra_constraint_bytes(self):
        self.make(data=self.constraint + b'\0')
        with self.assertRaises(FormatError): self.audit()

    def test_bad_io_counts(self):
        self.make(output=4)
        with self.assertRaises(FormatError): self.audit()

    def test_cli_exit_status(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.circuit), str(self.witness)]), 0)
            self.make(values=(1, 22, 3, 7))
            self.assertEqual(main([str(self.circuit), str(self.witness)]), 1)
            self.witness.write_bytes(b'bad')
            self.assertEqual(main([str(self.circuit), str(self.witness)]), 2)


if __name__ == '__main__': unittest.main()

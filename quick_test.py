import os
# force snarkjs backend
os.environ["PYSNARK_BACKEND"] = "snarkjs"

from pysnark.runtime import snark, PrivVal

@snark
def test_circuit(x, y):
    # a tiny circuit: z = x*x + 3*y + 7
    return x * x + (y * 3) + 7

if __name__ == "__main__":
    a = PrivVal(5)
    b = PrivVal(11)

    # this will invoke snarkjs to prove & verify the circuit
    out = test_circuit(a, b)

    # out is now a Python int
    print("Circuit output:", out)

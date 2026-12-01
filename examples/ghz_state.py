"""Prepare a GHZ state, read its stabilizers, and measure it.

Run:  python examples/ghz_state.py

The n-qubit GHZ state is (|00...0> + |11...1>) / sqrt(2). It is made by one
Hadamard and a chain of CNOTs, all Clifford gates, so the stabilizer
simulator describes it exactly with n Pauli strings instead of 2**n
amplitudes. The script walks through:

1. the circuit;
2. its stabilizers, and what each one predicts about measurements;
3. measuring in the Z basis (all bits agree);
4. measuring in the X basis (the number of 1s is always even);
5. the same Z measurement with depolarizing noise, against the formula;
6. a 100-qubit GHZ state, far past what a state vector could hold.
"""

from collections import Counter

from helioq import Circuit
from helioq.stabilizer import run, stabilizers

SHOTS = 2000
NOISE_SHOTS = 10000  # standard error about 0.005
SEED = 0


def ghz(n: int) -> Circuit:
    """H on qubit 0, then CNOTs down the line. Gate methods append in place,
    so every caller gets a fresh circuit to add measurements to."""
    circ = Circuit(n).h(0)
    for q in range(n - 1):
        circ.cx(q, q + 1)
    return circ


def histogram(bits) -> Counter:
    return Counter("".join(map(str, row)) for row in bits)


def show(counts: Counter) -> None:
    for outcome, k in sorted(counts.items()):
        print(f"  {outcome}  {k:5d}  {k / SHOTS:.3f}")


# --- 1. The circuit ----------------------------------------------------------

print("1. GHZ circuit on 3 qubits\n")
print(ghz(3).draw())

# --- 2. Stabilizers ----------------------------------------------------------

stabs = stabilizers(ghz(3))
print("\n2. Stabilizer generators:", stabs)
print("""
  +ZIZ, +IZZ: Z on any two qubits gives +1, so Z-basis bits always agree.
  +XXX:       the product of the three X outcomes is +1, so in the X basis
              the number of 1s is even.""")
assert stabs == ["+XXX", "+ZIZ", "+IZZ"]

# --- 3. Z-basis measurement --------------------------------------------------

z_counts = histogram(run(ghz(3).measure_all(), shots=SHOTS, seed=SEED))
print(f"\n3. Measure in the Z basis ({SHOTS} shots)\n")
show(z_counts)
assert set(z_counts) == {"000", "111"}  # about half each

# --- 4. X-basis measurement --------------------------------------------------

# A Hadamard before a Z measurement is a measurement of X.
x_circ = ghz(3)
for q in range(3):
    x_circ.h(q)
x_counts = histogram(run(x_circ.measure_all(), shots=SHOTS, seed=SEED))
print(f"\n4. Measure in the X basis ({SHOTS} shots)\n")
show(x_counts)
print("  Each bit alone is a fair coin, yet the parity never fails.")
assert all(outcome.count("1") % 2 == 0 for outcome in x_counts)

# --- 5. Depolarizing noise before measurement --------------------------------

# depolarize1(p) applies X, Y or Z with probability p/3 each. X and Y flip a
# Z-basis outcome, so each bit flips with probability f = 2p/3, independently.
# The bits still agree when none flip or all flip: (1 - f)**n + f**n.
n = 3
print(f"\n5. Depolarizing noise, then Z measurement ({NOISE_SHOTS} shots)\n")
print("   p     P(bits agree)  formula")
for p in (0.0, 0.05, 0.1, 0.2, 0.3):
    circ = ghz(n).depolarize1(p, *range(n)).measure_all()
    bits = run(circ, shots=NOISE_SHOTS, seed=SEED)
    agree = ((bits.sum(axis=1) == 0) | (bits.sum(axis=1) == n)).mean()
    f = 2 * p / 3
    print(f"  {p:<5}  {agree:<13.3f}  {(1 - f) ** n + f**n:.3f}")

# --- 6. A large GHZ state ----------------------------------------------------

n = 100
big = stabilizers(ghz(n))
print(f"\n6. GHZ on {n} qubits: {len(big)} stabilizers")
print(f"   (a state vector would need 2**{n} = {2**n:.2e} amplitudes)")
print("  ", big[0][:12] + "...", big[1][:12] + "...")
bits = run(ghz(n).measure_all(), shots=10, seed=SEED)
print("   Sum of the 100 bits in each of 10 shots:", bits.sum(axis=1).tolist())
assert set(bits.sum(axis=1).tolist()) <= {0, n}

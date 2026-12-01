"""Teleport |+> with a Bell pair and classical feed-forward.

Run: python examples/quantum_teleportation.py

The circuit IR does not have classically controlled gates yet, so this example
executes the Bell measurement, applies its two corrections to the resulting
tableau, then checks the receiver in the X basis. Every corrected result must
be +1 (bit 0).
"""

import numpy as np

from helioq import Circuit
from helioq.stabilizer import run_once

SHOTS = 100
ALICE, BELL, RECEIVER = range(3)

# Alice prepares |+>; Bob and Alice share a Bell pair on BELL, RECEIVER.
teleportation = (
    Circuit(3)
    .h(ALICE)
    .h(BELL)
    .cx(BELL, RECEIVER)
    .cx(ALICE, BELL)
    .h(ALICE)
    .measure(ALICE, BELL)
)

print("Teleportation circuit:")
print(teleportation.draw())
print("\nBell measurement | receiver X result")

rng = np.random.default_rng(0)
counts = np.zeros((4, 2), dtype=int)
for _ in range(SHOTS):
    tableau, (alice_bit, bell_bit) = run_once(teleportation, rng)

    # Standard teleportation feed-forward: X**bell_bit Z**alice_bit.
    if bell_bit:
        tableau.pauli_x(RECEIVER)
    if alice_bit:
        tableau.pauli_z(RECEIVER)

    # Measuring X is an H followed by Z measurement. |+> always gives 0.
    tableau.h(RECEIVER)
    result = tableau.measure(RECEIVER, rng)
    counts[2 * alice_bit + bell_bit, result] += 1

for outcome, (zero, one) in enumerate(counts):
    print(f"       {outcome:02b}      |   {zero:3d} zeros, {one:3d} ones")
print(f"\nCorrected receiver was |+> in {counts[:, 0].sum()} of {SHOTS} shots.")

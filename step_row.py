"""The row with the step, x''' = -A x'' - x' - x + H(x), around its printed value A = 0.7: irregular there, periodic next door.

H(x) = 1 for x > 0 and 0 otherwise; start (0, 1, 0) as printed in Table I of Am. J. Phys. 68, 758 (2000).  For 81 values of A from
0.690 to 0.710 the orbit is followed through 9,000 switches with the closed-form module jerk.py (no time step).  Printed for each:
the largest growth rate with the jump, over the last 4,000 switches, and whether the speeds at the upward switches repeat (to 1e-7)
with some number of turns up to 60 during the last 600 turns.  The smallest such number is given, and only once some number of
turns repeats to 1e-9 over those 600 turns: next to a period doubling an orbit repeats after twice its period long before it
repeats after the period itself.

What it shows: a closed orbit of 4 turns at A = 0.690, of 8 and 16 turns a little higher, then irregular motion that is broken
again and again by narrow ranges of A with a closed orbit.  The printed A = 0.7 lies in the irregular part, with closed orbits
within a fraction of a percent on both sides.  This is why a switch that is only nearly a step can turn the motion of this row into
a closed orbit (smooth.py: steepness 1,000 and 2,000), while steeper and flatter ones leave it irregular.

Run: python step_row.py         (about twenty-five minutes; needs numpy)
"""
import sys

import numpy as np

from jerk import System

START = (0.0, 1.0, 0.0)


def turns(speeds, most=60, tol=1e-7, tight=1e-9):
    """The number of turns after which the last 600 upward speeds repeat, or 0."""
    tail = np.array(speeds[-600:])

    def holds(p, eps):
        return np.abs(tail[p:] - tail[:-p]).max() < eps

    if not any(holds(p, tight) for p in range(1, most + 1)):
        return 0
    return next((p for p in range(1, most + 1) if holds(p, tol)), 0)


def main():
    ok = True
    found = {}
    print("x''' = -A x'' - x' - x + H(x) from (0, 1, 0), exact switch: largest growth rate with the jump (4000 switches after 5000) and what the orbit does")
    for i in range(81):
        A = round(0.690 + 0.00025 * i, 5)
        s = System(A, 1.0, -1.0, 1.0, -1.0, 0.0)
        out, word = s.crossings(START, 9000)
        if word != 'ok':
            print(f'  A = {A:.5f}: the orbit leaves after {len(out)} switches', flush=True)
            found[A] = ('leaves', None)
            continue
        up = [v for _, v, _, side in out if side > 0]
        p = turns(up)
        r = s.rates(START, 4000, 5000)
        found[A] = (p, float(r['rates'][0]))
        print(f'  A = {A:.5f}: largest rate {r["rates"][0]:+.4f} +- {r["se"][0]:.4f} | ' + (f'closed orbit of {p} turns' if p else 'no repeat up to 60 turns')
              + f' | upward speeds from {min(up[-600:]):.5f} to {max(up[-600:]):.5f}', flush=True)
    closed = sorted(A for A, (p, _) in found.items() if p not in (0, 'leaves'))
    below = [A for A in closed if 0.697 <= A < 0.7]
    above = [A for A in closed if 0.7 < A <= 0.703]
    print(f'closed orbits at {len(closed)} of {len(found)} values of A; nearest to 0.7 below: {max(below) if below else None}, above: {min(above) if above else None}')
    ok &= found[0.69][0] == 4 and abs(found[0.69][1]) < 1e-3                                     # a closed orbit of 4 turns at the lower end
    ok &= found[0.7][0] == 0 and found[0.7][1] > 0.04                                     # irregular at the printed value
    ok &= bool(below) and bool(above)                                                     # closed orbits within 0.003 on both sides
    ok &= all(abs(rate) < 2e-3 for p, rate in found.values() if p not in (0, 'leaves'))   # a closed orbit has no positive rate
    print('asked for: a closed orbit of 4 turns at A = 0.690; no repeat and a rate above 0.04 at A = 0.700; a closed orbit within 0.003 of 0.7 on each side; no rate above 0.002 on any closed orbit')
    print('ALL CHECKS HOLD:', bool(ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

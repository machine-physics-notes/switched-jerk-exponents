"""Do starts near rest run away when C1 is 4.5% low and C2 is 4.5% high?  A check added on 27 December 2026.

AI-generated (model: Claude Fable 5.2, by Anthropic), not peer reviewed.  See the correction of that date in the section on the circuit in README.md.

second_look.py followed 40 starts for this circuit, with an ideal comparator, and none ran away.  This program follows 400 starts of its own with
the solver of this repository (jerk.System.crossings, which finds every flip of the comparator) for three circuits: C1 low and C2 high by 4.5%,
the same by 4%, and the parts as printed.  A start is counted as running away when the solver stops with another word than 'ok' before the
number of flips asked for is reached.  The starts are the same for the three circuits: |x|, |x'|, |x''| below 0.01, drawn with a fixed seed.

usage: python runaway_45.py [STARTS, default 400] [FLIPS, default 300]       one process; several minutes of processor time; it writes no file
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig5_parts import PRINTED                     # noqa: E402
from jerk import System                            # noqa: E402


def system(a, b, c):
    """The circuit with C1, C2, C3 multiplied by a, b, c, as in fig5_parts.py."""
    c1, c2, c3 = PRINTED['C1'] * a, PRINTED['C2'] * b, PRINTED['C3'] * c
    lead, damp = c2 * c3 / c1 ** 2, 3 * c3 / c1
    return System(damp / lead, 1 / lead, 1 / lead, -1 / lead, 1 / lead, 1 / lead)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    flips = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rng = np.random.default_rng([20261227, 1])
    starts = [tuple(float(v) for v in rng.uniform(-0.01, 0.01, 3)) for _ in range(n)]
    began = time.time()
    counts = []
    for label, (a, b, c) in (('C1 x 0.955, C2 x 1.045, C3 x 1', (0.955, 1.045, 1.0)), ('C1 x 0.96, C2 x 1.04, C3 x 1', (0.96, 1.04, 1.0)),
                             ('parts as printed', (1.0, 1.0, 1.0))):
        s = system(a, b, c)
        away = []
        for i, y0 in enumerate(starts):
            pts, word = s.crossings(y0, flips)
            if word != 'ok':
                away.append((i, len(pts), float(pts[-1][0]) if len(pts) else 0.0, word))
        counts.append(len(away))
        print(f'{label}: {n} starts with |x|, |x\'|, |x\'\'| below 0.01 (seed 20261227 and 1), each followed for at most {flips} flips: {len(away)} run away',
              flush=True)
        for i, k, t, word in away:
            print(f'    start {i} = ({starts[i][0]:+.8f}, {starts[i][1]:+.8f}, {starts[i][2]:+.8f}): {word} after {k} flips, last flip at t = {t:.1f}')
    print(f'run time {time.time() - began:.0f} s')
    print('counts of starts that run away, in this order:', counts)


if __name__ == '__main__':
    main()

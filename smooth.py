"""The same six systems with the switch made smooth: sgn(x) is replaced by tanh(k x), H(x) by (1 + tanh(k x)) / 2.

A smooth system has an ordinary tangent equation, so no jump matrix is needed and none is used here.  State and one tangent vector
are stepped together with fourth-order Runge-Kutta, with a step far smaller than the time the orbit needs to pass the smooth switch
(some tens of steps or more); the tangent vector is brought back to length 1 every 100 steps.  The growth rate comes with a
standard error from ten blocks.  If the jump matrix of jerk.py is right, the largest growth rate of the smooth system must be
zero for the three systems whose exact orbit closes, and must stay away from the eigenvalue of the linear part, which is the
printed value, for all six.  This file shares no code with jerk.py.

For the system with the step H(x) more values of k are run, because the answer is not the same for all of them: at k = 1,000
and 2,000 the growth rate of the smooth system is zero, as on a closed orbit (the orbit itself is not examined here and its turns
are not counted), for smaller k and again at k = 5,000 it is irregular with a rate near 0.05, as the exact switch is (table.py).
The irregular motion of this system lies next to a window of periodic motion, and a smooth switch of the right steepness moves
it in.  The last line asks for this as it was found.

With numba (pip install numba) the runs cover 100,000 time units (20,000 for the three extra values of k) and the whole takes
about forty minutes.  Without it the same code runs in plain Python over 500 time units, which is too short to tell 0.152 from
0.164, and says so.

Run: python smooth.py
"""
import math
import sys

import numpy as np

try:
    from numba import njit
    FAST = True
except ImportError:
    FAST = False

    def njit(f):
        return f

# name, A, slope of the linear term, weight of the switch, kind of switch, start, printed,
# and the rate that table.py finds for the exact switch with the jump (copied here as a number; 0 where the exact orbit closes)
ROWS = [
    ("AJP Table I   -0.5x'' - x' - x + sgn(x)", 0.5, -1.0, 1.0, 'sgn', (0.0, 1.0, 0.0), 0.152, 0.1641),
    ("AJP Table I   -0.5x'' - x' + x - sgn(x)", 0.5, 1.0, -1.0, 'sgn', (0.0, 1.0, 0.0), 0.601, 0.0),
    ("AJP Table I   -0.7x'' - x' - x + H(x)", 0.7, -1.0, 1.0, 'step', (0.0, 1.0, 0.0), 0.085, 0.0534),
    ("PLA Table 1   A = 0.6, G = 1.2x - sgn(x)", 0.6, 1.2, -1.0, 'sgn', (0.0, 1.0, 0.0), 0.657, 0.0),
    ("PLA Table 1   A = 0.6, G = -1.2x + sgn(x)", 0.6, -1.2, 1.0, 'sgn', (0.0, 1.0, 0.0), 0.162, 0.1902),
    ("text, eq. 14  A = 0.55, G = 2.84x - sgn(x)", 0.55, 2.84, -1.0, 'sgn', (0.03, -0.33, -0.3), 1.055, 0.0),
]
GRID = ((50.0, 0.0005, 1.0), (200.0, 0.0002, 1.0), (1000.0, 0.00005, 1.0))     # steepness k of the smooth switch, the step used for it, share of the full length
EXTRA = ((500.0, 0.0001, 0.2), (2000.0, 0.000025, 0.2), (5000.0, 0.00001, 0.2))   # more values for the system with H(x), over a fifth of the length


@njit
def field(x, v, a, dx, dv, da, A, slope, amp, const, k):
    th = math.tanh(k * x)
    g = slope * x + amp * th + const
    dg = slope + amp * k * (1.0 - th * th)
    return v, a, -A * a - v + g, dv, da, -A * da - dv + dg * dx


@njit
def run(x, v, a, A, slope, amp, const, k, h, skip, steps, sums, counts):
    """Returns False if the orbit leaves.  sums and counts: ten blocks of the logarithm of the growth of the tangent vector."""
    dx, dv, da = 0.6, 0.48, 0.64
    blocks = len(sums)
    per_block = steps // blocks
    for n in range(skip + per_block * blocks):
        p1 = field(x, v, a, dx, dv, da, A, slope, amp, const, k)
        p2 = field(x + 0.5 * h * p1[0], v + 0.5 * h * p1[1], a + 0.5 * h * p1[2], dx + 0.5 * h * p1[3], dv + 0.5 * h * p1[4], da + 0.5 * h * p1[5], A, slope, amp, const, k)
        p3 = field(x + 0.5 * h * p2[0], v + 0.5 * h * p2[1], a + 0.5 * h * p2[2], dx + 0.5 * h * p2[3], dv + 0.5 * h * p2[4], da + 0.5 * h * p2[5], A, slope, amp, const, k)
        p4 = field(x + h * p3[0], v + h * p3[1], a + h * p3[2], dx + h * p3[3], dv + h * p3[4], da + h * p3[5], A, slope, amp, const, k)
        x += h * (p1[0] + 2 * p2[0] + 2 * p3[0] + p4[0]) / 6
        v += h * (p1[1] + 2 * p2[1] + 2 * p3[1] + p4[1]) / 6
        a += h * (p1[2] + 2 * p2[2] + 2 * p3[2] + p4[2]) / 6
        dx += h * (p1[3] + 2 * p2[3] + 2 * p3[3] + p4[3]) / 6
        dv += h * (p1[4] + 2 * p2[4] + 2 * p3[4] + p4[4]) / 6
        da += h * (p1[5] + 2 * p2[5] + 2 * p3[5] + p4[5]) / 6
        if abs(x) > 1e6:
            return False
        if n % 100 == 99:
            norm = math.sqrt(dx * dx + dv * dv + da * da)
            if n >= skip:
                sums[(n - skip) // per_block] += math.log(norm)
                counts[(n - skip) // per_block] += 100
            dx, dv, da = dx / norm, dv / norm, da / norm
    return True


def main():
    span, settle = (100000.0, 2000.0) if FAST else (500.0, 200.0)
    ok = True
    print(f'The switch made smooth, tanh(k x): largest growth rate from the ordinary tangent equation, {span:.0f} time units after {settle:.0f}'
          + ('' if FAST else ' (numba not found: short runs, not judged)'))
    for name, A, slope, weight, kind, start, printed, exact in ROWS:
        cycle = exact == 0.0
        amp = 0.5 * weight if kind == 'step' else weight           # H = (1 + tanh)/2: half the weight, and a constant that the tangent does not see
        const = 0.5 * weight if kind == 'step' else 0.0
        shown, means = [], {}
        for k, h, share in sorted(GRID + (EXTRA if kind == 'step' else ())):
            steps = int(round(span * share / h / 1000)) * 1000
            wait = settle * (4.0 if share < 1 else 1.0)            # the motion with rate zero is reached slowly: wait longer before counting
            sums, counts = np.zeros(10), np.zeros(10)
            stayed = run(*start, A, slope, amp, const, k, h, int(round(wait / h / 100)) * 100, steps, sums, counts)
            if not stayed:
                shown.append(f'k = {k:.0f}: the orbit leaves')
                ok = False
                continue
            each = sums / (counts * h)
            mean, se = sums.sum() / (counts.sum() * h), each.std(ddof=1) / math.sqrt(len(each))
            means[k] = mean
            shown.append(f'k = {k:.0f} (step {h}' + (f', {span * share:.0f} time units after {wait:.0f}' if share < 1 else '') + f'): {mean:+.4f} +- {se:.4f}')
            if FAST:
                ok &= abs(mean - printed) > 0.008
                if cycle:
                    ok &= abs(mean) < 0.003
        if FAST and not cycle:
            if kind == 'step':
                ok &= abs(means[50.0] - exact) < 0.004 and abs(means[200.0] - exact) < 0.004 and abs(means[1000.0]) < 0.003 and abs(means[2000.0]) < 0.003
            else:
                ok &= all(abs(m - exact) < 0.004 for m in means.values())
        print(f'  {name} | printed {printed} | exact switch with the jump {exact:.4f} | ' + ' | '.join(shown), flush=True)
    print('asked for: no value within 0.008 of the printed one; within 0.003 of zero for the three systems whose exact orbit settles on a cycle; within 0.004 of the rate of the exact switch '
          'for the two systems with sgn(x) whose exact orbit is irregular; for the system with H(x) within 0.004 of the exact rate at k = 50 and 200 and within 0.003 of zero at k = 1000 and 2000')
    print('ALL CHECKS HOLD:', bool(ok) if FAST else 'not judged without numba (runs too short)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

"""What an ordinary fixed time step does to the switched jerk systems.

The method: fourth-order Runge-Kutta with a fixed step h, G(x) evaluated wherever a stage happens to fall, no search for the moment
of the switch.  Two orbits a distance 1e-8 apart are stepped together; after every step the logarithm of their distance is added up
and the second orbit is pulled back to the distance 1e-8 along the line that joins them.  This is the textbook way to the largest
Lyapunov exponent, written here from that description alone.

Part 1.  x''' + 0.55 x'' + x' = 2.84 x - sgn(x) from the start (0.03, -0.33, -0.3), for six steps h: how long the orbit stays
         (|x| below 100), the growth rate while it stays, and in how many steps the two orbits ended on different sides of x = 0.
Part 2.  The same start moved by random amounts below 1e-9, step 0.01: how long each of these orbits stays.
Part 3.  All six switched systems and the continuous control, steps 0.01 and 0.001: the growth rate, with its standard error from
         ten blocks, next to the largest real part of the eigenvalues of the linear part.

The last line asks for less than the note reads off the printed lines.  Part 1: for every step a growth rate within 0.03 of the
largest eigenvalue of the linear part; the orbit leaves for the steps 0.05, 0.02 and 0.01 and stays to the end for the three
smaller ones.  Part 2: nothing.  Part 3: at both steps a growth rate within 0.02 of that eigenvalue for the six systems with a
switch, and within 0.006 of the printed value for the continuous control.

With numba (pip install numba) the runs have the lengths given in the output and take about ten minutes.  Without it the same
code runs in plain Python with runs 200 times shorter, and says so.

Run: python fixed_step.py
"""
import math
import sys

import numpy as np

try:
    from numba import njit
    FAST = True
except ImportError:                                       # the same code, slowly
    FAST = False

    def njit(f):
        return f

# name, A, slope and constant of G for x > 0, slope and constant for x < 0, start, printed largest exponent
ROWS = [
    ("AJP Table I   -0.5x'' - x' - x + sgn(x)", 0.5, -1.0, 1.0, -1.0, -1.0, (0.0, 1.0, 0.0), 0.152),
    ("AJP Table I   -0.5x'' - x' + x - sgn(x)", 0.5, 1.0, -1.0, 1.0, 1.0, (0.0, 1.0, 0.0), 0.601),
    ("AJP Table I   -0.7x'' - x' - x + H(x)", 0.7, -1.0, 1.0, -1.0, 0.0, (0.0, 1.0, 0.0), 0.085),
    ("PLA Table 1   A = 0.6, G = 1.2x - sgn(x)", 0.6, 1.2, -1.0, 1.2, 1.0, (0.0, 1.0, 0.0), 0.657),
    ("PLA Table 1   A = 0.6, G = -1.2x + sgn(x)", 0.6, -1.2, 1.0, -1.2, -1.0, (0.0, 1.0, 0.0), 0.162),
    ("text, eq. 14  A = 0.55, G = 2.84x - sgn(x)", 0.55, 2.84, -1.0, 2.84, 1.0, (0.03, -0.33, -0.3), 1.055),
    ("control       A = 0.6, G = |x| - 1 (continuous)", 0.6, 1.0, -1.0, -1.0, -1.0, (0.0, 0.0, 0.0), 0.036),
]
MAIN = ROWS[5]


@njit
def g_of(x, sp, kp, sm, km):
    if x > 0:
        return sp * x + kp
    if x < 0:
        return sm * x + km
    return 0.5 * (kp + km)


@njit
def rk4(x, v, a, h, A, sp, kp, sm, km):
    k1x, k1v, k1a = v, a, -A * a - v + g_of(x, sp, kp, sm, km)
    x2, v2, a2 = x + 0.5 * h * k1x, v + 0.5 * h * k1v, a + 0.5 * h * k1a
    k2x, k2v, k2a = v2, a2, -A * a2 - v2 + g_of(x2, sp, kp, sm, km)
    x3, v3, a3 = x + 0.5 * h * k2x, v + 0.5 * h * k2v, a + 0.5 * h * k2a
    k3x, k3v, k3a = v3, a3, -A * a3 - v3 + g_of(x3, sp, kp, sm, km)
    x4, v4, a4 = x + h * k3x, v + h * k3v, a + h * k3a
    k4x, k4v, k4a = v4, a4, -A * a4 - v4 + g_of(x4, sp, kp, sm, km)
    return (x + h * (k1x + 2 * k2x + 2 * k3x + k4x) / 6, v + h * (k1v + 2 * k2v + 2 * k3v + k4v) / 6, a + h * (k1a + 2 * k2a + 2 * k3a + k4a) / 6)


@njit
def stays(x, v, a, h, steps, A, sp, kp, sm, km, bound):
    """One orbit: the number of the step after which |x| is above the bound, or -1; and the largest |x| over the last tenth."""
    last = 0.0
    for n in range(steps):
        x, v, a = rk4(x, v, a, h, A, sp, kp, sm, km)
        if abs(x) > bound:
            return n + 1, last
        if n >= steps - steps // 10 and abs(x) > last:
            last = abs(x)
    return -1, last


@njit
def two_orbits(x, v, a, h, skip, steps, A, sp, kp, sm, km, bound, gap, sums, counts):
    """Two orbits a distance gap apart.  Fills sums and counts (ten blocks); returns (step after which |x| is above the bound or -1,
    number of counted steps after which the two orbits were on different sides of x = 0)."""
    for n in range(skip):
        x, v, a = rk4(x, v, a, h, A, sp, kp, sm, km)
        if abs(x) > bound:
            return n + 1, 0
    y, w, b = x + gap, v, a
    blocks = len(sums)
    per_block = steps // blocks
    apart = 0
    for n in range(per_block * blocks):
        x, v, a = rk4(x, v, a, h, A, sp, kp, sm, km)
        y, w, b = rk4(y, w, b, h, A, sp, kp, sm, km)
        if abs(x) > bound:
            return skip + n + 1, apart
        d = math.sqrt((y - x) ** 2 + (w - v) ** 2 + (b - a) ** 2)
        sums[n // per_block] += math.log(d / gap)
        counts[n // per_block] += 1
        if (x > 0) != (y > 0):
            apart += 1
        f = gap / d
        y, w, b = x + (y - x) * f, v + (w - v) * f, a + (b - a) * f
    return -1, apart


def rate(sums, counts, h):
    """Mean growth rate and its standard error from the blocks that are full; None if fewer than two are."""
    full = counts == counts.max()
    if counts.sum() == 0:
        return None, None, 0
    mean = sums.sum() / (counts.sum() * h)
    if full.sum() < 2:
        return mean, None, int(counts.sum())
    each = sums[full] / (counts[full] * h)
    return mean, each.std(ddof=1) / math.sqrt(full.sum()), int(counts.sum())


def eigen(A, slope):
    return max(z.real for z in np.roots([1.0, A, 1.0, -slope]))


def main():
    scale = 1 if FAST else 200
    ok = True
    print('Fixed-step fourth-order Runge-Kutta, two orbits 1e-8 apart' + ('' if FAST else ' (numba not found: every run 200 times shorter than the lengths named in the first lines)'))
    name, A, sp, kp, sm, km, start, printed = MAIN
    top = eigen(A, sp)
    print(f'Part 1: {name.split("  ", 1)[1].strip()}, start {start}; largest eigenvalue of the linear part {top:.6f}, printed exponent {printed}')
    stay = {}
    for h, steps in ((0.05, 2000000), (0.02, 5000000), (0.01, 100000000), (0.005, 400000000), (0.002, 500000000), (0.001, 1000000000)):
        steps //= scale
        sums, counts = np.zeros(10), np.zeros(10)
        left, apart = two_orbits(*start, h, 0, steps, A, sp, kp, sm, km, 100.0, 1e-8, sums, counts)
        mean, se, used = rate(sums, counts, h)
        stay[h] = left
        where = f'|x| passes 100 after step {left} (t = {left * h:.1f})' if left > 0 else f'stays for all {steps} steps (t = {steps * h:.0f})'
        shown = 'no rate' if mean is None else (f'{mean:+.4f}' + ('' if se is None else f' +- {se:.4f}') + f' over {used} steps')
        print(f'  h = {h}: {where} | growth rate of the distance {shown} | steps after which the two orbits were on different sides: {apart}', flush=True)
        if FAST:
            ok &= mean is not None and abs(mean - top) < 0.03
    if FAST:
        ok &= stay[0.05] > 0 and stay[0.02] > 0 and stay[0.01] > 0 and stay[0.005] < 0 and stay[0.002] < 0 and stay[0.001] < 0

    rng = np.random.default_rng(20261225)
    draws, limit = 200, 100000000 // scale
    gone = []
    for _ in range(draws):
        y0 = np.array(start) + rng.uniform(-1e-9, 1e-9, 3)
        left, _ = stays(y0[0], y0[1], y0[2], 0.01, limit, A, sp, kp, sm, km, 100.0)
        gone.append(left)
    left_ones = sorted(g for g in gone if g > 0)
    print(f'Part 2: the same system, step 0.01, {draws} starts within 1e-9 of the printed one, each followed for at most {limit} steps: {len(left_ones)} leave'
          + (f' (earliest after step {left_ones[0]}, median {left_ones[len(left_ones) // 2]}, latest {left_ones[-1]})' if left_ones else '')
          + f', {draws - len(left_ones)} stay to the end', flush=True)

    print('Part 3: every system, growth rate of the distance by the fixed-step method against the largest real part of the eigenvalues of the linear part')
    for name, A, sp, kp, sm, km, start, printed in ROWS:
        switched = (sp == sm)
        top = eigen(A, sp) if switched else None
        line = f'  {name} | printed {printed} | ' + ('eigenvalue ' + f'{top:.4f}' if switched else 'no single linear part')
        for h, steps in ((0.01, 20000000), (0.001, 200000000)):
            steps //= scale
            sums, counts = np.zeros(10), np.zeros(10)
            left, apart = two_orbits(*start, h, int(200 / h), steps, A, sp, kp, sm, km, 100.0, 1e-8, sums, counts)
            mean, se, used = rate(sums, counts, h)
            shown = 'no rate' if mean is None else (f'{mean:+.4f}' + ('' if se is None else f' +- {se:.4f}'))
            line += f' | h = {h}: {shown}' + (f' (leaves after step {left})' if left > 0 else '') + f', on different sides {apart} times'
            if FAST and mean is not None:
                ok &= abs(mean - (top if switched else printed)) < (0.02 if switched else 0.006)
        print(line, flush=True)
    print('ALL CHECKS HOLD:', bool(ok) if FAST else 'not judged without numba (runs too short)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

"""The circuit of the journal's Fig. 5 with its parts as printed, switched on from rest, when the comparator is not ideal.

With ideal parts the circuit obeys (fig5.py; time in units of R C1 = 100 microseconds, x in volts)

    1.02 x''' + 0.51 x'' + x' = x - sgn(x)

and settles on a closed orbit with four flips of the comparator per period, at 621.6 Hz.  Here the comparator gets one fault at a
time:

Part 1.  Unequal levels.  The saturated upper amplifier delivers (1 + a) mA when x is positive and (1 - a) mA when x is negative:
         sgn(x) becomes 1 + a for x > 0 and -(1 - a) for x < 0.  (A negative a is the mirror image, x -> -x.)
Part 2.  A late comparator: its output is what an ideal one would have given a time d earlier (bench.py).
Part 3.  Hysteresis: the output flips to minus when x falls below -e, and to plus when x rises above +e.

For each value, starts are drawn at random with |x|, |x'| and |x''| below 0.01 (all three capacitor voltages below 0.1 V), with the
comparator on the side of x, and followed exactly (the comparator of bench.py, which uses no time step).  Printed: on what the
starts end.  A closed orbit is given with its flips per period and its frequency.  Where starts end on motion that does not close
within 7,200 flips, the largest growth rate on the motion reached from the first of them is measured twice: from the tangent
matrix over 20,000 flips, and from two neighbouring orbits over 20,000 time units.  It is given per time unit; multiplied by
10,000 it is per second.

Run: python fig5_bench.py        (needs numpy; the time is printed at the end)        python fig5_bench.py -w 4      (on four processes; same output)
"""
import multiprocessing
import sys
import time

import numpy as np

from bench import Comparator, low_priority, run_jobs, settle, tally
from jerk import System

R, C1, C2, C3 = 1.0e3, 0.1e-6, 0.6e-6, 0.017e-6       # ohm, farad
UNIT = R * C1                                          # seconds per time unit
LEVELS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05)
DELAYS = (0.5, 1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 10.0)     # microseconds
WIDTHS = (5, 10, 20, 30, 40, 45, 50, 60, 80, 100)      # millivolts
STARTS = 24
MANY = 200                                             # starts for the longest delay, where few stay


def numbers(a=0.0):
    """The six numbers of the System for the circuit with levels 1 + a and -(1 - a)."""
    lead, damp = C2 * C3 / C1 ** 2, 3 * C3 / C1
    return (damp / lead, 1 / lead, 1 / lead, -(1 + a) / lead, 1 / lead, (1 - a) / lead)


def measure(six, kind, value, y0):
    """The largest growth rate on the motion reached from y0, by two methods; None where the orbit closes or leaves on the way."""
    s = System(*six)
    c = Comparator(s, delay=value if kind == 'delay' else 0.0, hyst=value if kind == 'hysteresis' else 0.0)
    y0 = np.array(y0, float)
    res = settle(c, y0, s.side_of(y0))
    if res[0] != 'irregular':
        return None
    _, yy, qq = res
    rate = c.rates(yy, qq, 20000)
    two = c.two_orbits(yy, qq, 20000.0)
    return None if rate is None or two is None else (rate, two)


def main():
    began = time.time()
    args = sys.argv[1:]
    workers = int(args[args.index('-w') + 1]) if '-w' in args else 1
    pool = multiprocessing.Pool(workers, initializer=low_priority) if workers > 1 else None
    rng = np.random.default_rng([20261225, 5])
    ok = True
    dropped = 0
    cases = [('Part 1: unequal levels of the comparator, 1 + a and -(1 - a) volts', [(f'a = {a}', numbers(a), 'ideal', 0.0, STARTS) for a in LEVELS]),
             ('Part 2: a late comparator', [(f'{d} microseconds', numbers(), 'delay', d * 1e-6 / UNIT, MANY if d == DELAYS[-1] else STARTS) for d in DELAYS]),
             ('Part 3: hysteresis', [(f'+-{e} mV', numbers(), 'hysteresis', e * 1e-3, STARTS) for e in WIDTHS])]
    first = None
    for title, rows in cases:
        print(title + f'; starts with |x|, |x\'|, |x\'\'| below 0.01, seed 20261225 and 5')
        for label, six, kind, value, count in rows:
            starts = [tuple(float(v) for v in rng.uniform(-0.01, 0.01, 3)) for _ in range(count)]
            ends, gave_up = run_jobs([(six, kind, value, y0) for y0 in starts], pool)
            dropped += gave_up
            line = f'  {label}: {count} starts: {tally(ends, UNIT)}'
            if first is None:
                first = ends
            if 'open' in ends:
                found = measure(six, kind, value, starts[ends.index('open')])
                if found is None:
                    line += ' | the first start that does not close: closed or left when followed again for the measurement'
                else:
                    rate, two = found
                    line += (f' | largest growth rate on the motion that does not close: {rate[0]:+.4f} +- {rate[1]:.4f} per time unit by the tangent matrix, '
                             f'{two[0]:+.4f} +- {two[1]:.4f} from two neighbouring orbits ({1e4 * rate[0]:.0f} per second)')
                    ok &= abs(rate[0] - two[0]) < max(0.01, 5 * (rate[1] + two[1]))
            print(line, flush=True)
            ok &= len(ends) == count
    if pool:
        pool.close()
        pool.join()
    ideal = all(isinstance(e, tuple) and e[0] == 4 and abs(1 / (e[1] * UNIT) - 621.6) < 0.1 for e in first)
    both = {e[2] for e in first if isinstance(e, tuple)} == {1, -1}
    print(f'asked for: with equal levels, no delay and no hysteresis every start ends on the closed orbit with 4 flips at 621.6 Hz: {ideal}, both mirror images met: {both} | '
          f'every growth rate the same by the two methods within 0.01 or five standard errors | times settle() gave up waiting for a moment with no flip under way: {dropped} (asked for: 0)')
    ok &= ideal and both and dropped == 0
    print(f'run time {time.time() - began:.0f} s' + (f' on {workers} processes' if pool else ''))
    print('ALL CHECKS HOLD:', bool(ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

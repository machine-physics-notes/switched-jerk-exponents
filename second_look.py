"""What a second round of referees asked for: the circuit of the journal's Fig. 5 with more hysteresis than fig5_bench.py tries and
with two capacitors off together from many starts, and three orbits that the other programs leave open, followed for longer.

Part 1.  Hysteresis of the comparator from +-90 to +-250 mV, parts as printed.  fig5_bench.py stops at +-100 mV, where the motion
         does not close.  Same comparator and same kind of starts as there: 24 for each value, |x|, |x'|, |x''| below 0.01.
Part 2.  Ideal comparator, C1 lowered and C2 raised together.  fig5_parts.py follows one start for each such circuit; here 40
         starts with |x|, |x'|, |x''| below 0.01 for each: both off by 4.5, 5, 5.5 and 6% with C3 as printed, and C1 at 95% with C2
         at 105% and C3 at 95, 97.5, 102.5 and 105%.  (With C3 at 100% that is the 5% case.  These five are the circuits, among
         the 125 of fig5_parts.py, in which its one start ran away.)
Part 3.  Followed for longer, from the ideal closed orbit of the system (cases a and b) or from the start of fig5_parts.py (case c):
           a.  Eq. (9), x''' + 0.5 x'' + x' = x - sgn(x), with a hysteresis of 0.04 (+-40 mV in the circuit): bench.py finds no
               repeat within 7,200 switches and a growth rate of zero;
           b.  x''' + 0.6 x'' + x' = 1.2 x - sgn(x) with a comparator that is 0.032 time units late: the same in bench.py;
           c.  the circuit with C3 at 97% of its printed value, ideal comparator: not closed after 12,000 flips in fig5_parts.py.

The numbers that the last line asks for were taken from the referees' reports and written into this program before its first run.
The first run gave all of them but one, so its last line was False (its output is kept as second_look.first_run.txt): for case c
a report said "about 1.31 kHz" and the program finds 1274.0 Hz.  The same referee's own output file gives the period 7.8493 time
units for that orbit, which is 1274.0 Hz, and the neighbouring rows of fig5_parts.out.txt (1291.0 and 1282.4 Hz for C3 at 95 and
96%) point there as well: the slip was in the report.  The last line now asks for 1274.0 Hz; nothing else was changed after the
first run.  The referees' programs are not in this repository and share nothing with it.

Run: python second_look.py        (needs numpy; the time is printed at the end)        python second_look.py -w 4      (on four processes; same output)
"""
import multiprocessing
import sys
import time

import numpy as np

from bench import Comparator, low_priority, run_jobs, settle, tally
from fig5_bench import UNIT, measure, numbers
from fig5_parts import FLIPS, PRINTED, R, START, kind, settle_on
from jerk import System, repeats, sgn_system

WIDTHS = (90, 110, 112, 115, 120, 125, 140, 150, 175, 200, 210, 220, 230, 250)          # millivolts
STARTS = 24
TOGETHER = (0.045, 0.05, 0.055, 0.06)                   # C1 lowered and C2 raised by this fraction, C3 as printed
THIRD = (0.95, 0.975, 1.025, 1.05)                      # C3 times this, with C1 at 95% and C2 at 105%
MANY = 40
LONG = 60000                                            # flips in Part 3, cases a and b
LONGER = 100000                                         # flips in Part 3, case c


def closed_ones(ends):
    return [e for e in ends if isinstance(e, tuple)]


def hertz(e):
    return 1.0 / (e[1] * UNIT)


def main():
    began = time.time()
    args = sys.argv[1:]
    workers = int(args[args.index('-w') + 1]) if '-w' in args else 1
    pool = multiprocessing.Pool(workers, initializer=low_priority) if workers > 1 else None
    ok = True
    dropped = 0

    print(f'Part 1: hysteresis of the comparator beyond +-100 mV, parts as printed; {STARTS} starts with |x|, |x\'|, |x\'\'| below 0.01 for each value, seed 20261225 and 6')
    rng = np.random.default_rng([20261225, 6])
    seen = {}
    for e in WIDTHS:
        starts = [tuple(float(v) for v in rng.uniform(-0.01, 0.01, 3)) for _ in range(STARTS)]
        ends, gave_up = run_jobs([(numbers(), 'hysteresis', e * 1e-3, y0) for y0 in starts], pool)
        dropped += gave_up
        seen[e] = ends
        line = f'  +-{e} mV: {STARTS} starts: {tally(ends, UNIT)}'
        if 'open' in ends:
            found = measure(numbers(), 'hysteresis', e * 1e-3, starts[ends.index('open')])
            if found is None:
                line += ' | the first start that does not close: closed or left when followed again for the measurement'
            else:
                rate, two = found
                line += (f' | largest growth rate on the motion that does not close: {rate[0]:+.4f} +- {rate[1]:.4f} per time unit by the tangent matrix, '
                         f'{two[0]:+.4f} +- {two[1]:.4f} from two neighbouring orbits ({1e4 * rate[0]:.0f} per second)')
                ok &= abs(rate[0] - two[0]) < max(0.01, 5 * (rate[1] + two[1]))
        print(line, flush=True)
        ok &= len(ends) == STARTS
    part1 = True
    for e, flips, want in ((115, 8, 297.6), (150, 2, 1181.7), (200, 2, 1143.7)):
        cl = closed_ones(seen[e])
        part1 &= bool(cl) and all(c[0] == flips and abs(hertz(c) - want) < 0.5 for c in cl)
    for e in (120, 125):
        cl = closed_ones(seen[e])
        part1 &= bool(cl) and all(c[0] == 4 for c in cl)
    part1 &= all(end == 'leaves' for end in seen[250])
    ok &= part1

    print(f'Part 2: ideal comparator, C1 lowered and C2 raised together; {MANY} starts with |x|, |x\'|, |x\'\'| below 0.01 for each circuit, seed 20261225 and 7')
    rng = np.random.default_rng([20261225, 7])
    p1, p2, p3 = PRINTED['C1'], PRINTED['C2'], PRINTED['C3']
    circuits = [(1 - p, 1 + p, 1.0) for p in TOGETHER] + [(0.95, 1.05, c) for c in THIRD]
    met = {}
    for a, b, c in circuits:
        starts = [tuple(float(v) for v in rng.uniform(-0.01, 0.01, 3)) for _ in range(MANY)]
        jobs = [(p1 * a, p2 * b, p3 * c, y0) for y0 in starts]
        results = pool.map(settle_on, jobs, chunksize=2) if pool else [settle_on(job) for job in jobs]
        met[(a, b, c)] = results
        counts = {}
        for what in results:
            word = kind(what) + (f' ({what[2]:.1f} Hz)' if what[0] == 'cycle' else '')
            counts[word] = counts.get(word, 0) + 1
        rates = [what[1] for what in results if what[0] == 'irregular']
        print(f'  C1 x {a:g}, C2 x {b:g}, C3 x {c:g}: ' + ', '.join(f'{n} {word}' for word, n in sorted(counts.items(), key=lambda item: -item[1]))
              + (f' | growth rates of the irregular ones between {min(rates):+.4f} and {max(rates):+.4f} per unit of R C1' if rates else ''), flush=True)
        ok &= len(results) == MANY
    five = met[(0.95, 1.05, 1.0)]
    twelve = any(what[:2] == ('cycle', 12) and abs(what[2] - 158.0) < 0.5 for what in five)
    away = any('leaves' in what[0] for what in five)
    irregular = any(what[0] == 'irregular' for c in (0.95, 0.975, 1.025) for what in met[(0.95, 1.05, c)])
    ok &= twelve and away and irregular
    if pool:
        pool.close()
        pool.join()

    print('Part 3: three orbits that bench.py and fig5_parts.py leave open, followed for longer')
    part3 = True
    for label, s, how, value, flips, period_asked, mult_asked in (
            ('a. x\'\'\' + 0.5 x\'\' + x\' = x - sgn(x), hysteresis 0.04', sgn_system(0.5, 1.0, 1.0), 'hysteresis', 0.04, 32, 131.896, 0.968),
            ('b. x\'\'\' + 0.6 x\'\' + x\' = 1.2 x - sgn(x), delay 0.032', sgn_system(0.6, 1.2, 1.0), 'delay', 0.032, 4, None, 0.996)):
        ideal = Comparator(s)
        y0 = np.array((0.0, 1.0, 0.0))
        res = settle(ideal, y0, s.side_of(y0), flips=4000)
        assert res[0] == 'closes', res[0]
        _, k0, y, q, _ = res
        c = Comparator(s, delay=value) if how == 'delay' else Comparator(s, hyst=value)
        res = settle(c, y, q, flips=1200, more=LONG)
        dropped += ideal.dropped + c.dropped
        if res[0] != 'closes':
            print(f'  {label}, from the ideal closed orbit ({k0} switches): {"the orbit leaves" if res[0] == "leaves" else f"does not close within {LONG} switches"}')
            part3 = False
            continue
        _, kk, yy, qq, mark = res
        per, mult = c.cycle(yy, qq, kk)
        diff = c.multipliers_by_differences(mark, -qq, kk)
        if diff is None:
            diff = (float('nan'), float('nan'))
        print(f'  {label}, from the ideal closed orbit ({k0} switches): closes after {kk} switches when followed for {LONG}, period {per:.6f}, '
              f'multipliers {", ".join(f"{m:.5f}" for m in mult)} | by differences {diff[0]:.5f}, {diff[1]:.5f}', flush=True)
        part3 &= kk == flips and abs(mult[0] - 1) < 1e-4 and abs(mult[1] - mult_asked) < 0.002 and abs(mult[1] - diff[0]) < 2e-4 and mult[1] < 1
        if period_asked is not None:
            part3 &= abs(per - period_asked) < 0.001
    c3 = 0.97 * p3
    lead, damp, unit = p2 * c3 / p1 ** 2, 3 * c3 / p1, R * p1
    s = System(damp / lead, 1 / lead, 1 / lead, -1 / lead, 1 / lead, 1 / lead)
    pts, word = s.crossings(START, LONGER)
    k = repeats([(p[1], p[2]) for p in pts], tol=1e-7, tight=1e-10, counts=FLIPS) if word == 'ok' else None
    if k is None:
        print(f'  c. the circuit with C3 x 0.97, start {START}: ' + ('the voltages run away' if word != 'ok' else f'not closed to the tolerance after {LONGER} flips'))
        part3 = False
    else:
        freq = 1.0 / ((pts[-1][0] - pts[-1 - k][0]) * unit)
        print(f'  c. the circuit with C3 x 0.97, start {START}: closed orbit, {k} flips per period, {freq:.1f} Hz, when followed for {LONGER} flips')
        part3 &= k == 2 and abs(freq - 1274.0) < 0.5
    ok &= part3

    print(f'asked for (from the referees\' reports, fixed before the first run, but for the frequency of case c, see the first lines of the program): Part 1: every start that closes does so with 8 switches at 297.6 Hz for +-115 mV, with 2 switches '
          f'at 1181.7 Hz for +-150 mV and at 1143.7 Hz for +-200 mV (each within 0.5 Hz), with 4 switches for +-120 and +-125 mV, and at least one start closes for each of these; all '
          f'starts leave for +-250 mV: {part1} | every growth rate the same by the two methods within 0.01 or five standard errors | Part 2: with both capacitors off by 5% at least one '
          f'start ends on a closed orbit with 12 flips at 158.0 Hz (within 0.5 Hz): {twelve}, and at least one runs away: {away}; with C3 at 95, 97.5 or 102.5% as well at least one '
          f'start is irregular: {irregular} | Part 3: a closes after 32 switches with period 131.896 (within 0.001) and largest multiplier 0.968 (within 0.002), b closes after 4 switches '
          f'with multiplier 0.996 (within 0.002), c closes with 2 flips at 1274.0 Hz (within 0.5 Hz): {part3} | times settle() gave up waiting for a moment with no flip under way: '
          f'{dropped} (asked for: 0)')
    ok &= dropped == 0
    print(f'run time {time.time() - began:.0f} s' + (f' on {workers} processes' if pool else ''))
    print('ALL CHECKS HOLD:', bool(ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

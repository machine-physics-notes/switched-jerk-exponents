"""The circuit of the journal's Fig. 5 when its capacitors are off their printed values: what it settles on after being switched on.

With ideal parts the circuit obeys (fig5.py; time in units of R C1, x in volts)

    (C2 C3 / C1^2) x''' + (3 C3 / C1) x'' + x' = x - sgn(x),          printed: C1 = 0.1, C2 = 0.6, C3 = 0.017 microfarad, R = 1 kilohm.

Part 1.  One capacitor at a time is multiplied by a factor from 0.80 to 1.20 in steps of 0.01, the other two keep their printed
         values.  The circuit is switched on with nearly empty capacitors, (x, x', x'') = (0.001, 0.002, -0.001).
Part 2.  Two or three capacitors off together, same start: C1 lowered and C2 raised by the same fraction (the direction in which
         Part 1 meets irregular motion and runaway soonest), the opposite direction, and every combination of 95%, 97.5%, 100%,
         102.5% and 105% for the three capacitors (125 circuits).
Part 3.  Other starts.  At values of C1 and C2 next to the edge of Part 1, twenty starts drawn at random with |x|, |x'|, |x''|
         below 0.01: near the edge the outcome depends on the start.

Each orbit is followed exactly (jerk.py) through 3,200 flips of an ideal comparator.  Printed: a closed orbit with its number of
flips per period and its frequency, or that the voltages run away, or, if neither has happened, what a further 8,800 flips show:
a closed orbit after all, irregular motion with its largest growth rate (with the jump), irregular motion that runs away in the
end, or an orbit that has not closed to the tolerance although its growth rate is zero within the error (slow settling next to a
change of kind, or a period of more than 64 flips).  "Closed" means that the last flips repeat to 1e-7, asked only once some
number of flips repeats to 1e-10 (jerk.py, repeats: this keeps twice the period from being taken for the period).

Run: python fig5_parts.py        (needs numpy; the time is printed at the end)        python fig5_parts.py -w 4      (on four processes)
"""
import multiprocessing
import sys
import time

import numpy as np

from jerk import System, repeats

R = 1.0e3                                      # ohm
PRINTED = {'C1': 0.1e-6, 'C2': 0.6e-6, 'C3': 0.017e-6}          # farad
START = (0.001, 0.002, -0.001)
FLIPS = (2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64)


def closed(pts):
    """Number of flips per period if the last crossings repeat, else None."""
    return repeats([(p[1], p[2]) for p in pts], tol=1e-7, tight=1e-10, counts=FLIPS)


def settle_on(job):
    """job = (C1, C2, C3, start).  Returns ('cycle', flips, hertz) | ('leaves', flips so far) | ('irregular', rate, standard error)
    | ('irregular, then leaves', flips) | ('unsettled', rate, standard error)."""
    c1, c2, c3, start = job
    lead, damp, unit = c2 * c3 / c1 ** 2, 3 * c3 / c1, R * c1
    s = System(damp / lead, 1 / lead, 1 / lead, -1 / lead, 1 / lead, 1 / lead)
    pts, word = s.crossings(start, 3200)
    if word != 'ok':
        return ('leaves', len(pts))
    k = closed(pts)
    if k is None:
        pts, word = s.crossings(start, 12000)
        if word != 'ok':
            return ('irregular, then leaves', len(pts))
        k = closed(pts)
        if k is None:
            r = s.rates(start, 6000, 6000)
            rate, se = float(r['rates'][0]), float(r['se'][0])
            return ('irregular' if rate > 0.002 + 3 * se else 'unsettled', rate, se)
    return ('cycle', k, 1.0 / ((pts[-1][0] - pts[-1 - k][0]) * unit))


def words(what):
    if what[0] == 'cycle':
        return f'closed orbit, {what[1]} flips per period, {what[2]:.1f} Hz'
    if what[0] == 'leaves':
        return f'the voltages run away (after {what[1]} flips)'
    if what[0] == 'irregular':
        return f'irregular for 12000 flips, largest growth rate {what[1]:+.4f} +- {what[2]:.4f} per unit of R C1'
    if what[0] == 'unsettled':
        return f'not closed to the tolerance after 12000 flips, largest growth rate {what[1]:+.4f} +- {what[2]:.4f}: slow settling or a long period'
    return f'irregular at first, the voltages run away after {what[1]} flips'


def kind(what):
    return f'{what[1]} flips' if what[0] == 'cycle' else ('run away' if 'leaves' in what[0] else what[0])


def low_priority():
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p          # without the types the call fails without a word on 64-bit Windows
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x40)
    except Exception:
        pass


def main():
    began = time.time()
    args = sys.argv[1:]
    workers = int(args[args.index('-w') + 1]) if '-w' in args else 1
    pool = multiprocessing.Pool(workers, initializer=low_priority) if workers > 1 else None

    def run(jobs):
        return pool.map(settle_on, jobs, chunksize=2) if pool else [settle_on(job) for job in jobs]

    ok = True
    p1, p2, p3 = PRINTED['C1'], PRINTED['C2'], PRINTED['C3']
    print('Part 1: one capacitor multiplied by a factor, the other two as printed; start', START)
    seen = {}
    for name in ('C1', 'C2', 'C3'):
        factors = [round(0.80 + 0.01 * i, 2) for i in range(41)]
        jobs = []
        for factor in factors:
            parts = dict(PRINTED)
            parts[name] *= factor
            jobs.append((parts['C1'], parts['C2'], parts['C3'], START))
        for factor, what in zip(factors, run(jobs)):
            seen[(name, factor)] = what
            print(f'  {name} x {factor:.2f}: {words(what)}', flush=True)
        stretches = []                                     # consecutive factors with the same kind of outcome
        for factor in factors:
            word = kind(seen[(name, factor)])
            if stretches and stretches[-1][0] == word:
                stretches[-1][2] = factor
            else:
                stretches.append([word, factor, factor])
        print(f'  {name} in short: ' + '; '.join(f'{lo:.2f}' + ('' if lo == hi else f' to {hi:.2f}') + f': {word}' for word, lo, hi in stretches))
    for name in ('C1', 'C2', 'C3'):
        ok &= seen[(name, 1.0)][:2] == ('cycle', 4) and abs(seen[(name, 1.0)][2] - 621.6) < 0.1       # the printed parts: the orbit of fig5.py
    ok &= seen[('C1', 0.80)][0] == 'leaves' and seen[('C2', 1.20)][0] == 'leaves'
    ok &= all(seen[key][:2] == ('cycle', 2) for key in (('C1', 1.20), ('C2', 0.80), ('C3', 0.80)))
    ok &= all(seen[('C3', f)][0] != 'leaves' for f in [round(0.80 + 0.01 * i, 2) for i in range(41)])

    print('Part 2: more than one capacitor off; start', START)
    steps = [round(0.005 * i, 3) for i in range(1, 13)]
    for label, sign in (('C1 lowered and C2 raised by the same fraction, C3 as printed', -1), ('C1 raised and C2 lowered by the same fraction, C3 as printed', 1)):
        print(f'  {label}:')
        results = run([(p1 * (1 + sign * p), p2 * (1 - sign * p), p3, START) for p in steps])
        for p, what in zip(steps, results):
            seen[(sign, p)] = what
            print(f'    {100 * p:.1f}%: {words(what)}', flush=True)
    grid = (0.95, 0.975, 1.0, 1.025, 1.05)
    combos = [(a, b, c) for a in grid for b in grid for c in grid]
    results = run([(p1 * a, p2 * b, p3 * c, START) for a, b, c in combos])
    counts = {}
    for what in results:
        counts[kind(what)] = counts.get(kind(what), 0) + 1
    print('  every combination of 95%, 97.5%, 100%, 102.5%, 105% for C1, C2 and C3 (125 circuits): ' + ', '.join(f'{n} {word}' for word, n in sorted(counts.items(), key=lambda item: -item[1])))
    for (a, b, c), what in zip(combos, results):
        if kind(what) not in ('2 flips', '4 flips'):
            print(f'    C1 x {a}, C2 x {b}, C3 x {c}: {words(what)}')
    ok &= sum(counts.values()) == 125 and results[combos.index((1.0, 1.0, 1.0))][:2] == ('cycle', 4)
    ok &= seen[(-1, 0.06)][0] == 'leaves' and all(seen[(1, p)][:2] == ('cycle', 2) for p in steps if p >= 0.02)

    print('Part 3: twenty starts drawn with |x|, |x\'|, |x\'\'| below 0.01, seed 20261225')
    rng = np.random.default_rng(20261225)
    for name, factor in (('C1', 0.93), ('C1', 0.92), ('C1', 0.91), ('C1', 0.905), ('C1', 0.90), ('C2', 1.09), ('C2', 1.10), ('C2', 1.11)):
        parts = dict(PRINTED)
        parts[name] *= factor
        starts = [tuple(float(v) for v in rng.uniform(-0.01, 0.01, 3)) for _ in range(20)]
        results = run([(parts['C1'], parts['C2'], parts['C3'], y0) for y0 in starts])
        counts = {}
        for what in results:
            word = kind(what) + (f' ({what[2]:.0f} Hz)' if what[0] == 'cycle' else '')
            counts[word] = counts.get(word, 0) + 1
        rates = [what[1] for what in results if what[0] == 'irregular']
        print(f'  {name} x {factor}: ' + ', '.join(f'{n} {word}' for word, n in sorted(counts.items(), key=lambda item: -item[1]))
              + (f' | growth rates of the irregular ones between {min(rates):+.4f} and {max(rates):+.4f}' if rates else ''), flush=True)
        ok &= len(results) == 20
    if pool:
        pool.close()
        pool.join()
    print('asked for: Part 1: at the printed values a closed orbit with 4 flips per period at 621.6 Hz, in all three lists; C1 x 0.80 and C2 x 1.20 run away; C1 x 1.20, C2 x 0.80 '
          'and C3 x 0.80 give 2 flips; no value of C3 runs away | Part 2: C1 lowered and C2 raised by 6% runs away; C1 raised and C2 lowered by 2% or more gives 2 flips; the '
          'middle of the 125 circuits is the printed one')
    print(f'run time {time.time() - began:.0f} s' + (f' on {workers} processes' if pool else ''))
    print('ALL CHECKS HOLD:', bool(ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

"""The printed largest Lyapunov exponents of the switched jerk systems of 2000, against four calculations, with two controls.

Rows (printed values read from the tables and the text of the papers):
  Am. J. Phys. 68, 758 (2000), Table I, start (0, 1, 0) each:
      x''' = -0.5 x'' - x' - x + sgn(x)        0.152
      x''' = -0.5 x'' - x' + x - sgn(x)        0.601
      x''' = -0.7 x'' - x' - x + H(x)          0.085        (H(x) = 1 for x > 0, else 0)
  Phys. Lett. A 266, 19 (2000), Table 1, x''' + 0.6 x'' + x' = G(x), no start printed (here (0, 1, 0)); the review has the same rows:
      G = B x - C sgn(x), B = 1.2              0.657
      G = -B x + C sgn(x), B = 1.2             0.162
  the text of all three papers, start (0.03, -0.33, -0.3) from the review:
      x''' + 0.55 x'' + x' = 2.84 x - sgn(x)   1.055
  two rows with a continuous G, as controls of the method (same tables):
      x''' = -0.6 x'' - x' + (|x| - 1)         0.036        (start (0, 0, 0) from the journal's Table I)
      x''' + 0.6 x'' + x' = C - B max(x, 0), B = 6          0.093        (Phys. Lett. A Table 1, no start printed; here (0, 1, 0), C = 1)

For each row: the largest real part of the eigenvalues of the linear part (for the switched rows the linear part is the same on both
sides, so a tangent matrix that is not made to jump at the switch grows at exactly this rate, whatever the orbit does); the growth
rates with the jump (jerk.py: rates); the largest rate from two neighbouring orbits followed exactly (no tangent matrix at all); and
the largest rate from the fixed-step method that does not look for the switches.  If the orbit settles on a cycle, its period and
multipliers are given too.

Run: python table.py            (about twenty minutes; needs numpy)             python table.py quick      (shorter runs, two minutes)
"""
import sys

import numpy as np

from jerk import System, repeats, sgn_system

ROWS = [
    ('AJP Table I   -0.5x\'\' - x\' - x + sgn(x)', System(0.5, 1.0, -1.0, 1.0, -1.0, -1.0), (0.0, 1.0, 0.0), 0.152, True),
    ('AJP Table I   -0.5x\'\' - x\' + x - sgn(x)', sgn_system(0.5, 1.0, 1.0), (0.0, 1.0, 0.0), 0.601, True),
    ('AJP Table I   -0.7x\'\' - x\' - x + H(x)', System(0.7, 1.0, -1.0, 1.0, -1.0, 0.0), (0.0, 1.0, 0.0), 0.085, True),
    ('PLA Table 1   A = 0.6, G = 1.2x - sgn(x)', sgn_system(0.6, 1.2, 1.0), (0.0, 1.0, 0.0), 0.657, True),
    ('PLA Table 1   A = 0.6, G = -1.2x + sgn(x)', System(0.6, 1.0, -1.2, 1.0, -1.2, -1.0), (0.0, 1.0, 0.0), 0.162, True),
    ('text, eq. 14  A = 0.55, G = 2.84x - sgn(x)', sgn_system(0.55, 2.84, 1.0), (0.03, -0.33, -0.3), 1.055, True),
    ('control       A = 0.6, G = |x| - 1 (continuous)', System(0.6, 1.0, 1.0, -1.0, -1.0, -1.0), (0.0, 0.0, 0.0), 0.036, False),
    ('control       A = 0.6, G = 1 - 6 max(x, 0) (continuous)', System(0.6, 1.0, -6.0, 1.0, 0.0, 1.0), (0.0, 1.0, 0.0), 0.093, False),
]


def cycle_of(s, start, settle):
    """If the orbit has settled on a cycle: (crossings per period, period, multipliers with jumps), else None."""
    out, how = s.crossings(start, settle + 40)
    if how != 'ok':
        return how
    k = repeats([(o[1], o[2]) for o in out])
    if k is None:
        return None
    period = out[-1][0] - out[-1 - k][0]
    mono = np.eye(3)
    for j in range(k, 0, -1):                             # the last k crossings, in order
        t, v, a, side_after = out[-j]
        dt = t - out[-j - 1][0]
        mono = s.jump_matrix(v) @ s.expm(-side_after, dt) @ mono
    mult = sorted((abs(z) for z in np.linalg.eigvals(mono)), reverse=True)
    return k, period, mult


def main():
    quick = 'quick' in sys.argv[1:]
    count, settle, span, steps = (4000, 1500, 2000.0, 100000) if quick else (40000, 3000, 20000.0, 400000)
    ok = True
    print(f'Printed largest exponents against four calculations ({"short" if quick else "full"} runs: {count} switches after {settle}, two orbits over {span:.0f} time units, '
          f'fixed-step method {steps} steps of 0.01, five times as many for the two controls)')
    table = []
    asked = (None, 4, None, 4, None, 2, None, None)           # switches per period of the closed orbit; None: no closed orbit
    for (name, s, start, printed, switched), want in zip(ROWS, asked):
        eig = s.largest_real_part() if switched else None
        cyc = cycle_of(s, start, settle)
        r = s.rates(start, count, settle)
        bare = s.rates(start, count // 10, settle, jumps=False) if switched else None
        two = s.two_orbits(start, span)
        naive = s.naive_rk4(start, steps if switched else 5 * steps)      # the controls are weakly irregular: a short run is too noisy to compare
        print(name, '| start', start, '| printed', printed)
        if switched:
            print(f'    largest real part of the eigenvalues of the linear part: {eig:.5f} (to three decimals {round(eig, 3):.3f}) | tangent matrix without the jump: {bare["rates"][0]:+.4f}')
        print(f'    tangent matrix with the jump: {r["rates"][0]:+.4f} +- {r["se"][0]:.4f}, {r["rates"][1]:+.4f}, {r["rates"][2]:+.4f} | sum {r["rates"].sum():+.4f} (-A = {-s.A:+.2f}) '
              f'| over {r["time"]:.0f} time units | slowest crossing {r["slowest_crossing"]:.4f}')
        print(f'    two neighbouring orbits followed exactly: {two["rate"]:+.4f} +- {two["se"]:.4f} | fixed-step method without a search for the switches: '
              f'{naive["rate"]:+.4f}' + ('' if naive['se'] is None else f' +- {naive["se"]:.4f}') + f' over {naive["counted"]} steps'
              + ('' if naive['left'] is None else f' (its orbit leaves at step {naive["left"]})'))
        if isinstance(cyc, tuple):
            k, period, mult = cyc
            print(f'    the orbit settles on a cycle with {k} switches per period, period {period:.6f}, multipliers {", ".join(f"{m:.5f}" for m in mult)}')
        else:
            print('    the orbit does not settle on a cycle with up to 32 switches per period' if cyc is None else f'    the orbit: {cyc}')
        table.append((name, printed, eig, r, two, naive, cyc))
        ok &= abs(r['rates'].sum() + s.A) < 1e-3
        ok &= abs(r['rates'][0] - two['rate']) < max(0.004, 4 * (r['se'][0] + two['se']))         # the two exact ways agree
        if want is None:
            ok &= cyc is None
            if switched:                                   # the exact exponent is not the printed one
                ok &= abs(r['rates'][0] - printed) > max(0.008, 5 * r['se'][0]) and abs(two['rate'] - printed) > max(0.008, 5 * two['se'])
        else:
            ok &= isinstance(cyc, tuple) and cyc[0] == want
        if switched:
            ok &= round(eig, 3) == printed and abs(bare['rates'][0] - eig) < 2e-3 and naive['counted'] >= 50000 and abs(naive['rate'] - eig) < 0.02
        else:
            ok &= abs(r['rates'][0] - printed) < 0.004 and naive['left'] is None and abs(naive['rate'] - printed) < max(0.006, 3 * naive['se'])
        if isinstance(cyc, tuple):
            ok &= abs(cyc[2][0] - 1) < 1e-5 and cyc[2][1] < 1 and abs(r['rates'][0]) < 1e-3
    print()
    print('summary: printed | eigenvalue | with the jump | two exact orbits | fixed step, no search')
    for name, printed, eig, r, two, naive, cyc in table:
        kind = f'cycle ({cyc[0]} switches)' if isinstance(cyc, tuple) else 'no cycle found'
        print(f'  {name:52s} {printed:.3f} | {"   -   " if eig is None else f"{eig:.5f}"} | {r["rates"][0]:+.4f} | {two["rate"]:+.4f} | {naive["rate"]:+.4f} | {kind}')
    print('asked for: rows 2, 4 and 6 settle on a closed orbit with 4, 4 and 2 switches per period, one multiplier 1 and the others below 1, largest rate zero within 0.001 | '
          'the other rows do not close; in rows 1, 3 and 5 both exact rates differ from the printed value by more than 0.008 and five standard errors | '
          'the two exact rates agree within 0.004 or four times the sum of their standard errors | the rates add up to -A within 0.001 | switched rows: the eigenvalue '
          'rounds to the printed value, the tangent matrix without the jump gives it within 0.002 and the fixed-step method within 0.02 over at least 50000 steps | '
          'controls: the rate with the jump within 0.004 of the printed value, the fixed-step method within 0.006 or three standard errors')
    print('ALL CHECKS HOLD:', bool(ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

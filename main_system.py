"""The circuit called maximally chaotic: x''' + 0.55 x'' + x' = 2.84 x - sgn(x), from the printed start (0.03, -0.33, -0.3).

Printed for it (Am. J. Phys. 68, 758 (2000), text at eq. 14; Phys. Lett. A 266, 19 (2000); Sprott and Linz, Int. J. Chaos Theory
Appl. 5(2) (2000), which also prints the start): Lyapunov exponents (1.055, 0, -1.655), Kaplan-Yorke dimension 2.637.

This program follows the orbit exactly (jerk.py) and prints
  1. what the orbit settles on, and how large the closed curve is,
  2. the multipliers of that cycle over one period, with the jump of the tangent matrix at each switch, and without it,
  3. the growth rates along the orbit: tangent matrix with jumps, tangent matrix without jumps, two neighbouring orbits followed
     exactly, and the fixed-step method that does not look for the switches,
  4. the sum of the growth rates against -0.55 and against the sum of the printed values,
  5. the same orbit in the scaling of the journal paper, x''' + 0.55 x'' + x' = 2.84 [x - sgn(x)].
  6. the return map of the section x = 0 near the cycle by plain differences: start a little beside the crossing point, follow the
     orbit exactly through two switches, see where it comes back.  No tangent matrix and no jump formula enter; the two
     multipliers of the cycle must come out again.
  7. the symmetric closed orbits with two switches straight from the closed form, without following any orbit: an orbit that enters
     x > 0 at (0, v, a) and arrives at (0, -v, -a) a time H later exists exactly if the first component of tanh(M H / 2) p
     vanishes (M the matrix of the linear part, p the rest point of that side), and (0, v, a) is then that vector.  Every such H
     below 40 is listed with its multipliers; the stable cycle must be among them, with half the period found in item 1.
  8. the same closed form with other values of B at A = 0.55: between which values of B around the printed one such an orbit
     exists and attracts.  Below the lower value the symmetric orbit repels; above the upper value the equation of item 7 has no
     solution at all, the stable orbit and its twin having merged.  The printed B = 2.84 lies inside this narrow range.  Then
     every B from 0.02 to 3.20 in steps of 0.02: all the ranges in which such an orbit attracts.
  9. a neighbour that is irregular when followed exactly: B = 2.7 at A = 0.55, from the start (0, 0.388, 0.319).  Its largest
     growth rate, with the jump and from two neighbouring orbits, is about a tenth of the eigenvalue of its linear part.
 10. below the lower end of item 8: for ten values of B the orbit is followed from a point next to the symmetric orbit, which
     repels there.  Printed: the closed orbit it settles on (switches per period, period, lopsided or its own mirror image), or
     the largest growth rate if it does not close, or that it runs away.

The last line asks for: item 1, 600 switches without leaving, a period that no longer changes (1e-10) and two crossings that are
mirror images; item 2, multipliers 1 and one below 1, and the determinant equal to exp(-A T); item 3, the largest rate with the
jumps zero within 1e-4 and from two orbits within 0.01, the rate without the jumps within 0.001 of the largest eigenvalue, which
rounds to the printed 1.055, and the fixed-step rate within 0.02 of it over a run in which the orbit stays; item 4, the rates add
up to -A; item 5, the same switching times in the journal's scaling, and the unscaled start runs away; item 6, the multipliers of
item 2 again within 3e-7; item 7, exactly one attracting solution, with half the period of item 1; item 8, the printed B inside a
range narrower than 0.2 and inside one of the ranges of the scan; item 9, a largest rate above 0.05 that is the same by two
methods within 0.015; item 10, only that at B = 2.80 the orbit closes with two switches and is lopsided.  The other lines of item
10, the ends of the ranges and the number of roots in item 7 are printed and not asked for.

Run: python main_system.py        (about six minutes; needs numpy)
"""
import sys

import numpy as np

from jerk import System, repeats, sgn_system

A, B = 0.55, 2.84
START = (0.03, -0.33, -0.3)
PRINTED = (1.055, 0.0, -1.655)


def symmetric_orbits(s, top=40.0, points=19901):
    """Symmetric closed orbits with two switches from the closed form: list of (half period H, x' and x'' at the upward switch,
    whether x keeps one sign between the switches, sizes of the multipliers over the period)."""
    V, Vinv, lam1, rest = s.V[1], s.Vinv[1], s.lam[1], s.rest[1]
    c = Vinv @ rest

    def start_of(H):                                      # tanh(M H / 2) p
        return ((V * np.tanh(lam1 * H / 2)) @ c).real

    grid = np.linspace(0.2, top, points)
    vals = [start_of(H)[0] for H in grid]
    out = []
    for lo, hi, f_lo, f_hi in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if f_lo * f_hi < 0:
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if mid == lo or mid == hi:
                    break
                if start_of(lo)[0] * start_of(mid)[0] <= 0:
                    hi = mid
                else:
                    lo = mid
            H = 0.5 * (lo + hi)
            y0 = start_of(H)
            xs = np.array([s.state(np.array([0.0, y0[1], y0[2]]), 1, u)[0] for u in np.linspace(0.0, H, 4001)[1:-1]])
            real = bool(y0[1] > 0 and xs.min() > 0)
            m = s.jump_matrix(y0[1]) @ s.expm(-1, H) @ s.jump_matrix(y0[1]) @ s.expm(1, H)
            out.append((H, float(y0[1]), float(y0[2]), real, sorted((abs(z) for z in np.linalg.eigvals(m)), reverse=True)))
    return out


def main():
    ok = True
    s = sgn_system(A, B, 1.0)
    lam = sorted(s.lam[1], key=lambda z: -z.real)
    print(f"x''' + {A} x'' + x' = {B} x - sgn(x), start {START} read as (x, x', x'')")
    print('1. eigenvalues of the linear part (the same on both sides):', ', '.join(f'{z.real:.9f}{z.imag:+.9f}i' for z in lam))
    out, how = s.crossings(START, 600)
    ok &= how == 'ok' and len(out) == 600
    period = out[-1][0] - out[-3][0]
    up = [o for o in out[-2:] if o[3] > 0][0]
    down = [o for o in out[-2:] if o[3] < 0][0]
    drift = max(abs(out[-1][1] - out[-3][1]), abs(out[-1][2] - out[-3][2]))
    print(f'   first switch at t = {out[0][0]:.8f}; after 600 switches: period {period:.12f}; upward crossing (x\', x\'\') = ({up[1]:.8f}, {up[2]:.8f}), '
          f'downward ({down[1]:.8f}, {down[2]:.8f}); change over the last period {drift:.1e}; smallest crossing speed on the way {min(abs(o[1]) for o in out):.8f}')
    ok &= drift < 1e-10 and abs(up[1] + down[1]) < 1e-9 and abs(up[2] + down[2]) < 1e-9
    approach = [abs(abs(o[1]) - abs(up[1])) for o in out[:120]]
    print('   distance of the crossing speed from its final value after 10, 20, 40, 80 switches:', ', '.join(f'{approach[k - 1]:.1e}' for k in (10, 20, 40, 80)))
    # size of the closed curve: sample one period from the last upward crossing
    y = np.array([0.0, up[1], up[2]])
    half = out[-1][0] - out[-2][0]
    ts = np.linspace(0.0, half, 4001)
    pts = np.array([s.state(y, 1, t) for t in ts])
    print(f'   on the cycle x runs between -{pts[:, 0].max():.4f} and {pts[:, 0].max():.4f} and x\' between {-np.abs(pts[:, 1]).max():.4f} and {np.abs(pts[:, 1]).max():.4f} '
          f'(rest points at x = -{1 / B:.4f} and {1 / B:.4f})')

    first, second = out[-2], out[-1]
    t1, t2 = out[-2][0] - out[-3][0], out[-1][0] - out[-2][0]
    side1 = -first[3]                                    # the side the orbit is on before the crossing named first
    mono = s.jump_matrix(second[1]) @ s.expm(-side1, t2) @ s.jump_matrix(first[1]) @ s.expm(side1, t1)
    mult = sorted(np.linalg.eigvals(mono), key=lambda z: -abs(z))
    bare = s.expm(-side1, t2) @ s.expm(side1, t1)
    mult_bare = sorted(np.linalg.eigvals(bare), key=lambda z: -abs(z))
    print('2. multipliers of the cycle over one period, with the jumps:', ', '.join(f'{abs(z):.8f}' for z in mult),
          '| logarithm over the period:', ', '.join(f'{np.log(abs(z)) / period:+.6f}' for z in mult))
    print(f'   determinant {np.linalg.det(mono):.10e} | exp(-A T) = {np.exp(-A * period):.10e} | half periods {t1:.10f}, {t2:.10f}')
    print('   the same product without the jumps:', ', '.join(f'{abs(z):.4f}' for z in mult_bare),
          '| logarithm over the period:', ', '.join(f'{np.log(abs(z)) / period:+.6f}' for z in mult_bare))
    ok &= abs(abs(mult[0]) - 1) < 1e-6 and abs(mult[1]) < 1 and abs(np.linalg.det(mono) / np.exp(-A * period) - 1) < 1e-8

    with_jumps = s.rates(START, 2000, 400)
    without = s.rates(START, 2000, 400, jumps=False)
    two = s.two_orbits(START, 4000.0)
    naive = s.naive_rk4(START, 200000)
    print('3. growth rates along the orbit, tangent matrix with the jumps:   ', ', '.join(f'{x:+.6f}' for x in with_jumps['rates']), f'| sum {with_jumps["rates"].sum():+.6f}')
    print('                                tangent matrix without the jumps:', ', '.join(f'{x:+.6f}' for x in without['rates']), f'| sum {without["rates"].sum():+.6f}')
    print(f'   largest rate from two neighbouring orbits followed exactly (no tangent matrix): {two["rate"]:+.5f} +- {two["se"]:.5f} over {two["time"]:.0f} time units')
    print(f'   largest rate from the fixed-step method that does not look for the switches (step 0.01, {naive["counted"]} steps): {naive["rate"]:+.4f}'
          + ('' if naive['left'] is None else f' (its orbit leaves at step {naive["left"]})'))
    print(f'   printed: {PRINTED[0]} | largest eigenvalue of the linear part: {s.largest_real_part():.6f}')
    ok &= abs(with_jumps['rates'][0]) < 1e-4 and abs(two['rate']) < 0.01
    ok &= abs(without['rates'][0] - s.largest_real_part()) < 1e-3 and naive['left'] is None and abs(naive['rate'] - s.largest_real_part()) < 0.02
    ok &= round(s.largest_real_part(), 3) == PRINTED[0]
    print(f'4. sum of the rates with the jumps {with_jumps["rates"].sum():+.6f} | -A = {-A:+.2f} | sum of the printed values {sum(PRINTED):+.3f} '
          f'| 2 + {PRINTED[0]}/{-PRINTED[2]} = {2 + PRINTED[0] / -PRINTED[2]:.3f} (printed dimension 2.637) | with -A - {PRINTED[0]} = {-A - PRINTED[0]:.3f} in place of {PRINTED[2]}: '
          f'{2 + PRINTED[0] / (A + PRINTED[0]):.3f}')
    ok &= abs(with_jumps['rates'].sum() + A) < 1e-6
    other = sgn_system(0.6, B, 1.0).largest_real_part()
    print(f'   if A were 0.6 (the value of the tables), the three printed values would add up to -A, but the largest eigenvalue of the linear part would be {other:.4f}')

    journal = System(A, 1.0, B, -B, B, B)                 # x''' + A x'' + x' = B [x - sgn(x)]
    scaled = tuple(B * c for c in START)
    out_j, how_j = journal.crossings(scaled, 600)
    same_times = how_j == 'ok' and max(abs(a[0] - b[0]) for a, b in zip(out, out_j)) < 1e-8
    same_size = how_j == 'ok' and abs(out_j[-1][1] / out[-1][1] - B) < 1e-8
    raw, how_raw = journal.crossings(START, 600)
    print(f"5. in the journal's scaling, x''' + {A} x'' + x' = {B} [x - sgn(x)]: start multiplied by {B}: the same switching times: {same_times}, "
          f'crossing speeds {B} times as large: {same_size} | start not multiplied: {how_raw} after {len(raw)} switches')
    ok &= same_times and same_size and how_raw == 'escape'

    def back(v, a, switches=2):                           # from (0, v, a) on the section through the given number of switches
        pts, word = s.crossings((0.0, v, a), switches)
        assert word == 'ok'
        return np.array([pts[-1][1], pts[-1][2]])

    v0, a0 = up[1], up[2]
    lines = []
    for e in (1e-5, 1e-6, 1e-7):
        jac = np.column_stack([(back(v0 + e, a0) - back(v0 - e, a0)) / (2 * e), (back(v0, a0 + e) - back(v0, a0 - e)) / (2 * e)])
        found = sorted(abs(z) for z in np.linalg.eigvals(jac))[::-1]
        lines.append((e, found))
    fixed = float(np.abs(back(v0, a0) - np.array([v0, a0])).max())
    print('6. return map of the section x = 0 by differences (no jump formula): the crossing point comes back to itself within', f'{fixed:.1e};',
          'multipliers', ' | '.join(f'step {e:.0e}: {f[0]:.8f}, {f[1]:.8f}' for e, f in lines), f'| from the jump formula: {abs(mult[1]):.8f}, {abs(mult[2]):.8f}')
    ok &= fixed < 1e-10 and all(abs(f[0] - abs(mult[1])) < 3e-7 and abs(f[1] - abs(mult[2])) < 3e-7 for e, f in lines[1:])      # the error falls with the square of the step

    found = symmetric_orbits(s)
    print(f'7. symmetric closed orbits with two switches from the closed form alone: {len(found)} half periods below 40 solve the equation')
    stable = []
    for H, v, a, real, sizes in found:
        print(f"   H = {H:.10f}: (x', x'') = ({v:+.8f}, {a:+.8f}) | x stays positive between the switches: {real} | multipliers over the period {', '.join(f'{z:.6f}' for z in sizes)}")
        if real and sizes[0] < 1 + 1e-6:
            stable.append(H)
    ok &= len(stable) == 1 and abs(2 * stable[0] - period) < 1e-9

    def attracting(b):                                    # is there a symmetric orbit with two switches that attracts
        return any(real and sizes[0] < 1 + 1e-6 for _, _, _, real, sizes in symmetric_orbits(sgn_system(A, b, 1.0), points=9951))

    def any_orbit(b):
        return any(real for _, _, _, real, _ in symmetric_orbits(sgn_system(A, b, 1.0), points=9951))

    def edge(test, inside, outside):                      # bisection between a value where the test holds and one where it fails
        for _ in range(17):
            mid = 0.5 * (inside + outside)
            if test(mid):
                inside = mid
            else:
                outside = mid
        return inside, outside

    low = edge(attracting, 2.84, 2.76)
    high = edge(any_orbit, 2.84, 2.92)
    still = attracting(high[0])
    r_low, r_high = sgn_system(A, low[0], 1.0).largest_real_part(), sgn_system(A, high[0], 1.0).largest_real_part()
    print(f'8. at A = {A} a symmetric closed orbit with two switches that attracts exists from B = {low[0]:.5f} (at {low[1]:.5f} it repels) up to B = {high[0]:.5f} '
          f'(at {high[1]:.5f} the equation of item 7 has no solution; still attracting at {high[0]:.5f}: {still})')
    print(f'   the printed B = {B} lies {100 * (B / low[0] - 1):.1f}% above the lower end and {100 * (1 - B / high[0]):.1f}% below the upper end; '
          f'largest eigenvalue of the linear part at the two ends: {r_low:.4f} and {r_high:.4f}')
    ok &= low[0] < B < high[0] and still and high[0] - low[0] < 0.2
    grid = [round(0.02 * i, 2) for i in range(1, 161)]
    spans = []                                            # stretches of the grid on which such an orbit attracts
    for b in grid:
        if attracting(b):
            if spans and spans[-1][1] == round(b - 0.02, 2):
                spans[-1][1] = b
            else:
                spans.append([b, b])
    texts = []
    for lo, hi in spans:
        lower = f'{edge(attracting, lo, round(lo - 0.02, 2))[0]:.5f}' if lo > grid[0] else f'{lo} or less (the smallest value tried)'
        upper = f'{edge(attracting, hi, round(hi + 0.02, 2))[0]:.5f}' if hi < grid[-1] else f'{hi} or more (the largest value tried)'
        texts.append(f'from {lower} to {upper}')
    print(f'   every B from 0.02 to 3.20 in steps of 0.02: a symmetric closed orbit with two switches attracts in {len(spans)} ranges of B: ' + '; '.join(texts))
    ok &= any(lo <= B <= hi for lo, hi in spans)

    near = sgn_system(A, 2.7, 1.0)
    near_start = (0.0, 0.388, 0.319)
    near_rates = near.rates(near_start, 30000, 3000)
    near_two = near.two_orbits(near_start, 20000.0)
    grown = near_rates['rates']
    print(f"9. a neighbour: x''' + {A} x'' + x' = 2.7 x - sgn(x) from {near_start}: growth rates with the jump {grown[0]:+.4f} +- {near_rates['se'][0]:.4f}, "
          f"{grown[1]:+.4f}, {grown[2]:+.4f} (sum {grown.sum():+.4f}) | two neighbouring orbits {near_two['rate']:+.4f} +- {near_two['se']:.4f} "
          f"| largest eigenvalue of its linear part {near.largest_real_part():.4f}")
    ok &= grown[0] > 0.05 and abs(grown[0] - near_two['rate']) < 0.015 and abs(grown.sum() + A) < 1e-3
    print('10. below the lower end of item 8, followed from next to the symmetric orbit (crossing speed raised by a thousandth), which repels there:')
    below = {}
    for b in (2.80, 2.79, 2.77, 2.75, 2.74, 2.73, 2.72, 2.70, 2.68, 2.65):
        sb = sgn_system(A, b, 1.0)
        H, v, a = min((H, v, a) for H, v, a, real, _ in symmetric_orbits(sb, points=9951) if real)
        begin = (0.0, v * 1.001, a)
        pts, word = sb.crossings(begin, 4000)
        k = repeats([(p[1], p[2]) for p in pts]) if word == 'ok' else None
        if word == 'ok' and k is None:
            pts, word = sb.crossings(begin, 12000)
            k = repeats([(p[1], p[2]) for p in pts]) if word == 'ok' else None
        if word != 'ok':
            below[b] = 'gone'
            text = f'the orbit runs away after {len(pts)} switches'
        elif k:
            speeds = sorted(abs(p[1]) for p in pts[-k:])
            lopsided = abs(speeds[-1] - speeds[-2]) > 1e-6
            below[b] = (k, lopsided)
            text = (f'closed orbit with {k} switches, period {pts[-1][0] - pts[-1 - k][0]:.6f}, '
                    + ('lopsided: it and its mirror image attract' if lopsided else 'its own mirror image'))
        else:
            found = sb.rates(begin, 20000, 4000)
            below[b] = 'open' if found is not None else 'gone'
            text = ('does not close within 12000 switches, then runs away' if found is None else
                    f'no closed orbit with up to 32 switches within 12000 switches; largest growth rate with the jump {found["rates"][0]:+.4f} +- {found["se"][0]:.4f}')
        print(f'    B = {b}: symmetric orbit with half period {H:.4f} | {text}', flush=True)
    ok &= below[2.80] == (2, True)
    print('ALL CHECKS HOLD:', bool(ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

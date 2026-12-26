"""Does another start give something else?  Random starts for the three switched systems whose printed start leads to a cycle,
and one member of the same family that is chaotic when followed exactly.

Part 1.  For each of the three systems, starts are drawn at random in a box around the cycle (half widths 1.5 times the largest
|x|, |x'|, |x''| on the cycle).  Each orbit is followed exactly.  It either escapes (no further switch, or a coordinate beyond 1e6),
or after 700 switches it repeats with the period of the known cycle and the same crossing speeds (both within 0.00001); an orbit
that does neither is followed for 6,000 switches, because one of the cycles is approached slowly (multiplier 0.9025 per period),
and only then counted as "other", with its start printed.

Part 2.  x''' + 0.65 x'' + x' = 2.5 x - sgn(x): the growth rates with the jump, from a start that stays bounded.

Run: python starts.py            (about twenty minutes; needs numpy)
"""
import sys

import numpy as np

from jerk import repeats, sgn_system

SYSTEMS = [
    ('A = 0.55, G = 2.84x - sgn(x)', sgn_system(0.55, 2.84, 1.0), (0.03, -0.33, -0.3), 20000),
    ('A = 0.5,  G = x - sgn(x)', sgn_system(0.5, 1.0, 1.0), (0.0, 1.0, 0.0), 1500),
    ('A = 0.6,  G = 1.2x - sgn(x)', sgn_system(0.6, 1.2, 1.0), (0.0, 1.0, 0.0), 1500),
]


def reference(s, start):
    """The cycle reached from the given start: switches per period, period, sorted crossing speeds, half widths of the curve."""
    out, how = s.crossings(start, 4000)
    assert how == 'ok'
    k = repeats([(o[1], o[2]) for o in out])
    assert k is not None, 'the reference orbit did not settle on a cycle'
    period = out[-1][0] - out[-1 - k][0]
    speeds = sorted(abs(o[1]) for o in out[-k:])
    width = np.zeros(3)
    for j in range(k, 0, -1):
        t, v, a, side_after = out[-j - 1]
        y = np.array([0.0, v, a])
        dt = out[-j][0] - t
        pts = np.array([s.state(y, side_after, u) for u in np.linspace(0.0, dt, 400)])
        width = np.maximum(width, np.abs(pts).max(axis=0))
    return k, period, speeds, width


def way_round(out, k):
    """Which of two mirror images: the sign of x' at the fastest of the last k switches; 0 if the orbit is its own mirror image
    (every crossing speed then occurs with both signs)."""
    last = sorted(out[-k:], key=lambda o: abs(o[1]))
    if abs(abs(last[-1][1]) - abs(last[-2][1])) < 1e-6:
        return 0
    return 1 if last[-1][1] > 0 else -1


def main():
    ok = True
    rng = np.random.default_rng(20261225)
    print('Part 1: random starts around the cycle, seed 20261225')
    for name, s, start, draws in SYSTEMS:
        k, period, speeds, width = reference(s, start)
        box = 1.5 * width
        escaped = on_cycle = other = slow = late_escape = 0
        ways = {1: 0, -1: 0, 0: 0}
        examples = []
        for _ in range(draws):
            y0 = tuple(float(c) for c in rng.uniform(-box, box))
            out, how = s.crossings(y0, 700)
            if how != 'ok':
                escaped += 1
                continue
            p = out[-1][0] - out[-1 - k][0]
            sp = sorted(abs(o[1]) for o in out[-k:])
            if not (abs(p - period) < 1e-5 and max(abs(a - b) for a, b in zip(sp, speeds)) < 1e-5):
                slow += 1
                out, how = s.crossings(y0, 6000)
                if how != 'ok':
                    escaped += 1
                    late_escape += 1
                    continue
                p = out[-1][0] - out[-1 - k][0]
                sp = sorted(abs(o[1]) for o in out[-k:])
            if abs(p - period) < 1e-5 and max(abs(a - b) for a, b in zip(sp, speeds)) < 1e-5:
                on_cycle += 1
                ways[way_round(out, k)] += 1
            else:
                other += 1
                if len(examples) < 5:
                    examples.append((y0, p, sp))
        print(f'  {name}: cycle with {k} switches per period, period {period:.6f}; box half widths {box[0]:.3f}, {box[1]:.3f}, {box[2]:.3f}; '
              f'{draws} starts: {escaped} escape, {on_cycle} end on this cycle, {other} other | followed for 6000 switches because not settled after 700: {slow} '
              f'(of these {late_escape} escaped later)'
              + (f' | the orbit is its own mirror image' if ways[0] == on_cycle else f' | {ways[1]} end on the orbit and {ways[-1]} on its mirror image ({ways[0]} not told apart)'))
        for y0, p, sp in examples:
            print(f'      other: start ({y0[0]:.4f}, {y0[1]:.4f}, {y0[2]:.4f}) | last {k} switches take {p:.6f} | crossing speeds {", ".join(f"{x:.5f}" for x in sp)}')
        ok &= on_cycle > 0 and other == 0 and (ways[0] == on_cycle or (ways[0] == 0 and min(ways[1], ways[-1]) > 0))
    print('Part 2: a member of the family that is chaotic when followed exactly')
    s = sgn_system(0.65, 2.5, 1.0)
    found = None
    for _ in range(4000):
        y0 = tuple(float(c) for c in rng.uniform(-0.6, 0.6, 3))
        out, how = s.crossings(y0, 400)
        if how == 'ok':
            found = y0
            break
    if found is None:
        print('  no bounded start found in 4000 draws')
        ok = False
    else:
        r = s.rates(found, 40000, 2000)
        two = s.two_orbits(found, 20000.0)
        print(f"  x''' + 0.65 x'' + x' = 2.5 x - sgn(x), start ({found[0]:.4f}, {found[1]:.4f}, {found[2]:.4f}): rates with the jump {r['rates'][0]:+.4f} +- {r['se'][0]:.4f}, "
              f"{r['rates'][1]:+.4f}, {r['rates'][2]:+.4f} | two exact orbits {two['rate']:+.4f} +- {two['se']:.4f} | largest eigenvalue of the linear part {s.largest_real_part():.4f}")
        ok &= r['rates'][0] > 0.05 and abs(r['rates'][0] - two['rate']) < 0.02
    print('asked for: Part 1: no start does anything but escape or end on the closed orbit (or its mirror image; both are met where they differ) | '
          'Part 2: a largest rate above 0.05, the same within 0.02 from two exact orbits')
    print('ALL CHECKS HOLD:', bool(ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

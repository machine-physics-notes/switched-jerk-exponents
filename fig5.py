"""The circuit of Fig. 5 of Am. J. Phys. 68, 758 (2000) with its parts as printed: what it does if every part is ideal.

The figure is captioned "Chaotic circuit implementation of Eq. (9) with the plus sign": three operational amplifiers, capacitors of
0.017, 0.1 and 0.6 microfarad, four resistors of 1 kilohm and a fifth, R, "adjusted to give a current of 1 mA when the upper op amp
is saturated".  As we read the figure (voltages x, y, z as lettered there; both integrator inputs sit at zero volts):

    right amplifier, integrator with 0.1 uF, fed from y:                     R C1 x' = -y
    node y, 0.6 uF to ground, one resistor to z and one to each input:       R C2 y' = z - 3 y
    left amplifier, integrator with 0.017 uF, fed from x, from y and from
    the upper amplifier, which works as an inverting comparator:             R C3 z' = -(x + y) + sgn(x)        (1 mA through 1 kilohm = 1 volt)

Eliminating y and z, with time counted in units of R C1 = 100 microseconds and x in volts:

    (C2 C3 / C1^2) x''' + (3 C3 / C1) x'' + x' = x - sgn(x),       with the printed parts:    1.02 x''' + 0.51 x'' + x' = x - sgn(x).

With C3 = 1/60 uF this is Eq. (9) with the plus sign exactly, x''' + 0.5 x'' + x' = x - sgn(x); the printed 0.017 is that value
rounded.  That the reading of the figure gives back the equation of the caption, with all three coefficients, is the check on the
reading.

For both values of C3 this program finds the closed orbit, by the closed-form module jerk.py and the comparator class of bench.py:
period and frequency, the multipliers, the times between the comparator's flips, the largest voltages and the fastest change of z
that the amplifiers have to deliver, and the room to the edge beyond which the voltages run away (bench.py, Part 1).  It then steps
the three circuit equations above directly (Runge-Kutta, step 0.0002 R C1, the step in which x changes sign cut at the change) once
around, from a point of the orbit that the closed form gives, midway between two flips: a check on the elimination that uses neither
jerk.py nor the third-order equation.

The last line asks for, with both values of C3: a closed orbit with four flips from the start used, multipliers 1 and one below
1, room left to the edge, and that the three circuit equations stepped directly come back to their start within 1e-6 V after one
period with four flips.  The direct stepping takes its starting point, the period and the state of the comparator from the closed
form: it checks the elimination and the orbit, and does not find the orbit by itself.

Run: python fig5.py            (about a minute; needs numpy)
"""
import math
import sys

import numpy as np

from bench import Comparator, settle
from jerk import System

R = 1.0e3                     # ohm
C1, C2 = 0.1e-6, 0.6e-6       # farad
UNIT = R * C1                 # seconds: the time unit of the equation


def circuit_step(x, y, z, h, out, t1, t2, t3):
    """One Runge-Kutta step of the three circuit equations; out = +1 or -1 is what sgn(x) is taken to be during the step."""
    def f(x, y, z):
        return -y / t1, (z - 3 * y) / t2, (-(x + y) + out) / t3
    k1 = f(x, y, z)
    k2 = f(x + 0.5 * h * k1[0], y + 0.5 * h * k1[1], z + 0.5 * h * k1[2])
    k3 = f(x + 0.5 * h * k2[0], y + 0.5 * h * k2[1], z + 0.5 * h * k2[2])
    k4 = f(x + h * k3[0], y + h * k3[1], z + h * k3[2])
    return (x + h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6, y + h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6,
            z + h * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6)


def main():
    ok = True
    y_start, q_start = np.array([0.0, 1.0, 0.0]), 1
    for label, c3 in (('C3 = 1/60 uF (Eq. 9 exactly)', 1e-6 / 60), ('C3 = 0.017 uF (as printed)', 0.017e-6)):
        lead, damp = C2 * c3 / C1 ** 2, 3 * c3 / C1
        s = System(damp / lead, 1 / lead, 1 / lead, -1 / lead, 1 / lead, 1 / lead)
        A, c = damp / lead, 1 / lead
        r = s.largest_real_part()
        w = np.array([c / r, r + A, 1.0])                 # u = w . (x, x', x'') obeys u' = r u - c sgn(x); the edge is |u| = c / r
        comp = Comparator(s)
        res = settle(comp, y_start, q_start, flips=4000)
        print(f'{label}: {lead:.4f} x\'\'\' + {damp:.4f} x\'\' + x\' = x - sgn(x)')
        if res[0] != 'closes':
            print(f'    from the start used, the orbit {res[0]}')
            ok = False
            continue
        _, k, y, q, _ = res
        period, mult = comp.cycle(y, q, k)
        y_start, q_start = y.copy(), q                      # the next value of C3 starts on this orbit
        gaps, us, speeds, top, fastest = [], [], [], np.zeros(3), 0.0
        yy, qq = y.copy(), q
        for _ in range(k):
            dt, y_next, _, _ = comp.flip(yy, qq)
            gaps.append(dt)
            for t in np.linspace(0.0, dt, 4001):
                p = s.state(yy, qq, t)
                jerk = s.field(p, qq)[2]
                volts = np.array([p[0], -p[1], -(C2 / C1) * p[2] - 3 * p[1]])            # x, y, z
                top = np.maximum(top, np.abs(volts))
                fastest = max(fastest, abs(-(C2 / C1) * jerk - 3 * p[2]))                 # |z'| in volts per time unit
            us.append(float(w @ y_next))
            speeds.append(abs(float(y_next[1])))                # |x'| at the flip, in volts per time unit
            yy, qq = y_next, -qq
        room = c / r - max(abs(u) for u in us)
        print(f'    closed orbit with {k} flips of the comparator per period; period {period:.6f} R C1 = {period * UNIT * 1e3:.4f} ms; frequency {1 / (period * UNIT):.1f} Hz')
        print(f'    multipliers {", ".join(f"{m:.5f}" for m in mult)} (a small disturbance shrinks by the second number in each period: to 1/e in {-1 / math.log(mult[1]):.1f} periods '
              f'= {-period * UNIT * 1e3 / math.log(mult[1]):.1f} ms)')
        print(f'    times between flips: {", ".join(f"{g * UNIT * 1e3:.4f}" for g in gaps)} ms')
        print(f'    speed of x at the flips: {", ".join(f"{v * 1e3 / (UNIT * 1e6):.2f}" for v in speeds)} mV per microsecond')
        print(f'    largest voltages on the orbit: |x| {top[0]:.3f} V, |y| {top[1]:.3f} V, |z| {top[2]:.3f} V; fastest change of z: {fastest / (UNIT * 1e6):.4f} V per microsecond')
        print(f'    the edge: r = {r:.6f}, u at the flips {", ".join(f"{u:+.4f}" for u in us)}, runs away beyond {c / r:.4f}: room {room:.4f} ({100 * room * r / c:.1f}%)')
        ok &= k == 4 and abs(mult[0] - 1) < 1e-5 and mult[1] < 1 and room > 0

        # the three circuit equations stepped directly, once around
        t1, t2, t3 = 1.0, C2 / C1, c3 / C1                 # time constants in units of R C1
        mid = s.state(y, q, 0.5 * gaps[0])                 # a point of the closed orbit midway between two flips
        x0, y0, z0 = mid[0], -mid[1], -(C2 / C1) * mid[2] - 3 * mid[1]
        n = int(round(period / 2e-4))
        h = period / n
        state, out, flips = (x0, y0, z0), float(q), 0
        for _ in range(n):
            new = circuit_step(*state, h, out, t1, t2, t3)
            if new[0] * out < 0:                           # x changed sign inside this step: cut the step there
                lo, hi = 0.0, h
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if circuit_step(*state, mid, out, t1, t2, t3)[0] * out < 0:
                        hi = mid
                    else:
                        lo = mid
                at = circuit_step(*state, lo, out, t1, t2, t3)
                out, flips = -out, flips + 1
                new = circuit_step(0.0, at[1], at[2], h - lo, out, t1, t2, t3)
            state = new
        miss = max(abs(state[0] - x0), abs(state[1] - y0), abs(state[2] - z0))
        print(f'    the three circuit equations stepped directly ({n} steps, {flips} flips): back at the start after one period to within {miss:.1e} V')
        ok &= miss < 1e-6 and flips == k
    print('ALL CHECKS HOLD:', bool(ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

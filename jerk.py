"""Jerk systems that are linear on each side of x = 0, followed exactly:

    x''' = -A x'' - D x' + G(x),     G(x) = s_plus x + k_plus  for x > 0,     G(x) = s_minus x + k_minus  for x < 0.

Between two crossings of x = 0 the state (x, x', x'') is known in closed form (matrix exponential about the rest point of the side the
orbit is on; on a side with slope 0, which has no rest point, about the solution that moves at constant speed), so nothing is
integrated with a time step.  A crossing time is the first zero of x(t) on a fine grid of the closed form,
then narrowed by bisection.

Growth rates (Lyapunov exponents) are found in two ways that share only the orbit:

  rates()        carries a tangent matrix along.  Between crossings it is multiplied by the matrix exponential of the side.  At a
                 crossing with speed v it is multiplied by the jump matrix  S = I + (jump / |v|) e3 e1^T,  jump = G(0+) - G(0-),
                 which is the identity when G is continuous.  With jumps=False the jump matrix is left out.
  two_orbits()   follows two orbits a distance 1e-7 apart, each through its own crossings, and measures how fast they separate.  It
                 uses no tangent matrix and no jump matrix.

naive_rk4() is the textbook method that does not look for the crossings: two orbits 1e-8 apart, fourth-order Runge-Kutta with a fixed
step, sgn evaluated wherever a stage happens to fall.  Its orbit can leave for good (the step errors at the switches push it out of
a narrow basin); the rate is then the one measured up to that step, and the step is reported.

Needs numpy.
"""
import math

import numpy as np

GRID = 0.002          # spacing of the grid on which a change of sign of x(t) is looked for
SPAN = 4.0            # the grid is laid out in pieces of this length
COUNTS = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32)        # numbers of switches per period that are looked for


def repeats(marks, tol=1e-9, tight=None, counts=COUNTS):
    """The number of switches after which the end of a list of switches repeats, or None.  marks holds one tuple of numbers per
    switch (the speed x' and x'' there).  An orbit that settles on a closed orbit with a multiplier near -1 repeats after twice the
    period long before it repeats after the period itself.  So the question is put in two steps: some count has to repeat to the
    tight tolerance (a hundredth of tol unless given), and the answer is then the smallest count that repeats to tol.  This tells a
    period from its double as long as the multiplier is further from -1 than about tight / tol."""
    tight = tol / 100 if tight is None else tight

    def holds(k, eps):
        return len(marks) > 2 * k and all(abs(a - b) < eps for j in range(k) for a, b in zip(marks[-1 - j], marks[-1 - j - k]))

    if not any(holds(k, tight) for k in counts):
        return None
    return next((k for k in counts if holds(k, tol)), None)


class System:
    def __init__(self, A, D, s_plus, k_plus, s_minus, k_minus, name=''):
        self.A, self.D, self.name = A, D, name
        self.s = {1: s_plus, -1: s_minus}
        self.k = {1: k_plus, -1: k_minus}
        self.jump = k_plus - k_minus                     # G(0+) - G(0-)
        self.M, self.lam, self.V, self.Vinv, self.rest, self.drift = {}, {}, {}, {}, {}, {}
        for side in (1, -1):
            s, k = self.s[side], self.k[side]
            M = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [s, -D, -A]])
            lam, V = np.linalg.eig(M)
            assert min(abs(lam[i] - lam[j]) for i in range(3) for j in range(i)) > 1e-6, 'eigenvalues too close for this method'
            self.M[side], self.lam[side], self.V[side], self.Vinv[side] = M, lam, V, np.linalg.inv(V)
            if s != 0:
                self.rest[side], self.drift[side] = np.array([-k / s, 0.0, 0.0]), np.zeros(3)
            else:                       # no rest point: (k t / D, k / D, 0) solves the equation of this side; the state is that plus a solution of the linear part
                assert D != 0, 'a side with slope 0 and D = 0 is not handled'
                self.rest[side], self.drift[side] = np.array([0.0, k / D, 0.0]), np.array([k / D, 0.0, 0.0])
        self.times = GRID * np.arange(1, int(round(SPAN / GRID)) + 1)

    # ---- the closed form on one side
    def expm(self, side, t):
        return ((self.V[side] * np.exp(self.lam[side] * t)) @ self.Vinv[side]).real

    def state(self, y, side, t):
        return self.rest[side] + self.drift[side] * t + self.expm(side, t) @ (y - self.rest[side])

    def field(self, y, side):
        return np.array([y[1], y[2], -self.A * y[2] - self.D * y[1] + self.s[side] * y[0] + self.k[side]])

    def side_of(self, y):
        """The side an orbit at y is on or is about to enter."""
        if y[0] != 0:
            return 1 if y[0] > 0 else -1
        for value in (y[1], y[2]):
            if value != 0:
                return 1 if value > 0 else -1
        g_plus, g_minus = self.k[1], self.k[-1]           # x = x' = x'' = 0: the sign of x''' decides, if both sides agree
        assert g_plus * g_minus > 0, 'start at the origin with G(0+) and G(0-) of different sign'
        return 1 if g_plus > 0 else -1

    def next_crossing(self, y, side, limit=400.0):
        """Time to the next change of sign of x for the orbit that is on the given side now; None if there is none before the limit."""
        coeff = self.V[side][0] * (self.Vinv[side] @ (y - self.rest[side]))
        lam = self.lam[side]
        rest_x, drift_x = self.rest[side][0], self.drift[side][0]

        def x_at(t):
            return rest_x + drift_x * t + (coeff * np.exp(lam * t)).real.sum()

        base = 0.0
        while base < limit:
            xs = rest_x + drift_x * (base + self.times) + (np.exp(np.outer(base + self.times, lam)) @ coeff).real
            if not np.all(np.isfinite(xs)):
                return None
            hit = np.nonzero(xs * side < 0)[0]
            if len(hit):
                hi = base + self.times[hit[0]]
                lo = hi - GRID
                for _ in range(200):
                    mid = 0.5 * (lo + hi)
                    if mid == lo or mid == hi:
                        break
                    if x_at(mid) * side < 0:
                        hi = mid
                    else:
                        lo = mid
                return 0.5 * (lo + hi)
            if np.abs(xs).max() > 1e8:
                return None
            base += SPAN
        return None

    def jump_matrix(self, v):
        s = np.eye(3)
        s[2, 0] = self.jump / abs(v)
        return s

    # ---- following an orbit
    def crossings(self, start, count):
        """The first count crossings: list of (time, x', x'', side entered).  Ends early, with a word, if the orbit escapes."""
        y = np.array(start, float)
        side = self.side_of(y)
        t = 0.0
        out = []
        for _ in range(count):
            dt = self.next_crossing(y, side)
            if dt is None:
                return out, 'escape'
            y = self.state(y, side, dt)
            if np.abs(y).max() > 1e6:
                return out, 'escape'
            y[0] = 0.0
            t += dt
            side = -side
            out.append((t, float(y[1]), float(y[2]), side))
        return out, 'ok'

    def rates(self, start, count, skip, jumps=True, blocks=10):
        """Growth rates along the orbit from the given start, over count crossings after skipping some: mean and standard error over blocks."""
        y = np.array(start, float)
        side = self.side_of(y)
        q = np.eye(3)
        per_block = count // blocks
        sums = np.zeros((blocks, 3))
        spans = np.zeros(blocks)
        slowest = math.inf
        for n in range(skip + per_block * blocks):
            dt = self.next_crossing(y, side)
            if dt is None:
                return None
            tangent = self.expm(side, dt)
            y = self.state(y, side, dt)
            if np.abs(y).max() > 1e6:
                return None
            y[0] = 0.0
            if jumps:
                tangent = self.jump_matrix(y[1]) @ tangent
            q, r = np.linalg.qr(tangent @ q)
            if n >= skip:
                b = (n - skip) // per_block
                sums[b] += np.log(np.abs(np.diag(r)))
                spans[b] += dt
                slowest = min(slowest, abs(y[1]))
            side = -side
        each = sums / spans[:, None]
        mean = sums.sum(axis=0) / spans.sum()
        return {'rates': mean, 'se': each.std(axis=0, ddof=1) / math.sqrt(blocks), 'time': float(spans.sum()), 'slowest_crossing': slowest}

    def advance(self, y, side, T):
        """The state a time T later, through every crossing on the way."""
        left = T
        while True:
            dt = self.next_crossing(y, side, limit=left + 2 * GRID)
            if dt is None or dt > left:
                return self.state(y, side, left), side
            y = self.state(y, side, dt)
            y[0] = 0.0
            side = -side
            left -= dt
            if left <= 0:
                return y, side

    def two_orbits(self, start, total, skip=200.0, every=0.5, gap=1e-7, blocks=10):
        """Largest growth rate from two neighbouring orbits, each followed exactly through its own crossings."""
        y1 = np.array(start, float)
        s1 = self.side_of(y1)
        y1, s1 = self.advance(y1, s1, skip)
        if not np.all(np.isfinite(y1)) or np.abs(y1).max() > 1e6:
            return None
        y2 = y1 + gap * np.array([0.6, 0.48, 0.64])
        steps = int(round(total / every))
        per_block = steps // blocks
        sums = np.zeros(blocks)
        for n in range(per_block * blocks):
            y1, s1 = self.advance(y1, s1, every)
            y2, _ = self.advance(y2, self.side_of(y2), every)
            if np.abs(y1).max() > 1e6:
                return None
            d = float(np.linalg.norm(y2 - y1))
            sums[n // per_block] += math.log(d / gap)
            y2 = y1 + (y2 - y1) * (gap / d)
        each = sums / (per_block * every)
        return {'rate': float(each.mean()), 'se': float(each.std(ddof=1) / math.sqrt(blocks)), 'time': per_block * blocks * every}

    # ---- the method that does not look for the crossings
    def naive_rk4(self, start, steps, h=0.01, gap=1e-8, skip=20000, bound=100.0):
        """Returns {'rate': growth rate over the steps counted, 'se': its standard error from ten blocks (None if the orbit left),
        'counted': how many steps, 'left': the step, counted from the start, at which |x| passed the bound, or None if the orbit stayed}."""
        A, D = self.A, self.D
        sp, kp, sm, km = self.s[1], self.k[1], self.s[-1], self.k[-1]

        def f(x, v, a):
            g = sp * x + kp if x > 0 else (sm * x + km if x < 0 else 0.5 * (kp + km))
            return v, a, -A * a - D * v + g

        def step(x, v, a):
            k1 = f(x, v, a)
            k2 = f(x + 0.5 * h * k1[0], v + 0.5 * h * k1[1], a + 0.5 * h * k1[2])
            k3 = f(x + 0.5 * h * k2[0], v + 0.5 * h * k2[1], a + 0.5 * h * k2[2])
            k4 = f(x + h * k3[0], v + h * k3[1], a + h * k3[2])
            return (x + h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6, v + h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6,
                    a + h * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6)

        p = tuple(float(c) for c in start)
        for n in range(skip):
            p = step(*p)
            if abs(p[0]) > bound:
                return {'rate': None, 'se': None, 'counted': 0, 'left': n + 1}
        q = (p[0] + gap, p[1], p[2])
        blocks = 10
        per_block = steps // blocks
        sums = np.zeros(blocks)
        for n in range(per_block * blocks):
            p = step(*p)
            q = step(*q)
            if abs(p[0]) > bound:
                return {'rate': sums.sum() / (n * h) if n else None, 'se': None, 'counted': n, 'left': skip + n + 1}
            d = math.sqrt(sum((b - c) ** 2 for b, c in zip(q, p)))
            sums[n // per_block] += math.log(d / gap)
            q = tuple(c + (b - c) * (gap / d) for b, c in zip(q, p))
        each = sums / (per_block * h)
        return {'rate': float(each.mean()), 'se': float(each.std(ddof=1) / math.sqrt(blocks)), 'counted': per_block * blocks, 'left': None}

    def largest_real_part(self, side=1):
        return float(max(z.real for z in self.lam[side]))


def sgn_system(A, B, C, name=''):
    """x''' = -A x'' - x' + B x - C sgn(x)."""
    return System(A, 1.0, B, -C, B, C, name)

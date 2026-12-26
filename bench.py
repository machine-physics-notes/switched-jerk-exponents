"""For someone who builds the circuits: how close the three closed orbits run to the edge, where a circuit that is switched on ends
up, and what a comparator that is late or has hysteresis does to them.

The three systems are those whose orbit from the printed start settles on a closed orbit:  x''' + A x'' + x' = B x - sgn(x)  with
(A, B) = (0.55, 2.84), (0.5, 1) and (0.6, 1.2).  Time is in the unit of the equation.  The second is Eq. (9) of the journal paper,
which its Fig. 5 realises exactly when C3 = 1/60 uF; the circuit with its parts as printed has a program of its own,
fig5_bench.py.  For that circuit and for those of the letter the time unit is 100 microseconds, so a delay of 0.01 is one microsecond.

Part 1.  The edge.  r is the positive root of r^3 + A r^2 + r = B, and  u = x'' + (r + A) x' + (B / r) x.  Then  u' = r u - sgn(x)
         along every orbit (one line of algebra; pointed out by GPT-6, by OpenAI, in its check of the first system).  So an orbit on
         which |u| once exceeds 1/r never comes back, and an orbit stays bounded exactly if |u| <= 1/r for all time (the other two
         directions are damped).  Printed: the identity on the closed orbit by finite differences, u at every switch of the orbit,
         and how much room is left to 1/r.  For a symmetric orbit with two switches per period T the value at the switch is
         tanh(r T / 4) / r.
Part 2.  Switched on, ideal comparator.  Starts drawn at random in a small cube around the origin (all three capacitors nearly
         empty): how many end on the closed orbit (for a lopsided orbit: on it and on its mirror image), how many leave, how many
         do anything else.  1,000 starts per cube for the first system, 200 for the other two, whose orbits take long to settle.
Part 3.  A comparator that is not ideal, followed exactly (no time step):
           delay d:       the output at time t is what an ideal comparator would have given at time t - d.  So every passage of x
                          through zero is followed by a flip of the output a time d later, also when x passes zero again before
                          that flip (the two flips then follow each other as closely as the two passages did);
           hysteresis e:  the output flips to minus when x falls below -e, and to plus when x rises above +e.
         The closed orbit is followed from the ideal one while d (or e) is raised step by step, each step starting on the orbit of
         the step before.  For each value: does the orbit still close (how many switches, period, multipliers), does it not close
         (largest growth rate, also from two neighbouring orbits), or does it leave.  The multipliers are found twice: from the
         tangent matrix, and from differences of the return map on the threshold, which uses no formula for the tangent matrix.  The
         tangent matrix is multiplied by the flow matrix between events; at a flip its third row gets (step of G) / v times the
         first row it had at the moment of the passage that caused the flip, v being the speed of x at that passage.
Part 4.  Switched on with a comparator that is not ideal: starts drawn in the cube of half width 0.01 around the origin, the output
         of the comparator on the side of x at the start.  A circuit is switched on from rest and not from the ideal orbit, so this
         is what Part 3 leaves open: the orbit of Part 3 may not be reached, and another orbit may attract as well.

"Closes after k switches" means: the last passages repeat after k switches to 1e-9, asked only once some number of switches
repeats to 1e-11 (jerk.py, repeats: a multiplier near -1 would otherwise let twice the period be taken for the period).  "Does not
close" means that none of the numbers of switches 2, 4, 6, 8, 10, 12, 14, 16, 20, 24 and 32 does so within 7,200 switches; where
the output says "up to 32 switches", this list is meant.

Run: python bench.py             (needs numpy; the time is printed at the end)
     python bench.py 3           (only the parts named, here Part 3; the closed orbits of Part 1 are always found first)
     python bench.py -w 4        (Parts 2 and 4 on four processes; the output is the same)
"""
import math
import multiprocessing
import sys
import time

import numpy as np

from jerk import GRID, SPAN, System, repeats, sgn_system

SYSTEMS = [                    # name, A, B, a start that ends on the closed orbit, number of starts per cube in Part 2
    ('A = 0.55, B = 2.84', 0.55, 2.84, (0.03, -0.33, -0.3), 1000),
    ('A = 0.5,  B = 1', 0.5, 1.0, (0.0, 1.0, 0.0), 200),
    ('A = 0.6,  B = 1.2', 0.6, 1.2, (0.0, 1.0, 0.0), 200),
]
DELAYS = ((0.001, 0.002, 0.003, 0.004, 0.005),
          (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.06, 0.062, 0.064, 0.07, 0.1),
          (0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.031, 0.032, 0.033, 0.035, 0.04, 0.05, 0.1))
WIDTHS = ((0.0002, 0.0005, 0.001),
          (0.001, 0.002, 0.005, 0.01, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.08, 0.1),
          (0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05))
SWITCHED_ON = (                # Part 4: for each system (kind of comparator, value, number of starts)
    (('delay', 0.001, 1000), ('delay', 0.002, 1000)),
    (('delay', 0.02, 40), ('delay', 0.05, 40), ('delay', 0.1, 200), ('hysteresis', 0.02, 40), ('hysteresis', 0.05, 40)),
    (('delay', 0.02, 40), ('delay', 0.03, 40), ('delay', 0.05, 40), ('delay', 0.1, 40),
     ('hysteresis', 0.01, 40), ('hysteresis', 0.02, 40), ('hysteresis', 0.03, 40), ('hysteresis', 0.05, 40)),
)
ASKED = {}                     # Part 3: the number of switches per period that the text of the note gives
ASKED.update({(0, 'delay', d): 2 for d in (0.001, 0.002)})
ASKED.update({(1, 'delay', d): 4 for d in (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05)})
ASKED.update({(1, 'hysteresis', e): 4 for e in (0.001, 0.002, 0.005, 0.01, 0.02)})
ASKED.update({(2, 'delay', d): 4 for d in (0.001, 0.002, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03)})
ASKED.update({(2, 'hysteresis', e): 4 for e in (0.001, 0.002, 0.005, 0.01)})


class State:
    """Where an orbit and its comparator are: (x, x', x''), the side q the output is on, the side sx on which the comparator has last
    seen x (equal to q unless a flip is under way), and the flips under way, oldest first: for each the time left and, when a tangent
    matrix is carried, its first row at the moment of the passage divided by the speed of x there."""
    __slots__ = ('y', 'q', 'sx', 'queue', 'tangent')

    def __init__(self, y, q):
        self.y, self.q, self.sx, self.queue, self.tangent = np.array(y, float), q, q, [], None

    def copy(self):
        twin = State(self.y, self.q)
        twin.sx = self.sx
        twin.queue = [[left, None if row is None else row.copy()] for left, row in self.queue]
        twin.tangent = None if self.tangent is None else self.tangent.copy()
        return twin


class Comparator:
    """A system of jerk.py with a comparator that is late (delay) or flips only beyond a threshold (hyst).  The methods that take
    (y, q) want a state just after a flip onto side q with no other flip under way; with an ideal comparator every flip is such a
    moment."""

    def __init__(self, s, delay=0.0, hyst=0.0):
        self.s, self.delay, self.hyst = s, delay, hyst
        self.close_pairs = 0                 # passages that came while the flip of the passage before was still under way
        self.dropped = 0                     # times settle() gave up waiting for a moment with no flip under way (must stay 0)

    # ---- one event
    def passage(self, st, horizon):
        """Time until x, moving with the output on side q, has passed the threshold -sx * hyst away from the side sx; None if that
        does not happen within the horizon."""
        s, q, level = self.s, st.q, -st.sx * self.hyst
        coeff = s.V[q][0] * (s.Vinv[q] @ (st.y - s.rest[q]))
        lam, rest_x, drift_x = s.lam[q], s.rest[q][0], s.drift[q][0]

        def x_at(t):
            return rest_x + drift_x * t + (coeff * np.exp(lam * t)).real.sum()

        base = 0.0
        while base < horizon:
            ts = base + s.times
            if ts[-1] > horizon + GRID:
                ts = ts[: int(np.searchsorted(ts, horizon + GRID)) + 1]
            xs = rest_x + drift_x * ts + (np.exp(np.outer(ts, lam)) @ coeff).real
            if not np.all(np.isfinite(xs)):
                return None
            hit = np.nonzero((xs - level) * st.sx < 0)[0]
            if len(hit):
                hi = ts[hit[0]]
                lo = hi - GRID
                for _ in range(200):
                    mid = 0.5 * (lo + hi)
                    if mid == lo or mid == hi:
                        break
                    if (x_at(mid) - level) * st.sx < 0:
                        hi = mid
                    else:
                        lo = mid
                t = 0.5 * (lo + hi)
                return t if t <= horizon else None
            if np.abs(xs).max() > 1e8:
                return None
            base += SPAN
        return None

    def event(self, st, limit=math.inf):
        """Moves the state to its next event.  Returns (kind, time taken, mark):
             'pass'   x has passed the threshold and a flip is now under way (only with a delay); mark = (v, x'') at the passage
             'flip'   the output has flipped; with no delay this is the passage itself and mark is set, otherwise mark is None
             'time'   the time limit came first
             'gone'   no passage within 400 time units, or a state beyond 1e6: the orbit leaves."""
        s = self.s
        due = st.queue[0][0] if st.queue else math.inf
        horizon = min(due, limit)
        dt = self.passage(st, min(horizon, 400.0))
        if dt is not None:
            kind = 'pass'
        elif horizon == math.inf:
            return 'gone', 0.0, None
        else:
            dt, kind = horizon, ('flip' if due <= limit else 'time')
        y = s.state(st.y, st.q, dt)
        if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e6:
            return 'gone', dt, None
        if st.tangent is not None:
            st.tangent = s.expm(st.q, dt) @ st.tangent
        st.y = y
        for item in st.queue:
            item[0] -= dt
        mark = None
        if kind == 'pass':
            y[0] = -st.sx * self.hyst
            mark = (float(y[1]), float(y[2]))
            self.close_pairs += bool(st.queue)
            st.sx = -st.sx
            st.queue.append([self.delay, None if st.tangent is None else st.tangent[0, :] / y[1]])
            if self.delay > 0:
                return 'pass', dt, mark
            kind = 'flip'
        if kind == 'flip':
            row = st.queue.pop(0)[1]
            new = -st.q
            if st.tangent is not None:                   # the flip comes earlier by (change of x at the passage) / v
                st.tangent[2, :] += ((s.s[new] - s.s[st.q]) * y[0] + s.k[new] - s.k[st.q]) * row
            st.q = new
        return kind, dt, mark

    def follow(self, st, flips):
        """Runs the state on until the output has flipped the given number of times.  Returns (the marks of the passages on the way,
        the time taken), or None if the orbit leaves."""
        marks, total, done = [], 0.0, 0
        while done < flips:
            kind, dt, mark = self.event(st)
            if kind == 'gone':
                return None
            total += dt
            if mark is not None:
                marks.append(mark)
            done += kind == 'flip'
        return marks, total

    # ---- from a state (y, q) just after a flip, no other flip under way
    def flip(self, y, q):
        """To just after the next flip: (time, state, tangent matrix, (v, x'') at the passage); None if the orbit leaves."""
        st = State(y, q)
        st.tangent = np.eye(3)
        out = self.follow(st, 1)
        if out is None:
            return None
        assert not st.queue, 'another flip is under way'
        return out[1], st.y, st.tangent, out[0][-1]

    def marks(self, y, q, flips):
        """The (v, x'') of the passages during the given number of flips; None if the orbit leaves."""
        out = self.follow(State(y, q), flips)
        return None if out is None else out[0]

    def closes(self, marks, tol=1e-9):
        """Switches per period if the last passages repeat (jerk.py: repeats), else None."""
        return repeats(marks, tol)

    def cycle(self, y, q, k):
        """Period and multipliers of the closed orbit through (y, q), k flips long, from the tangent matrix."""
        st = State(y, q)
        st.tangent = np.eye(3)
        _, total = self.follow(st, k)
        assert not st.queue, 'a flip is under way at the end of the period'
        return total, sorted((abs(z) for z in np.linalg.eigvals(st.tangent)), reverse=True)

    def threshold_map(self, point, side, k):
        """From a passage of the threshold with (v, x'') = point, the comparator on the given side until then and no flip under way,
        to the passage k passages later.  None if the orbit leaves or a flip is still under way at that passage."""
        st = State([-side * self.hyst, point[0], point[1]], side)
        st.sx = -side
        st.queue.append([self.delay, None])
        seen, mark = 0, None
        while seen < k:
            kind, _, m = self.event(st)
            if kind == 'gone':
                return None
            if m is not None:
                seen, mark = seen + 1, m
        if len(st.queue) > (1 if self.delay > 0 else 0):
            return None
        return np.array(mark)

    def multipliers_by_differences(self, point, side, k, e=1e-7):
        J = np.zeros((2, 2))
        for j in range(2):
            d = np.zeros(2)
            d[j] = e
            up, down = self.threshold_map(np.array(point) + d, side, k), self.threshold_map(np.array(point) - d, side, k)
            if up is None or down is None:
                return None
            J[:, j] = (up - down) / (2 * e)
        return sorted((abs(z) for z in np.linalg.eigvals(J)), reverse=True)

    def rates(self, y, q, flips, blocks=10):
        """Largest growth rate from the tangent matrix over the given number of flips: mean, and standard error from ten blocks."""
        st = State(y, q)
        st.tangent = np.eye(3)
        per_block = flips // blocks
        sums, spans = np.zeros(blocks), np.zeros(blocks)
        for n in range(per_block * blocks):
            out = self.follow(st, 1)
            if out is None:
                return None
            Q, R = np.linalg.qr(st.tangent)
            st.tangent = Q
            for item in st.queue:                        # a row kept for a flip under way is carried over to the new basis
                item[1] = np.linalg.solve(R.T, item[1])
            sums[n // per_block] += math.log(abs(R[0, 0]))
            spans[n // per_block] += out[1]
        each = sums / spans
        return float(sums.sum() / spans.sum()), float(each.std(ddof=1) / math.sqrt(blocks))

    def advance(self, st, T):
        """Runs the state on for a time T; False if the orbit leaves on the way."""
        left = T
        while left > 0:
            kind, dt, _ = self.event(st, limit=left)
            if kind == 'gone':
                return False
            left -= dt
        return True

    def two_orbits(self, y, q, total, every=0.5, gap=1e-7, blocks=10):
        """Largest growth rate from two neighbouring orbits, each with its own comparator and its own flips under way; no tangent
        matrix.  The two are compared, and the second pulled back to the distance gap, only at samples at which their comparators are
        in the same condition (same sides, same number of flips under way)."""
        a = State(y, q)
        if not self.advance(a, 0.37):
            return None
        b = a.copy()
        b.y = a.y + gap * np.array([0.6, 0.48, 0.64])
        per_block = int(round(total / every)) // blocks
        sums = np.zeros(blocks)
        for n in range(per_block * blocks):
            if not (self.advance(a, every) and self.advance(b, every)):
                return None
            if (a.q, a.sx, len(a.queue)) != (b.q, b.sx, len(b.queue)):
                continue
            d = float(np.linalg.norm(b.y - a.y))
            sums[n // per_block] += math.log(d / gap)
            b.y = a.y + (b.y - a.y) * (gap / d)
            for one, other in zip(a.queue, b.queue):
                other[0] = one[0] + (other[0] - one[0]) * (gap / d)
        each = sums / (per_block * every)
        return float(each.mean()), float(each.std(ddof=1) / math.sqrt(blocks))


def settle(c, y, q, flips=1200, more=6000):
    """Follow the orbit from (y, q).  Returns ('leaves',), ('closes', k, y, q, mark of the last passage) or ('irregular', y, q); the
    state returned is just after a flip, with no other flip under way."""
    st = State(y, q)
    k = None
    for count in (flips, more):
        out = c.follow(st, count)
        if out is None:
            return ('leaves',)
        marks = out[0]
        k = c.closes(marks)
        if k:
            break
    for _ in range(50):                                   # run on to a flip after which no other flip is under way
        if not st.queue:
            break
        out = c.follow(st, 1)
        if out is None:
            return ('leaves',)
        marks += out[0]
    if st.queue:
        c.dropped += 1
        st.queue = []
    return ('closes', k, st.y, st.q, marks[-1]) if k else ('irregular', st.y, st.q)


def ending(c, res):
    """Where an orbit ended, from what settle() returned: 'leaves', 'open' (does not close), or the closed orbit as (switches per
    period, period to four decimals, which way round: +1 or -1 for the two mirror images of a lopsided orbit, 0 for an orbit that
    is its own mirror image, on which every crossing speed occurs with both signs)."""
    if res[0] == 'leaves':
        return 'leaves'
    if res[0] == 'irregular':
        return 'open'
    _, k, y, q, _ = res
    marks = c.marks(y, q, k)
    period = c.cycle(y, q, k)[0]
    by_speed = sorted(marks, key=lambda m: abs(m[0]))
    own_mirror = abs(abs(by_speed[-1][0]) - abs(by_speed[-2][0])) < 1e-6
    return (k, round(period, 4), 0 if own_mirror else (1 if by_speed[-1][0] > 0 else -1))


def where_it_ends(job):
    """One start.  job = (the six numbers of a System, kind of comparator, its delay or hysteresis, start).  Returns the ending and
    the number of times settle() gave up waiting."""
    numbers, kind, value, y0 = job
    s = System(*numbers)
    c = Comparator(s, delay=value if kind == 'delay' else 0.0, hyst=value if kind == 'hysteresis' else 0.0)
    y0 = np.array(y0, float)
    return ending(c, settle(c, y0, s.side_of(y0))), c.dropped


def tally(endings, unit=None):
    """The endings of many starts in words.  With unit (seconds per time unit) the frequency is given instead of the period."""
    closed = {}
    for e in endings:
        if isinstance(e, tuple):
            closed.setdefault(e[:2], {1: 0, -1: 0, 0: 0})[e[2]] += 1
    parts = []
    for (k, period), n in sorted(closed.items(), key=lambda item: -sum(item[1].values())):
        total = sum(n.values())
        size = f'period {period:.4f}' if unit is None else f'{1 / (period * unit):.1f} Hz'
        parts.append(f'{total} on a closed orbit with {k} switches, {size}' + ('' if n[0] == total else f' ({n[1]} and {n[-1]} on its two mirror images)'))
    for word, text in (('open', 'do not close within 7200 switches'), ('leaves', 'leave')):
        count = sum(1 for e in endings if e == word)
        if count:
            parts.append(f'{count} {text}')
    return ', '.join(parts)


def run_jobs(jobs, pool):
    """The endings of the jobs, in order, and the total number of times settle() gave up waiting."""
    results = pool.map(where_it_ends, jobs, chunksize=4) if pool else [where_it_ends(job) for job in jobs]
    return [r[0] for r in results], sum(r[1] for r in results)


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
    ok = True
    args = sys.argv[1:]
    workers = 1
    if '-w' in args:
        workers = int(args[args.index('-w') + 1])
        del args[args.index('-w'): args.index('-w') + 2]
    parts = set(''.join(args)) or set('1234')
    pool = multiprocessing.Pool(workers, initializer=low_priority) if workers > 1 and parts & set('24') else None
    dropped = 0
    systems = []
    if '1' in parts:
        print("Part 1: the edge.  u = x'' + (r + A) x' + (B / r) x obeys u' = r u - sgn(x); an orbit is lost once |u| > 1/r")
    for name, A, B, start, count in SYSTEMS:
        s = sgn_system(A, B, 1.0)
        r = s.largest_real_part()
        w = np.array([B / r, r + A, 1.0])
        c = Comparator(s)
        y0 = np.array(start, float)
        res = settle(c, y0, s.side_of(y0), flips=4000)
        assert res[0] == 'closes', res[0]
        _, k, y, q, _ = res
        period, mult = c.cycle(y, q, k)
        worst, us, yy, qq = 0.0, [], y.copy(), q
        for _ in range(k):                                   # one period, piece by piece
            dt, y_next, _, _ = c.flip(yy, qq)
            for t in np.linspace(0.0, dt, 200)[1:-1]:
                e = 1e-6
                du = (w @ s.state(yy, qq, t + e) - w @ s.state(yy, qq, t - e)) / (2 * e)
                worst = max(worst, abs(du - (r * (w @ s.state(yy, qq, t)) - qq)))
            us.append(float(w @ y_next))
            yy, qq = y_next, -qq
        room = 1 / r - max(abs(u) for u in us)
        line = (f"  {name}: r = {r:.6f}, 1/r = {1 / r:.6f} | closed orbit with {k} switches, period {period:.6f} | u' - (r u - sgn x) on the orbit: at most {worst:.1e} "
                f'| u at the switches: {", ".join(f"{u:+.6f}" for u in us)} | room to 1/r: {room:.6f} ({100 * room * r:.1f}% of 1/r)')
        if k == 2:
            closed = math.tanh(r * period / 4) / r
            line += f' | tanh(r T / 4) / r = {closed:.6f}'
            ok &= abs(closed - abs(us[0])) < 1e-6
        if '1' in parts:
            print(line)
        ok &= worst < 1e-5 and room > 0
        dropped += c.dropped
        systems.append((name, s, r, w, y, q, k, period, count))

    if '2' in parts:
        print('Part 2: switched on with nearly empty capacitors (starts drawn in a cube around the origin), ideal comparator, seed 20261225')
        rng = np.random.default_rng(20261225)
        for index, (name, s, r, w, y, q, k, period, count) in enumerate(systems):
            numbers = (s.A, s.D, s.s[1], s.k[1], s.s[-1], s.k[-1])
            for half in (0.01, 0.1):
                jobs = [(numbers, 'ideal', 0.0, tuple(rng.uniform(-half, half, 3))) for _ in range(count)]
                ends, gave_up = run_jobs(jobs, pool)
                dropped += gave_up
                on = sum(1 for e in ends if isinstance(e, tuple) and e[0] == k and abs(e[1] - period) < 2e-4)
                gone = sum(1 for e in ends if e == 'leaves')
                print(f'  {name}, cube of half width {half}: {count} starts: {tally(ends)} | on the closed orbit of Part 1 or its mirror image: {on}, '
                      f'leave: {gone}, anything else: {count - on - gone}', flush=True)
                ok &= on + gone == count and (0 < on < count / 10 if index == 0 else on == count)

    if '3' in parts:
        print('Part 3: a comparator that is late (delay d) or has hysteresis (flips at -e and +e); the closed orbit followed from the ideal one')
        seen = {}
        for index, (name, s, r, w, y, q, k, period, count) in enumerate(systems):
            for kind, values in (('delay', DELAYS[index]), ('hysteresis', WIDTHS[index])):
                yy, qq = y.copy(), q
                print(f'  {name}, {kind}:')
                for value in values:
                    c = Comparator(s, delay=value) if kind == 'delay' else Comparator(s, hyst=value)
                    res = settle(c, yy, qq)
                    dropped += c.dropped
                    if res[0] == 'leaves':
                        print(f'    {value}: the orbit leaves; larger values not tried')
                        seen[(index, kind, value)] = 'leaves'
                        break
                    if res[0] == 'closes':
                        _, kk, yy, qq, mark = res
                        per, mult = c.cycle(yy, qq, kk)
                        diff = c.multipliers_by_differences(mark, -qq, kk)
                        if diff is None:                 # a flip was under way at the passage the map would start from
                            diff = (math.nan, math.nan)
                        print(f'    {value}: closes after {kk} switches, period {per:.6f}, multipliers {", ".join(f"{m:.5f}" for m in mult)} | by differences {diff[0]:.5f}, {diff[1]:.5f}', flush=True)
                        ok &= abs(mult[0] - 1) < 1e-4 and abs(mult[1] - diff[0]) < 2e-4 * max(1.0, mult[1]) and abs(mult[2] - diff[1]) < 2e-4 and mult[1] < 1
                        seen[(index, kind, value)] = kk
                    else:
                        _, yy, qq = res
                        c.close_pairs = 0
                        rate = c.rates(yy, qq, 20000)
                        pairs = c.close_pairs
                        two = c.two_orbits(yy, qq, 20000.0)
                        if rate is None or two is None:
                            print(f'    {value}: does not close within 7200 switches, then the orbit leaves; larger values not tried')
                            seen[(index, kind, value)] = 'leaves'
                            break
                        print(f'    {value}: does not close (up to 32 switches per period, 7200 switches): largest growth rate {rate[0]:+.4f} +- {rate[1]:.4f} over 20000 switches '
                              f'({pairs} passages came before the flip of the passage before) | two neighbouring orbits {two[0]:+.4f} +- {two[1]:.4f}', flush=True)
                        ok &= abs(rate[0] - two[0]) < max(0.01, 5 * (rate[1] + two[1]))
                        seen[(index, kind, value)] = 'open'
        wrong = [key for key, want in ASKED.items() if seen.get(key) != want]
        lost = all(any(seen.get((0, kind, v)) == 'leaves' for v in values) for kind, values in (('delay', DELAYS[0]), ('hysteresis', WIDTHS[0])))
        print(f'  asked for: the numbers of switches that the note gives (2 for the first system at delays 0.001 and 0.002; 4 for the second up to a delay of 0.05 and a '
              f'hysteresis of 0.02; 4 for the third up to a delay of 0.03 and a hysteresis of 0.01): not met at {wrong if wrong else "none"} | the first system leaves by a delay of 0.005 '
              f'and by a hysteresis of 0.001: {lost} | every closed orbit: multipliers 1 and two below 1, the same from the tangent matrix and by differences | every orbit that does '
              f'not close: the same rate by two methods within 0.01 or five standard errors')
        ok &= not wrong and lost

    if '4' in parts:
        print('Part 4: switched on with a comparator that is not ideal (starts in the cube of half width 0.01 around the origin, output on the side of x), seed 20261225 and 4')
        rng = np.random.default_rng([20261225, 4])
        for index, (name, s, r, w, y, q, k, period, count) in enumerate(systems):
            numbers = (s.A, s.D, s.s[1], s.k[1], s.s[-1], s.k[-1])
            for kind, value, starts in SWITCHED_ON[index]:
                jobs = [(numbers, kind, value, tuple(rng.uniform(-0.01, 0.01, 3))) for _ in range(starts)]
                ends, gave_up = run_jobs(jobs, pool)
                dropped += gave_up
                print(f'  {name}, {kind} {value}: {starts} starts: {tally(ends)}', flush=True)
                ok &= len(ends) == starts
    if pool:
        pool.close()
        pool.join()
    print(f'times settle() gave up waiting for a moment with no flip under way: {dropped} (asked for: 0)')
    ok &= dropped == 0
    print(f'run time {time.time() - began:.0f} s' + (f' on {workers} processes' if pool else ''))
    print('ALL CHECKS HOLD:', bool(ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

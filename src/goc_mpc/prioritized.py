"""Prioritized scheduling of the agents' motions, for `TracedTimingMPC`'s
`schedule="prioritized"`.

The agents' motions (each a segment from one of its nodes to the next) are
committed one at a time, in the order the waypoint layer has them arrive
(`t_by_node`), each at the earliest finish of:
  - its free path (planned against the scene alone) from the earliest time
    its own previous motion, its node's dwell and the graph orderings allow,
    or from a later time another agent's motion starts or ends, if it, and
    then the agent parked at its goal, stays `clear_margin` from every
    motion committed before it (`agent_gaps`, every `check_dt` s);
  - once every other agent is parked, a path planned with them parked there
    as obstacles (the segment planner's `plan_batch(..., parked=...)`).
A motion whose fallback can't be planned (or whose goal isn't clear of the
parked agents) waits for another agent's motion to be committed first.

Each motion is a C1 cubic Hermite in time through its path's waypoints, at
rest at its ends: each interior waypoint's velocity is the harmonic mean of
its adjacent segments' slopes (zero where they differ in sign, so no joint
overshoots; `smooth`), each interval the shortest keeping every joint under
`vmax`. A smooth curve is used only where the planner's `motions_valid`
finds it clear of the scene; else the waypoints are at rest too, and the
curve traces the planner's straight segments exactly. Agents' configurations
are treated as Euclidean.
"""

from __future__ import annotations

import dataclasses

import numpy as np

_U = np.linspace(0.0, 1.0, 33)


@dataclasses.dataclass
class Knot:
    t: float
    q: np.ndarray
    v: np.ndarray
    node: int = -1  # the graph node it reaches, -1: synthetic


def harmonic_velocities(path, vmax, scale=0.9):
    """Waypoint velocities of `path` timed at constant `vmax` (the largest
    joint's speed), per joint the harmonic mean of the adjacent segments'
    slopes (zero where they differ in sign), times `scale`; zero at the ends."""
    d = np.diff(path, axis=0)
    h = np.maximum(np.abs(d).max(1), 1e-9)[:, None] / vmax
    s0, s1 = d[:-1] / h[:-1], d[1:] / h[1:]
    total = s0 + s1
    V = np.zeros_like(path)
    V[1:-1] = scale * np.where(s0 * s1 > 0, 2 * s0 * s1 / np.where(total == 0, 1.0, total), 0.0)
    return V


def interval_durations(path, V, vmax, min_dt, iterations=40):
    """Each interval's shortest duration (at least `min_dt`) keeping every
    joint of the Hermite through `path` with velocities `V` under `vmax`
    (sampled at 33 points); bisection."""
    dp = np.diff(path, axis=0)[:, None, :]
    v0, v1 = V[:-1, None, :], V[1:, None, :]
    u = _U[None, :, None]
    shape, a, b = 6 * u - 6 * u**2, 3 * u**2 - 4 * u + 1, 3 * u**2 - 2 * u

    def speed(D):
        return np.abs(dp / D[:, None, None] * shape + v0 * a + v1 * b).max((1, 2))

    hi = np.maximum(1.5 * np.abs(dp[:, 0]).max(1) / vmax, min_dt)
    for _ in range(60):
        bad = speed(hi) > vmax
        if not bad.any():
            break
        hi = np.where(bad, 2 * hi, hi)
    lo = np.full_like(hi, min_dt)
    ok = speed(lo) <= vmax
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        fast = speed(mid) <= vmax
        hi = np.where(fast, mid, hi)
        lo = np.where(fast, lo, mid)
    return np.where(ok, lo, hi)


def time_motion(start, path, vmax, smooth, min_dt):
    """(times, positions, velocities) of `path` from time `start`."""
    path = np.asarray(path, dtype=float)
    if len(path) < 2:
        path = np.stack([path[0], path[0]])
    V = harmonic_velocities(path, vmax) if smooth else np.zeros_like(path)
    D = interval_durations(path, V, vmax, min_dt)
    return start + np.concatenate([[0.0], np.cumsum(D)]), path, V


def evaluate(knots, ts):
    """Positions at times `ts` of the C1 Hermite through `knots`, held
    outside their span."""
    T = np.array([k.t for k in knots])
    Q = np.stack([k.q for k in knots])
    V = np.stack([k.v for k in knots])
    if len(T) == 1:
        return np.repeat(Q, len(ts), axis=0)
    i = np.clip(np.searchsorted(T, ts, side="right") - 1, 0, len(T) - 2)
    h = np.maximum(T[i + 1] - T[i], 1e-12)[:, None]
    u = np.clip((ts - T[i]) / h[:, 0], 0.0, 1.0)[:, None]
    return ((2 * u**3 - 3 * u**2 + 1) * Q[i] + (u**3 - 2 * u**2 + u) * h * V[i]
            + (-2 * u**3 + 3 * u**2) * Q[i + 1] + (u**3 - u**2) * h * V[i + 1])


def velocity_at(knots, t):
    """The velocity of the Hermite through `knots` at time `t` (zero outside)."""
    T = np.array([k.t for k in knots])
    if len(T) < 2 or t <= T[0] or t >= T[-1]:
        return np.zeros_like(knots[0].v)
    i = int(np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2))
    h = T[i + 1] - T[i]
    u = (t - T[i]) / h
    a, b = knots[i], knots[i + 1]
    return ((6 * u**2 - 6 * u) * (a.q - b.q) / h + (3 * u**2 - 4 * u + 1) * a.v + (3 * u**2 - 2 * u) * b.v)


@dataclasses.dataclass
class Schedule:
    #: Per agent its knots from time 0 (its current state).
    knots: list
    #: Per committed motion: (agent, goal node, start, end, kind), kind
    #: "concurrent", "waited" or "serialized".
    motions: list
    #: Why no motion could be committed, when one couldn't (else None).
    blocked: str | None = None


def prioritize(x0s, agent_nodes, goals, free_paths, planners, *, arrival, into, dwell, agent_gaps, vmax,
               done=lambda node: None, clear_margin=0.01, check_dt=0.02, min_dt=0.02, scene_samples=16):
    """The prioritized schedule (see the module docstring).

    x0s: per agent its current configuration. agent_nodes: per agent its
    remaining nodes in order; goals[a][k] the configuration of its k-th.
    free_paths[a][k]: the free path to it from the previous one (None: not
    found). planners[a]: its segment planner (`plan_batch(pairs, parked=)`,
    optionally `motions_valid`). arrival(node): the waypoint layer's arrival
    time (the commit order). into(node): [(u, gap)], the graph orderings
    into it. dwell(node): its dwell. agent_gaps(a, Qa, b, Qb): per sample the
    least gap between agent a at Qa and b at Qb. done(node): when a node no
    longer remaining was reached (s, relative to now: <= 0), or None (now)."""
    n = len(x0s)
    tl = [[Knot(0.0, np.asarray(x0s[a], dtype=float), np.zeros_like(x0s[a], dtype=float))] for a in range(n)]
    bounds = [[] for _ in range(n)]
    ready = [0.0] * n
    idx = [0] * n
    arrived = {}
    pending = {v for nodes in agent_nodes for v in nodes}
    motions = []

    def snap(t, end):
        return t if t - end <= 1e-9 else max(t, end + min_dt)

    def knots_of(t0, path, smooth, node):
        T, Q, V = time_motion(t0, path, vmax, smooth, min_dt)
        return [Knot(float(t), q, v, node if j == len(T) - 1 else -1) for j, (t, q, v) in enumerate(zip(T, Q, V))][1:]

    def samples(ks, per_interval):
        T = np.array([k.t for k in ks])
        return np.concatenate([np.linspace(T[j], T[j + 1], per_interval, endpoint=False)
                               for j in range(len(T) - 1)] + [T[-1:]])

    def scene_clear(a, ks):
        valid = getattr(planners[a], "motions_valid", None)
        return valid is not None and bool(np.all(valid(evaluate(ks, samples(ks, scene_samples)))))

    def gap(a, ks, start_knot):
        """The least gap of agent a along `ks` (after `start_knot`), then
        parked at its end, to every other agent's committed timeline."""
        horizon = max([ks[-1].t] + [tl[b][-1].t for b in range(n) if b != a])
        ts = np.arange(start_knot.t, horizon + check_dt, check_dt)
        Qa = evaluate([start_knot] + ks, ts)
        return min((float(np.min(agent_gaps(a, Qa, b, evaluate(tl[b], ts)))) for b in range(n) if b != a),
                   default=float("inf"))

    while any(idx[a] < len(agent_nodes[a]) for a in range(n)):
        heads = sorted((a for a in range(n) if idx[a] < len(agent_nodes[a])),
                       key=lambda a: arrival(agent_nodes[a][idx[a]]))
        chosen, why = None, []
        for a in heads:
            k, v = idx[a], agent_nodes[a][idx[a]]
            preds = [(u, g) for u, g in into(v) if u in pending]
            if any(u not in arrived for u, _ in preds):
                why.append(f"agent {a} -> node {v}: waits for an ordering")
                continue
            past = [(0.0 if done(u) is None else done(u)) + g for u, g in into(v) if u not in pending]
            last = tl[a][-1]
            t_min = snap(max([ready[a]] + [arrived[u] + g for u, g in preds] + past), last.t)
            t_serial = snap(max([t_min] + [tl[b][-1].t for b in range(n) if b != a]), last.t)
            hold = lambda t: [] if t - last.t <= 1e-9 else [Knot(t, last.q.copy(), np.zeros_like(last.v))]
            options = []
            free = free_paths[a][k]
            if free is not None:
                smooth = scene_clear(a, knots_of(0.0, free, True, v))
                events = sorted({snap(t, last.t) for b in range(n) if b != a for t in bounds[b]
                                 if t_min < t <= t_serial})
                for t in [t_min] + events:
                    ks = hold(t) + knots_of(t, free, smooth, v)
                    if gap(a, ks, last) >= clear_margin:
                        options.append((ks, "concurrent" if t == t_min else "waited"))
                        break
            goal = np.asarray(goals[a][k], dtype=float)
            lower = t_serial + float(np.abs(goal - last.q).max()) / vmax
            if not options or options[0][0][-1].t > lower:
                parked = [(b, tl[b][-1].q) for b in range(n) if b != a]
                if all(float(np.min(agent_gaps(a, goal[None], b, q[None]))) >= 0.0 for b, q in parked):
                    path = planners[a].plan_batch([(last.q, goal)], parked=parked)[0]
                    if not planners[a].last_failed[0]:
                        ks = knots_of(t_serial, path, True, v)
                        if not (scene_clear(a, ks) and gap(a, hold(t_serial) + ks, last) >= clear_margin):
                            ks = knots_of(t_serial, path, False, v)  # the planner's segments, the others parked
                        options.append((hold(t_serial) + ks, "serialized"))
                    else:
                        why.append(f"agent {a} -> node {v}: no path with the others parked")
                else:
                    why.append(f"agent {a} -> node {v}: its goal is not clear of a parked agent")
            if options:
                chosen = (a, v) + min(options, key=lambda o: o[0][-1].t)
                break
        if chosen is None:
            return Schedule(tl, motions, blocked="; ".join(why))
        a, v, ks, kind = chosen
        start = ks[0].t if ks[0].node == -1 and np.allclose(ks[0].q, tl[a][-1].q) else tl[a][-1].t
        tl[a].extend(ks)
        bounds[a] += [start, ks[-1].t]
        arrived[v] = ks[-1].t
        ready[a] = ks[-1].t + dwell(v)
        idx[a] += 1
        motions.append((a, v, start, ks[-1].t, kind))
    return Schedule(tl, motions)

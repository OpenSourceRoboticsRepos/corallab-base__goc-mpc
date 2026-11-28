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

Motions that must arrive together (`together`: agents meeting at a shared
node, as for a handoff, or nodes the graph constrains to equal times) are
committed as one group, at the earliest arrival every member can make: a
member that would arrive early waits at its previous node before leaving
(or, for less than `min_dt`, moves slower). The members are checked against
the motions committed before them, and against each other except within
`sync_window` of their meeting. Every ordering and minimum delay is met by
waiting; upper bounds on times can't be.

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
               together=(), done=lambda node: None, clear_margin=0.01, check_dt=0.02, min_dt=0.02,
               sync_window=1.0, scene_samples=16):
    """The prioritized schedule (see the module docstring).

    x0s: per agent its current configuration. agent_nodes: per agent its
    remaining nodes in order; goals[a][k] the configuration of its k-th.
    free_paths[a][k]: the free path to it from the previous one (None: not
    found). planners[a]: its segment planner (`plan_batch(pairs, parked=)`,
    optionally `motions_valid`). arrival(node): the waypoint layer's arrival
    time (the commit order). into(node): [(u, separation)], the orderings into
    it (v at least the separation after u). dwell(node): its dwell.
    together: groups of (agent, node) reached at the same time (e.g. both
    agents at a handoff); a group's agents are not checked against each other
    within `sync_window` s of it. agent_gaps(a, Qa, b, Qb): per sample the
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
    group_of = {}
    for group in together:
        members = sorted({(int(a), int(v)) for a, v in group})
        for m in members:
            group_of[m] = members
    exempt = {}  # (a, b) -> [(t0, t1)]: windows their gap isn't checked in

    def snap(t, end):
        return t if t - end <= 1e-9 else max(t, end + min_dt)

    def knots_of(t0, path, smooth, node):
        T, Q, V = time_motion(t0, path, vmax, smooth, min_dt)
        return [Knot(float(t), q, v, node if j == len(T) - 1 else -1) for j, (t, q, v) in enumerate(zip(T, Q, V))][1:]

    def duration(path, smooth):
        return float(time_motion(0.0, path, vmax, smooth, min_dt)[0][-1])

    def aligned(last, t_arrive, path, smooth, node):
        """`path` from `last`, arriving at `t_arrive`: a hold at `last` until it
        leaves, or, when that hold would be shorter than `min_dt`, the motion
        slowed to take the whole time. None if it can't arrive that early."""
        T, Q, V = time_motion(0.0, path, vmax, smooth, min_dt)
        start = t_arrive - T[-1]
        if start < last.t - 1e-9:
            return None
        if 1e-9 < start - last.t < min_dt:
            scale = (t_arrive - last.t) / T[-1]
            T, V, start = last.t + T * scale, V / scale, last.t
        else:
            T = start + T
        ks = [Knot(float(t), q, v, node if j == len(T) - 1 else -1) for j, (t, q, v) in enumerate(zip(T, Q, V))][1:]
        hold = [] if start - last.t <= 1e-9 else [Knot(float(start), last.q.copy(), np.zeros_like(last.v))]
        return hold + ks

    def samples(ks, per_interval):
        T = np.array([k.t for k in ks])
        return np.concatenate([np.linspace(T[j], T[j + 1], per_interval, endpoint=False)
                               for j in range(len(T) - 1)] + [T[-1:]])

    def scene_clear(a, ks):
        valid = getattr(planners[a], "motions_valid", None)
        return valid is not None and bool(np.all(valid(evaluate(ks, samples(ks, scene_samples)))))

    def least(a, Qa, b, Qb, ts):
        keep = np.ones(len(ts), dtype=bool)
        for t0, t1 in exempt.get((a, b), []):
            keep &= ~((ts >= t0) & (ts <= t1))
        return float(np.min(agent_gaps(a, Qa[keep], b, Qb[keep]))) if keep.any() else float("inf")

    def gap(a, ks, start_knot, skip=()):
        """The least gap of agent a along `ks` (after `start_knot`), then
        parked at its end, to every other agent's committed timeline (but
        `skip`'s)."""
        others = [b for b in range(n) if b != a and b not in skip]
        horizon = max([ks[-1].t] + [tl[b][-1].t for b in others])
        ts = np.arange(start_knot.t, horizon + check_dt, check_dt)
        Qa = evaluate([start_knot] + ks, ts)
        return min((least(a, Qa, b, evaluate(tl[b], ts), ts) for b in others), default=float("inf"))

    def mutual(members, kss, t_arrive):
        """The least gap between a group's members along their new knots,
        outside `sync_window` of their joint arrival."""
        worst = float("inf")
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                mi, mj = members[i], members[j]
                ts = np.arange(min(mi["last"].t, mj["last"].t), t_arrive - sync_window, check_dt)
                if len(ts):
                    worst = min(worst, float(np.min(agent_gaps(
                        mi["a"], evaluate([mi["last"]] + kss[i], ts), mj["a"], evaluate([mj["last"]] + kss[j], ts)))))
        return worst

    def checked(members, kss, t_arrive, ids):
        return (all(ks is not None for ks in kss) and mutual(members, kss, t_arrive) >= clear_margin
                and all(gap(m["a"], ks, m["last"], skip=ids) >= clear_margin for m, ks in zip(members, kss)))

    while any(idx[a] < len(agent_nodes[a]) for a in range(n)):
        heads = sorted((a for a in range(n) if idx[a] < len(agent_nodes[a])),
                       key=lambda a: arrival(agent_nodes[a][idx[a]]))
        chosen, why = None, []
        for a in heads:
            group = group_of.get((a, agent_nodes[a][idx[a]]), [(a, agent_nodes[a][idx[a]])])
            if any(idx[b] >= len(agent_nodes[b]) or agent_nodes[b][idx[b]] != w for b, w in group):
                why.append(f"agent {a} -> node {agent_nodes[a][idx[a]]}: waits for its partners")
                continue
            members, waiting = [], False
            for b, w in group:
                preds = [(u, g) for u, g in into(w) if u in pending and u not in {x for _, x in group}]
                if any(u not in arrived for u, _ in preds):
                    waiting = True
                    break
                past = [(0.0 if done(u) is None else done(u)) + g for u, g in into(w) if u not in pending]
                last = tl[b][-1]
                members.append(dict(a=b, k=idx[b], v=w, last=last, free=free_paths[b][idx[b]],
                                    goal=np.asarray(goals[b][idx[b]], dtype=float),
                                    t_min=snap(max([ready[b]] + [arrived[u] + g for u, g in preds] + past), last.t)))
            if waiting:
                why.append(f"agent {a} -> node {agent_nodes[a][idx[a]]}: waits for an ordering")
                continue
            ids = {m["a"] for m in members}
            others = [c for c in range(n) if c not in ids]
            other_end = max([tl[c][-1].t for c in others], default=0.0)
            options = []
            if all(m["free"] is not None for m in members):
                for m in members:
                    m["smooth"] = scene_clear(m["a"], knots_of(0.0, m["free"], True, m["v"]))
                    m["D"] = duration(m["free"], m["smooth"])
                first = max(m["t_min"] + m["D"] for m in members)
                latest = max(max(m["t_min"], other_end) + m["D"] for m in members)
                events = sorted({e + m["D"] for c in others for e in bounds[c] for m in members
                                 if first < e + m["D"] <= latest})
                for t_arrive in [first] + events:
                    kss = [aligned(m["last"], t_arrive, m["free"], m["smooth"], m["v"]) for m in members]
                    if checked(members, kss, t_arrive, ids):
                        options.append((kss, "concurrent" if t_arrive == first else "waited"))
                        break
            lower = max(max(m["t_min"], other_end) + float(np.abs(m["goal"] - m["last"].q).max()) / vmax
                        for m in members)
            if not options or options[0][0][0][-1].t > lower:
                parked = [(c, tl[c][-1].q) for c in others]
                paths = []
                for m in members:
                    if not all(float(np.min(agent_gaps(m["a"], m["goal"][None], c, q[None]))) >= 0.0
                               for c, q in parked):
                        why.append(f"agent {m['a']} -> node {m['v']}: its goal is not clear of a parked agent")
                        break
                    path = planners[m["a"]].plan_batch([(m["last"].q, m["goal"])], parked=parked)[0]
                    if planners[m["a"]].last_failed[0]:
                        why.append(f"agent {m['a']} -> node {m['v']}: no path with the others parked")
                        break
                    paths.append(path)
                if len(paths) == len(members):
                    for smooth in (True, False):
                        t_arrive = max(max(m["t_min"], other_end) + duration(p, smooth) for m, p in zip(members, paths))
                        kss = [aligned(m["last"], t_arrive, p, smooth, m["v"]) for m, p in zip(members, paths)]
                        if smooth and not (all(scene_clear(m["a"], ks) for m, ks in zip(members, kss))
                                           and checked(members, kss, t_arrive, ids)):
                            continue
                        # At rest the curves trace the planner's segments, the others parked; a group's members
                        # are still checked against each other.
                        if len(members) == 1 or mutual(members, kss, t_arrive) >= clear_margin:
                            options.append((kss, "serialized"))
                        else:
                            why.append(f"agents {sorted(ids)} -> node {group[0][1]}: no clear joint approach")
                        break
            if options:
                chosen = (members,) + min(options, key=lambda o: o[0][0][-1].t)
                break
        if chosen is None:
            return Schedule(tl, motions, blocked="; ".join(why))
        members, kss, kind = chosen
        t_arrive = kss[0][-1].t
        for m, ks in zip(members, kss):
            a = m["a"]
            start = ks[0].t if ks[0].node == -1 and np.allclose(ks[0].q, tl[a][-1].q) else tl[a][-1].t
            tl[a].extend(ks)
            bounds[a] += [start, t_arrive]
            arrived[m["v"]] = t_arrive
            ready[a] = t_arrive + dwell(m["v"])
            idx[a] += 1
            motions.append((a, m["v"], start, t_arrive, kind))
        for i, mi in enumerate(members):
            for mj in members[i + 1:]:
                window = (t_arrive - sync_window, t_arrive + max(dwell(m["v"]) for m in members) + sync_window)
                exempt.setdefault((mi["a"], mj["a"]), []).append(window)
                exempt.setdefault((mj["a"], mi["a"]), []).append(window)
    return Schedule(tl, motions)

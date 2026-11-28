"""Prioritized scheduling of the agents' motions, for `TracedTimingMPC`'s
`schedule="prioritized"`: `prioritize` runs the C++ `prioritized_schedule`
(`prioritized_schedule.hpp` has the algorithm).

The agents' motions (each a path from one of its nodes to the next) are
committed one at a time, in the order the waypoint layer has them arrive,
each at the earliest finish of its free path (concurrently, or after waiting
for another agent's motion to start or end), kept `clear_margin` from every
motion committed before it by the collision checker's sphere gaps; or, once
the other agents are parked, a path among them (the free path when it is
already clear of them, else one planned around them). Each motion is its
path timed as a polyline, each segment at constant velocity with the fastest
joint at `vmax`, so it traces the planner's segments exactly.

The schedule's knots are those of a C1 cubic Hermite (`evaluate`): each
velocity change is a knot with the incoming velocity and one `blend` s later
on the next segment.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class Knot:
    t: float
    q: np.ndarray
    v: np.ndarray
    node: int = -1  # the graph node it reaches, -1: synthetic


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


def prioritize(x0s, agent_nodes, goals, free_paths, planners, *, graph, checker, arrival, into, dwell, vmax,
               together=(), done=None, clear_margin=0.01, check_dt=0.02, min_dt=0.02, sync_window=1.0,
               blend=1e-4, min_hold=0.0) -> Schedule:
    """The prioritized schedule (see the module docstring).

    x0s: per agent its current configuration. agent_nodes: per agent its
    remaining nodes in order; goals[a][k] the configuration of its k-th.
    free_paths[a][k]: the free path to it from the previous one (None: not
    found). planners[a]: its segment planner (`plan_batch(pairs, parked=)`,
    `motions_valid(Q, parked=)`), planning and checking around parked
    agents. graph, checker: the `GraphOfConstraints` and the
    `CollisionChecker` whose `paired_gaps` keeps agents apart. arrival:
    {node: the waypoint layer's arrival time} (the commit order). into:
    {node: [(u, separation)]}, the orderings into it. dwell: {node: dwell}.
    together: groups of (agent, node) reached at the same time. done: {node:
    when a node no longer remaining was reached (s, relative to now: <= 0)};
    one not listed was reached now. min_hold: the least time (s) an agent
    stays at a node it reaches, its dwell if longer."""
    from ._ext.goc_mpc import prioritized_schedule

    def plan_around(agent, start, goal, parked):
        planner = planners[agent]
        path = planner.plan_batch([(start, goal)], parked=parked)[0]
        return None if planner.last_failed[0] else np.asarray(path, dtype=float)

    def clear_around(agent, path, parked):
        return bool(np.all(planners[agent].motions_valid(path, parked=parked)))

    result = prioritized_schedule(
        [np.asarray(x, dtype=float) for x in x0s], [[int(v) for v in nodes] for nodes in agent_nodes],
        [[np.asarray(g, dtype=float) for g in gs] for gs in goals],
        [[None if p is None else np.asarray(p, dtype=float) for p in ps] for ps in free_paths],
        {int(v): float(t) for v, t in arrival.items()},
        {int(v): [(int(u), float(s)) for u, s in us] for v, us in into.items()},
        {int(v): float(d) for v, d in dwell.items()},
        [sorted((int(a), int(v)) for a, v in group) for group in together],
        {int(v): float(t) for v, t in (done or {}).items()},
        graph, checker, plan_around, clear_around, vmax=vmax, clear_margin=clear_margin, check_dt=check_dt,
        min_dt=min_dt, sync_window=sync_window, blend=blend, min_hold=min_hold)
    knots = [[Knot(k.t, np.array(k.q), np.array(k.v), k.node) for k in agent] for agent in result.knots]
    motions = [(m.agent, m.node, m.start, m.end, m.kind) for m in result.motions]
    return Schedule(knots, motions, result.blocked or None)

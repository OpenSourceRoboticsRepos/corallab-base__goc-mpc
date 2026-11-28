"""TracedTimingMPC: a GraphTimingMPC-compatible (duck-typed) timing solver
that traces an obstacle-avoiding path between each pair of consecutive
waypoints per agent before optimizing the timed spline through it, instead
of GraphTimingMPC's straight-line chord between graph nodes.

`GraphOfConstraintsMPC` (goc_mpc.py) accepts any object satisfying
GraphTimingMPC's public surface via its `timing_mpc=` constructor argument
(no isinstance check).

A single `GraphTimingMPC` instance backs this class -- NOT a coarse/traced
pair of separate MPC objects (that was this class's original design; see
git history if you need it). `GraphOfConstraints.get_agent_paths` resolves
ordering and cross-agent LESS_THAN/EQUAL timing interactions exactly as
`GraphTimingMPC.solve` itself does internally (both call the same C++
method) -- calling it directly here, rather than running a full separate
coarse `GraphTimingMPC.solve()` first, means there's exactly one place
(`GraphTimingMPC`) that knows how to time a sequence of fixed points,
whether that sequence is the graph's real nodes (`solve()`) or a denser one
with traced interior waypoints spliced in between them (`solve_dense()`).
Each consecutive pair of positions on the resolved per-agent path (x0 ->
first node -> second node -> ...) is planned through the agent's `ntfields`
`Field` (see `AgentField`) or its own `segment_planners` entry into a dense
obstacle-avoiding polyline, or kept as a straight segment for an agent with
neither;
`GraphOfConstraints.reindex_agent_interactions` then remaps the
cross-agent interactions' depths (originally indices into the real-node-only
list `get_agent_paths` returns) onto that denser sequence, so
`solve_dense()`'s cross-agent LESS_THAN/EQUAL constraints are exact --
unlike the old coarse/traced split, which only enforced them approximately
(against the coarse per-edge time budget, not the refined per-segment one).

Every segment of a solve is known once the waypoints are, so all of them are
planned before any is timed, each field's segments in one batch. The `mppi`
planner runs on `fast_ntfields`' CUDA planner (`fast_ntfields.plan.mppi_batch`)
when it is installed and supports the field (one loaded from a TD-NTFields
checkpoint), and otherwise, with a warning, on `ntfields.plan.mppi` one
segment at a time.

With `path_reuse_tolerance` set, planned segments are cached per (agent,
goal node) and reused by later solves: a segment between two nodes when both
endpoints are where they were (within `path_endpoint_tolerance`), and an
agent's first segment, from its current position, when that position lies
within `path_reuse_tolerance` of the cached path to the same goal: the path
from its nearest point on, starting at the current position.

With `schedule="prioritized"`, the segments are not timed by the QP: they
are planned (each agent's in one batch, every segment) and committed one
motion at a time by `goc_mpc.prioritized.prioritize` (see its docstring),
each timed as a polyline under `vmax` and concurrent where it stays clear
of the agents' motions committed before it (`collision_checker`'s
`paired_gaps`), else with the others parked (the planner's
`motions_valid(..., parked=...)` / `plan_batch(..., parked=...)`); the
result is stored as the solution
(`GraphTimingMPC.set_dense_solution`). The schedule is kept: `advance`
continues it (GraphOfConstraintsMPC does on cycles whose plan stands, under
a `ReplanPolicy`), each later solve schedules anew from the current state,
at rest. `last_schedule` holds the last one.

`ntfields` and `fast_ntfields` are optional dependencies (the `ntfields` and
`fast-ntfields` extras), imported only when some agent has a field.
"""

import functools
import warnings
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from .fields import AgentField
from ._ext.configuration_spline import BlockType
from .goc_mpc import GraphOfConstraints, GraphTimingMPC


def _trim_trailing_duplicates(path, eps=1e-9):
    """Drops trailing near-duplicate points from a planned (K, dim)
    polyline, keeping everything up to (and one past) the last point where
    consecutive positions actually differ, plus forcing the true final
    point back on unconditionally.

    A planner that converges early can repeat its final position; left
    untrimmed, `_resample_by_arclength` below would spend its output budget
    on those points -- inflating the QP's size (every extra dense point is
    another free velocity/time-delta pair, see add_agent_timing_segments)
    for no benefit.
    """
    path = np.asarray(path)
    if len(path) <= 2:
        return path

    diffs = np.linalg.norm(np.diff(path, axis=0), axis=1)
    moving = np.where(diffs > eps)[0]
    if len(moving) == 0:
        return path[[0, -1]]

    trimmed = path[:moving[-1] + 2]
    if not np.array_equal(trimmed[-1], path[-1]):
        trimmed = np.concatenate([trimmed, path[-1:]], axis=0)
    return trimmed


def _rdp(path, epsilon):
    """Ramer-Douglas-Peucker simplification: keeps only the points needed
    to represent a (K, dim) polyline's actual SHAPE within `epsilon`
    perpendicular distance of the straight chord spanning each kept span
    -- endpoints always kept, an interior point only if some point in its
    span deviates from that chord by more than `epsilon`. Iterative
    (explicit stack, not recursion) since a raw trace can be a few hundred
    points long.

    Replaces a flat per-segment point count (`_resample_by_arclength`)
    as the primary way `_agent_dense_wps_and_ids` thins a traced polyline:
    a near-straight segment (no real obstacle interaction, or one that's
    shrunk down to almost nothing as the agent approaches its goal)
    collapses to just its two endpoints regardless of how many raw
    descent steps produced it, while a segment that genuinely bends
    around an obstacle keeps the points that capture the bend. A flat
    count instead pads a near-straight/near-zero-length segment out to
    the same point budget as a real detour -- and since each point is a
    free velocity/time-delta pair with its own effectively nonzero
    minimum tau (add_agent_timing_segments / stability_cost's 1/tau
    term), that inflates the minimum time required to traverse a segment
    far past what its real shape needs -- see `_agent_dense_wps_and_ids`
    for how this showed up as the timing MPC stalling indefinitely just
    short of a real waypoint.
    """
    path = np.asarray(path)
    n = len(path)
    if n <= 2:
        return path

    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        a, b = path[start], path[end]
        ab = b - a
        ab_norm = np.linalg.norm(ab)
        if ab_norm < 1e-12:
            dists = np.linalg.norm(path[start + 1:end] - a, axis=1)
        else:
            ab_unit = ab / ab_norm
            proj = np.clip((path[start + 1:end] - a) @ ab_unit, 0.0, ab_norm)
            closest = a + np.outer(proj, ab_unit)
            dists = np.linalg.norm(path[start + 1:end] - closest, axis=1)
        idx = int(np.argmax(dists))
        if dists[idx] > epsilon:
            split = start + 1 + idx
            keep[split] = True
            stack.append((start, split))
            stack.append((split, end))

    return path[keep]


def _resample_by_arclength(path, n_points):
    """Downsamples a traced (K, dim) polyline to `n_points` evenly spaced
    (by world arc length) points, endpoints included exactly. A raw
    gradient-descent trace takes one point per fixed-size descent step,
    which is far denser than the timing QP needs -- every extra point is
    another free velocity/time-delta pair (see add_agent_timing_segments)
    -- so this keeps the QP a fixed, small size per segment regardless of
    trace resolution.
    """
    path = np.asarray(path)
    if len(path) <= n_points:
        return path

    diffs = np.diff(path, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cum_length = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_length = cum_length[-1]

    if total_length == 0.0:
        return path[[0, -1]]

    sample_distances = np.linspace(0.0, total_length, n_points)
    return np.stack([
        np.interp(sample_distances, cum_length, path[:, d])
        for d in range(path.shape[1])
    ], axis=1)


def _interpolate_on_spec(a, b, t, spec):
    """Rows of the per-block interpolation from `a` to `b` (an agent's ambient
    rows) at fractions `t` (n,): R linearly, Torus the short way and wrapped,
    SO3Quat by slerp (the nearer sign of `b`), SO3Mat linearly and projected
    back onto SO(3)."""
    t = np.asarray(t, dtype=float)[:, None]
    out, col = [], 0
    for block in spec:
        ca, cb = a[col:col + block.size], b[col:col + block.size]
        if block.type == BlockType.Torus:
            delta = (cb - ca + np.pi) % (2.0 * np.pi) - np.pi
            out.append((ca + t * delta + np.pi) % (2.0 * np.pi) - np.pi)
        elif block.type == BlockType.SO3Quat:
            qa, qb = ca / np.linalg.norm(ca), cb / np.linalg.norm(cb)
            if np.dot(qa, qb) < 0.0:
                qb = -qb
            angle = np.arccos(np.clip(np.dot(qa, qb), -1.0, 1.0))
            if angle < 1e-9:
                q = np.repeat(qa[None], len(t), axis=0)
            else:
                q = (np.sin((1.0 - t) * angle) * qa + np.sin(t * angle) * qb) / np.sin(angle)
            out.append(q / np.linalg.norm(q, axis=1, keepdims=True))
        elif block.type == BlockType.SO3Mat:
            mats = []
            for ti in t[:, 0]:
                u, _sv, vt = np.linalg.svd(((1.0 - ti) * ca + ti * cb).reshape(3, 3))
                r = u @ vt
                if np.linalg.det(r) < 0.0:
                    u[:, -1] *= -1.0
                    r = u @ vt
                mats.append(r.reshape(-1))
            out.append(np.asarray(mats))
        else:
            out.append(ca + t * (cb - ca))
        col += block.size
    return np.concatenate(out, axis=1)


def _edge_length(a, b, spec):
    """The distance from `a` to `b` (an agent's ambient rows) on its blocks'
    manifolds: R and wrapped Torus differences, and the rotation angle of
    SO3Quat and SO3Mat blocks, combined as a Euclidean norm."""
    parts, col = [], 0
    for block in spec:
        ca, cb = a[col:col + block.size], b[col:col + block.size]
        if block.type == BlockType.Torus:
            parts.append((cb - ca + np.pi) % (2.0 * np.pi) - np.pi)
        elif block.type == BlockType.SO3Quat:
            dot = abs(np.dot(ca, cb)) / (np.linalg.norm(ca) * np.linalg.norm(cb))
            parts.append([2.0 * np.arccos(np.clip(dot, -1.0, 1.0))])
        elif block.type == BlockType.SO3Mat:
            cos = (np.trace(ca.reshape(3, 3).T @ cb.reshape(3, 3)) - 1.0) / 2.0
            parts.append([np.arccos(np.clip(cos, -1.0, 1.0))])
        else:
            parts.append(cb - ca)
        col += block.size
    return float(np.linalg.norm(np.concatenate([np.ravel(p) for p in parts])))


def _subdivide(path, spacing, spec):
    """`path` (K, ambient) with every edge longer than `spacing` (on the
    blocks' manifolds, `_edge_length`) split into equal pieces no longer than
    it, the new points interpolated on each block's own manifold
    (`_interpolate_on_spec`)."""
    path = np.asarray(path, dtype=float)
    rows = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(_edge_length(a, b, spec) / spacing)))
        if n > 1:
            rows.extend(_interpolate_on_spec(a, b, np.arange(1, n) / n, spec))
        rows.append(b)
    return np.asarray(rows)


def _wrapped(d, torus):
    """`d` with its `torus` columns wrapped into [-pi, pi)."""
    d = np.array(d, dtype=float)
    d[..., torus] = (d[..., torus] + np.pi) % (2.0 * np.pi) - np.pi
    return d


def _remainder_from(path, q, torus):
    """(distance, rest): the distance from `q` to the polyline `path` (wrapped
    differences on `torus` columns), and the path from its point nearest `q`
    on, with that point replaced by `q`."""
    best, best_k = np.inf, 0
    for k in range(len(path) - 1):
        d, w = _wrapped(path[k + 1] - path[k], torus), _wrapped(q - path[k], torus)
        dd = float(d @ d)
        t = 0.0 if dd == 0.0 else min(1.0, max(0.0, float(w @ d) / dd))
        dist = float(np.linalg.norm(w - t * d))
        if dist < best:
            best, best_k = dist, k
    return best, np.concatenate([q[None], path[best_k + 1:]], axis=0)


def _torus_columns(spec) -> np.ndarray:
    """Boolean mask over an agent's ambient columns: True on Torus blocks."""
    return np.concatenate([np.full(b.size, b.type == BlockType.Torus) for b in spec]).astype(bool)


def _interpolate_trailing(lead, start, goal, torus=None):
    """`lead` (K, dim), a path over the leading `dim` columns from `start[:dim]`
    to `goal[:dim]`, with the trailing columns of `start`/`goal` interpolated
    linearly in `lead`'s arc length. Columns where the mask `torus` (over all
    of `start`'s columns) is True are angles: they turn the short way, and the
    path ends exactly at `goal`."""
    dim = lead.shape[1]
    if start.shape[0] == dim:
        return lead
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(lead, axis=0), axis=1))])
    alpha = cum / cum[-1] if cum[-1] > 0.0 else np.linspace(0.0, 1.0, len(lead))
    delta = goal[dim:] - start[dim:]
    angle = np.zeros_like(delta, dtype=bool) if torus is None else np.asarray(torus, dtype=bool)[dim:]
    delta[angle] = (delta[angle] + np.pi) % (2.0 * np.pi) - np.pi
    trailing = start[dim:] + alpha[:, None] * delta
    trailing[:, angle] = (trailing[:, angle] + np.pi) % (2.0 * np.pi) - np.pi
    trailing[0], trailing[-1] = start[dim:], goal[dim:]
    return np.concatenate([lead, trailing], axis=1)


@functools.cache
def _fast_ntfields_plan():
    """`fast_ntfields.plan`, or None (with a warning) if fast_ntfields is not
    installed."""
    try:
        from fast_ntfields import plan
    except ImportError as e:
        warnings.warn(f"fast_ntfields is not available ({e}); planning mppi segments with "
                      "ntfields.plan.mppi, one at a time", stacklevel=3)
        return None
    return plan


def _fast_mppi_batch(field):
    """`fast_ntfields.plan.mppi_batch` if it can plan on `field`, else None
    (with a warning)."""
    plan = _fast_ntfields_plan()
    if plan is None:
        return None
    if not plan.supports(field):
        warnings.warn(f"fast_ntfields cannot plan on this {type(field).__name__} (not loaded from a TD-NTFields "
                      "checkpoint); planning its mppi segments with ntfields.plan.mppi, one at a time",
                      stacklevel=3)
        return None
    return plan.mppi_batch


class TracedTimingMPC:

    def __init__(
            self,
            graph,
            splines,
            # Per-agent `AgentField`, or None for a straight segment: each
            # segment is planned by an `ntfields` planner
            # (`ntfields.plan.PLANNERS`; `mppi` on fast_ntfields when it is
            # installed, see the module docstring).
            fields: Sequence[AgentField | None],
            time_cost: float = 1.0,
            time_cost2: float = 0.0,
            # Default ON (1.0) -- see GraphOfConstraintsMPC's matching
            # acceleration_cost comment (goc_mpc.py) for why: GraphTimingMPC
            # is a trust-region Gauss-Newton/qpOASES solver, which converges
            # to a local optimum regardless of convexity, so the old
            # default-off/stability_cost-proxy workaround (needed only
            # because that non-convex residual could make IPOPT fail
            # outright) no longer applies or exists.
            acceleration_cost: float = 1.0,
            # energy_cost/arclength_cost: NOT supported by GraphTimingMPC's
            # current (trust-region SQP) implementation -- constructing it
            # with either nonzero throws. See GraphOfConstraintsMPC's
            # matching comment (goc_mpc.py).
            energy_cost: float = 0.0,
            arclength_cost: float = 0.0,
            # A bare float broadcasts to every block in splines[0]'s spec; a
            # list[float] must have exactly one entry per block, in spec
            # order. NOT supported by GraphTimingMPC's current (trust-region
            # SQP) implementation -- constructing it with an actual (> 0)
            # bound throws; the unbounded sentinel <= 0 (the default) is fine.
            max_vel: float | list[float] = -1.0,
            max_acc: float | list[float] = -1.0,
            max_jerk: float | list[float] = -1.0,
            # Primary mechanism for thinning each segment's traced polyline
            # before handing it to the timing QP: Ramer-Douglas-Peucker
            # simplification (see _rdp's doc comment) with epsilon set to
            # `rdp_tolerance` FRACTION of that segment's own straight-line
            # chord length (‖goal - start‖), not an absolute world-unit
            # distance -- keeps the tolerance scale-free across differently
            # -scaled scenarios and automatically tight on a segment that's
            # shrunk down toward its goal. 0.02 (2%) is an empirically
            # reasonable starting point, not a derived value -- tune lower
            # for more shape fidelity, higher for fewer points. None
            # disables simplification entirely, falling back to the old
            # flat-count `_resample_by_arclength(traced,
            # max_points_per_segment)` behavior.
            rdp_tolerance: float | None = 0.02,
            # Safety cap, not the primary mechanism: if RDP still returns
            # more than this many points (a genuinely convoluted segment),
            # arc-length-resample ITS output down to this count so QP size
            # stays bounded in the worst case. None disables the cap (use
            # RDP's output as-is). Also doubles as the flat point count
            # `_resample_by_arclength` uses when rdp_tolerance is None.
            max_points_per_segment: int | None = 8,
            *,
            # After RDP, every edge of a segment's polyline longer than this
            # (on the blocks' manifolds: wrapped angles, rotation angles) is
            # split into equal pieces no longer than it,
            # the new knots interpolated on each block's manifold, and
            # max_points_per_segment no longer caps the count. Long straight
            # edges are where a cubic through sparse knots bows away from the
            # path. None (the default) adds no knots.
            max_knot_spacing: float | None = None,
            # `None` uses each field's method's own default planner.
            planner: str | None = None,
            planner_kwargs: Mapping | None = None,
            # Per-agent `plan(start, goal) -> (K, dim)` path over the agent's
            # leading `dim` columns, from start[:dim] to goal[:dim], or None.
            # An agent's planner takes the place of its field. A planner with
            # a `plan_batch([(start, goal), ...]) -> [path, ...]` method gets
            # all of a solve's segments of its agent in one call.
            segment_planners: Sequence[Callable | None] | None = None,
            # How many of each agent's next segments a solve plans (through
            # its segment planner or field); the later ones are straight
            # segments between their waypoints. None plans them all.
            planned_segments: int | None = None,
            # Reuse planned segments across solves (see the module
            # docstring): an agent within this distance of its cached path
            # to its next node keeps that path. None plans every solve anew.
            path_reuse_tolerance: float | None = None,
            # How far a cached segment's endpoints may have moved and still
            # be reused.
            path_endpoint_tolerance: float = 1e-4,
            # "dense": the timing QP through the planned paths.
            # "prioritized": the prioritized schedule (see the module
            # docstring), with `collision_checker` (a goc-mpc
            # `CollisionChecker`, e.g. the waypoint oracle's
            # `VampCollisionChecker`) keeping the agents `clear_margin` apart
            # at every `check_dt`, each joint under `vmax`, and a motion's
            # start at least `min_dt` after its arm's previous arrival
            # unless right at it; each agent stays at every node it reaches
            # at least `min_hold` s (its dwell if longer), e.g. a control
            # step so the controller's completion check sees it there.
            schedule: str = "dense",
            collision_checker=None,
            vmax: float = 1.0,
            clear_margin: float = 0.01,
            check_dt: float = 0.02,
            min_dt: float = 0.02,
            min_hold: float = 0.0,
    ):
        if schedule not in ("dense", "prioritized"):
            raise ValueError(f"schedule must be 'dense' or 'prioritized', not {schedule!r}")
        if schedule == "prioritized" and (collision_checker is None or planned_segments is not None):
            raise ValueError("schedule='prioritized' needs a collision_checker and plans every segment "
                             "(planned_segments=None)")
        self.schedule = schedule
        self.collision_checker = collision_checker
        self.vmax, self.clear_margin, self.check_dt, self.min_dt = vmax, clear_margin, check_dt, min_dt
        self.min_hold = min_hold
        #: The last prioritized schedule (`goc_mpc.prioritized.Schedule`), and
        #: how far into it the solution is (s).
        self.last_schedule = None
        self._elapsed = 0.0
        self._v_now = None
        #: The controller's clock (`set_time`), and each node's arrival in the
        #: schedules so far, on that clock.
        self._now = 0.0
        self._arrivals = {}
        self._completed = {}
        #: Why the last `advance` re-solved instead (None: it didn't).
        self.last_advance_failure = None
        if len(fields) != graph.num_agents:
            raise ValueError(f"fields has {len(fields)} entries for {graph.num_agents} agents")
        self.segment_planners = [None] * graph.num_agents if segment_planners is None else list(segment_planners)
        if len(self.segment_planners) != graph.num_agents:
            raise ValueError(f"segment_planners has {len(self.segment_planners)} entries for {graph.num_agents} agents")
        self.graph = graph
        self._torus = [_torus_columns(spec) for spec in graph._robot_specs]
        self.fields = [None if p is not None else f for f, p in zip(fields, self.segment_planners)]
        self.planner = planner
        self.planner_kwargs = dict(planner_kwargs or {})
        #: Segments in the last `solve` whose planner did not reach its goal;
        #: their paths end with a jump to the goal.
        self.last_failed_segments = 0
        self.rdp_tolerance = rdp_tolerance
        self.max_points_per_segment = max_points_per_segment
        if max_knot_spacing is not None and not max_knot_spacing > 0.0:
            raise ValueError(f"max_knot_spacing must be > 0 or None, got {max_knot_spacing}")
        self.max_knot_spacing = max_knot_spacing
        if planned_segments is not None and planned_segments < 0:
            raise ValueError(f"planned_segments must be >= 0 or None, got {planned_segments}")
        self.planned_segments = planned_segments
        self.path_reuse_tolerance = path_reuse_tolerance
        self.path_endpoint_tolerance = path_endpoint_tolerance
        # (agent, goal node) -> (start node or None, start row, goal row, path).
        self._path_cache = {}
        #: Cross-agent precedence rows added to every solve, on its dense
        #: knots: (agent_i, depth_i, agent_j, depth_j), agent i's knot at
        #: depth_i (0: its first knot after the current state) no later than
        #: agent j's at depth_j. For coordinating agents in time.
        self.extra_interactions = []
        #: Segments the last `solve` planned and reused from the cache.
        self.last_planned_segments = 0
        self.last_reused_segments = 0

        cost_args = (time_cost, time_cost2, acceleration_cost, energy_cost,
                     arclength_cost, max_vel, max_acc, max_jerk)

        # Own internal spline copy -- fill_cubic_splines is never called on
        # this; it's only used inside solve_dense() for ambient_dim()/
        # tangent_dim() and the cost functors. The caller's real output
        # splines are whatever is passed to this class's own
        # fill_cubic_splines(splines, x0, v0), delegated straight to
        # self._timing below.
        self._timing = GraphTimingMPC(graph, list(splines), *cost_args)
        self._build_fast_planners()

    def _build_fast_planners(self):
        """Builds, before any solve, every fast_ntfields MPPI planner a solve
        can use: fast_ntfields keeps one per power-of-two batch size, so one
        per power of two up to every segment the field's agents can have (one
        per graph node each), each built by planning that many segments from
        the field's center to itself."""
        import torch

        agents_per_field = {}
        for spec in self.fields:
            if spec is None:
                continue
            planner = self.planner or getattr(getattr(spec.field, "method", None), "default_planner", "mppi")
            if planner == "mppi":
                agents_per_field.setdefault(id(spec.field), [spec.field, 0])[1] += 1
        for field, n_agents in agents_per_field.values():
            fast = _fast_mppi_batch(field)
            if fast is None:
                continue
            bounds = field.problem.env.bounds.detach().to(device=field.device, dtype=torch.float32)
            center = bounds.mean(dim=1)
            n_max = max(1, n_agents * self.graph.structure.num_nodes)
            n = 1
            while True:
                fast(field, center.expand(n, -1), center.expand(n, -1), **self.planner_kwargs)
                if n >= n_max:
                    break
                n *= 2

    def plan_segment(self, agent, start, goal):
        """`start` -> `goal` (this agent's full rows) through its `AgentField`
        (see `plan_segments`)."""
        return self.plan_segments([(agent, start, goal)])[0]

    def plan_segments(self, segments):
        """Each `(agent, start, goal)` of `segments` (the agent's full rows)
        planned through that agent's `AgentField`: the leading columns in
        field coordinates by the `ntfields` planner, mapped back, endpoints
        exact, trailing columns interpolated. Segments on the same field are
        planned together. An agent with a segment planner gets its path
        instead; an agent with neither gets the straight segment."""
        segments = [(agent, np.asarray(start, dtype=float), np.asarray(goal, dtype=float))
                    for agent, start, goal in segments]
        # Indices into `segments` whose planner reported no path (a segment
        # planner's `last_failed` flags).
        self._failed_segments = set()
        traced = [None] * len(segments)
        groups = {}
        by_planner = {}
        for k, (agent, start, goal) in enumerate(segments):
            if self.segment_planners[agent] is not None:
                by_planner.setdefault(agent, []).append(k)
                continue
            spec = self.fields[agent]
            if spec is None:
                traced[k] = np.stack([start, goal])
                continue
            planner = self.planner or getattr(getattr(spec.field, "method", None), "default_planner", "mppi")
            groups.setdefault((id(spec.field), planner), []).append(k)
        for agent, ks in by_planner.items():
            plan = self.segment_planners[agent]
            pairs = [(segments[k][1], segments[k][2]) for k in ks]
            if hasattr(plan, "plan_batch"):
                leads = plan.plan_batch(pairs)
            else:
                leads = [plan(start, goal) for start, goal in pairs]
            failed = list(getattr(plan, "last_failed", None) or [False] * len(ks))
            for k, bad in zip(ks, failed):
                if bad:
                    self._failed_segments.add(k)
                    self.last_failed_segments += 1
            for k, lead in zip(ks, leads):
                _agent, start, goal = segments[k]
                lead = np.array(lead, dtype=float)
                dim = lead.shape[1]
                lead[0], lead[-1] = start[:dim], goal[:dim]
                traced[k] = _interpolate_trailing(lead, start, goal, self._torus[agent])
        if not groups:
            return traced

        import torch
        from ntfields.plan import PLANNERS

        for (_, planner), ks in groups.items():
            specs = [self.fields[segments[k][0]] for k in ks]
            field = specs[0].field

            def to_field(spec, q):
                offset = np.asarray(spec.offset, dtype=float)
                return (q[:offset.shape[0]] - offset) / float(spec.scale)

            starts = torch.as_tensor(np.stack([to_field(sp, segments[k][1]) for sp, k in zip(specs, ks)]),
                                     dtype=torch.float32, device=field.device)
            goals = torch.as_tensor(np.stack([to_field(sp, segments[k][2]) for sp, k in zip(specs, ks)]),
                                    dtype=torch.float32, device=field.device)
            fast = _fast_mppi_batch(field) if planner == "mppi" else None
            if fast is not None:
                results = fast(field, starts, goals, **self.planner_kwargs)
            else:
                results = [PLANNERS[planner](field, s, g, **self.planner_kwargs) for s, g in zip(starts, goals)]
            for k, spec, result in zip(ks, specs, results):
                traced[k] = self._map_back(spec, segments[k][1], segments[k][2], result,
                                           self._torus[segments[k][0]])
        return traced

    def _map_back(self, spec, start, goal, result, torus):
        offset = np.asarray(spec.offset, dtype=float)
        dim = offset.shape[0]
        lead = result.path.detach().cpu().numpy().astype(float) * float(spec.scale) + offset
        lead[0] = start[:dim]
        if result.success:
            lead[-1] = goal[:dim]
        else:
            self.last_failed_segments += 1
            lead = np.concatenate([lead, goal[None, :dim]], axis=0)
        return _interpolate_trailing(lead, start, goal, torus)

    @staticmethod
    def _agent_segments(x0_i, coarse_wps_i):
        """The (start, goal) pairs along an agent's coarse path: its current
        position `x0_i`, then each real graph-node waypoint in order."""
        positions = [x0_i] + list(coarse_wps_i)
        return [(positions[k], positions[k + 1]) for k in range(len(positions) - 1)]

    def _agent_dense_wps_and_ids(self, agent, coarse_node_ids, segments, traced_segments, planned=None):
        """Concatenates an agent's traced segments (`segments`' (start, goal)
        pairs, see `_agent_segments`, as planned by `plan_segments`) into one
        dense (K, dim) waypoint matrix plus a parallel length-K list of real
        graph-node ids (-1 for a synthetic traced interior point). The
        agent's current position itself is never included in the returned
        arrays, matching build_dense_graph_timing_problem's wps_i convention
        (x0/v0 are solve_dense()'s own separate boundary-condition
        arguments). Only the first `planned` segments (None: all) were
        planned; `max_knot_spacing` splits only theirs, the rest being straight.
        """
        if len(coarse_node_ids) == 0:
            return np.zeros((0, self.graph.robot_ambient_dim(agent))), []

        node_ids = [None] + list(coarse_node_ids)
        dense_positions = []
        dense_ids = []
        for k, (start, goal) in enumerate(segments):
            goal_node_id = node_ids[k + 1]

            traced = np.asarray(traced_segments[k])
            traced = _trim_trailing_duplicates(traced)
            if self.rdp_tolerance is not None:
                chord = np.linalg.norm(np.asarray(goal) - np.asarray(start))
                traced = _rdp(traced, self.rdp_tolerance * chord)
                if (self.max_knot_spacing is None and self.max_points_per_segment is not None
                        and len(traced) > self.max_points_per_segment):
                    traced = _resample_by_arclength(traced, self.max_points_per_segment)
            elif self.max_knot_spacing is None and self.max_points_per_segment is not None:
                traced = _resample_by_arclength(traced, self.max_points_per_segment)
            if self.max_knot_spacing is not None and (planned is None or k < planned):
                traced = _subdivide(traced, self.max_knot_spacing, self.graph._robot_specs[agent])
            # traced[0] == start (already accounted for -- either dropped
            # here for k==0 since x0_i isn't part of the dense array, or
            # already appended as the previous segment's goal); keep
            # everything after it. A zero-length segment (start == goal,
            # e.g. the agent is already sitting exactly at this node's
            # target) collapses the plan to a single point == goal --
            # keep that one point rather than dropping it, since there's
            # nothing to drop it as a duplicate "start" of.
            interior = traced[1:] if len(traced) > 1 else traced
            for point in interior[:-1]:
                dense_positions.append(np.asarray(point))
                dense_ids.append(-1)
            dense_positions.append(np.asarray(interior[-1]))  # == goal, exact
            dense_ids.append(-1 if goal_node_id is None else int(goal_node_id))

        return np.asarray(dense_positions), dense_ids

    def solve(self, x0, v0, remaining_vertices, waypoints, var_assignments, t_by_node=None):
        if t_by_node is None:
            t_by_node = np.array([])
        self.last_failed_segments = 0

        # Resolves ordering + cross-agent LESS_THAN/EQUAL interactions --
        # the same call GraphTimingMPC.solve makes internally -- directly,
        # instead of running a full separate coarse GraphTimingMPC.solve()
        # first (this class's original design; see module docstring).
        _parents, agent_nodes, agent_interactions = self.graph.get_agent_paths(
            remaining_vertices, var_assignments, t_by_node)
        interactions = list(agent_interactions)

        agent_segments = []
        agent_offsets = self.graph.agent_col_offsets
        self.last_planned_segments = self.last_reused_segments = 0
        for i in range(self.graph.num_agents):
            lo, hi = agent_offsets[i], agent_offsets[i + 1]
            x0_i = np.asarray(x0[lo:hi])
            node_ids_i = agent_nodes[i]
            # get_agent_paths resolves WHICH real nodes/order, not their
            # positions -- look those up from `waypoints` ourselves, the
            # same indexing build_graph_timing_problem's wps_i uses.
            if len(node_ids_i) == 0:
                wps_i = np.zeros((0, hi - lo))
            else:
                wps_i = np.asarray([
                    waypoints[node, lo:hi]
                    for node in node_ids_i
                ])
            agent_segments.append(self._agent_segments(x0_i, wps_i) if len(node_ids_i) else [])

        # The first `planned_segments` of each agent's segments are planned
        # (or taken from the cache); the rest stay straight between their
        # waypoints, unless cached.
        traced = []
        to_plan = []
        #: Per segment of the last solve: agent, goal node, its source
        #: ("planned", "reused", "straight" or "failed") and its path.
        self.last_traced = []
        sources = []
        for i, segments in enumerate(agent_segments):
            n_planned = len(segments) if self.planned_segments is None else min(len(segments), self.planned_segments)
            for k, (start, goal) in enumerate(segments):
                start_node = None if k == 0 else int(agent_nodes[i][k - 1])
                cached = self._cached_segment(i, start_node, int(agent_nodes[i][k]), start, goal)
                if cached is not None:
                    self.last_reused_segments += 1
                    traced.append(cached)
                    sources.append((i, int(agent_nodes[i][k]), "reused"))
                elif k < n_planned:
                    to_plan.append((len(traced), i, start_node, int(agent_nodes[i][k]), start, goal))
                    traced.append(None)
                    sources.append((i, int(agent_nodes[i][k]), "planned"))
                else:
                    traced.append(np.stack([np.asarray(start, dtype=float), np.asarray(goal, dtype=float)]))
                    sources.append((i, int(agent_nodes[i][k]), "straight"))
        planned = self.plan_segments([(i, start, goal) for _, i, _, _, start, goal in to_plan])
        self.last_planned_segments = len(to_plan)
        #: (agent, goal node) of the last solve's segments planned without reaching a path.
        self.last_failed_arcs = []
        for k, ((at, i, start_node, goal_node, start, goal), path) in enumerate(zip(to_plan, planned)):
            traced[at] = path
            if k in self._failed_segments:
                self.last_failed_arcs.append((i, goal_node))
                sources[at] = (i, goal_node, "failed")
                continue  # never cache a failed plan
            if self.path_reuse_tolerance is not None:
                self._path_cache[(i, goal_node)] = (start_node, np.array(start, dtype=float),
                                                    np.array(goal, dtype=float), np.asarray(path, dtype=float))
        self.last_traced = [dict(agent=i, goal_node=g, source=src, path=np.asarray(p, dtype=float))
                            for (i, g, src), p in zip(sources, traced)]
        if self.schedule == "prioritized":
            self._traced_by_agent = []
            rest = list(traced)
            for i, segments in enumerate(agent_segments):
                mine, rest = rest[:len(segments)], rest[len(segments):]
                failed = {g for a, g in self.last_failed_arcs if a == i}
                self._traced_by_agent.append([None if int(agent_nodes[i][k]) in failed else np.asarray(p, dtype=float)
                                              for k, p in enumerate(mine)])
        agent_dense_wps = []
        agent_dense_node_ids = []
        for i, segments in enumerate(agent_segments):
            traced_i, traced = traced[:len(segments)], traced[len(segments):]
            n_planned = len(segments) if self.planned_segments is None else min(len(segments), self.planned_segments)
            dense_wps, dense_ids = self._agent_dense_wps_and_ids(i, agent_nodes[i], segments, traced_i,
                                                                 planned=n_planned)
            agent_dense_wps.append(dense_wps)
            agent_dense_node_ids.append(dense_ids)

        # agent_interactions' depths are indices into agent_nodes (real
        # nodes only) -- reindex them onto the now-denser
        # agent_dense_node_ids, or a cross-agent LESS_THAN/EQUAL constraint
        # would sum too few segments and under-constrain the refined
        # timing (see GraphOfConstraints.reindex_agent_interactions).
        agent_interactions = GraphOfConstraints.reindex_agent_interactions(
            agent_interactions, agent_dense_node_ids)
        if self.schedule == "prioritized":
            return self._solve_prioritized(x0, agent_nodes, agent_segments, var_assignments, t_by_node,
                                           interactions)
        if self.extra_interactions:
            from ._ext.goc_mpc import AgentInteraction

            agent_interactions = list(agent_interactions) + [
                AgentInteraction(i, di, j, dj, -1, -1, AgentInteraction.Type.LESS_THAN)
                for i, di, j, dj in self.extra_interactions]

        # var_assignments is forwarded (not just used above for
        # get_agent_paths) so fill_cubic_splines' per-node knot mask can
        # resolve var_agent_q(...) constraints -- otherwise a real node
        # pinned only by an assignable-agent constraint looks unconstrained
        # and the spline wrongly bridges past it.
        success = self._timing.solve_dense(
            x0, v0, agent_dense_wps, agent_dense_node_ids, agent_interactions,
            var_assignments)
        return success

    def _solve_prioritized(self, x0, agent_nodes, agent_segments, var_assignments, t_by_node, interactions):
        from ._ext.goc_mpc import AgentInteraction
        from .prioritized import prioritize

        graph = self.graph
        offsets = graph.agent_col_offsets
        owned = {int(v) for nodes in agent_nodes for v in nodes}
        min_tau = dict(graph.edge_min_tau_map)

        def separation(u, v):
            return graph.get_node_dwell(u) + float(min_tau.get((u, v), 0.0))

        # Orderings: the graph's edges (out of every node, done or not) and the
        # cross-agent ones get_agent_paths resolved (conditional ones too).
        into = {}
        for u in range(graph.structure.num_nodes):
            for edge in graph.structure.neighbors(u):
                if edge.label is True and edge.to in owned:
                    into.setdefault(edge.to, []).append((u, separation(u, edge.to)))
        # Agents meeting at a shared node, and equal-time interactions, arrive together.
        together = {}
        for a, nodes in enumerate(agent_nodes):
            for v in nodes:
                together.setdefault(int(v), set()).add((a, int(v)))
        groups = [g for g in together.values() if len(g) > 1]
        for it in interactions:
            if it.node_u < 0 or it.node_v < 0:
                continue
            if it.type == AgentInteraction.Type.EQUAL and it.agent_i != it.agent_j:
                groups.append({(it.agent_i, int(it.node_u)), (it.agent_j, int(it.node_v))})
            elif it.type == AgentInteraction.Type.LESS_THAN and int(it.node_v) in owned:
                into.setdefault(int(it.node_v), []).append((int(it.node_u), separation(it.node_u, it.node_v)))
        rank = {int(v): k for nodes in agent_nodes for k, v in enumerate(nodes)}
        t_by_node = np.asarray(t_by_node, dtype=float)
        arrival = ({v: float(t_by_node[v]) for v in owned} if len(t_by_node) > max(owned, default=-1)
                   else {v: float(k) for v, k in rank.items()})
        done = {}
        for us in into.values():
            for u, _sep in us:
                if u not in owned:
                    when = (self._completed[u] if u in self._completed
                            else self._arrivals[u] - self._now if u in self._arrivals else None)
                    if when is not None:
                        done[u] = float(when)
        x0s = [np.asarray(x0[offsets[i]:offsets[i + 1]], dtype=float) for i in range(graph.num_agents)]
        schedule = prioritize(
            x0s, [[int(v) for v in nodes] for nodes in agent_nodes],
            [[np.asarray(goal, dtype=float) for _start, goal in segments] for segments in agent_segments],
            self._traced_by_agent, self.segment_planners, graph=graph, checker=self.collision_checker,
            arrival=arrival, into=into, dwell={v: graph.get_node_dwell(v) for v in owned}, vmax=self.vmax,
            together=groups, done=done, clear_margin=self.clear_margin, check_dt=self.check_dt,
            min_dt=self.min_dt, min_hold=self.min_hold)
        self.last_schedule = schedule
        if schedule.blocked is not None:
            print(f"TracedTimingMPC: no prioritized schedule: {schedule.blocked}")
            return False
        self._arrivals.update({v: self._now + end for _a, v, _start, end, _kind in schedule.motions})
        self._elapsed = 0.0
        self._var_assignments = var_assignments
        self._store_schedule()
        return True

    def _store_schedule(self):
        """Stores the kept schedule from `_elapsed` on as the solution."""
        from .prioritized import velocity_at

        wps, vs, deltas, ids, v_now = [], [], [], [], []
        for i, knots in enumerate(self.last_schedule.knots):
            ahead = [k for k in knots[1:] if k.t > self._elapsed + 1e-9]
            dim = self.graph.robot_ambient_dim(i)
            v_now.append(velocity_at(knots, self._elapsed))
            if not ahead:
                wps.append(np.zeros((0, dim)))
                vs.append(np.zeros((0, dim)))
                deltas.append(np.zeros(0))
                ids.append([])
                continue
            wps.append(np.stack([k.q for k in ahead]))
            vs.append(np.stack([k.v for k in ahead[:-1]]) if len(ahead) > 1 else np.zeros((0, dim)))
            deltas.append(np.diff(np.array([self._elapsed] + [k.t for k in ahead])))
            ids.append([k.node for k in ahead])
        self._v_now = np.concatenate(v_now)
        self._timing.set_dense_solution(wps, vs, deltas, ids, self._var_assignments)

    def set_time(self, t, completed=None):
        """The controller's clock now (s), and `completed`: {completed node:
        when it completed, s before now (<= 0)}, which the orderings out of it
        count from (else its arrival in an earlier schedule, else now)."""
        self._now = float(t)
        self._completed = dict(completed or {})

    @property
    def keeps_plan(self):
        return self.schedule == "prioritized"

    def advance(self, elapsed, remaining_vertices):
        """Continues the kept schedule `elapsed` s on; False (re-solve) if
        there is none, or a remaining node it reaches has been passed."""
        self.last_advance_failure = None
        if self.last_schedule is None or self.last_schedule.blocked is not None:
            self.last_advance_failure = "no schedule"
            return False
        self._elapsed += elapsed
        scheduled = {k.node for knots in self.last_schedule.knots for k in knots if k.node >= 0}
        ahead = {k.node for knots in self.last_schedule.knots for k in knots if k.node >= 0 and k.t > self._elapsed}
        passed = [int(v) for v in remaining_vertices if int(v) in scheduled and int(v) not in ahead]
        if passed:
            self.last_advance_failure = f"node {passed[0]} reached but not completed"
            return False
        self._store_schedule()
        return True

    def _cached_segment(self, agent, start_node, goal_node, start, goal):
        """The cached path for this segment, if it still applies (see the
        module docstring), else None."""
        if self.path_reuse_tolerance is None:
            return None
        entry = self._path_cache.get((agent, goal_node))
        if entry is None:
            return None
        cached_start_node, cached_start, cached_goal, path = entry
        spec = self.graph._robot_specs[agent]
        if _edge_length(cached_goal, np.asarray(goal, dtype=float), spec) > self.path_endpoint_tolerance:
            return None
        if start_node is not None:
            if (cached_start_node != start_node
                    or _edge_length(cached_start, np.asarray(start, dtype=float), spec) > self.path_endpoint_tolerance):
                return None
            return path
        distance, rest = _remainder_from(path, np.asarray(start, dtype=float), self._torus[agent])
        return rest if distance <= self.path_reuse_tolerance else None

    def clear_path_cache(self):
        self._path_cache.clear()

    def seed_path_cache(self, traced):
        """Fills the path cache from `traced` (a solve's `last_traced`, in
        order): a later solve between the same endpoints reuses these paths."""
        previous = {}
        for t in traced:
            path = np.asarray(t["path"], dtype=float)
            agent, goal = int(t["agent"]), int(t["goal_node"])
            self._path_cache[(agent, goal)] = (previous.get(agent), path[0].copy(), path[-1].copy(), path)
            previous[agent] = goal

    # GraphTimingMPC-compatible duck-typed surface -- delegates straight to
    # self._timing, which holds both solve() and solve_dense()'s state.

    def get_agent_spline_length(self, agent):
        return self._timing.get_agent_spline_length(agent)

    def get_agent_spline_nodes(self, agent):
        return self._timing.get_agent_spline_nodes(agent)

    def set_progressed_time(self, delta, tau_cutoff):
        return self._timing.set_progressed_time(delta, tau_cutoff)

    def fill_cubic_splines(self, splines, x0, v0):
        if self.schedule == "prioritized" and self._v_now is not None:
            v0 = self._v_now  # the schedule's own velocity now (at rest after a solve)
        return self._timing.fill_cubic_splines(splines, x0, v0)

    def get_next_taus(self):
        return self._timing.get_next_taus()

    def get_next_nodes(self):
        return self._timing.get_next_nodes()

    def view_wps_list(self):
        return self._timing.view_wps_list()

    def view_vs_list(self):
        return self._timing.view_vs_list()

    def view_time_deltas_list(self):
        return self._timing.view_time_deltas_list()

    def view_agent_dwells_list(self):
        return self._timing.view_agent_dwells_list()

    def view_agent_nodes_list(self):
        return self._timing.view_agent_nodes_list()

    def view_agent_spline_length_map(self):
        return self._timing.view_agent_spline_length_map()

    def get_last_solve_time(self):
        return self._timing.get_last_solve_time()

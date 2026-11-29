import dataclasses
import logging
import pickle
import time
import numpy as np

from goc_mpc.graphs import Graph

# Configure verbosity via logging.getLogger("goc_mpc").setLevel(...).
logger = logging.getLogger(__name__)

from ._ext.configuration_spline import CubicConfigurationSpline, Block, BlockType
from ._ext.goc_mpc import (
    GraphOfConstraints,
    WaypointSolver,
    WaypointObjective,
    GraphWaypointMPC,
    MILPWaypointMPC,
    GCSWaypointMPC as _GCSWaypointMPC,
    SCIPWaypointMPC as _SCIPWaypointMPC,
    VRPWaypointMPC as _VRPWaypointMPC,
    LocalNLPSolver,
    InitializationOracle,
    InitializationRequest,
    AssignmentGuess,
    CandidateSet,
    RouteBackend,
    RouteSolverOptions,
    RouteSolution,
    solve_routes,
    VariableCoupling,
    detect_variable_couplings,
    InitialGuess,
    PropagationOracle,
    CollisionChecker,
    CollisionScene,
    CollisionResult,
    VampCollisionChecker,
    IkRequest,
    IkSolver,
    UrDhParameters,
    UrArm,
    UrAnalyticIK,
    PandaArm,
    PandaAnalyticIK,
    ArcTravelTimeModel,
    SubtourElimination,
    GraphTimingMPC,
    GraphShortPathMPC,
    ObstacleSet,
)

from .fields import field_solver_kwargs


class GCSWaypointMPC(_GCSWaypointMPC):
    """The C++ `GCSWaypointMPC`, also taking `fields=`: one `fields.AgentField`
    (or None, for the L2 distance) per agent, whose travel times price each
    agent's arcs under a travel-time objective (`kMinMaxTravelTime`, the
    default with `fields=`, or `kAvgTravelTime`). Pass the other constructor
    arguments by keyword when using `fields=`."""

    def __init__(self, graph, splines, *args, fields=None, **kwargs):
        if fields is not None:
            if args:
                raise TypeError("pass GCSWaypointMPC's other arguments by keyword with fields=")
            kwargs = field_solver_kwargs(graph, fields, kwargs)
        super().__init__(graph, splines, *args, **kwargs)
        # The C++ solver holds the models; this keeps their Python halves alive.
        self.travel_time_models = kwargs.get("travel_time_models")


class SCIPWaypointMPC(_SCIPWaypointMPC):
    """The C++ `SCIPWaypointMPC`, also taking `fields=` -- see
    `GCSWaypointMPC`."""

    def __init__(self, graph, splines, *args, fields=None, **kwargs):
        if fields is not None:
            if args:
                raise TypeError("pass SCIPWaypointMPC's other arguments by keyword with fields=")
            kwargs = field_solver_kwargs(graph, fields, kwargs)
        super().__init__(graph, splines, *args, **kwargs)
        self.travel_time_models = kwargs.get("travel_time_models")
        # Likewise for a Python-subclassed InitializationOracle.
        self._initialization_oracle_ref = kwargs.get("initialization_oracle")


class VRPWaypointMPC(_VRPWaypointMPC):
    """The C++ `VRPWaypointMPC`, also taking `fields=` -- see
    `GCSWaypointMPC`."""

    def __init__(self, graph, splines, *args, fields=None, **kwargs):
        if fields is not None:
            if args:
                raise TypeError("pass VRPWaypointMPC's other arguments by keyword with fields=")
            kwargs = field_solver_kwargs(graph, fields, kwargs)
        super().__init__(graph, splines, *args, **kwargs)
        self.travel_time_models = kwargs.get("travel_time_models")
        self._initialization_oracle_ref = kwargs.get("initialization_oracle")


def _quat_block_slice(spec):
    """Ambient (offset, size) of `spec`'s first Block.SO3Quat block, relative
    to that agent's OWN ambient slice -- or None if it has none. Mirrors
    default_fk.py's _default_kind (same has_quat-over-Block-list check),
    used here so step()'s teleport branch renormalizes whichever slice is
    actually a quaternion for THIS agent instead of a hardcoded [3:7]."""
    offset = 0
    for block in spec:
        if block.type == BlockType.SO3Quat:
            return offset, block.size
        offset += block.size
    return None


def agent_link_names(graph, agent_id: int) -> list[str]:
    """`[""]` (this agent's own body/base pose) plus every link name with a
    registered FK for this agent (`graph.robot_fk_registry`), in insertion
    order -- e.g. `["", "left_hand"]` for a G1 with an active arm whose body
    AND hand both have a registered `fk_fn`.

    `""` is the convention this function (and `agent_workspace_tracks`,
    below) uses for "the agent's own body pose": `link_pose`'s built-in
    `RobotKind` row-slicing fallback (no `fk_fn` registered) is correct for
    it whenever the agent's ENTIRE row already is a meaningful Cartesian
    pose -- a plain mobile base (`kPosYaw`/`kPointMass`), or a single-EE arm
    agent like a UR5e (`kPosQuat`, whose whole row IS the EE pose). An agent
    whose row mixes a planar base with something else (a G1 + active arm,
    whose leading 3 columns are `(x, y, yaw)`, not any single Cartesian
    point) needs `""` registered explicitly via `set_robot_fk`, same as any
    other link.
    """
    return [""] + [link for (ag, link) in graph.robot_fk_registry if ag == agent_id and link != ""]


def agent_workspace_tracks(graph, rows: np.ndarray, agent_id: int,
                            link_names: list[str] | None = None) -> dict:
    """One `(n, workspace_dim)` Cartesian track per link name (default:
    `agent_link_names(graph, agent_id)`) for one agent, resolved from a row
    array -- e.g. `WaypointMPC.view_waypoints()` (`(n, graph.total_dim)`,
    agent columns THEN object columns) or one MPC cycle's own short-horizon
    route (`xi_h`, `(n, graph.agent_col_offsets[-1])` -- agent columns ONLY:
    `GraphOfConstraintsMPC.step`'s own returned horizon carries no object
    state even when its INPUT `x` does) -- via `graph.link_pose(agent_id,
    row, link_name)` per row, per link. Lets a caller that only has a flat
    state/waypoint row recover the actual workspace point(s) that row maps
    to for one agent -- e.g. both a G1's body AND hand position, not just
    whatever its leading columns happen to be.

    `link_pose` itself hard-requires an exactly-`total_dim` row (`DRAKE_
    DEMAND`, not relaxed here -- every OTHER caller, e.g.
    `GraphOfConstraintsMPC`'s own hold tracking, always has and wants that
    strict full-state check kept, and it's what catches a caller that
    forgot to include object columns immediately instead of silently
    reading zeros for them). So `rows` narrower than `total_dim` (exactly
    `graph.agent_col_offsets[-1]` wide -- agent-only) are zero-padded to
    `total_dim` HERE, at this one caller that legitimately has them, before
    each `link_pose` call -- harmless, since `link_pose` only ever reads
    THIS agent's own column slice (never the object columns) once it's
    resolved which `fk_fn`/dispatch to use. Any other width raises.
    """
    agent_width = graph.agent_col_offsets[-1]
    if rows.shape[1] == graph.total_dim:
        full_rows = rows
    elif rows.shape[1] == agent_width:
        full_rows = np.zeros((len(rows), graph.total_dim), dtype=rows.dtype)
        full_rows[:, :agent_width] = rows
    else:
        raise ValueError(
            f"agent_workspace_tracks: rows.shape[1] ({rows.shape[1]}) is neither "
            f"graph.total_dim ({graph.total_dim}) nor graph.agent_col_offsets[-1] "
            f"({agent_width}) -- pass agent-only or full-width rows.")
    if link_names is None:
        link_names = agent_link_names(graph, agent_id)
    tracks = {name: np.empty((len(rows), graph.workspace_dim)) for name in link_names}
    for i, row in enumerate(full_rows):
        for name in link_names:
            position, _rotation = graph.link_pose(agent_id, row, name)
            tracks[name][i] = position
    return tracks


@dataclasses.dataclass
class ReplanPolicy:
    """Which layers `GraphOfConstraintsMPC.step` re-solves, by how far the
    state has moved from the current plan's prediction: each agent from its
    spline at this time, each resting object from where it last came to rest
    (objects being carried are checked by their holds). Below the small
    deviations, the waypoints and routing are kept (tier 0); from them, the
    oracle re-solves the configurations under the kept routing (tier 1);
    from the large ones, or after a backtrack, or when the kept routing no
    longer applies, the routing re-solves too (tier 2). The timing re-solves
    every cycle."""

    #: Agent deviation (ambient units, wrapped on Torus blocks).
    small_deviation: float = 0.05
    large_deviation: float = 0.5
    #: Resting object deviation (workspace units).
    small_object_deviation: float = 0.02
    large_object_deviation: float = 0.1


class GraphOfConstraintsMPC():

    def __init__(
            self,
            graph: GraphOfConstraints,
            # waypoint mpc hyperparameters
            waypoint_solver: WaypointSolver = WaypointSolver.kGurobi,
            waypoint_objective: WaypointObjective = WaypointObjective.kMinMaxL1,
            waypoint_enforce_rigidity: bool = False,
            # pass an already-constructed GraphWaypointMPC (e.g. a
            # VRPWaypointMPC) to use it directly; waypoint_solver/waypoint_objective/
            # waypoint_enforce_rigidity are then ignored, since the
            # instance is already configured. Leave unset (default) to keep
            # auto-building a MILPWaypointMPC from those args, as before.
            waypoint_mpc: GraphWaypointMPC | None = None,
            # pass an already-constructed timing solver (e.g. a
            # TracedTimingMPC, duck-typed to GraphTimingMPC's public
            # surface rather than a real C++ subclass -- see
            # goc_mpc.traced_timing_mpc) to use it directly; time_cost/...
            # below are then ignored, since the instance is already
            # configured. Leave unset (default) to keep auto-building a
            # GraphTimingMPC from those args, as before.
            timing_mpc=None,
            # timing mpc hyperparameters
            time_cost: float = 1.0,
            time_cost2: float = 0.0,
            # Default ON (1.0): GraphTimingMPC is a trust-region Gauss-
            # Newton/qpOASES solver (graph_timing_mpc.hpp), not the earlier
            # Drake/IPOPT implementation this default used to be tuned
            # around -- that implementation needed acceleration_cost OFF by
            # default (and a separate "stability_cost" convex proxy ON
            # instead) specifically because its non-convex coast-corrected
            # residual could make IPOPT fail outright. The trust-region
            # solver converges to a local optimum regardless of convexity
            # (see graph_timing_mpc.hpp's own doc comment), so that
            # workaround -- and the stability_cost parameter itself -- no
            # longer exists; acceleration_cost is just the real min-
            # acceleration cost, on by default.
            acceleration_cost: float = 1.0,
            # energy_cost/arclength_cost: NOT supported by GraphTimingMPC's
            # current (trust-region SQP) implementation -- constructing it
            # with either nonzero throws. arclength_cost in particular
            # contains terms bilinear in (tau, velocity) before being
            # normed (see the per-quadrature-point sqrt(...) in
            # CubicConfigurationSpline::compute_arclength_cost), and was a
            # real contributor to both Ipopt IterationLimit failures AND
            # severe per-cycle slowdowns under the old implementation.
            energy_cost: float = 0.0,
            arclength_cost: float = 0.0,
            phi_tolerance: float = 0.03,
            # Currently defunct
            max_vel: float | list[float] = -1.0,
            max_acc: float | list[float] = -1.0,
            max_jerk: float | list[float] = -1.0,
            # short path mpc hyperparameters
            short_path_length: int = 10,
            short_path_time_per_step: float = 0.05,
            # Static (per-episode) obstacle geometry consumed by the short
            # path MPC (sphere/box obstacles, point clouds, per-agent SDF
            # grids -- see ObstacleSet's own doc comment, obstacle_set.hpp).
            # Pass an ObstacleSet you've already registered geometry on, or
            # leave unset for an empty one.
            # GraphShortPathMPC stores it BY POINTER, not by copy, so
            # further mutation of the SAME object after construction remains
            # visible to every future solve() -- see `self.obstacles` below,
            # which is what keeps it alive.
            obstacles: ObstacleSet | None = None,
            # Remaining short path mpc hyperparameters mirror
            # GraphShortPathMPC's own constructor 1:1, same defaults -- see
            # its doc comment (graph_short_path_mpc.hpp) for the full
            # rationale behind each. agent_radii: one entry per agent,
            # default EMPTY meaning every agent has radius 0 (point agents
            # that still must not occupy the same position at the same
            # step); a pair's combined inter-agent avoidance radius is the
            # sum of both agents' own.
            agent_radii: np.ndarray | None = None,
            tracking_weight: float = 1.0,
            velocity_tracking_weight: float = 1.0,
            acceleration_weight: float = 1.0,
            penalty_weight: float = 1.0e3,
            max_iterations: int = 30,
            initial_trust_radius: float = 0.5,
            max_trust_radius: float = 5.0,
            min_trust_radius: float = 1.0e-6,
            grad_tol: float = 1.0e-6,
            constraint_prune_margin: float = 1.0,
            max_collision_pairs_per_step: int = 0,
            max_obstacle_pairs_per_step: int = 0,
            # Caller-supplied short-path solver, bypassing the
            # GraphShortPathMPC auto-construction below entirely -- mirrors
            # waypoint_mpc/timing_mpc's own override pattern. The override
            # need only expose the same solve()/view_points/view_vels/
            # view_times/view_obstacles/get_last_solve_time surface (see
            # GraphShortPathMPC's own doc comment) so this class's call site
            # (_solve_for_short_path) works unmodified. As with
            # waypoint_mpc/timing_mpc, the caller is responsible for having
            # built it against the same graph/specs/short_path_length,
            # and for keeping its own ObstacleSet alive (this class's
            # `self.obstacles` below is only populated in the
            # auto-constructed path).
            short_path_mpc=None,
            # misc. options
            solve_for_waypoints_once: bool = False,
            # Re-solve the waypoint layer by how far the state moved from the
            # plan (see ReplanPolicy; needs a VRPWaypointMPC). None
            # re-solves it every cycle (or once, solve_for_waypoints_once).
            replan: ReplanPolicy | None = None,
            # A refiner run on each cycle's splines right after the timing
            # fit, in place of one built from `collision_refinement`: any
            # object with `refine(timing_mpc, splines, x, x_dot) -> report`
            # that refines `splines` in place. One that also has
            # `advance(splines, x, x_dot, elapsed, remaining) -> report |
            # None` keeps its last refined plan: under `replan`, a cycle whose
            # waypoints and routing stand (tier 0) continues that plan
            # `elapsed` s on in place of the timing solve, unless it declines
            # (None: e.g. the plan went by a node still remaining).
            collision_refiner=None,
            # Return the (refined) splines sampled every
            # short_path_time_per_step for short_path_length steps, in place
            # of the short-path solve's horizon.
            track_splines: bool = False,
            linear_interpolation: bool = False,
            # Runtime drift check for add_hold/add_assignable_hold spans (see
            # _hold_violated): how far (per-axis, same units as x) a held
            # point may stray from where the holding robot's *current*
            # end-effector pose (graph.link_pose's forward kinematics)
            # predicts it should be, given the nominal end-effector -> point
            # offset captured when the hold was established
            # (_maybe_start_holds) -- before _backtrack treats the hold as
            # broken (e.g. a real grasp slip) and reopens the hold's u_node.
            # This is a coarse "did it fall out of the hand" sanity check,
            # not a rigidity tolerance -- plans no longer need to hand-roll
            # their own proximity edge constraint (formerly add_holding_box/
            # add_robot_holding_cube_constraint + add_manual_backtrack_links)
            # just to get this.
            hold_drift_tolerance: float = 0.3,
            # _solve_for_timing feeds the CURRENT measured (x, x_dot) as a
            # HARD boundary condition into BOTH timing_mpc.solve() (inside
            # BuildProblemLayout, timing_gn_layout.cpp) AND timing_mpc.
            # fill_cubic_splines() right after it, every cycle -- correct
            # for x (a fresh position fix is exactly what a receding-
            # horizon replan needs), but for x_dot this means ANY nonzero
            # velocity-tracking residual at the exact replan instant
            # perturbs the near-boundary shape of BOTH the newly re-timed
            # solve AND the newly-fit curve (a cubic segment's shape is
            # fully determined by its endpoint position+velocity; solve()'s
            # own warm start from its previous converged solution --
            # prev_vs_list/prev_time_deltas_list, see GraphTimingMPC::
            # solve's own comment -- does NOT change this, since the
            # boundary condition is still a hard constraint the warm-started
            # solve must satisfy exactly). Confirmed (not just suspected) as
            # the cause of a real, visible failure: a UR5e's short-path
            # spline visibly changing shape every ~1s replan cycle near a
            # waypoint, tracked faithfully by an otherwise well-tuned
            # controller (steady-state tracking error ~1cm/~0.01rad on an
            # unrelated, harder, moving-target test) into a persistent
            # position oscillation that never registered the waypoint as
            # reached across a full run -- the residual velocity swings
            # sign cycle to cycle, each new spline gets anchored to
            # whichever sign it landed on, the controller chases it, the
            # NEXT residual lands on the other side, repeat. (An earlier
            # version of this fix touched only fill_cubic_splines' own v0 --
            # confirmed empirically NOT sufficient on its own: solve()'s
            # OWN v0 boundary condition alone was still enough to reproduce
            # the oscillation, warm start notwithstanding.)
            #
            # spline_velocity_deadband (default 0.0, i.e. today's exact
            # behavior -- fully opt-in): when a component of the measured
            # x_dot differs from what the spline BEING REPLACED already
            # committed to, at THIS instant, by less than this amount, use
            # the PLANNED value instead of the measured one as that
            # component's boundary condition (for BOTH calls above) --
            # perfect continuity, zero reshaping, for a difference small
            # enough to be tracking noise rather than a real disturbance.
            # Differences at or above the deadband still use the full
            # measured value, unchanged -- this does not reduce MPC's own
            # responsiveness to genuine disturbances/drift, only its
            # sensitivity to sub-noise-floor residuals at the exact replan
            # boundary. Units match x_dot's own per-component units (mixed
            # linear/angular across a multi-agent graph's tangent space) --
            # a single scalar broadcasts to every component; pass a value
            # comfortably above your own controller's OWN measured steady-
            # state velocity tracking error (see this parameter's own
            # history above for how to get that number) as a starting
            # point, not a guess -- and expect a persistently-converging
            # component (e.g. angular velocity while orientation is still
            # actively rotating toward a target over several seconds) to
            # legitimately and correctly stay OUTSIDE the deadband the
            # whole time, not a bug to chase by loosening it further.
            spline_velocity_deadband: float = 0.0,
            # A `repulsive_refinement.RepulsiveRefinementConfig`: refines
            # every cycle's splines, right after fill_cubic_splines, against
            # inter-agent space-time repulsion between the graph's collision
            # spheres and repulsion from `obstacles` (see
            # repulsive_refinement.py). None leaves it off.
            collision_refinement=None,
    ):
        # problem definition data
        num_agents = graph.num_agents

        # persistent data
        self.graph = graph
        self.collision_refinement = collision_refinement
        # Built after the short-path solver, which owns self.obstacles.
        self._collision_refiner = None
        # The last refinement's report (see SplineRefiner.refine); None
        # when collision_refinement is unset or the graph has one agent.
        self.last_cycle_collision_refinement = None
        self.last_cycle_time = 0.0
        self.last_cycle_splines = [CubicConfigurationSpline(spec) for spec in graph._robot_specs]
        for s in self.last_cycle_splines:
            s.set_linear(linear_interpolation)
        self.spline_velocity_deadband = spline_velocity_deadband
        # Absolute time self.last_cycle_splines was last actually (re)fit at
        # -- see _blend_velocity_for_spline_fit's own doc comment for why
        # this (not last_cycle_time, which step() overwrites to the NEW t
        # before _solve_for_timing runs) is what elapsed time gets measured
        # against. _has_prior_spline distinguishes "no spline fit yet" (the
        # first cycle, or right after reset()) from a legitimate elapsed
        # time of 0.0 -- there is nothing to blend against yet either way.
        self._prev_spline_time = 0.0
        self._has_prior_spline = False
        self.last_cycle_waypoints = None
        self.last_cycle_var_assignments = None
        self.last_cycle_short_path = None
        self.last_cycle_backtracked_phases = set()
        self.last_grasp_commands = []
        # Wall-clock cost of the last step() call, broken down by the
        # sub-solve that spent it -- "backtrack"/"waypoint"/"timing"/
        # "short_path"/"total" (a phase absent from a given cycle, e.g.
        # "short_path" when short_path_mpc is None, or "timing" once
        # remaining_phases is empty, is simply left out of the dict rather
        # than recorded as 0.0). Callers (e.g. drive_loop.py's per-cycle
        # log line) read this right after step() returns to show where a
        # slow cycle's time actually went, instead of only ever seeing
        # step()'s combined total.
        self.last_cycle_solve_times = {}
        self.completed_phases = set()
        #: When each node completed (the controller's clock); only completed
        #: nodes' entries are read.
        self.node_completion_times = {}
        self.remaining_phases = list(range(graph.structure.num_nodes))
        # Nominal end-effector -> held-point transform for each currently
        # active hold (see _maybe_start_holds/_hold_violated), keyed by
        # hold_id. Populated the instant a hold's u_node completes; dropped
        # once its v_node completes or its u_node gets reopened (backtrack).
        self._hold_nominal_offsets = {}

        # configuration
        self.phi_tolerance = phi_tolerance
        self.solve_for_waypoints_once = solve_for_waypoints_once
        if replan is not None and solve_for_waypoints_once:
            raise ValueError("replan and solve_for_waypoints_once are exclusive")
        self.replan = replan
        #: (tier, reason) of the last step()'s waypoint layer under `replan`.
        self.last_cycle_tier = None
        #: Whether the last step() solved the timing (not: it continued the kept refined plan).
        self.last_cycle_timing_solved = False
        # Why the next cycle must re-solve the routing (None: nothing).
        self._unplanned_change = None
        # Object id -> the workspace position it is predicted to rest at.
        self._object_rest = {}
        self.time_cost = time_cost
        self.time_cost2 = time_cost2
        self.short_path_length = short_path_length
        self.acceleration_cost = acceleration_cost
        self.energy_cost = energy_cost
        self.arclength_cost = arclength_cost
        self.short_path_time_per_step = short_path_time_per_step
        self.hold_drift_tolerance = hold_drift_tolerance

        # solvers
        if waypoint_mpc is not None:
            # caller is responsible for having constructed waypoint_mpc with
            # splines built from the same spec/agent count as this
            # instance (each C++ solver keeps its own copy of the splines
            # passed at construction, same as the auto-built path below).
            self.waypoint_mpc = waypoint_mpc
        else:
            self.waypoint_mpc = MILPWaypointMPC(graph, self.last_cycle_splines,
                                                solver = waypoint_solver,
                                                objective = waypoint_objective,
                                                enforce_rigidity = waypoint_enforce_rigidity)
        if replan is not None and not isinstance(self.waypoint_mpc, _VRPWaypointMPC):
            raise NotImplementedError(f"replan needs a VRPWaypointMPC, not {type(self.waypoint_mpc).__name__}")
        if ((graph.alternative_groups or graph.repeat_reopen)
                and not isinstance(self.waypoint_mpc, _VRPWaypointMPC)):
            raise NotImplementedError(
                f"{type(self.waypoint_mpc).__name__} does not support alternative nodes "
                "(add_alternatives) or repeats (add_repeat) -- use VRPWaypointMPC")
        if timing_mpc is not None:
            # caller is responsible for having constructed timing_mpc with
            # splines built from the same spec/agent count as this
            # instance (each C++ solver keeps its own copy of the splines
            # passed at construction, same as the auto-built path below) --
            # fill_cubic_splines is called with self.last_cycle_splines
            # regardless, so that's the buffer that actually ends up filled.
            self.timing_mpc = timing_mpc
        else:
            self.timing_mpc = GraphTimingMPC(graph, self.last_cycle_splines,
                                             time_cost, time_cost2, acceleration_cost,
                                             energy_cost, arclength_cost,
                                             max_vel, max_acc, max_jerk)
        if short_path_mpc is not None:
            self.short_path_mpc = short_path_mpc
        else:
            # self.obstacles keeps the ObstacleSet alive for as long as this
            # GraphOfConstraintsMPC lives (mirrors self.graph = graph above)
            # -- required since GraphShortPathMPC stores it by pointer, not
            # by value (see obstacle_set.hpp's doc comment).
            self.obstacles = obstacles if obstacles is not None else ObstacleSet()
            self.short_path_mpc = GraphShortPathMPC(graph, short_path_length,
                                                    num_agents, short_path_time_per_step,
                                                    self.obstacles,
                                                    agent_radii if agent_radii is not None else np.array([]),
                                                    tracking_weight, velocity_tracking_weight,
                                                    acceleration_weight, penalty_weight,
                                                    max_iterations, initial_trust_radius,
                                                    max_trust_radius, min_trust_radius,
                                                    grad_tol, constraint_prune_margin,
                                                    max_collision_pairs_per_step,
                                                    max_obstacle_pairs_per_step)
        self.track_splines = track_splines
        if collision_refiner is not None:
            if collision_refinement is not None:
                raise ValueError("collision_refiner and collision_refinement are exclusive")
            self._collision_refiner = collision_refiner
        if collision_refinement is not None:
            from .repulsive_refinement import SplineRefiner
            refine_obstacles = getattr(self, "obstacles", obstacles)
            self._collision_refiner = SplineRefiner(graph, collision_refinement, refine_obstacles)

    def _solve_for_waypoints(self, x: np.ndarray):
        if (self.solve_for_waypoints_once and self.last_cycle_waypoints is not None):
            return True
        else:
            if hasattr(self.waypoint_mpc, "set_completion_times"):
                self.waypoint_mpc.set_completion_times(self._completed_since())
            success = self.waypoint_mpc.solve(self.remaining_phases, x)
            self.last_cycle_waypoints = self.waypoint_mpc.view_waypoints()
            return success

    def _held_objects(self) -> set:
        return {o for hold_id in self._hold_nominal_offsets for o in self.graph.hold_ops[hold_id].held_point_ids}

    def _set_object_rest(self, x, objects=None) -> None:
        held = self._held_objects()
        for o in range(self.graph.num_objects) if objects is None else objects:
            if o not in held:
                self._object_rest[o] = np.asarray(self.graph.point_position(o, x), dtype=float)

    def _plan_deviation(self, x):
        """(agent deviation, agent, object deviation, object): the largest of
        each, against the current plan's prediction (see ReplanPolicy)."""
        from .traced_timing_mpc import _torus_columns, _wrapped

        elapsed = self.last_cycle_time - self._prev_spline_time
        agent_dev, agent = 0.0, -1
        offsets = self.graph.agent_col_offsets
        for i, spline in enumerate(self.last_cycle_splines):
            q_plan = np.asarray(spline.eval(elapsed)[0], dtype=float)
            d = _wrapped(x[offsets[i]:offsets[i + 1]] - q_plan, _torus_columns(self.graph._robot_specs[i]))
            if np.linalg.norm(d) > agent_dev:
                agent_dev, agent = float(np.linalg.norm(d)), i
        object_dev, obj = 0.0, -1
        held = self._held_objects()
        for o, rest in self._object_rest.items():
            if o in held:
                continue
            d = float(np.linalg.norm(np.asarray(self.graph.point_position(o, x)) - rest))
            if d > object_dev:
                object_dev, obj = d, o
        return agent_dev, agent, object_dev, obj

    def _choose_tier(self, x):
        if self.last_cycle_waypoints is None or not self._has_prior_spline:
            return 2, "no plan"
        if self._unplanned_change is not None:
            return 2, self._unplanned_change
        p = self.replan
        agent_dev, agent, object_dev, obj = self._plan_deviation(x)
        if agent_dev >= p.large_deviation:
            return 2, f"agent {agent} {agent_dev:.3g} off its plan"
        if object_dev >= p.large_object_deviation:
            return 2, f"object {obj} moved {object_dev:.3g}"
        if agent_dev >= p.small_deviation:
            return 1, f"agent {agent} {agent_dev:.3g} off its plan"
        if object_dev >= p.small_object_deviation:
            return 1, f"object {obj} moved {object_dev:.3g}"
        return 0, "on plan"

    def _completed_since(self) -> dict:
        """{completed node: when it completed, in s before now (<= 0)}."""
        return {node: float(self.node_completion_times[node]) - self.last_cycle_time
                for node in self.completed_phases if node in self.node_completion_times}

    def _solve_for_waypoints_by_tier(self, x) -> bool:
        tier, reason = self._choose_tier(x)
        if hasattr(self.waypoint_mpc, "set_completion_times"):
            self.waypoint_mpc.set_completion_times(self._completed_since())
        if tier == 0:
            self.last_cycle_tier = (0, reason)
            return True
        success = False
        if tier == 1:
            success = self.waypoint_mpc.solve_keeping_route(self.remaining_phases, x)
            if not success:
                tier, reason = 2, f"{reason}; the kept routing no longer applies"
        if tier == 2:
            success = self.waypoint_mpc.solve(self.remaining_phases, x)
        self.last_cycle_tier = (tier, reason)
        if success:
            self.last_cycle_waypoints = self.waypoint_mpc.view_waypoints()
            self._unplanned_change = None
            self._set_object_rest(x)
        return success

    def pass_node(self, node: int, assignments: np.ndarray):
        logger.info("Completed %s", self.graph.get_node_name(node))
        self.completed_phases |= {node}
        self.node_completion_times[node] = (self.last_cycle_time if getattr(self, "_poll_time", None) is None
                                            else self._poll_time)
        self.remaining_phases.remove(node)
        self.last_grasp_commands.extend(self.graph.get_grasp_changes(node, assignments))

    def _frontier_nodes(self) -> set:
        """The next REAL (non-synthetic, `node_id >= 0`) node each agent is
        currently en route to, per the last-solved plan's own ordering
        (`timing_mpc.view_agent_nodes_list()`) -- deduplicated, since a
        shared node (e.g. a handoff) can be two agents' frontier at once.
        This is what `_check_progression` actually tests each call,
        instead of every node still in `remaining_phases` (which would
        also test nodes deeper in the plan that haven't genuinely been
        reached yet, in whatever order their own residual happens to
        already read as satisfied -- order-unsafe) or this method's own
        predecessor: a wall-clock "has the schedule's cumulative time for
        this node elapsed" gate (`set_progressed_time`, no longer called
        anywhere in this file -- dropped along with the
        now-unused `time_delta_cutoff` constructor arg it was paired
        with)."""
        frontier = set()
        for nodes in self.timing_mpc.view_agent_nodes_list():
            for node_id in nodes:
                if node_id >= 0:
                    frontier.add(node_id)
                    break
        return frontier

    def _check_progression(self, x) -> bool:
        """Completes (removes from `remaining_phases`, runs the same
        commit/hold/grasp bookkeeping `step()`'s old inline progression
        block did) whichever currently-frontier nodes (`_frontier_nodes`)
        already satisfy their own phi against the LIVE `x` -- no
        wall-clock gating, no dependence on how long it's been since the
        last call. Returns whether anything completed, so `poll()` (and
        `step()`, via `poll()`) knows whether `remaining_phases` actually
        changed.

        Safe to call every real control tick: unlike a fresh waypoint/
        timing/short_path solve, this only evaluates already-compiled
        residual expressions against `x` -- no solver runs. Calling it
        more often only ever detects a completion sooner, never
        differently -- the frontier itself only changes across a `step()`
        call (a fresh solve), so repeated calls between `step()`s just
        keep re-testing the same frontier until it's satisfied or `step()`
        replans a new one.
        """
        if len(self.remaining_phases) == 0:
            return False
        assignments = self.waypoint_mpc.view_assignments()
        changed = False
        for node in self._frontier_nodes():
            if node in self.graph.unpassable_nodes or node not in self.remaining_phases:
                continue
            # The frontier comes from the last timing solve, so right after a
            # backtrack it can still name a node whose predecessors were just
            # reopened; it must not pass before they do.
            if self._has_open_predecessor(node):
                logger.debug("Did not complete %s -- a predecessor is still remaining",
                             self.graph.get_node_name(node))
                continue
            # Routing-exempt constraints (add_constraint(routes=False), e.g. a
            # joint-limit box on every agent at every node) bound the waypoints,
            # not progress: another agent in transit outside them doesn't hold
            # this node back.
            exempt = self.graph.phi_routing_exempt
            phi_results = {phi_id: self.graph.evaluate_phi(phi_id, x, assignments, self.phi_tolerance)
                           for phi_id in self.graph.get_phi_ids(node) if phi_id not in exempt}
            if not all(phi_results.values()):
                if logger.isEnabledFor(logging.DEBUG):
                    failed = {phi_id: self.graph.evaluate_phi_value(phi_id, x, assignments)
                              for phi_id, ok in phi_results.items() if not ok}
                    logger.debug("Did not complete %s -- failed phi id(s) [tol=%.3f]: %s",
                                 self.graph.get_node_name(node), self.phi_tolerance, failed)
                continue
            self.complete_node(node, x)
            changed = True
        return changed

    def _active_phases(self) -> list:
        """`remaining_phases` minus the alternative nodes the last waypoint
        solve dropped (`add_alternatives`) -- what the timing solve plans and
        the running/hold checks enforce."""
        view = getattr(self.waypoint_mpc, "view_excluded_nodes", None)
        excluded = set(view()) if view is not None else set()
        return [node for node in self.remaining_phases if node not in excluded]

    def _alternatives_of(self, node) -> list:
        for group in self.graph.alternative_groups:
            if node in group:
                return list(group)
        return []

    def _reopen(self, node) -> None:
        """Puts a completed node back into `remaining_phases`, releasing its
        commitment and any hold it started -- what a backtrack does per node."""
        self.completed_phases -= {node}
        if node not in self.remaining_phases:
            self.remaining_phases.append(node)
        self._maybe_clear_commit(node)
        self._maybe_clear_holds(node)

    def _has_open_predecessor(self, node) -> bool:
        """Whether some node still in `remaining_phases` has an
        unconditional structure edge into `node`. Conditional edges
        (`add_edge(u, v, cond)`) are not counted."""
        for u in self.remaining_phases:
            for edge in self.graph.structure.neighbors(u):
                if edge.to == node and isinstance(edge.label, bool) and edge.label:
                    return True
        return False

    def complete_node(self, node, x) -> None:
        """Marks `node` complete against the live state `x`, with the
        bookkeeping a completion carries (grasp changes, committing its
        variable's assignment, starting and ending holds). `_check_progression`
        calls this once a frontier node's phis hold; an executor that decides
        completion itself (e.g. at the bottom of a grasp it runs while the
        plan dwells at the node) calls it directly."""
        logger.info("Completed %s", self.graph.get_node_name(node))
        self.completed_phases |= {node}
        self.node_completion_times[node] = (self.last_cycle_time if getattr(self, "_poll_time", None) is None
                                            else self._poll_time)
        self.remaining_phases.remove(node)
        self.last_grasp_commands.extend(
            self.graph.get_grasp_changes(node, self.waypoint_mpc.view_assignments()))
        self._maybe_commit(node, self.waypoint_mpc.view_var_assignments())
        self._maybe_start_holds(node, x)
        released = [o for hold in self.graph.hold_ops.values() if hold.v_node == node for o in hold.held_point_ids]
        self._maybe_end_holds(node)
        # A released object rests where it was put down.
        self._set_object_rest(x, released)

        group = self._alternatives_of(node)
        if node in self.graph.repeat_reopen:
            # Run the loop again: reopen the listed nodes and the whole
            # alternative group, this node included.
            for other in self.graph.repeat_reopen[node] + group:
                self._reopen(other)
            logger.info("Repeating from %s: reopened %s", self.graph.get_node_name(node),
                        [self.graph.get_node_name(n) for n in self.graph.repeat_reopen[node] + group])
        else:
            # The group's other members will never be completed.
            for other in group:
                if other != node and other in self.remaining_phases:
                    self.remaining_phases.remove(other)
                    self._maybe_end_holds(other)

    def poll(self, x, t=None) -> tuple[bool, bool]:
        """Cheap, solve-free progression/backtracking check against the
        LIVE state `x`: completes any currently-frontier node whose phi is
        already satisfied (`_check_progression`) and reopens any node
        whose edge/hold constraint is currently violated (`_backtrack`) --
        the same two things `step()` has always done at the top of every
        cycle, just factored out so a caller can ALSO run them BETWEEN
        `step()` calls, at whatever real control-tick rate it likes,
        without paying for a fresh waypoint/timing/short_path solve each
        time. Returns `(backtracked, progressed)` -- whether EACH one
        changed `remaining_phases`, kept separate (not OR'd into one flag)
        because callers care differently about each: a completion means
        the just-executing plan's own geometry is still valid (the spline
        was already fit through the WHOLE remaining route, not just the
        node that happened to complete -- see drive_loop.run_drive_loop's
        own doc comment on why it only aborts the current chunk for a
        backtrack, not a plain completion); a backtrack means the opposite
        -- remaining_phases just grew a node back that the CURRENT plan
        never accounted for, so anything still executing from it is
        already wrong.

        Why both are still checked together in one call, not two separate
        public methods: they're the same shape of operation (evaluate an
        already-compiled residual against `x`, no solver involved), and a
        backtrack trigger left undetected for a while is arguably worse
        than a completion left undetected -- the controller keeps
        executing a plan built on a now-false assumption (e.g. "still
        holding this object") for however long it takes the next check to
        catch it, not just drifting a bit further past an already-reached
        waypoint. Backtracking is checked first, same order `step()`
        always ran them in.

        A caller driving a real control loop (e.g. drive_loop.
        run_drive_loop) should call this after every real `env.step()`
        while executing a solve's returned horizon, and short-circuit
        straight to the next `step()` call the moment `backtracked` comes
        back `True` -- rather than blindly finishing out the rest of a
        horizon that was planned against a `remaining_phases` set that's
        now stale in a way the CURRENT plan can't account for. `step()`
        itself also calls this once, at the top of every cycle (replacing
        what used to be its own, separately-implemented, wall-clock-
        schedule-gated version of the progression half only) -- so a
        caller that never polls between `step()` calls still gets fully
        correct (if less prompt) behavior, and a caller that does poll
        just gets the SAME logic running sooner; `step()`'s own call is
        then a cheap, usually-no-op re-check, not a second implementation.

        No-ops (returns `(False, False)`) before the first successful
        `step()` call, same as the old inline check did -- nothing to
        backtrack/progress against yet (`last_cycle_var_assignments` is
        `None` until a waypoint solve has actually run).

        `t`: the time of `x`, recorded as the completion time of any node it
        completes (default: the last `step()`'s).
        """
        self._poll_time = t
        if self.last_cycle_var_assignments is None:
            return False, False
        backtracked = self._backtrack(x)
        progressed = self._check_progression(x)
        if backtracked:
            self._unplanned_change = "backtrack"
        return backtracked, progressed

    def _blend_velocity_for_spline_fit(self, x_dot: np.ndarray) -> np.ndarray:
        """The velocity boundary condition `fill_cubic_splines` (called
        right after this, in `_solve_for_timing`) should actually use --
        `x_dot` unchanged if `spline_velocity_deadband <= 0` (the default)
        or there's no PRIOR spline yet to blend against (first cycle, or
        right after `reset()`); otherwise, per tangent-space component,
        whichever of `x_dot` (measured) or the OUTGOING `self.
        last_cycle_splines`' own already-committed velocity AT THIS EXACT
        INSTANT is closer to continuity -- see `spline_velocity_deadband`'s
        own doc comment (this class's `__init__`) for the full rationale
        and the failure mode this exists to fix.

        Must be called BEFORE `fill_cubic_splines` overwrites `self.
        last_cycle_splines` in place -- it reads the OUTGOING splines, not
        the ones about to replace them. Elapsed time since those splines
        were fit is `self.last_cycle_time - self._prev_spline_time`: by the
        time this runs, `step()` has already advanced `last_cycle_time` to
        the CURRENT call's own `t`, while `_prev_spline_time` still holds
        the `t` those (about to be replaced) splines were fit at -- exactly
        the elapsed time to evaluate them at, since `CubicConfigurationSpline`
        stores its own knots in RELATIVE time (`begin() == 0`, see
        `fill_cubic_splines`'s own `CumsumWithZero`-built `times_i`).
        `CubicConfigurationSpline.eval` clamps its argument into `[begin(),
        end()]` internally, so this is well-defined even once a spline's
        own horizon has already fully elapsed (the common case right when a
        chunk finishes and this cycle's replan is happening BECAUSE of
        that) -- it simply reads that spline's own converged terminal
        velocity, typically ~0 approaching a waypoint.
        """
        if self.spline_velocity_deadband <= 0.0 or not self._has_prior_spline:
            return x_dot

        elapsed = self.last_cycle_time - self._prev_spline_time
        v_planned_parts = []
        for spline in self.last_cycle_splines:
            _q, v, _a = spline.eval(elapsed)
            v_planned_parts.append(v)
        v_planned = np.concatenate(v_planned_parts)

        close_enough = np.abs(x_dot - v_planned) < self.spline_velocity_deadband
        return np.where(close_enough, v_planned, x_dot)

    def _solve_for_timing(self, x, x_dot):

        # get references to the stored waypoints and assignments solutions from waypoint_mpc
        waypoints = self.waypoint_mpc.view_waypoints()
        var_assignments = self.waypoint_mpc.view_var_assignments()
        self.last_cycle_var_assignments = var_assignments

        self.last_cycle_timing_solved = False
        on_plan = (len(self.remaining_phases) > 0 and self.replan is not None and self.last_cycle_tier is not None
                   and self.last_cycle_tier[0] == 0 and self._has_prior_spline)
        if hasattr(self.timing_mpc, "set_time"):
            self.timing_mpc.set_time(self.last_cycle_time, self._completed_since())
        # A timing solver that keeps its plan (`keeps_plan`, e.g. TracedTimingMPC's
        # prioritized schedule) continues it while the plan stands.
        if on_plan and getattr(self.timing_mpc, "keeps_plan", False):
            if self.timing_mpc.advance(self.last_cycle_time - self._prev_spline_time, self._active_phases()):
                self.timing_mpc.fill_cubic_splines(self.last_cycle_splines, x, x_dot)
                self._prev_spline_time = self.last_cycle_time
                return True
        if on_plan and hasattr(self._collision_refiner, "advance"):
            refine_start = time.perf_counter()
            report = self._collision_refiner.advance(self.last_cycle_splines, x, x_dot,
                                                     self.last_cycle_time - self._prev_spline_time,
                                                     self.remaining_phases)
            if report is not None:
                self.last_cycle_collision_refinement = report
                self.last_cycle_solve_times["refine"] = time.perf_counter() - refine_start
                self._prev_spline_time = self.last_cycle_time
                return True

        if len(self.remaining_phases) > 0:
            self.last_cycle_timing_solved = True
            t_by_node = self.waypoint_mpc.view_t_by_node()
            # Computed from the OUTGOING self.last_cycle_splines, before
            # fill_cubic_splines below overwrites them -- see this method's
            # own doc comment. Used for BOTH calls below, not just
            # fill_cubic_splines: v0 is ALSO a hard boundary condition
            # inside timing_mpc.solve()'s own BuildProblemLayout
            # (timing_gn_layout.cpp) -- that solve IS already warm-started
            # from its own previous cycle's converged solution (prev_vs_list/
            # prev_time_deltas_list, see GraphTimingMPC::solve's own
            # comment), but the boundary condition itself is still a HARD
            # constraint the warm-started solve must satisfy exactly, so a
            # shifting v0 still perturbs the near-boundary solved shape
            # regardless of warm-starting -- confirmed empirically: blending
            # v0 into fill_cubic_splines ALONE (an earlier version of this
            # fix) did not resolve the oscillation this exists to fix, this
            # second call site was the missing half.
            v0_for_spline = self._blend_velocity_for_spline_fit(x_dot)
            success = self.timing_mpc.solve(x, v0_for_spline, self._active_phases(), waypoints, var_assignments, t_by_node)
            if success:
                self.timing_mpc.fill_cubic_splines(self.last_cycle_splines, x, v0_for_spline)
                if self._collision_refiner is not None:
                    if self.graph.node_dwell_map:
                        # The refiners rebuild knot times from the time
                        # deltas alone, without the dwells.
                        raise NotImplementedError(
                            "collision refinement doesn't support node dwells (set_node_dwell)")
                    refine_start = time.perf_counter()
                    self.last_cycle_collision_refinement = self._collision_refiner.refine(
                        self.timing_mpc, self.last_cycle_splines, x, v0_for_spline)
                    # Also inside `timing`: this is a split of it, not an addition.
                    self.last_cycle_solve_times["refine"] = time.perf_counter() - refine_start
                self._prev_spline_time = self.last_cycle_time
                self._has_prior_spline = True
                return True
            else:
                return False
        else:
            return True


    def _sample_splines(self):
        """(points, vels, times): every agent's spline at the next
        short_path_length steps of short_path_time_per_step."""
        times = self.short_path_time_per_step * np.arange(1, self.short_path_length + 1)
        points, vels = [], []
        for t in times:
            evals = [s.eval(min(t, s.end())) for s in self.last_cycle_splines]
            points.append(np.concatenate([np.asarray(e[0], dtype=float) for e in evals]))
            vels.append(np.concatenate([np.asarray(e[1], dtype=float) if t <= s.end() else np.zeros_like(e[1])
                                        for e, s in zip(evals, self.last_cycle_splines)]))
        return np.asarray(points), np.asarray(vels), times

    def _solve_for_short_path(self, x, x_dot):
        var_assignments = self.waypoint_mpc.view_var_assignments()

        success = self.short_path_mpc.solve(x, x_dot,
                                            var_assignments,
                                            self.remaining_phases,
                                            self.last_cycle_splines)

        if success:
            points = self.short_path_mpc.view_points()
            vels = self.short_path_mpc.view_vels()
            times = self.short_path_mpc.view_times()
            self.last_cycle_short_path = (points, vels, times)

        return success

    def _maybe_commit(self, node, var_assignments) -> None:
        # If `node` is a registered commit trigger (add_variable_commit, or
        # auto-registered by add_assignable_hold at its pick-up node), pin
        # the variable to whatever agent it just resolved to -- the routing
        # solve can no longer reassign it on subsequent cycles (see
        # Constraint 8b in milp_waypoint_mpc.cpp) until _maybe_clear_commit
        # reopens this same node via backtracking.
        var = self.graph.get_commit_trigger_var(node)
        if var is not None:
            self.graph.commit_variable_assignment(var, int(var_assignments[var]))

    def _maybe_clear_commit(self, node) -> None:
        # Symmetric undo for _maybe_commit: reopening a commit-trigger node
        # (backtracking past a broken grasp/placement) un-pins its variable
        # so the next MILP solve is free to resolve it fresh -- possibly to
        # a different agent -- rather than staying stuck on the agent that
        # just failed.
        var = self.graph.get_commit_trigger_var(node)
        if var is not None:
            self.graph.clear_variable_commitment(var)

    def _hold_agent(self, hold) -> int:
        if hold.robot_ag is not None:
            return hold.robot_ag
        return int(self.last_cycle_var_assignments[hold.var_id])

    def _maybe_start_holds(self, node, x) -> None:
        # Any hold (add_hold/add_assignable_hold) whose pick-up (u_node) is
        # `node` becomes active now -- capture the nominal end-effector pose
        # (via graph.link_pose's forward kinematics -- a Python-registered
        # override if the holding robot has one via graph.set_robot_fk,
        # otherwise the built-in per-robot-kind dispatch; never a raw
        # workspace-point read of x) and, from it, each held point's offset
        # expressed in the end-effector's own frame at this instant. This is
        # what _hold_violated later measures drift against, instead of
        # comparing raw positions against a fixed absolute tolerance -- see
        # hold_drift_tolerance's doc comment on __init__.
        for hold_id, hold in self.graph.hold_ops.items():
            if hold.u_node != node:
                continue
            agent_id = self._hold_agent(hold)
            p_we, R_we = self.graph.link_pose(agent_id, x)
            self._hold_nominal_offsets[hold_id] = {
                point_id: R_we.T @ (self.graph.point_position(point_id, x) - p_we)
                for point_id in hold.held_point_ids
            }

    def _maybe_end_holds(self, node) -> None:
        # Symmetric undo for _maybe_start_holds: once a hold's release
        # (v_node) completes, its nominal offset is no longer meaningful.
        for hold_id, hold in self.graph.hold_ops.items():
            if hold.v_node == node:
                self._hold_nominal_offsets.pop(hold_id, None)

    def _maybe_clear_holds(self, node) -> None:
        # Reopening a hold's pick-up node via backtracking invalidates
        # whatever nominal offset was captured there -- the next time this
        # node completes (possibly with a different agent/grasp), a fresh
        # one must be captured via _maybe_start_holds.
        for hold_id, hold in self.graph.hold_ops.items():
            if hold.u_node == node:
                self._hold_nominal_offsets.pop(hold_id, None)

    def _hold_violated(self, hold_id, hold, x) -> bool:
        # Coarse "did it fall out of the hand" sanity check (not a rigidity
        # tolerance): has each held point drifted more than
        # hold_drift_tolerance (per axis) from where it should be given the
        # holding robot's *current* end-effector pose and the nominal
        # offset captured when the hold was established (_maybe_start_holds)?
        # See hold_drift_tolerance's doc comment on __init__.
        offsets = self._hold_nominal_offsets.get(hold_id)
        if offsets is None:
            # Hold just became current this cycle, before its u_node's
            # completion handler ran (or a fresh offset hasn't been
            # captured yet after a backtrack) -- nothing to compare against.
            return False
        agent_id = self._hold_agent(hold)
        p_we, R_we = self.graph.link_pose(agent_id, x)
        for point_id in hold.held_point_ids:
            predicted = p_we + R_we @ offsets[point_id]
            actual = self.graph.point_position(point_id, x)
            if np.any(np.abs(actual - predicted) > self.hold_drift_tolerance):
                return True
        return False

    def _backtrack(self, x) -> bool:
        self.last_cycle_backtracked_phases = {}

        # BACKTRACKING: if the task has been finished
        if len(self.remaining_phases) > 0:
            remaining_phases_changed = True

            # otherwise,
            while remaining_phases_changed:
                remaining_phases_changed = False

                for (u_node, v_node), edge_phi_id in self.graph.get_next_edge_phis(self._active_phases()).items():
                    if not self.graph.evaluate_edge_phi(edge_phi_id, x, self.last_cycle_var_assignments, 0.00):
                        logger.warning("Violated path constraint on %s->%s (edge phi id: %d)! backtracking.",
                                       self.graph.get_node_name(u_node), self.graph.get_node_name(v_node), edge_phi_id)

                        if edge_phi_id in self.graph.backtrack_map:
                            for node in self.graph.backtrack_map[edge_phi_id]:
                                self.completed_phases -= {node}
                                if node not in self.remaining_phases:
                                    self.remaining_phases.append(node)
                                self._maybe_clear_commit(node)
                                self._maybe_clear_holds(node)
                                # TODO: This is meant to open the gripper for
                                # the right agent when backtracking. Replace it
                                # with edge constraint for gripper preceeding actions
                                backtracked_agent = self.graph.get_edge_phi_agent(edge_phi_id, self.last_cycle_var_assignments)
                                self.last_cycle_backtracked_phases[backtracked_agent] = u_node
                        else:
                            self.completed_phases -= {u_node}
                            self.remaining_phases.append(u_node)
                            self._maybe_clear_commit(u_node)
                            self._maybe_clear_holds(u_node)

                            backtracked_agent = self.graph.get_edge_phi_agent(edge_phi_id, self.last_cycle_var_assignments)
                            self.last_cycle_backtracked_phases[backtracked_agent] = u_node

                        remaining_phases_changed = True

                # Holds (add_hold/add_assignable_hold) currently in progress:
                # plans no longer need to hand-roll a proximity edge
                # constraint (formerly add_holding_box + add_manual_
                # backtrack_links) just to detect a dropped/slipped grasp --
                # backtrack straight to the hold's own u_node instead.
                for hold_id, hold in self.graph.get_current_holds(self._active_phases()).items():
                    if self._hold_violated(hold_id, hold, x):
                        logger.warning("Violated hold on %s->%s (hold id: %d)! backtracking.",
                                       self.graph.get_node_name(hold.u_node), self.graph.get_node_name(hold.v_node), hold_id)

                        self.completed_phases -= {hold.u_node}
                        if hold.u_node not in self.remaining_phases:
                            self.remaining_phases.append(hold.u_node)
                        self._maybe_clear_commit(hold.u_node)
                        self._maybe_clear_holds(hold.u_node)

                        self.last_cycle_backtracked_phases[self._hold_agent(hold)] = hold.u_node
                        remaining_phases_changed = True

            # while not self.timing_mpc.at_the_start() and phi.maxError(C, 0.5+timingMPC.phase+subSeqStart) > opt.precision:
            #     # back track appropriately
            #     self.timing_mpc.update_backtrack();
            #     phase_changed = True

        # Every branch above that sets remaining_phases_changed = True also
        # records into last_cycle_backtracked_phases, so its truthiness IS
        # "did anything change this call" -- no separate flag needed.
        return bool(self.last_cycle_backtracked_phases)

    def reset(self):
        self.last_cycle_time = 0.0
        self._prev_spline_time = 0.0
        self._has_prior_spline = False
        self.remaining_phases = list(range(self.graph.structure.num_nodes))
        self.node_completion_times = {}
        self._hold_nominal_offsets = {}
        self.last_cycle_tier = None
        self._unplanned_change = None
        self._object_rest = {}

    def step(self, t, x, x_dot, teleport=False):
        "Returns the short horizon for the controller to execute."

        assert x.size == self.graph.total_dim, f"x.size ({x.size}) != self.graph.total_dim ({self.graph.total_dim})"

        self.last_cycle_time = t

        self.last_grasp_commands = []

        # Reset rather than mutate in place: a phase this cycle doesn't
        # reach (e.g. "short_path" while teleport=True, or anything after
        # a RuntimeError below) should read as absent, not carry over a
        # stale value from the previous step() call.
        self.last_cycle_solve_times = {}
        step_start = time.perf_counter()

        # poll() (backtrack + frontier-node completion check) -- a caller
        # driving a real control loop at higher frequency than step() may
        # already have called this since the last step(), in which case
        # this is a cheap, usually-no-op re-check, not a second
        # implementation of the same logic. See poll()'s own doc comment.
        phase_start = time.perf_counter()
        self.poll(x)
        self.last_cycle_solve_times["poll"] = time.perf_counter() - phase_start

        phase_start = time.perf_counter()
        success = self._solve_for_waypoints(x) if self.replan is None else self._solve_for_waypoints_by_tier(x)
        self.last_cycle_solve_times["waypoint"] = time.perf_counter() - phase_start

        if not success:
            self.last_cycle_solve_times["total"] = time.perf_counter() - step_start
            raise RuntimeError("WaypointsMPC Failed!")

        phase_start = time.perf_counter()
        success = self._solve_for_timing(x, x_dot)
        self.last_cycle_solve_times["timing"] = time.perf_counter() - phase_start

        if teleport:
            wps = self.waypoint_mpc.view_waypoints()
            next_agent_states = []
            next_agent_deltas = []

            nodes_and_timings = list(zip(
                self.timing_mpc.view_agent_nodes_list(),
                self.timing_mpc.view_time_deltas_list()
            ))

            agent_offsets = self.graph.agent_col_offsets
            for i, (agent_nodes, timings) in enumerate(nodes_and_timings):
                next_agent_node = next(iter(agent_nodes), -1)
                next_agent_delta = next(iter(timings), 0.0)
                lo, hi = agent_offsets[i], agent_offsets[i + 1]
                if next_agent_node == -1:
                    next_agent_state = x[lo:hi].copy()
                else:
                    next_agent_state = wps[next_agent_node, lo:hi].copy()
                quat_slice = _quat_block_slice(self.graph._robot_specs[i])
                if quat_slice is not None:
                    qoff, qsize = quat_slice
                    next_agent_state[qoff:qoff + qsize] /= np.linalg.norm(next_agent_state[qoff:qoff + qsize])
                next_agent_states.append(next_agent_state)
                next_agent_deltas.append(next_agent_delta)

            next_agent_states = np.expand_dims(np.concatenate(next_agent_states), 0)
            next_agent_states = np.tile(next_agent_states, (self.short_path_length, 1))

            next_agent_times = np.array(max(next_agent_deltas))
            next_agent_times = np.tile(next_agent_times, (self.short_path_length,))

            self.last_cycle_solve_times["total"] = time.perf_counter() - step_start
            return next_agent_states, None, next_agent_times

        if not success:
            self.last_cycle_solve_times["total"] = time.perf_counter() - step_start
            raise RuntimeError("TimingMPC Failed!")

        if self.track_splines:
            self.last_cycle_short_path = self._sample_splines()
            self.last_cycle_solve_times["total"] = time.perf_counter() - step_start
            return self.last_cycle_short_path

        phase_start = time.perf_counter()
        success = self._solve_for_short_path(x, x_dot)
        self.last_cycle_solve_times["short_path"] = time.perf_counter() - phase_start

        if not success:
            self.last_cycle_solve_times["total"] = time.perf_counter() - step_start
            raise RuntimeError("ShortPathMPC Failed!")

        self.last_cycle_solve_times["total"] = time.perf_counter() - step_start

        # tuple:
        # points: n by d_pos
        # vels: n by d_vel
        # times: n
        return self.last_cycle_short_path

    #
    # utils
    #

    def dump(self, f, x, x_dot):
        pickle.dump({
            "x": x,
            "x_dot": x_dot,
            "whole_waypoints": self.waypoint_mpc.view_waypoints(),
            "wps_list": self.timing_mpc.view_wps_list(),
            "vs_list": self.timing_mpc.view_vs_list(),
            "time_deltas_list": self.timing_mpc.view_time_deltas_list(),
            "agent_nodes_list": self.timing_mpc.view_agent_nodes_list(),
            "agent_spline_length_map": self.timing_mpc.view_agent_spline_length_map(),
        }, f)

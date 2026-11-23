"""Alternative nodes (`add_alternatives`) and repeats (`add_repeat`) under
VRPWaypointMPC.

Alternatives: a group of nodes of which exactly one is completed, earlier
entries preferred. Each solve keeps one member per group (the first choice
that routes) and drops the rest (`view_excluded_nodes`); completing a member
removes the others from `remaining_phases`.

Repeat: completing a node reopens a listed set of nodes plus its alternative
group, releasing their commitments, so the next solve can re-choose the
assignment.

Run: python examples/test_alternatives_repeat.py
"""

import numpy as np
from pydrake.symbolic import logical_and

from goc_mpc import (
    GraphOfConstraints,
    GraphOfConstraintsMPC,
    PropagationOracle,
    VRPWaypointMPC,
    WaypointObjective,
)
from goc_mpc._ext.configuration_spline import Block, CubicConfigurationSpline

R2 = [Block.R(2)]


def controller(graph):
    splines = [CubicConfigurationSpline(spec) for spec in graph._robot_specs]
    vrp = VRPWaypointMPC(graph, splines, initialization_oracle=PropagationOracle({}),
                         objective=WaypointObjective.kAvgL2)
    return GraphOfConstraintsMPC(graph, waypoint_mpc=vrp)


# ---------------------------------------------------------------------------
# Alternatives
# ---------------------------------------------------------------------------

def build_alternatives(far_x):
    """One agent; start -> {far, near}, far preferred. The agent is boxed to
    x <= 1 at every node, so far (x == far_x) is feasible iff far_x <= 1."""
    graph = GraphOfConstraints([R2], [], state_lower_bound=-5.0, state_upper_bound=5.0,
                               robot_names=["r0"], object_names=[], workspace_dim=2)
    start, far, near = graph.add_nodes(3, ["start", "far", "near"])
    graph.add_edge(start, far, True)
    graph.add_edge(start, near, True)
    q = graph.agent_q(0)
    graph.add_constraint(start, logical_and(q[0] == 0.0, q[1] == 0.0))
    graph.add_constraint(far, logical_and(q[0] == far_x, q[1] == 1.0))
    graph.add_constraint(near, logical_and(q[0] == 0.5, q[1] == 1.0))
    for node in (start, far, near):
        graph.add_constraint(node, q[0] <= 1.0, routes=False)
    graph.add_alternatives([far, near])
    return graph, start, far, near


def test_fallback_when_preferred_infeasible():
    graph, start, far, near = build_alternatives(far_x=3.0)
    ctrl = controller(graph)
    x, v = np.zeros(2), np.zeros(2)
    ctrl.step(0.0, x, v)
    assert list(ctrl.waypoint_mpc.view_excluded_nodes()) == [far], ctrl.waypoint_mpc.view_excluded_nodes()
    ctrl.poll(x)                                     # completes start
    x = np.array([0.5, 1.0])
    ctrl.step(0.1, x, v)
    ctrl.poll(x)                                     # completes near
    assert not ctrl.remaining_phases, f"remaining {ctrl.remaining_phases}"
    print("[alternatives] infeasible preferred branch: near taken, far dropped, graph done")


def test_preferred_when_feasible():
    graph, start, far, near = build_alternatives(far_x=0.8)
    ctrl = controller(graph)
    x, v = np.zeros(2), np.zeros(2)
    ctrl.step(0.0, x, v)
    assert list(ctrl.waypoint_mpc.view_excluded_nodes()) == [near], ctrl.waypoint_mpc.view_excluded_nodes()
    wp = np.array(ctrl.waypoint_mpc.view_waypoints())
    assert np.allclose(wp[far, :2], [0.8, 1.0], atol=1e-6), wp[far]
    print("[alternatives] feasible preferred branch: far taken, near excluded")


# ---------------------------------------------------------------------------
# Repeat
# ---------------------------------------------------------------------------

def build_repeat():
    """Two agents carry a point object along x. robot0 (at x=0) only works at
    x <= 2, robot1 (at x=4) only at x >= 2. One variable `r` owns
    grab -> {goal (object at x=4), step (object at x=2)}, with a hold by `r`
    from grab to each. Neither agent can grab at 0 and reach 4, so the first
    leg must be `step` by robot0; `step` repeats, and the second leg is `goal`
    by robot1."""
    graph = GraphOfConstraints([R2, R2], [R2], state_lower_bound=-5.0, state_upper_bound=5.0,
                               robot_names=["r0", "r1"], object_names=["box"], workspace_dim=2)
    grab, goal, step = graph.add_nodes(3, ["grab", "goal", "step"])
    graph.add_edge(grab, goal, True)
    graph.add_edge(grab, step, True)
    r = graph.add_variable()
    rq, box = graph.var_agent_q(r), graph.object_q(0)
    with_box = logical_and(rq[0] == box[0], rq[1] == box[1])
    graph.add_constraint(grab, with_box)
    graph.add_constraint(goal, logical_and(box[0] == 4.0, box[1] == 0.0))
    graph.add_constraint(goal, with_box)
    graph.add_constraint(step, logical_and(box[0] == 2.0, box[1] == 0.0))
    graph.add_constraint(step, with_box)
    q0, q1 = graph.agent_q(0), graph.agent_q(1)
    for node in (grab, goal, step):
        graph.add_constraint(node, q0[0] <= 2.0, routes=False)
        graph.add_constraint(node, q1[0] >= 2.0, routes=False)
    graph.add_assignable_hold(grab, goal, r, [0])
    graph.add_assignable_hold(grab, step, r, [0])
    graph.add_alternatives([goal, step])
    graph.add_repeat(step, [grab])
    return graph, r, grab, goal, step


def state(a0, a1, box):
    return np.concatenate([a0, a1, box]).astype(float)


def test_repeat_hands_over():
    graph, r, grab, goal, step = build_repeat()
    ctrl = controller(graph)
    v = np.zeros(4)
    x = state([0.0, 0.0], [4.0, 0.0], [0.0, 0.0])

    ctrl.step(0.0, x, v)
    vrp = ctrl.waypoint_mpc
    assert list(vrp.view_excluded_nodes()) == [goal], vrp.view_excluded_nodes()
    assert int(vrp.view_var_assignments()[r]) == 0
    ctrl.poll(x)                                     # robot0 grabs at x=0
    assert grab not in ctrl.remaining_phases
    ctrl.step(0.05, x, v)                            # replan: frontier is now step

    x = state([2.0, 0.0], [4.0, 0.0], [2.0, 0.0])    # robot0 carried it to x=2
    ctrl.poll(x)                                     # step completes -> repeat
    assert sorted(ctrl.remaining_phases) == sorted([grab, goal, step]), ctrl.remaining_phases

    # grab committed r to robot0; robot1 taking the second leg shows the
    # repeat released that commitment.
    ctrl.step(0.1, x, v)
    assert list(vrp.view_excluded_nodes()) == [step], vrp.view_excluded_nodes()
    assert int(vrp.view_var_assignments()[r]) == 1, "second leg not handed to robot1"
    x = state([2.0, 0.0], [2.0, 0.0], [2.0, 0.0])    # robot1 at the box
    ctrl.step(0.2, x, v)
    ctrl.poll(x)
    assert grab not in ctrl.remaining_phases
    ctrl.step(0.3, x, v)                             # replan: frontier is now goal

    x = state([2.0, 0.0], [4.0, 0.0], [4.0, 0.0])    # robot1 carried it to x=4
    ctrl.poll(x)
    assert not ctrl.remaining_phases, f"remaining {ctrl.remaining_phases}"
    print("[repeat] leg 1 step by robot0, repeat released r, leg 2 goal by robot1, graph done")


def test_other_solvers_reject():
    graph, *_ = build_alternatives(far_x=0.8)
    try:
        GraphOfConstraintsMPC(graph)                 # default MILP waypoint solver
    except NotImplementedError:
        return
    raise AssertionError("a non-VRP waypoint solver accepted alternative nodes")


if __name__ == "__main__":
    test_fallback_when_preferred_infeasible()
    test_preferred_when_feasible()
    test_repeat_hands_over()
    test_other_solvers_reject()
    print("\nAll checks passed.")

"""A minimum time delta between two nodes of the same agent
(`add_edge_min_tau_constraint`) holds in the timing solve.

One planar agent visits A -> B -> C. A and B are 0.2 apart, so a time-optimal
schedule would reach B well within the 5 s the A -> B edge requires; the
solved arrival times must keep t_B - t_A >= 5. Checked with TracedTimingMPC's
straight segments and with a segment planner whose path, split by
`max_knot_spacing`, puts dense traced knots between the nodes.

Run: python examples/test_timing_min_tau_same_agent.py
"""

import numpy as np

from goc_mpc import GraphOfConstraints
from goc_mpc._ext.configuration_spline import CubicConfigurationSpline
from goc_mpc.splines import Block
from goc_mpc.traced_timing_mpc import TracedTimingMPC

MIN_TAU = 5.0
START = np.array([-1.0, 0.0])
POINTS = np.array([[0.0, 0.0], [0.2, 0.0], [1.0, 0.0]])  # A, B, C


def route(start, goal):
    return np.array([start, (start + goal) / 2 + [0.0, 0.3], goal])


def build():
    spec = [Block.R(2)]
    graph = GraphOfConstraints([spec], [], state_lower_bound=-5.0, state_upper_bound=5.0,
                               robot_names=["base"], object_names=[], workspace_dim=2)
    q = graph.agent_q(0)
    nodes = list(graph.structure.add_nodes(3))
    for node, point in zip(nodes, POINTS):
        for k in range(2):
            graph.add_constraint(node, q[k] == float(point[k]))
    graph.structure.add_edge(nodes[0], nodes[1], True)
    graph.structure.add_edge(nodes[1], nodes[2], True)
    graph.add_edge_min_tau_constraint(nodes[0], nodes[1], MIN_TAU)
    waypoints = np.zeros((graph.structure.num_nodes, 2))
    waypoints[nodes] = POINTS
    return spec, graph, nodes, waypoints


def arrival_times(timing):
    """Per real node, its arrival time in the solved schedule."""
    ids = list(timing.view_agent_nodes_list()[0])
    times = np.cumsum(np.asarray(timing.view_time_deltas_list()[0])[:len(ids)])
    return {node: float(t) for node, t in zip(ids, times) if node >= 0}


def check(label, timing, nodes, waypoints):
    assert timing.solve(START, np.zeros(2), nodes, waypoints, np.array([], dtype=int)), label
    t = arrival_times(timing)
    gap = t[nodes[1]] - t[nodes[0]]
    print(f"{label}: t_A {t[nodes[0]]:.2f}, t_B {t[nodes[1]]:.2f}, t_C {t[nodes[2]]:.2f}; t_B - t_A = {gap:.3f}")
    assert gap >= MIN_TAU - 1e-3, f"{label}: A -> B took {gap:.3f} s, the edge requires {MIN_TAU}"


def main():
    spec, graph, nodes, waypoints = build()
    check("traced, straight", TracedTimingMPC(graph, [CubicConfigurationSpline(spec)], [None]), nodes, waypoints)
    check("traced, routed + dense knots",
          TracedTimingMPC(graph, [CubicConfigurationSpline(spec)], [None], segment_planners=[route],
                          max_knot_spacing=0.05), nodes, waypoints)
    print("OK")


if __name__ == "__main__":
    main()

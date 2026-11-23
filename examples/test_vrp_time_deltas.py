"""Minimum time deltas (`add_edge_min_tau_constraint`) and node dwells
(`set_node_dwell`) in VRPWaypointMPC's routing: node times are in arc-cost
units, and a min-max objective minimises the makespan, waits included.

Point agents in the plane, L2 arc costs (distance at unit speed). A machine
is a Load and an Unload node at the same point, with a processing delta
from Load to Unload.

Run: python examples/test_vrp_time_deltas.py
"""

import numpy as np
from pydrake.symbolic import logical_and

from goc_mpc import GraphOfConstraints, PropagationOracle, RouteSolverOptions, VRPWaypointMPC, WaypointObjective
from goc_mpc._ext.configuration_spline import Block, CubicConfigurationSpline

R2 = [Block.R(2)]
PROCESS = 5.0


def make_graph(n_agents):
    return GraphOfConstraints([R2] * n_agents, [], state_lower_bound=-5.0, state_upper_bound=5.0,
                              robot_names=[f"r{k}" for k in range(n_agents)], object_names=[], workspace_dim=2)


def pin(graph, node, agent, xy):
    q = graph.agent_q(agent)
    graph.add_constraint(node, logical_and(q[0] == xy[0], q[1] == xy[1]))


def solve(graph, x0):
    splines = [CubicConfigurationSpline(spec) for spec in graph._robot_specs]
    vrp = VRPWaypointMPC(graph, splines, initialization_oracle=PropagationOracle({}),
                         objective=WaypointObjective.kMinMaxL2,
                         route_solver=RouteSolverOptions(gap=1e-6))
    assert vrp.solve(list(range(graph.structure.num_nodes)), np.asarray(x0, dtype=float))
    return vrp.view_route_solution()


def machine(graph, agent, name, xy, process=PROCESS):
    load, unload = graph.add_nodes(2, [f"load_{name}", f"unload_{name}"])
    pin(graph, load, agent, xy)
    pin(graph, unload, agent, xy)
    graph.add_edge(load, unload, True)
    if process > 0:
        graph.add_edge_min_tau_constraint(load, unload, process)
    return load, unload


def test_one_agent_interleaves_machines():
    """Machines at (1, 0) and (-1, 0), the agent at the origin. Serving one
    machine after the other takes 1 + 5 + 2 + 5 = 13; loading both first
    and unloading while they run takes 1 + 2 + 5 = 8."""
    graph = make_graph(1)
    la, ua = machine(graph, 0, "a", (1.0, 0.0))
    lb, ub = machine(graph, 0, "b", (-1.0, 0.0))
    rs = solve(graph, [0.0, 0.0])
    route = list(rs.routes[0])
    t = dict(zip(rs.nodes, rs.times))
    assert route.index(la) < route.index(ub) and route.index(lb) < route.index(ua), route
    assert t[ua] >= t[la] + PROCESS - 1e-6 and t[ub] >= t[lb] + PROCESS - 1e-6, t
    assert abs(rs.makespan - 8.0) < 1e-3, rs.makespan
    print(f"[deltas] one agent loads both machines first: route {route}, makespan {rs.makespan:.3f}")


def test_without_deltas_makespan_is_travel():
    graph = make_graph(1)
    machine(graph, 0, "a", (1.0, 0.0), process=0.0)
    machine(graph, 0, "b", (-1.0, 0.0), process=0.0)
    rs = solve(graph, [0.0, 0.0])
    assert abs(rs.makespan - 3.0) < 1e-2, rs.makespan     # 1 + 2, zero-length arcs at kMinStep
    print(f"[deltas] no deltas: makespan {rs.makespan:.3f} (pure travel)")


def test_cross_agent_delta_waits():
    """robot0 (at (0, 0)) loads a machine at (1, 0); robot1 (at (2, 0))
    unloads it, so it can't arrive before 1 + 5 = 6 although its own travel
    is 1."""
    graph = make_graph(2)
    load, unload = graph.add_nodes(2, ["load", "unload"])
    pin(graph, load, 0, (1.0, 0.0))
    pin(graph, unload, 1, (1.0, 0.0))
    graph.add_edge(load, unload, True)
    graph.add_edge_min_tau_constraint(load, unload, PROCESS)
    rs = solve(graph, [0.0, 0.0, 2.0, 0.0])
    t = dict(zip(rs.nodes, rs.times))
    assert t[unload] >= t[load] + PROCESS - 1e-6, t
    assert abs(rs.makespan - 6.0) < 1e-3, rs.makespan
    print(f"[deltas] cross-agent: unload at {t[unload]:.3f}, makespan {rs.makespan:.3f}")


def test_dwell_delays_departure():
    """A 2 s dwell at the first stop: the second stop, 1 further on, is
    reached at 1 + 2 + 1 = 4."""
    graph = make_graph(1)
    a, b = graph.add_nodes(2, ["a", "b"])
    pin(graph, a, 0, (1.0, 0.0))
    pin(graph, b, 0, (2.0, 0.0))
    graph.add_edge(a, b, True)
    graph.set_node_dwell(a, 2.0)
    rs = solve(graph, [0.0, 0.0])
    t = dict(zip(rs.nodes, rs.times))
    assert abs(t[b] - 4.0) < 1e-3, t
    print(f"[deltas] dwell: second stop at {t[b]:.3f}")


if __name__ == "__main__":
    test_one_agent_interleaves_machines()
    test_without_deltas_makespan_is_travel()
    test_cross_agent_delta_waits()
    test_dwell_delays_departure()
    print("all passed")

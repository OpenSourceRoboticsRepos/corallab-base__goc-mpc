"""Idle-agent park poses (`set_agent_park`).

An agent with no remaining nodes normally gets a spline that holds its
current configuration. With a park pose its spline instead runs straight to
that pose, taking max|q_park - x| / speed seconds (at least one), and ends
there at rest. It is not a node: it never completes and never keeps the graph
from finishing.

Run: python examples/test_agent_park.py
"""

import numpy as np
from pydrake.symbolic import logical_and

from goc_mpc import GraphOfConstraints, GraphOfConstraintsMPC
from goc_mpc._ext.configuration_spline import Block

PARK = np.array([-2.0, 3.0])
SPEED = 0.5


def build(with_park=True):
    """Two 2-D agents; only agent 0 has a node."""
    graph = GraphOfConstraints([[Block.R(2)], [Block.R(2)]], [], state_lower_bound=-5.0,
                               state_upper_bound=5.0, robot_names=["r0", "r1"], object_names=[],
                               workspace_dim=2)
    (node,) = graph.add_nodes(1, ["goal"])
    q0 = graph.agent_q(0)
    graph.add_constraint(node, logical_and(q0[0] == 1.0, q0[1] == 1.0))
    if with_park:
        graph.set_agent_park(1, PARK, speed=SPEED)
    return graph, node


def _ends(spline):
    return np.asarray(spline.eval(spline.begin())[0]), np.asarray(spline.eval(spline.end())[0])


def test_idle_agent_heads_to_park():
    graph, _node = build()
    ctrl = GraphOfConstraintsMPC(graph)
    x = np.array([0.0, 0.0, 2.0, -1.0])
    ctrl.step(0.0, x, np.zeros(4))
    start, end = _ends(ctrl.last_cycle_splines[1])
    duration = ctrl.last_cycle_splines[1].end() - ctrl.last_cycle_splines[1].begin()
    expected = max(1.0, np.abs(PARK - x[2:]).max() / SPEED)
    print(f"[park] idle agent spline {np.round(start, 3).tolist()} -> {np.round(end, 3).tolist()} "
          f"over {duration:.2f} s (expected {expected:.2f} s)")
    assert np.allclose(start, x[2:], atol=1e-9), start
    assert np.allclose(end, PARK, atol=1e-9), end
    assert abs(duration - expected) < 1e-6, (duration, expected)


def test_without_park_agent_holds():
    graph, _node = build(with_park=False)
    ctrl = GraphOfConstraintsMPC(graph)
    x = np.array([0.0, 0.0, 2.0, -1.0])
    ctrl.step(0.0, x, np.zeros(4))
    start, end = _ends(ctrl.last_cycle_splines[1])
    assert np.allclose(start, x[2:]) and np.allclose(end, x[2:]), (start, end)


def test_park_does_not_block_completion():
    graph, node = build()
    ctrl = GraphOfConstraintsMPC(graph)
    x = np.array([1.0, 1.0, 2.0, -1.0])                # agent 0 already at its goal
    ctrl.step(0.0, x, np.zeros(4))
    ctrl.poll(x)
    assert not ctrl.remaining_phases, ctrl.remaining_phases
    print("[park] graph finished with the idle agent still away from its park pose")


def test_invalid_park_raises():
    graph, _node = build(with_park=False)
    for args in [(1, np.zeros(3), 0.5), (1, PARK, 0.0), (2, PARK, 0.5)]:
        try:
            graph.set_agent_park(*args)
        except ValueError:
            continue
        raise AssertionError(f"set_agent_park{args} should raise")


if __name__ == "__main__":
    test_idle_agent_heads_to_park()
    test_without_park_agent_holds()
    test_park_does_not_block_completion()
    test_invalid_park_raises()
    print("\nAll checks passed.")

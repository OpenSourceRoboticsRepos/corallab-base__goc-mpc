"""agent_link_pos/agent_link_rot: placeholders for an agent's link pose
under a registered forward-kinematics function (`set_robot_fk`).

1 robot (a 2-link planar arm, dim=2: [theta1, theta2] -- deliberately NOT
representable in closed form by GraphOfConstraints' built-in RobotKind
dispatch, so this exercises arbitrary registered FK) + 1 object.

Checks:
  - `link_pose` evaluates the registered function: the pose it returns for
    a configuration matches the function's own output, in a 3D graph and a
    workspace_dim=2 graph (2D position, 2x2 rotation);
  - the placeholders size themselves to workspace_dim (3 / 9 wide in 3D,
    2 / 4 in 2D);
  - MILPWaypointMPC, which can't represent arbitrary FK in a
    drake::symbolic::Formula, raises a clear error naming the placeholder
    for a graph using either one.

Run directly: python examples/test_agent_link_fk_constraint.py
"""

import numpy as np
from pydrake.math import eq

from goc_mpc import GraphOfConstraints, MILPWaypointMPC
from goc_mpc._ext.configuration_spline import Block, CubicConfigurationSpline

AGENT_DIM = 2     # [theta1, theta2]
OBJECT_DIM = 3    # plain 3D position
L1, L2 = 1.0, 1.0
TARGET = np.array([1.2, 0.6, 0.0])
TARGET_ANGLE = 0.9  # ee orientation about z (theta1 + theta2), radians
_c, _s = np.cos(TARGET_ANGLE), np.sin(TARGET_ANGLE)
TARGET_ROT = np.array([[_c, -_s, 0.0], [_s, _c, 0.0], [0.0, 0.0, 1.0]])
Q = np.array([0.3, 0.8])  # a configuration to evaluate the FK at


def two_link_fk(q):
    """(theta1, theta2) -> (ee position (3,), ee rotation (3,3)). The ee
    frame is rotated about z by theta1+theta2 (the arm tip's heading)."""
    theta1, theta2 = q[0], q[1]
    phi = theta1 + theta2
    pos = np.array([L1 * np.cos(theta1) + L2 * np.cos(phi), L1 * np.sin(theta1) + L2 * np.sin(phi), 0.0])
    c, s = np.cos(phi), np.sin(phi)
    return pos, np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def two_link_fk_2d(q):
    """2D analogue of two_link_fk: (ee position (2,), ee rotation (2,2))."""
    pos, rot = two_link_fk(q)
    return pos[:2], rot[:2, :2]


def build_graph(rotation=False):
    """One node: the arm's ee on the object pinned at TARGET, or (with
    `rotation`) the ee's orientation at TARGET_ROT."""
    graph = GraphOfConstraints(
        [[Block.R(AGENT_DIM)]], [[Block.R(OBJECT_DIM)]],
        state_lower_bound=-20.0, state_upper_bound=20.0,
        robot_names=["arm"], object_names=["target_point"],
    )
    graph.set_robot_fk(0, "ee", two_link_fk)
    (n0,) = graph.structure.add_nodes(1)
    if rotation:
        graph.add_constraint(n0, eq(graph.agent_link_rot(0, "ee"), TARGET_ROT.flatten()))
    else:
        graph.add_constraint(n0, eq(graph.object_q(0), TARGET))
        graph.add_constraint(n0, eq(graph.agent_link_pos(0, "ee"), graph.object_q(0)))
    return graph, n0


def build_graph_2d():
    graph = GraphOfConstraints(
        [[Block.R(AGENT_DIM)]], [[Block.R(2)]],
        state_lower_bound=-20.0, state_upper_bound=20.0,
        robot_names=["arm"], object_names=["target_point"],
        workspace_dim=2,
    )
    graph.set_robot_fk(0, "ee", two_link_fk_2d)
    (n0,) = graph.structure.add_nodes(1)
    graph.add_constraint(n0, eq(graph.agent_link_pos(0, "ee"), graph.object_q(0)))
    return graph, n0


def test_link_pose_evaluates_registered_fk():
    graph, _ = build_graph()
    assert graph.agent_link_pos(0, "ee").shape == (3,)
    assert graph.agent_link_rot(0, "ee").shape == (9,), "3x3 rotation, flattened"
    pos, rot = graph.link_pose(0, np.concatenate([Q, TARGET]), "ee")
    want_pos, want_rot = two_link_fk(Q)
    assert np.allclose(pos, want_pos) and np.allclose(rot, want_rot), (pos, rot)
    print(f"[3D] link_pose at q = {Q}: ee at {np.round(pos, 4)}")


def test_link_pose_2d_workspace():
    graph, _ = build_graph_2d()
    assert graph.agent_link_pos(0, "ee").shape == (2,)
    assert graph.agent_link_rot(0, "ee").shape == (4,), "2x2 rotation, flattened"
    pos, rot = graph.link_pose(0, np.concatenate([Q, np.zeros(2)]), "ee")
    want_pos, want_rot = two_link_fk_2d(Q)
    assert pos.shape == (2,) and rot.shape == (2, 2), (pos.shape, rot.shape)
    assert np.allclose(pos, want_pos) and np.allclose(rot, want_rot), (pos, rot)
    print(f"[2D] link_pose at q = {Q}: ee at {np.round(pos, 4)}")


def _milp_raises(graph, placeholder):
    milp = MILPWaypointMPC(graph, [CubicConfigurationSpline([Block.R(AGENT_DIM)])])
    try:
        milp.solve(list(range(graph.structure.num_nodes)), np.zeros(AGENT_DIM + OBJECT_DIM))
    except RuntimeError as e:
        assert placeholder in str(e), f"unexpected error message: {e}"
        print(f"MILPWaypointMPC raised as expected: {str(e).splitlines()[0][:100]}")
        return
    raise AssertionError(f"MILPWaypointMPC.solve() should have raised for an {placeholder} constraint")


def test_milp_raises_clear_error():
    _milp_raises(build_graph()[0], "agent_link_pos")


def test_milp_raises_clear_error_rotation():
    _milp_raises(build_graph(rotation=True)[0], "agent_link_rot")


if __name__ == "__main__":
    test_link_pose_evaluates_registered_fk()
    test_link_pose_2d_workspace()
    test_milp_raises_clear_error()
    test_milp_raises_clear_error_rotation()
    print("\nAll checks passed.")

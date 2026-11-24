"""`add_hold(..., rigid=True)`: the held point keeps its offset in the
END-EFFECTOR's own frame, unlike the default translation-only hold (MILP's
linear Constraint 14a), which fixes the offset in world axes. MILP can't
represent that relation and must refuse a rigid hold whose pick-up hasn't
passed.

Run: python examples/test_rigid_hold.py
"""

import numpy as np

from goc_mpc import GraphOfConstraints, MILPWaypointMPC
from goc_mpc._ext.configuration_spline import Block, CubicConfigurationSpline

ROBOT_SPEC = [Block.R(2), Block.Torus(1)]   # (x, y) + yaw -> the built-in pos_yaw FK
OBJ_W = 2
#: The holder at the origin, the point 1 m in front of it.
X0 = np.array([0.0, 0.0, 0.0, 1.0, 0.0])


def build(rigid):
    g = GraphOfConstraints([ROBOT_SPEC], [[Block.R(OBJ_W)]], state_lower_bound=-10.0,
                           state_upper_bound=10.0, robot_names=["r0"],
                           object_names=["obj"], workspace_dim=2)
    u, v = g.structure.add_nodes(2)
    g.structure.add_edge(u, v, True)
    g.add_hold(u, v, 0, [0], rigid=rigid)
    return g, (u, v)


def test_milp_rejects_rigid():
    g, nodes = build(True)
    milp = MILPWaypointMPC(g, [CubicConfigurationSpline(ROBOT_SPEC)], enforce_rigidity=True)
    try:
        milp.solve(list(nodes), X0)
    except RuntimeError as e:
        if "Gurobi" in str(e):   # no usable licence here; nothing to assert
            print(f"[milp] skipped: {str(e).splitlines()[0][:80]}")
            return
        assert "rigid" in str(e), e
        print(f"[milp] refused a rigid hold: {str(e).splitlines()[0][:96]}...")
        return
    raise AssertionError("MILPWaypointMPC accepted a rigid hold")


if __name__ == "__main__":
    test_milp_rejects_rigid()
    print("\nAll checks passed.")

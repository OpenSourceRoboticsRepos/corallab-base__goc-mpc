"""PropagationOracle's sampled-rotation IK: a link whose position is pinned
and whose rotation is only constrained.

One UR5e (standard DH, base at the origin, the flange as the graph's "ee"
link) and UrAnalyticIK, no collision checker. Each case pins the link's
position at one node and constrains its rotation R (row major; z = R[:, 2]
the approach axis, y = R[:, 1] the finger axis):

  cone      pitch fixed (z_z == -sin 25 deg), fingers horizontal (R[2, 1] ==
            0), yaw within 30 deg of +x (z_x >= cos 30 cos 25). Both rolls
            (finger axis sign) are in the set.
  cardinal  pitch in [10, 40] deg, fingers horizontal, approach along +-x or
            +-y (z_x * z_y == 0, a nonlinear equality).
  free yaw  pitch fixed, fingers horizontal, any yaw: equalities that step 1
            solves on their own, leaving the other entries unread.
  full      the whole rotation pinned: the existing exact IK, unchanged.
  chain     A (full pose, behind the base) -> B (the cone) -> C (full pose),
            hard edges: B's sampled IK is ranked by A's configuration and
            C's exact IK by B's, not by x0.

Every single-node case checks that the guess holds, the chosen
configuration's FK meets the constraints and is the candidate nearest x0;
the cone case that both rolls and a spread of yaws come out, the cardinal
case that the candidates cover the four directions.

Run: python examples/test_oracle_rotation_set.py
"""

import numpy as np
from pydrake.math import eq
from pydrake.symbolic import cos, logical_and, sin

from goc_mpc import GraphOfConstraints, PropagationOracle, UrAnalyticIK, UrArm, UrDhParameters
from goc_mpc._ext.configuration_spline import Block

LINK = "ee"
DH = dict(d1=0.1625, a2=-0.425, a3=-0.3922, d4=0.1333, d5=0.0997, d6=0.0996)
ALPHA = (np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0)
LIMIT = 2 * np.pi - 0.05
X0 = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0, 2.0, 2.0, 0.0])  # arm, then an unused object
TARGET = np.array([0.45, 0.10, 0.25])
PITCH = np.radians(25.0)


def make_fk(sin_, cos_):
    d = [DH["d1"], 0.0, 0.0, DH["d4"], DH["d5"], DH["d6"]]
    a = [0.0, DH["a2"], DH["a3"], 0.0, 0.0, 0.0]

    def fk(q):
        T = np.eye(4, dtype=object)
        for i in range(6):
            ct, st, ca, sa = cos_(q[i]), sin_(q[i]), np.cos(ALPHA[i]), np.sin(ALPHA[i])
            ca, sa = (0.0 if abs(ca) < 1e-12 else ca), (0.0 if abs(sa) < 1e-12 else sa)
            A = np.array([[ct, -st * ca, st * sa, a[i] * ct],
                          [st, ct * ca, -ct * sa, a[i] * st],
                          [0.0, sa, ca, d[i]],
                          [0.0, 0.0, 0.0, 1.0]], dtype=object)
            T = T @ A
        return T[:3, 3], T[:3, :3]

    return fk


FK = make_fk(np.sin, np.cos)


def fk(q):
    p, R = FK(q)
    return np.asarray(p, dtype=float), np.asarray(R, dtype=float)


def build(rotation_constraint):
    graph = GraphOfConstraints([[Block.R(6)]], [[Block.R(3)]], state_lower_bound=-LIMIT,
                               state_upper_bound=LIMIT, robot_names=["arm"], object_names=["box"],
                               workspace_dim=3)
    graph.set_robot_fk(0, LINK, FK, symbolic_fk_fn=make_fk(sin, cos))
    (node,) = graph.structure.add_nodes(1)
    graph.add_constraint(node, eq(graph.agent_link_pos(0, LINK), TARGET))
    R = np.asarray(graph.agent_link_rot(0, LINK)).reshape(3, 3)
    graph.add_constraint(node, rotation_constraint(R))
    return graph, node


def oracle():
    arm = UrArm(dh=UrDhParameters(**DH), world_T_base=np.eye(4), flange_T_link=np.eye(4), link=LINK,
                lower=np.full(6, -LIMIT), upper=np.full(6, LIMIT))
    # Enough rotations per batch (about one in six lands in the cone) to check the set is covered.
    return PropagationOracle({0: UrAnalyticIK({0: arm})}, orientation_samples=128, orientation_batches=4)


def solve(rotation_constraint):
    graph, node = build(rotation_constraint)
    guess = oracle().initialize_graph(graph, [node], X0)
    assert guess.success, (guess.violations, guess.log)
    q = guess.X[0, :6]
    (cands,) = [c for c in guess.candidates if c.node == node and c.agent == 0]
    configs = [np.asarray(c) for c in cands.configurations]
    assert cands.chosen == 0 and np.allclose(configs[0], q), (cands.chosen, q)
    dist = [np.linalg.norm(c - X0[:6]) for c in configs]
    assert dist == sorted(dist), dist
    p, R = fk(q)
    assert np.allclose(p, TARGET, atol=1e-6), p
    return q, R, configs, guess


def yaw(R):
    return np.degrees(np.arctan2(R[1, 2], R[0, 2]))


def roll_sign(R):
    # Finger axis against up x approach: which way the fingers point.
    return np.sign(np.dot(R[:, 1], np.cross([0.0, 0.0, 1.0], R[:, 2])))


def test_cone():
    cos_yaw = np.cos(np.radians(30.0)) * np.cos(PITCH)

    def cone(R):
        return logical_and(R[2, 2] == -np.sin(PITCH), R[2, 1] == 0.0, R[0, 2] >= cos_yaw)

    q, R, configs, guess = solve(cone)
    tol = 1e-6
    assert abs(R[2, 2] + np.sin(PITCH)) < tol and abs(R[2, 1]) < tol and R[0, 2] >= cos_yaw - tol, R
    rots = [fk(c)[1] for c in configs]
    for Rc in rots:
        assert abs(Rc[2, 2] + np.sin(PITCH)) < tol and abs(Rc[2, 1]) < tol and Rc[0, 2] >= cos_yaw - tol
    rolls = {roll_sign(Rc) for Rc in rots}
    yaws = [yaw(Rc) for Rc in rots]
    assert rolls == {-1.0, 1.0}, rolls
    assert max(yaws) - min(yaws) > 20.0, yaws
    print(f"cone: {len(configs)} candidates, rolls {sorted(rolls)}, yaws {min(yaws):.1f}..{max(yaws):.1f} deg, "
          f"chosen yaw {yaw(R):.1f}, |q - x0| {np.linalg.norm(q - X0[:6]):.2f}")


def test_cardinal():
    lo, hi = -np.sin(np.radians(40.0)), -np.sin(np.radians(10.0))

    def cardinal(R):
        return logical_and(R[0, 2] * R[1, 2] == 0.0, R[2, 1] == 0.0, R[2, 2] >= lo, R[2, 2] <= hi)

    q, R, configs, guess = solve(cardinal)
    tol = 1e-6
    directions = set()
    for c in configs:
        Rc = fk(c)[1]
        assert abs(Rc[0, 2] * Rc[1, 2]) < tol and abs(Rc[2, 1]) < tol and lo - tol <= Rc[2, 2] <= hi + tol, Rc
        directions.add(int(round(yaw(Rc) / 90.0)) % 4)
    assert directions == {0, 1, 2, 3}, directions
    print(f"cardinal: {len(configs)} candidates over directions {sorted(directions)}, chosen yaw {yaw(R):.1f} deg")


def test_free_yaw():
    def free_yaw(R):
        return logical_and(R[2, 2] == -np.sin(PITCH), R[2, 1] == 0.0)

    q, R, configs, guess = solve(free_yaw)
    tol = 1e-6
    assert abs(R[2, 2] + np.sin(PITCH)) < tol and abs(R[2, 1]) < tol, R
    yaws = [yaw(fk(c)[1]) for c in configs]
    assert max(yaws) - min(yaws) > 180.0, yaws
    print(f"free yaw: {len(configs)} candidates, yaws {min(yaws):.1f}..{max(yaws):.1f} deg, chosen yaw {yaw(R):.1f}")


def test_full():
    R_full = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])

    def full(R):
        return logical_and(*eq(R.flatten(), R_full.flatten()))

    q, R, configs, guess = solve(full)
    assert np.allclose(R, R_full, atol=1e-6), R
    assert any("IK ->" in line for line in guess.log), guess.log
    assert not any("rotation set" in line for line in guess.log), guess.log
    print(f"full: {len(configs)} IK branches, exact IK path")


def test_chain():
    cos_yaw = np.cos(np.radians(30.0)) * np.cos(PITCH)
    behind = np.array([-0.40, -0.15, 0.30])
    R_back = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # approach along -x
    R_full = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    graph = GraphOfConstraints([[Block.R(6)]], [[Block.R(3)]], state_lower_bound=-LIMIT,
                               state_upper_bound=LIMIT, robot_names=["arm"], object_names=["box"],
                               workspace_dim=3)
    graph.set_robot_fk(0, LINK, FK, symbolic_fk_fn=make_fk(sin, cos))
    a, b, c = graph.structure.add_nodes(3)
    graph.structure.add_edge(a, b, True)
    graph.structure.add_edge(b, c, True)
    pos = graph.agent_link_pos(0, LINK)
    R = np.asarray(graph.agent_link_rot(0, LINK)).reshape(3, 3)
    graph.add_constraint(a, logical_and(*eq(pos, behind), *eq(R.flatten(), R_back.flatten())))
    graph.add_constraint(b, eq(pos, TARGET))
    graph.add_constraint(b, logical_and(R[2, 2] == -np.sin(PITCH), R[2, 1] == 0.0, R[0, 2] >= cos_yaw))
    graph.add_constraint(c, logical_and(*eq(pos, TARGET + np.array([0.0, 0.1, 0.0])),
                                        *eq(R.flatten(), R_full.flatten())))
    guess = oracle().initialize_graph(graph, [a, b, c], X0)
    assert guess.success, (guess.violations, guess.log)
    rows = {node: guess.X[k, :6] for k, node in enumerate(guess.nodes)}
    for prev, node in ((a, b), (b, c)):
        (cands,) = [cs for cs in guess.candidates if cs.node == node and cs.agent == 0]
        configs = [np.asarray(q) for q in cands.configurations]
        to_prev = [np.linalg.norm(q - rows[prev]) for q in configs]
        assert to_prev == sorted(to_prev), (node, to_prev)
        assert cands.chosen == 0 and np.allclose(configs[0], rows[node]), node
        assert any(f"nearest node {prev}" in line for line in guess.log), guess.log
        nearest_x0 = min(configs, key=lambda q: np.linalg.norm(q - X0[:6]))
        print(f"chain: node {node} takes the candidate nearest node {prev} "
              f"(|dq| {to_prev[0]:.2f}); the one nearest x0 is {np.linalg.norm(nearest_x0 - rows[prev]):.2f} away")
    print(f"chain: A base {rows[a][0]:.2f}, B base {rows[b][0]:.2f}, C base {rows[c][0]:.2f}")


if __name__ == "__main__":
    test_cone()
    test_cardinal()
    test_free_yaw()
    test_full()
    test_chain()
    print("ALL OK")

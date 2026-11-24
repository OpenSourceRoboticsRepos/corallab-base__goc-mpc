"""PropagationOracle's dependency couplings: variables whose agents must be
chosen together, from what each value depends on.

Point agents and one point object in the plane, no IK and no collision
checker. Each case builds a small graph, runs the oracle per coupling, and
checks which variables come out coupled (the base, with no variables, is
the part every coupling shares).

Run: python examples/test_oracle_dependency_couplings.py
"""

import numpy as np
from pydrake.symbolic import logical_and

from goc_mpc import GraphOfConstraints, PropagationOracle
from goc_mpc._ext.configuration_spline import Block

R2 = [Block.R(2)]
X0 = np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0])  # robot0, robot1, box


def make_graph():
    return GraphOfConstraints([R2, R2], [R2], state_lower_bound=-5.0, state_upper_bound=5.0,
                              robot_names=["r0", "r1"], object_names=["box"], workspace_dim=2)


def at(q, xy):
    return logical_and(q[0] == xy[0], q[1] == xy[1])


def same(p, q):
    return logical_and(p[0] == q[0], p[1] == q[1])


def couplings(graph, dependency_couplings=True):
    oracle = PropagationOracle({}, per_coupling=True, dependency_couplings=dependency_couplings)
    guess = oracle.initialize_graph(graph, list(range(graph.structure.num_nodes)), X0)
    assert guess.success, guess.violations
    assert not any(line.startswith("couplings by") for line in guess.log), guess.log
    return guess, sorted(sorted(c.variables) for c in guess.couplings if len(c.variables))


def test_constant_at_every_node():
    """Fixed agents pinned at each node: nothing to enumerate, all base."""
    graph = make_graph()
    a, b = graph.add_nodes(2, ["a", "b"])
    graph.add_edge(a, b, True)
    graph.add_constraint(a, at(graph.agent_q(0), (1.0, 0.0)))
    graph.add_constraint(b, at(graph.agent_q(1), (2.0, 0.0)))
    guess, coupled = couplings(graph)
    assert coupled == [], coupled
    assert len(guess.couplings) == 1 and guess.assignments_tried == 1, guess.log
    print(f"[dependency couplings] constants: base only")


def test_one_variable_per_node():
    """Each node's variable pinned to a constant: one coupling each, two
    options each."""
    graph = make_graph()
    a, b = graph.add_nodes(2, ["a", "b"])
    graph.add_edge(a, b, True)
    r0, r1 = graph.add_variable(), graph.add_variable()
    graph.add_constraint(a, at(graph.var_agent_q(r0), (1.0, 0.0)))
    graph.add_constraint(b, at(graph.var_agent_q(r1), (2.0, 0.0)))
    guess, coupled = couplings(graph)
    assert coupled == [[r0], [r1]], coupled
    assert all(len(c.feasible) == 2 for c in guess.couplings if len(c.variables)), guess.log
    print(f"[dependency couplings] one variable per node: {coupled}")


def carry(graph, placement):
    """r0 grabs the box at a and carries it to b, where it holds it at
    (1, 1); `placement` adds the box's own constraint at b. r1 picks the box
    up at c."""
    a, b, c = graph.add_nodes(3, ["a", "b", "c"])
    graph.add_edge(a, b, True)
    graph.add_edge(b, c, True)
    r0, r1 = graph.add_variable(), graph.add_variable()
    box = graph.object_q(0)
    graph.add_constraint(a, same(graph.var_agent_q(r0), box))
    graph.add_constraint(b, at(graph.var_agent_q(r0), (1.0, 1.0)))
    graph.add_assignable_hold(a, b, r0, [0])
    placement(graph, b, box)
    graph.add_constraint(c, same(graph.var_agent_q(r1), box))
    return r0, r1


def test_chain_through_an_object():
    """Where r1 picks up depends on where r0 put the box: one coupling."""
    graph = make_graph()
    r0, r1 = carry(graph, lambda graph, node, box: None)
    _, coupled = couplings(graph)
    assert coupled == [[r0, r1]], coupled
    print(f"[dependency couplings] chain through the box: {coupled}")


def test_exact_placement_cuts_the_chain():
    """The box is pinned at b: its pose there depends on nothing, r0's hold
    only checks it, and r1 reads the pin. Two couplings (one, by
    references)."""
    graph = make_graph()
    r0, r1 = carry(graph, lambda graph, node, box: graph.add_constraint(node, at(box, (1.0, 1.0))))
    _, coupled = couplings(graph)
    assert coupled == [[r0], [r1]], coupled
    _, by_entities = couplings(graph, dependency_couplings=False)
    assert by_entities == [[r0, r1]], by_entities
    print(f"[dependency couplings] exact placement: {coupled} (by entities {by_entities})")


def test_band_placement_keeps_the_chain():
    """The box is only within a band at b: r0's hold places it, so r1 still
    depends on r0."""
    def band(graph, node, box):
        for k, c in enumerate((1.0, 1.0)):
            graph.add_constraint(node, box[k] <= c + 0.02)
            graph.add_constraint(node, box[k] >= c - 0.02)

    graph = make_graph()
    r0, r1 = carry(graph, band)
    _, coupled = couplings(graph)
    assert coupled == [[r0, r1]], coupled
    print(f"[dependency couplings] band placement: {coupled}")


def test_relation_across_an_edge():
    """r0 carries the box from a to b; r1 at c stands 0.5 beside where the
    box was at b (an edge constraint): r1 depends on r0."""
    graph = make_graph()
    a, b, c = graph.add_nodes(3, ["a", "b", "c"])
    graph.add_edge(a, b, True)
    graph.add_edge(b, c, True)
    r0, r1 = graph.add_variable(), graph.add_variable()
    graph.add_constraint(a, same(graph.var_agent_q(r0), graph.object_q(0)))
    graph.add_constraint(b, at(graph.var_agent_q(r0), (2.0, 1.0)))
    graph.add_assignable_hold(a, b, r0, [0])
    box_b, r1_c = graph.u_object_q(0), graph.v_var_agent_q(r1)
    graph.add_edge_constraint(b, c, logical_and(r1_c[0] == box_b[0] + 0.5, r1_c[1] == box_b[1]))
    for dependency_couplings in (True, False):
        guess, coupled = couplings(graph, dependency_couplings)
        assert coupled == [[r0, r1]], coupled
        j = dict(guess.assignments)[r1]
        assert np.allclose(guess.X[c][2 * j:2 * j + 2], [2.5, 1.0]), guess.X[c]
    print(f"[dependency couplings] relation across an edge: {coupled}")


def test_two_variable_node_constraint():
    """r1 appears only in a node constraint that also reads r0: it's still
    a variable of the solve, coupled to r0."""
    graph = make_graph()
    a, b = graph.add_nodes(2, ["a", "b"])
    graph.add_edge(a, b, True)
    r0, r1 = graph.add_variable(), graph.add_variable()
    graph.add_constraint(a, at(graph.var_agent_q(r0), (1.0, 0.0)))
    q0, q1 = graph.var_agent_q(r0), graph.var_agent_q(r1)
    graph.add_constraint(b, logical_and(q1[0] == q0[0] + 1.0, q1[1] == q0[1]))
    for dependency_couplings in (True, False):
        guess, coupled = couplings(graph, dependency_couplings)
        assert coupled == [[r0, r1]], coupled
        assert r1 in dict(guess.assignments), guess.assignments
    print(f"[dependency couplings] two-variable node constraint: {coupled}")


def test_edge_from_a_completed_node():
    """Only b remains: r1 at b stands 1 beside where r0's agent is now (an
    edge from a, done, reads it at x0). r0 has no remaining node, yet the
    edge couples it to r1."""
    graph = make_graph()
    a, b = graph.add_nodes(2, ["a", "b"])
    graph.add_edge(a, b, True)
    r0, r1 = graph.add_variable(), graph.add_variable()
    graph.add_constraint(a, at(graph.var_agent_q(r0), (1.0, 0.0)))
    r0_a, r1_b = graph.u_var_agent_q(r0), graph.v_var_agent_q(r1)
    graph.add_edge_constraint(a, b, logical_and(r1_b[0] == r0_a[0] + 1.0, r1_b[1] == r0_a[1]))
    for dependency_couplings in (True, False):
        oracle = PropagationOracle({}, per_coupling=True, dependency_couplings=dependency_couplings)
        guess = oracle.initialize_graph(graph, [b], X0)
        assert guess.success, guess.violations
        coupled = sorted(sorted(c.variables) for c in guess.couplings if len(c.variables))
        assert coupled == [[r0, r1]], coupled
        asg = dict(guess.assignments)
        r1_q = guess.X[0][2 * asg[r1]:2 * asg[r1] + 2]
        assert np.allclose(r1_q, X0[2 * asg[r0]:2 * asg[r0] + 2] + [1.0, 0.0]), (asg, r1_q)
    print(f"[dependency couplings] edge from a completed node: {coupled}")


if __name__ == "__main__":
    test_constant_at_every_node()
    test_one_variable_per_node()
    test_chain_through_an_object()
    test_exact_placement_cuts_the_chain()
    test_band_placement_keeps_the_chain()
    test_relation_across_an_edge()
    test_two_variable_node_constraint()
    test_edge_from_a_completed_node()
    print("all passed")

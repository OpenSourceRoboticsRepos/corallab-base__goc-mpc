#pragma once

#include <drake/solvers/mathematical_program.h>

#include "graph_of_constraints.hpp"

// Compiles a stored SymbolicNodeConstraint/SymbolicEdgeConstraint record (as
// produced by GraphOfConstraints::add_constraint / add_assignable_constraint /
// add_edge_constraint) into real Drake MathematicalProgram constraints, at
// MILPWaypointMPC build time, parameterized by the stored record so the raw
// Formula stays introspectable for the other solvers and the runtime
// evaluator.
void CompileSymbolicNodeConstraint(
	drake::solvers::MathematicalProgram& prog,
	const SubgraphOfConstraints& subgraph,
	const GraphOfConstraints& graph,
	const SymbolicNodeConstraint& rec,
	const drake::solvers::MatrixXDecisionVariable& W,
	const drake::solvers::MatrixXDecisionVariable& Assignments);

// `previous_X` (this solver's persisted per-node waypoint buffer, indexed by
// GLOBAL node id -- MILPWaypointMPC::_waypoints) is the fallback for a
// relational (non-along_edge) formula's u_node/v_node when that endpoint
// isn't in `subgraph` (it's already passed out of remaining_vertices; the
// edge is still compiled here as long as the OTHER endpoint remains -- see
// SubgraphOfConstraints' constructor). MILPWaypointMPC::Solve() keeps a passed node's
// row in `previous_X` live-rebound to the real x0 as of the cycle it passed
// (rather than merely its last-solved value), so this fallback reads the
// real state, not a stale plan.
void CompileSymbolicEdgeConstraint(
	drake::solvers::MathematicalProgram& prog,
	const SubgraphOfConstraints& subgraph,
	const GraphOfConstraints& graph,
	const SymbolicEdgeConstraint& rec,
	const drake::solvers::MatrixXDecisionVariable& W,
	const drake::solvers::MatrixXDecisionVariable& Assignments,
	const Eigen::MatrixXd& previous_X);

// Compiles an "along the edge" SymbolicEdgeConstraint (rec.along_edge) at a
// single subgraph node -- substituting the plain agent_q/object_q/var_agent_q
// placeholders at sg_node, same as a node constraint would. CompileSymbolic-
// EdgeConstraint calls this at the edge's own u_node/v_node (extra_gate =
// nullptr, unconditional besides any assignable-var assignment gating); the
// MILP build loop (BuildGraphWaypointProblem) additionally calls this
// directly for every OTHER subgraph node the edge might span, passing a
// betweenness-indicator expression as extra_gate.
void CompileAlongEdgeConstraintAtNode(
	drake::solvers::MathematicalProgram& prog,
	const SubgraphOfConstraints& subgraph,
	const GraphOfConstraints& graph,
	const SymbolicEdgeConstraint& rec,
	const drake::solvers::MatrixXDecisionVariable& W,
	const drake::solvers::MatrixXDecisionVariable& Assignments,
	int sg_node,
	const drake::symbolic::Expression* extra_gate);

// Conservative big-M: maximum absolute value any component of x could take.
double ConservativeStateBigM(const GraphOfConstraints& graph);

// Adds big-M gated linear equalities/inequalities for formula ff (a
// conjunction of Eq/Leq/Geq atoms), enforced only when every expression in
// `gates` evaluates to 1 (each gate contributes its own M*(1-gate) slack).
void AddBigMGatedFormula(drake::solvers::MathematicalProgram& prog,
                         const drake::symbolic::Formula& ff,
                         const std::vector<drake::symbolic::Expression>& gates,
                         double M);

// Raises a clear error if `formula` still has free variables `sub` doesn't
// cover (e.g. an agent_link_pos/agent_link_rot placeholder).
void RequireFullySubstituted(const drake::symbolic::Formula& formula,
                             const drake::symbolic::Substitution& sub);

// Numeric constraint-violation evaluators, used by
// GraphOfConstraints::evaluate_phi/evaluate_edge_phi.
double EvaluateSymbolicNodeConstraint(
	const GraphOfConstraints& graph,
	const SymbolicNodeConstraint& rec,
	const Eigen::VectorXd& x,
	int assigned_agent);

// Multi-variable (>1 assignable var referenced) symbolic node constraints have
// no numeric evaluator (matches the pre-refactor eval_fn_multi stub, which
// always returned 0.0) — EvaluateSymbolicNodeConstraint returns 0.0 for those.

double EvaluateSymbolicEdgeConstraint(
	const GraphOfConstraints& graph,
	const SymbolicEdgeConstraint& rec,
	const Eigen::VectorXd& x,
	const Eigen::VectorXi& var_assignments);

#include "symbolic_constraint_compiler.hpp"

#include <functional>
#include <limits>

using drake::symbolic::Expression;

namespace {

// Per-leaf (never And -- FlattenConjunction/PopulateBlockResidualGroups,
// graph_of_constraints.cpp, already reduced every formula down to its
// non-And atoms at construction time, caching the result as
// SymbolicNodeConstraint/EdgeConstraint's block_residual_groups/
// ungrouped_leaves) violation, exactly as ComputeViolation used to compute
// it inline before block grouping existed.
double ComputeLeafViolation(const drake::symbolic::Formula& f,
                            const drake::symbolic::Environment& env) {
	using drake::symbolic::FormulaKind;
	switch (f.get_kind()) {
	case FormulaKind::Eq:
		return std::abs(get_lhs_expression(f).Evaluate(env) -
		                get_rhs_expression(f).Evaluate(env));
	case FormulaKind::Leq:
		return std::max(0.0, get_lhs_expression(f).Evaluate(env) -
		                     get_rhs_expression(f).Evaluate(env));
	case FormulaKind::Geq:
		return std::max(0.0, get_rhs_expression(f).Evaluate(env) -
		                     get_lhs_expression(f).Evaluate(env));
	case FormulaKind::Lt:
		return std::max(0.0, get_lhs_expression(f).Evaluate(env) -
		                     get_rhs_expression(f).Evaluate(env));
	case FormulaKind::Gt:
		return std::max(0.0, get_rhs_expression(f).Evaluate(env) -
		                     get_lhs_expression(f).Evaluate(env));
	default:
		return f.Evaluate(env) ? 0.0 : 1.0;
	}
}

// Signed counterpart to ComputeLeafViolation -- see ComputeSignedViolation's
// own doc comment below for why this exists.
double ComputeLeafSignedViolation(const drake::symbolic::Formula& f,
                                  const drake::symbolic::Environment& env) {
	using drake::symbolic::FormulaKind;
	switch (f.get_kind()) {
	case FormulaKind::Eq:
		return std::abs(get_lhs_expression(f).Evaluate(env) -
		                get_rhs_expression(f).Evaluate(env));
	case FormulaKind::Leq:
	case FormulaKind::Lt:
		return get_lhs_expression(f).Evaluate(env) -
		       get_rhs_expression(f).Evaluate(env);
	case FormulaKind::Geq:
	case FormulaKind::Gt:
		return get_rhs_expression(f).Evaluate(env) -
		       get_lhs_expression(f).Evaluate(env);
	default:
		return f.Evaluate(env) ? -1.0 : 1.0;
	}
}

// A BlockResidualGroup's scalar violation: evaluates every component's
// (lhs, rhs) Expression pair against `env`, then reduces through
// CubicConfigurationSpline::BlockPositionDelta -- the SAME per-block
// residual add_agent_timing_segments' stability_cost and max_acc bound
// already use -- to the correct wrap-aware (Torus) or quaternion-log
// (SO3Quat/SO3Mat) tangent-space residual. Its norm is the group's
// violation: the geodesic angle between the two rotations for SO3Quat/Mat,
// the wrapped angular gap for Torus -- always >= 0, so this is shared
// as-is between ComputeViolation and ComputeSignedViolation (an Eq
// residual can never read as negative regardless -- see
// ComputeSignedViolation's own doc comment).
double ComputeGroupViolation(const BlockResidualGroup& group,
                             const drake::symbolic::Environment& env) {
	const int n = static_cast<int>(group.components.size());
	Eigen::VectorXd lhs_vals(n), rhs_vals(n);
	for (int j = 0; j < n; ++j) {
		lhs_vals(j) = group.components[j].first.Evaluate(env);
		rhs_vals(j) = group.components[j].second.Evaluate(env);
	}
	const bool is_rotation = group.type == CubicConfigurationSpline::Block::Type::SO3Quat ||
	                         group.type == CubicConfigurationSpline::Block::Type::SO3Mat;
	const CubicConfigurationSpline::BlockOffset offset{
		0, 0, n, is_rotation ? 3 : n, group.type};
	return CubicConfigurationSpline::BlockPositionDelta<double>(offset, lhs_vals, rhs_vals).norm();
}

// Combines every cached BlockResidualGroup (see that struct's own doc
// comment, graph_of_constraints.hpp, for why a manifold-block equality --
// e.g. two quaternions, or a Torus angle -- can't be evaluated correctly
// leaf-by-leaf) with every leftover ungrouped leaf, both computed ONCE at
// add_constraint/add_edge_constraint time (PopulateBlockResidualGroups),
// not re-derived from a raw Formula on every call -- this runs every
// control cycle (phi_tolerance's node-completion check).
double ComputeViolation(const std::vector<BlockResidualGroup>& groups,
                        const std::vector<drake::symbolic::Formula>& ungrouped,
                        const drake::symbolic::Environment& env) {
	double v = 0.0;
	for (const auto& group : groups) v = std::max(v, ComputeGroupViolation(group, env));
	for (const auto& leaf : ungrouped) v = std::max(v, ComputeLeafViolation(leaf, env));
	return v;
}

// Signed counterpart to ComputeViolation, for callers that compare against a
// hard tol=0.00 (GraphOfConstraintsMPC._backtrack's edge-phi check) rather
// than a small positive fuzz tolerance (phi_tolerance's node-completion
// check). ComputeViolation clips inequality residuals to >= 0, so a
// comfortably-satisfied Leq/Geq atom reads identically (0.0) to one sitting
// exactly on the boundary -- fine against tol > 0, but indistinguishable
// from "violated" against tol == 0. This version leaves the sign in place so
// "satisfied with margin" is strictly negative and passes a hard `< 0.0`
// check. Only meaningful for inequality-only formulas (see
// get_next_edge_ops's IsInequalityFormula gate) -- the Eq/default cases
// (and so every BlockResidualGroup, which only ever comes from Eq leaves)
// exist only as a safe fallback, not as an intended calling convention,
// since an exact-equality residual can never read as negative.
double ComputeSignedViolation(const std::vector<BlockResidualGroup>& groups,
                              const std::vector<drake::symbolic::Formula>& ungrouped,
                              const drake::symbolic::Environment& env) {
	double v = -std::numeric_limits<double>::infinity();
	for (const auto& group : groups) v = std::max(v, ComputeGroupViolation(group, env));
	for (const auto& leaf : ungrouped) v = std::max(v, ComputeLeafSignedViolation(leaf, env));
	return v;
}

// Inserts, into `env`, the world position and/or rotation value of every
// agent_link_pos(...)/agent_link_rot(...) placeholder (see
// GraphOfConstraints::agent_link_pos/agent_link_rot) that `formula` actually
// references -- computed via the CONCRETE fk_fn backend (graph.link_pose,
// which wraps robot_fk_registry). Mirrors PlaceholderVarFamily::InsertRange,
// just for these two families, which aren't a plain [0,n) integer range
// (keyed by (agent_id, link_name) instead) so don't fit InsertRange's
// contract directly; merged into one function (rather than one per family)
// so a formula referencing both a link's position and rotation only calls
// the (possibly Python) fk_fn once per link, not twice. Called only from the
// two Evaluate* functions below (the *runtime* evaluator -- MILPWaypointMPC's
// compiler path raises via RequireFullySubstituted instead of ever reaching
// this).
void InsertAgentLinkPoseEnv(const GraphOfConstraints& graph,
                            const drake::symbolic::Formula& formula,
                            const Eigen::VectorXd& x,
                            drake::symbolic::Environment* env,
                            const std::function<int(int)>& var_to_agent = {}) {
	const drake::symbolic::Variables free_vars = formula.GetFreeVariables();

	// (pos_family, rot_family, key, agent_id-to-run-FK-for) tuples -- the
	// concrete families keyed on (agent_id, link) resolve agent_id straight
	// off the key; the assignable var_agent_link_* families resolve it
	// through `var_to_agent` (which agent the variable was assigned).
	auto fill = [&](const PlaceholderVarFamily<std::pair<int, std::string>>& pos_fam,
	                const PlaceholderVarFamily<std::pair<int, std::string>>& rot_fam,
	                std::function<int(const std::pair<int, std::string>&)> key_agent) {
		std::set<std::pair<int, std::string>> keys;
		for (const auto& key : pos_fam.KeysReferencedBy(free_vars)) keys.insert(key);
		for (const auto& key : rot_fam.KeysReferencedBy(free_vars)) keys.insert(key);
		for (const auto& key : keys) {
			const int agent_id = key_agent(key);
			const auto [p_we, R_we] = graph.link_pose(agent_id, x, key.second);
			if (pos_fam.Contains(key)) {
				const auto& pos_vec = pos_fam.Vars(key);
				DRAKE_DEMAND(p_we.size() == pos_vec.size());
				for (int j = 0; j < pos_vec.size(); ++j) env->insert(pos_vec[j], p_we[j]);
			}
			if (rot_fam.Contains(key)) {
				const auto& rot_vec = rot_fam.Vars(key);
				DRAKE_DEMAND(R_we.size() == rot_vec.size());
				// Row-major flatten (see _agent_link_rot's doc comment).
				for (int i = 0; i < graph.workspace_dim; ++i)
					for (int j = 0; j < graph.workspace_dim; ++j)
						env->insert(rot_vec[i * graph.workspace_dim + j], R_we(i, j));
			}
		}
	};

	fill(graph._agent_link_pos, graph._agent_link_rot,
	     [](const std::pair<int, std::string>& k) { return k.first; });
	if (var_to_agent) {
		fill(graph._var_agent_link_pos, graph._var_agent_link_rot,
		     [&](const std::pair<int, std::string>& k) { return var_to_agent(k.first); });
	}
}

}  // namespace

// Conservative big-M: maximum absolute value any component of x could take.
double ConservativeStateBigM(const GraphOfConstraints& graph) {
	return graph._global_x_ub.array().abs().maxCoeff() +
	       (-graph._global_x_lb).array().abs().maxCoeff() + 1.0;
}

// Recursively adds big-M gated linear equalities/inequalities for formula ff,
// enforced only when every expression in `gates` evaluates to 1 (each gate
// contributes its own M*(1-gate) slack term, so this stays linear -- no
// bilinear "AND of two binaries" term is needed). An empty `gates` list makes
// every atom unconditional (slack=0). Shared by CompileSymbolicNodeConstraint's
// assignable-var branch and CompileAlongEdgeConstraintAtNode below.
void AddBigMGatedFormula(drake::solvers::MathematicalProgram& prog,
                         const drake::symbolic::Formula& ff,
                         const std::vector<Expression>& gates,
                         double M) {
	using drake::symbolic::FormulaKind;
	using drake::symbolic::is_conjunction;
	using drake::symbolic::is_relational;
	using drake::symbolic::get_operands;
	using drake::symbolic::get_lhs_expression;
	using drake::symbolic::get_rhs_expression;
	const double neg_inf = -std::numeric_limits<double>::infinity();

	if (is_conjunction(ff)) {
		for (const auto& sub_f : get_operands(ff)) AddBigMGatedFormula(prog, sub_f, gates, M);
		return;
	}
	if (!is_relational(ff)) return;

	Expression slack = Expression::Zero();
	for (const auto& g : gates) slack += M * (1.0 - g);

	Expression e = get_lhs_expression(ff) - get_rhs_expression(ff);
	if (ff.get_kind() == FormulaKind::Eq) {
		prog.AddLinearConstraint(e - slack, neg_inf, 0.0);
		prog.AddLinearConstraint(-e - slack, neg_inf, 0.0);
	} else if (ff.get_kind() == FormulaKind::Geq) {
		prog.AddLinearConstraint(-e - slack, neg_inf, 0.0);
	} else if (ff.get_kind() == FormulaKind::Leq) {
		prog.AddLinearConstraint(e - slack, neg_inf, 0.0);
	}
}

// Raises a clear error if `formula` still has free variables `sub` doesn't
// cover -- the case for a formula referencing agent_link_pos(...)/
// agent_link_rot(...) (see GraphOfConstraints::agent_link_pos/
// agent_link_rot), which none of this file's Substitution maps populate
// (MILP's linear program has no way to represent arbitrary forward
// kinematics; GCSWaypointMPC substitutes the registered symbolic FK before
// calling this, except on a relational edge constraint). Without this
// check, an unresolved placeholder would instead surface much later as an
// opaque Drake failure deep inside MathematicalProgram::AddConstraint.
void RequireFullySubstituted(const drake::symbolic::Formula& formula,
                             const drake::symbolic::Substitution& sub) {
	for (const auto& var : formula.GetFreeVariables()) {
		if (sub.contains(var)) continue;
		throw std::runtime_error(fmt::format(
			"MILPWaypointMPC cannot compile a constraint referencing placeholder "
			"variable '{}' -- this is almost certainly an agent_link_pos / "
			"agent_link_rot (or its assignable var_agent_link_pos / "
			"var_agent_link_rot) forward-kinematics placeholder, which "
			"this solver doesn't support here. GCSWaypointMPC and SCIPWaypointMPC "
			"compile one in a node constraint when its agent has a symbolic FK "
			"(set_robot_fk's symbolic_fk_fn).",
			var.get_name()));
	}
}

void CompileSymbolicNodeConstraint(
	drake::solvers::MathematicalProgram& prog,
	const SubgraphOfConstraints& subgraph,
	const GraphOfConstraints& graph,
	const SymbolicNodeConstraint& rec,
	const drake::solvers::MatrixXDecisionVariable& W,
	const drake::solvers::MatrixXDecisionVariable& Assignments) {

	const int n_agents = graph.num_agents;
	const int n_objects = graph.num_objects;

	if (!rec.multi_var_ids.empty()) {
		// Multi-variable disjunction: enumerate all n_agents^k combos and emit Or.
		const int sg_node = subgraph.subgraph_id(rec.node);
		const int k = static_cast<int>(rec.multi_var_ids.size());
		std::vector<int> combo(k, 0);

		drake::symbolic::Formula f_or;
		bool first = true;

		auto advance = [&]() -> bool {
			for (int p = k - 1; p >= 0; --p) {
				if (++combo[p] < n_agents) return true;
				combo[p] = 0;
			}
			return false;
		};

		do {
			drake::symbolic::Substitution sub;
			for (int p = 0; p < k; ++p) {
				const auto& pvec = graph._var_agent_q.Vars(rec.multi_var_ids[p]);
				for (int j = 0; j < pvec.size(); ++j)
					sub[pvec[j]] = Expression(W(sg_node, graph.agent_col_offset(combo[p]) + j));
			}
			graph._agent_q.SubstituteRange(&sub, n_agents, [&](int ag, int j) {
				return Expression(W(sg_node, graph.agent_col_offset(ag) + j)); });
			graph._object_q.SubstituteRange(&sub, n_objects, [&](int o, int j) {
				return Expression(W(sg_node, graph.object_col_offset(o) + j)); });
			graph._param.SubstituteRange(&sub, graph.num_params(), [&](int p, int) {
				return Expression(graph.view_param_values()(p)); });
			RequireFullySubstituted(rec.formula, sub);
			drake::symbolic::Formula f_sub = rec.formula.Substitute(sub);
			if (first) { f_or = f_sub; first = false; }
			else        f_or = f_or || f_sub;
		} while (advance());

		prog.AddConstraint(f_or);
		return;
	}

	if (rec.var_id.has_value()) {
		const int var = rec.var_id.value();
		const int sg_node = subgraph.subgraph_id(rec.node);
		const int variable_k = subgraph.subgraph_variable_id(var);
		if (variable_k < 0) return;

		const auto& var_agent_vars = graph._var_agent_q.Vars(var);
		const double M_sym = ConservativeStateBigM(graph);

		for (int i = 0; i < n_agents; ++i) {
			drake::symbolic::Substitution sub;
			for (int j = 0; j < var_agent_vars.size(); ++j)
				sub[var_agent_vars[j]] = Expression(W(sg_node, graph.agent_col_offset(i) + j));
			graph._agent_q.SubstituteRange(&sub, n_agents, [&](int kk, int j) {
				return Expression(W(sg_node, graph.agent_col_offset(kk) + j)); });
			graph._object_q.SubstituteRange(&sub, n_objects, [&](int o, int j) {
				return Expression(W(sg_node, graph.object_col_offset(o) + j)); });
			graph._param.SubstituteRange(&sub, graph.num_params(), [&](int p, int) {
				return Expression(graph.view_param_values()(p)); });
			RequireFullySubstituted(rec.formula, sub);
			drake::symbolic::Formula f_sub = rec.formula.Substitute(sub);
			Expression s = Assignments(variable_k, i);
			AddBigMGatedFormula(prog, f_sub, {s}, M_sym);
		}

		// Exactly one agent is assigned to this variable.
		{
			Expression sum_A = Expression::Zero();
			for (int ia = 0; ia < n_agents; ++ia) sum_A += Assignments(variable_k, ia);
			prog.AddLinearEqualityConstraint(sum_A, 1.0);
		}
		return;
	}

	// Plain node constraint (no assignable var placeholders referenced).
	const int sg_node = subgraph.subgraph_id(rec.node);
	drake::symbolic::Substitution sub;
	graph._agent_q.SubstituteRange(&sub, n_agents, [&](int i, int j) {
		return Expression(W(sg_node, graph.agent_col_offset(i) + j)); });
	graph._object_q.SubstituteRange(&sub, n_objects, [&](int o, int j) {
		return Expression(W(sg_node, graph.object_col_offset(o) + j)); });
	graph._param.SubstituteRange(&sub, graph.num_params(), [&](int p, int) {
		return Expression(graph.view_param_values()(p)); });
	RequireFullySubstituted(rec.formula, sub);
	prog.AddConstraint(rec.formula.Substitute(sub));
}

void CompileAlongEdgeConstraintAtNode(
	drake::solvers::MathematicalProgram& prog,
	const SubgraphOfConstraints& subgraph,
	const GraphOfConstraints& graph,
	const SymbolicEdgeConstraint& rec,
	const drake::solvers::MatrixXDecisionVariable& W,
	const drake::solvers::MatrixXDecisionVariable& Assignments,
	int sg_node,
	const Expression* extra_gate) {

	const int n_agents = graph.num_agents;
	const int n_objects = graph.num_objects;

	if (rec.var_id.has_value()) {
		const int var = rec.var_id.value();
		const int variable_k = subgraph.subgraph_variable_id(var);
		if (variable_k < 0) return;

		const auto& var_agent_vars = graph._var_agent_q.Vars(var);
		const double M_sym = ConservativeStateBigM(graph);

		for (int i = 0; i < n_agents; ++i) {
			drake::symbolic::Substitution sub;
			for (int j = 0; j < var_agent_vars.size(); ++j)
				sub[var_agent_vars[j]] = Expression(W(sg_node, graph.agent_col_offset(i) + j));
			graph._agent_q.SubstituteRange(&sub, n_agents, [&](int kk, int j) {
				return Expression(W(sg_node, graph.agent_col_offset(kk) + j)); });
			graph._object_q.SubstituteRange(&sub, n_objects, [&](int o, int j) {
				return Expression(W(sg_node, graph.object_col_offset(o) + j)); });
			graph._param.SubstituteRange(&sub, graph.num_params(), [&](int p, int) {
				return Expression(graph.view_param_values()(p)); });
			RequireFullySubstituted(rec.formula, sub);
			drake::symbolic::Formula f_sub = rec.formula.Substitute(sub);
			std::vector<Expression> gates = {Assignments(variable_k, i)};
			if (extra_gate) gates.push_back(*extra_gate);
			AddBigMGatedFormula(prog, f_sub, gates, M_sym);
		}
		return;
	}

	// Literal-agent / object-only formula.
	drake::symbolic::Substitution sub;
	graph._agent_q.SubstituteRange(&sub, n_agents, [&](int i, int j) {
		return Expression(W(sg_node, graph.agent_col_offset(i) + j)); });
	graph._object_q.SubstituteRange(&sub, n_objects, [&](int o, int j) {
		return Expression(W(sg_node, graph.object_col_offset(o) + j)); });
	graph._param.SubstituteRange(&sub, graph.num_params(), [&](int p, int) {
		return Expression(graph.view_param_values()(p)); });
	RequireFullySubstituted(rec.formula, sub);
	drake::symbolic::Formula f_sub = rec.formula.Substitute(sub);

	if (!extra_gate) {
		prog.AddConstraint(f_sub);
	} else {
		AddBigMGatedFormula(prog, f_sub, {*extra_gate}, ConservativeStateBigM(graph));
	}
}

void CompileSymbolicEdgeConstraint(
	drake::solvers::MathematicalProgram& prog,
	const SubgraphOfConstraints& subgraph,
	const GraphOfConstraints& graph,
	const SymbolicEdgeConstraint& rec,
	const drake::solvers::MatrixXDecisionVariable& W,
	const drake::solvers::MatrixXDecisionVariable& Assignments,
	const Eigen::MatrixXd& previous_X) {

	if (rec.along_edge) {
		// Endpoints only -- re-application at interior subgraph nodes the
		// edge might span (betweenness-gated) is driven by the MILP build
		// loop (BuildGraphWaypointProblem), which calls
		// CompileAlongEdgeConstraintAtNode directly with a betweenness gate.
		const int sg_u_node = subgraph.subgraph_id(rec.u_node);
		const int sg_v_node = subgraph.subgraph_id(rec.v_node);
		if (sg_u_node >= 0) CompileAlongEdgeConstraintAtNode(prog, subgraph, graph, rec, W, Assignments, sg_u_node, nullptr);
		if (sg_v_node >= 0) CompileAlongEdgeConstraintAtNode(prog, subgraph, graph, rec, W, Assignments, sg_v_node, nullptr);
		return;
	}

	const int n_agents = graph.num_agents;
	const int n_objects = graph.num_objects;

	const int sg_u_node = subgraph.subgraph_id(rec.u_node);
	const int sg_v_node = subgraph.subgraph_id(rec.v_node);

	// A relational formula's u/v side is normally a live decision-variable
	// row (W(sg_node, ...)) -- but this edge is compiled as soon as EITHER
	// endpoint remains (see SubgraphOfConstraints' constructor), so the
	// OTHER endpoint may have already passed out of remaining_vertices, in
	// which case subgraph_id returns -1 and there's no W row for it.
	// Substitute previous_X's row instead (a numeric constant) -- see this
	// function's header comment for why that's the real, live-rebound
	// state rather than a stale plan.
	auto row_expr = [&](int sg_node, int node, int col) -> Expression {
		return sg_node >= 0 ? Expression(W(sg_node, col)) : Expression(previous_X(node, col));
	};

	drake::symbolic::Substitution sub;
	graph._agent_q_u.SubstituteRange(&sub, n_agents, [&](int i, int j) {
		return row_expr(sg_u_node, rec.u_node, graph.agent_col_offset(i) + j); });
	graph._agent_q_v.SubstituteRange(&sub, n_agents, [&](int i, int j) {
		return row_expr(sg_v_node, rec.v_node, graph.agent_col_offset(i) + j); });
	graph._object_q_u.SubstituteRange(&sub, n_objects, [&](int o, int j) {
		return row_expr(sg_u_node, rec.u_node, graph.object_col_offset(o) + j); });
	graph._object_q_v.SubstituteRange(&sub, n_objects, [&](int o, int j) {
		return row_expr(sg_v_node, rec.v_node, graph.object_col_offset(o) + j); });
	graph._param.SubstituteRange(&sub, graph.num_params(), [&](int p, int) {
		return Expression(graph.view_param_values()(p)); });
	RequireFullySubstituted(rec.formula, sub);
	prog.AddConstraint(rec.formula.Substitute(sub));
}

double EvaluateSymbolicNodeConstraint(
	const GraphOfConstraints& graph,
	const SymbolicNodeConstraint& rec,
	const Eigen::VectorXd& x,
	int assigned_agent) {

	if (!rec.multi_var_ids.empty()) {
		// Matches the pre-refactor eval_fn_multi stub (always 0.0).
		return 0.0;
	}

	const int n_agents = graph.num_agents;
	const int n_objects = graph.num_objects;

	drake::symbolic::Environment env;
	if (rec.var_id.has_value()) {
		const auto& var_agent_vars = graph._var_agent_q.Vars(rec.var_id.value());
		for (int j = 0; j < var_agent_vars.size(); ++j)
			env.insert(var_agent_vars[j], x[graph.agent_col_offset(assigned_agent) + j]);
	}
	graph._agent_q.InsertRange(&env, n_agents, [&](int i, int j) { return x[graph.agent_col_offset(i) + j]; });
	graph._object_q.InsertRange(&env, n_objects, [&](int o, int j) {
		return x[graph.object_col_offset(o) + j]; });
	graph._param.InsertRange(&env, graph.num_params(), [&](int p, int) { return graph.view_param_values()(p); });
	// A node assignable constraint has exactly one variable (rec.var_id), so
	// every var_agent_link_*(var, ...) placeholder resolves to this phi's
	// own assigned agent.
	InsertAgentLinkPoseEnv(graph, rec.formula, x, &env,
	                       [assigned_agent](int) { return assigned_agent; });
	return ComputeViolation(rec.block_residual_groups, rec.ungrouped_leaves, env);
}

double EvaluateSymbolicEdgeConstraint(
	const GraphOfConstraints& graph,
	const SymbolicEdgeConstraint& rec,
	const Eigen::VectorXd& x,
	const Eigen::VectorXi& var_assignments) {

	const int n_agents = graph.num_agents;
	const int n_objects = graph.num_objects;

	drake::symbolic::Environment env;

	if (rec.along_edge) {
		// "Along the edge" formulas only ever reference the plain
		// agent_q/object_q/var_agent_q placeholder set (see
		// add_edge_constraint) -- a single joint configuration snapshot
		// substitutes them all, same as a node constraint's evaluator.
		if (rec.var_id.has_value()) {
			const auto& var_agent_vars = graph._var_agent_q.Vars(rec.var_id.value());
			const int assigned_agent = var_assignments(rec.var_id.value());
			for (int j = 0; j < var_agent_vars.size(); ++j)
				env.insert(var_agent_vars[j], x[graph.agent_col_offset(assigned_agent) + j]);
		}
		graph._agent_q.InsertRange(&env, n_agents, [&](int i, int j) { return x[graph.agent_col_offset(i) + j]; });
		graph._object_q.InsertRange(&env, n_objects, [&](int o, int j) {
			return x[graph.object_col_offset(o) + j]; });
		graph._param.InsertRange(&env, graph.num_params(), [&](int p, int) { return graph.view_param_values()(p); });
		InsertAgentLinkPoseEnv(graph, rec.formula, x, &env,
		                       [&](int v) { return var_assignments(v); });
		return ComputeSignedViolation(rec.block_residual_groups, rec.ungrouped_leaves, env);
	}

	// Relational formula coupling u_agent_q/u_object_q (u side) and
	// v_agent_q/v_object_q (v side). Runtime backtracking only ever has one
	// observed state (the current x), not the two separate solved waypoints
	// add_edge_constraint's formula was written against for u_node/v_node --
	// so both sides substitute from that same x. That's moot in practice for
	// a purely relational formula (e.g. the rigid-transport equality), which
	// collapses to a tautology here, since get_next_edge_ops only ever
	// routes inequality-only formulas through evaluate_edge_phi's tol=0.00
	// backtracking path (see IsInequalityFormula there); an equality edge
	// phi's invariant isn't observable from a single snapshot anyway.
	graph._agent_q_u.InsertRange(&env, n_agents, [&](int i, int j) { return x[graph.agent_col_offset(i) + j]; });
	graph._agent_q_v.InsertRange(&env, n_agents, [&](int i, int j) { return x[graph.agent_col_offset(i) + j]; });
	graph._object_q_u.InsertRange(&env, n_objects, [&](int o, int j) {
		return x[graph.object_col_offset(o) + j]; });
	graph._object_q_v.InsertRange(&env, n_objects, [&](int o, int j) {
		return x[graph.object_col_offset(o) + j]; });
	graph._param.InsertRange(&env, graph.num_params(), [&](int p, int) { return graph.view_param_values()(p); });
	return ComputeSignedViolation(rec.block_residual_groups, rec.ungrouped_leaves, env);
}

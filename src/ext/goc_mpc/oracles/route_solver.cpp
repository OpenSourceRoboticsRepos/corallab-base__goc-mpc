#include "route_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include <drake/solvers/gurobi_solver.h>
#include <drake/solvers/solve.h>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include "../graph_of_constraints.hpp"
#include "../waypoint_common.hpp"

using drake::solvers::MathematicalProgram;
using drake::solvers::MatrixXDecisionVariable;
using drake::solvers::VectorXDecisionVariable;
using drake::symbolic::Expression;

ArcCost DistanceArcCost(bool l1) {
	return [l1](int, const Eigen::MatrixXd& from, const Eigen::MatrixXd& to) -> Eigen::VectorXd {
		const Eigen::MatrixXd d = to - from;
		return l1 ? Eigen::VectorXd(d.cwiseAbs().rowwise().sum()) : Eigen::VectorXd(d.rowwise().norm());
	};
}

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kMinStep = 1e-3;

// One selectable option: a feasible assignment of a group (a coupling's, or
// with no couplings the whole graph's).
struct Option {
	int group;
	const AssignmentGuess* guess;
	// The object cells (object, node) it covers; null: every column.
	const std::vector<std::pair<int, int>>* objects;
};

// An ordering guard as a RouteGuard over the subgraph's variable rows.
RouteGuard TranslateGuard(const drake::symbolic::Formula& f, const GraphOfConstraints& graph,
			  const SubgraphOfConstraints& subgraph) {
	using drake::symbolic::FormulaKind;
	RouteGuard g;
	switch (f.get_kind()) {
	case FormulaKind::Eq: {
		const Expression& lhs = drake::symbolic::get_lhs_expression(f);
		const Expression& rhs = drake::symbolic::get_rhs_expression(f);
		auto var_of = [&](const Expression& e) -> int {
			if (!drake::symbolic::is_variable(e)) return -1;
			const auto it = graph._sym_id_to_variable_id.find(drake::symbolic::get_variable(e).get_id());
			return it == graph._sym_id_to_variable_id.end() ? -1 : it->second;
		};
		if (const int r0 = var_of(lhs), r1 = var_of(rhs); r0 >= 0 && r1 >= 0) {
			g.kind = RouteGuard::Kind::kSameAgent;
			g.a = subgraph.subgraph_variable_id(r0);
			g.b = subgraph.subgraph_variable_id(r1);
			if (g.a < 0 || g.b < 0)
				throw std::invalid_argument("SolveRoutes: an ordering's condition names a variable not in the solve");
			return g;
		}
		for (const auto& [var_expr, val_expr] : {std::pair{lhs, rhs}, std::pair{rhs, lhs}}) {
			if (!drake::symbolic::is_variable(var_expr)) continue;
			const auto it = graph._sym_id_to_binary_cond_id.find(drake::symbolic::get_variable(var_expr).get_id());
			if (it == graph._sym_id_to_binary_cond_id.end()) continue;
			g.kind = RouteGuard::Kind::kBinary;
			g.a = it->second;
			g.value = val_expr.Evaluate() == 1.0;
			return g;
		}
		throw std::runtime_error("Unsupported Eq atom in conditional edge formula");
	}
	case FormulaKind::And:
	case FormulaKind::Or:
		g.kind = f.get_kind() == FormulaKind::And ? RouteGuard::Kind::kAnd : RouteGuard::Kind::kOr;
		for (const auto& sub : drake::symbolic::get_operands(f)) g.operands.push_back(TranslateGuard(sub, graph, subgraph));
		return g;
	case FormulaKind::Not:
		g.kind = RouteGuard::Kind::kNot;
		g.operands.push_back(TranslateGuard(drake::symbolic::get_operand(f), graph, subgraph));
		return g;
	default:
		throw std::runtime_error("Unsupported FormulaKind in conditional edge ordering");
	}
}

// Whether every assignable variable `f` names is in the solve.
bool Resolvable(const drake::symbolic::Formula& f, const GraphOfConstraints& graph,
		const SubgraphOfConstraints& subgraph) {
	for (const auto& sym : f.GetFreeVariables()) {
		const auto it = graph._sym_id_to_variable_id.find(sym.get_id());
		if (it != graph._sym_id_to_variable_id.end() && subgraph.subgraph_variable_id(it->second) < 0) return false;
	}
	return true;
}

// The start `previous` gives, where it still applies (route_solver.hpp).
std::optional<RouteStart> StartFrom(const RouteSolution& previous, const RouteInstance& in,
				    const std::vector<Option>& choices, const SubgraphOfConstraints& subgraph,
				    std::vector<std::string>& log) {
	RouteStart start;
	start.options.assign(in.n_groups, -1);
	for (size_t f = 0; f < choices.size(); ++f) {
		int& g = start.options[choices[f].group];
		if (g >= 0) continue;
		bool agrees = true;
		for (const auto& [var, j] : choices[f].guess->assignments) {
			const auto it = previous.assignments.find(var);
			agrees = agrees && (it == previous.assignments.end() || it->second == j);
		}
		if (agrees) g = static_cast<int>(f);
	}
	if (!std::all_of(start.options.begin(), start.options.end(), [](int f) { return f >= 0; })) {
		log.push_back("start: the previous assignment matches no option of some group");
		return std::nullopt;
	}
	const int sink = in.n_routing - 1;
	start.routes.assign(in.n_agents, {});
	for (int j = 0; j < in.n_agents; ++j) {
		std::set<int> visit;
		for (int f : start.options)
			for (int ri : in.option_visits[f][j]) visit.insert(ri);
		std::vector<int> seq{0};
		if (j < static_cast<int>(previous.routes.size()))
			for (int node : previous.routes[j]) {
				const int sg = subgraph.subgraph_id(node);
				if (sg >= 0 && visit.contains(sg + 1)) seq.push_back(sg + 1);
			}
		if (seq.size() != visit.size() + 1) continue;
		seq.push_back(sink);
		std::set<std::pair<int, int>> have;
		for (const RouteArc& arc : in.arcs[j]) have.insert({arc.a, arc.b});
		bool ok = true;
		for (size_t i = 0; ok && i + 1 < seq.size(); ++i) ok = have.contains({seq[i], seq[i + 1]});
		if (ok) start.routes[j] = std::move(seq);
	}
	return start;
}

void WriteInstance(const char* path, const RouteInstance& in) {
	std::FILE* fp = std::fopen(path, "w");
	if (fp == nullptr) throw std::runtime_error(fmt::format("SolveRoutes: can't write {}", path));
	std::vector<int> nodes(in.node_of.begin() + 1, in.node_of.end() - 1);
	fmt::print(fp, "{{\"n_agents\": {}, \"n_routing\": {}, \"min_step\": {}, \"node_of\": [{}], \"dwell\": [{}],\n",
		   in.n_agents, in.n_routing, in.min_step, fmt::join(nodes, ", "), fmt::join(in.dwell, ", "));
	fmt::print(fp, " \"options\": [\n");
	const int F = static_cast<int>(in.option_group.size());
	for (int f = 0; f < F; ++f) {
		std::vector<std::string> asg, vis;
		for (const auto& [var, row] : in.var_row)
			for (const auto& [r, j] : in.option_assignments[f])
				if (r == row) asg.push_back(fmt::format("\"{}\": {}", var, j));
		for (int j = 0; j < in.n_agents; ++j) vis.push_back(fmt::format("[{}]", fmt::join(in.option_visits[f][j], ", ")));
		fmt::print(fp, "  {{\"group\": {}, \"assignments\": {{{}}}, \"visits\": [{}]}}{}\n", in.option_group[f],
			   fmt::join(asg, ", "), fmt::join(vis, ", "), f + 1 < F ? "," : "");
	}
	fmt::print(fp, " ],\n \"arcs\": [\n");
	for (int j = 0; j < in.n_agents; ++j) {
		std::vector<std::string> a;
		for (const RouteArc& arc : in.arcs[j]) a.push_back(fmt::format("[{}, {}, {}]", arc.a, arc.b, arc.length));
		fmt::print(fp, "  [{}]{}\n", fmt::join(a, ", "), j + 1 < in.n_agents ? "," : "");
	}
	fmt::print(fp, " ]}}\n");
	std::fclose(fp);
}

}  // namespace

RouteSolution SolveRoutes(const GraphOfConstraints& graph, const InitialGuess& guess, const Eigen::VectorXd& x0,
			  const ArcCost& arc_cost, bool min_max, double length_weight, const RouteSolverOptions& options,
			  const RouteSolution* previous, const CollisionChecker* checker) {
	const auto t0 = std::chrono::steady_clock::now();
	if (x0.size() != graph.total_dim)
		throw std::invalid_argument(fmt::format("SolveRoutes: x0 has {} entries, the graph's state {}", x0.size(),
							graph.total_dim));
	RouteSolution out;
	out.nodes = guess.nodes;
	const std::vector<int>& nodes = guess.nodes;
	const int n_A = graph.num_agents;

	// What the solve selects from: one option per group. With per-coupling
	// choices (guess.couplings), a group per coupling, an option per
	// feasible assignment of its variables, covering the coupling's object cells
	// and its agents' visits; otherwise one group of the whole feasible
	// assignments.
	std::vector<Option> choices;
	int n_groups = 0;
	if (!guess.couplings.empty()) {
		for (const CouplingOptions& c : guess.couplings) {
			if (c.feasible.empty()) {
				out.log.push_back(fmt::format("coupling of variables {} has no feasible option", c.variables));
				return out;
			}
			for (const AssignmentGuess& o : c.feasible) choices.push_back({n_groups, &o, &c.object_nodes});
			++n_groups;
		}
	} else {
		if (guess.feasible.empty()) {
			out.log.push_back("no feasible assignment in the guess");
			return out;
		}
		for (const AssignmentGuess& o : guess.feasible) choices.push_back({0, &o, nullptr});
		n_groups = 1;
	}
	const int F = static_cast<int>(choices.size());
	const SubgraphOfConstraints subgraph(const_cast<GraphOfConstraints*>(&graph), nodes);
	const RoutingPresolve presolve = BuildRoutingPresolve(graph, subgraph);
	const int n_V = subgraph.num_nodes();
	const int n_N = n_V + 2, sink = n_N - 1;
	std::vector<int> row_of(n_V, -1);

	RouteInstance in;
	in.n_agents = n_A;
	in.n_routing = n_N;
	in.n_groups = n_groups;
	in.n_vars = subgraph.num_variables();
	in.n_binaries = static_cast<int>(graph._binary_cond_sym_vars.size());
	in.min_step = kMinStep;
	in.min_max = min_max;
	in.length_weight = length_weight;
	in.node_of.assign(n_N, -1);
	for (size_t r = 0; r < nodes.size(); ++r) {
		const int sg = subgraph.subgraph_id(nodes[r]);
		if (sg >= 0) in.node_of[sg + 1] = nodes[r], row_of[sg] = static_cast<int>(r);
	}
	in.dwell.assign(n_N, 0.0);
	for (int ri = 1; ri < sink; ++ri) in.dwell[ri] = graph.get_node_dwell(in.node_of[ri]);
	auto agent_q = [&](const Eigen::MatrixXd& X, int r, int j) -> Eigen::VectorXd {
		return X.row(r).segment(graph.agent_col_offset(j), graph.robot_ambient_dim(j)).transpose();
	};

	// Options: their groups, the agents they give the rows, and their visits.
	// One configuration per (node, agent): the first option's that has the
	// agent there.
	for (const auto& [var, row] : subgraph._variable_to_subgraph_variable_id) in.var_row[var] = row;
	std::vector<std::vector<Eigen::VectorXd>> q(n_V, std::vector<Eigen::VectorXd>(n_A));
	in.option_group.resize(F);
	in.option_assignments.resize(F);
	in.option_visits.assign(F, std::vector<std::vector<int>>(n_A));
	for (int f = 0; f < F; ++f) {
		const AssignmentGuess& fa = *choices[f].guess;
		if (fa.X.rows() != static_cast<int>(nodes.size()) || fa.X.cols() != graph.total_dim)
			throw std::invalid_argument("SolveRoutes: a feasible guess's X doesn't match the guess's nodes");
		in.option_group[f] = choices[f].group;
		for (const auto& [var, j] : fa.assignments)
			if (const auto it = in.var_row.find(var); it != in.var_row.end())
				in.option_assignments[f].push_back({it->second, j});
		for (int j = 0; j < n_A; ++j) {
			std::vector<bool> seen(n_V, false);
			for (int node : fa.routes.at(j)) {
				const int sg = subgraph.subgraph_id(node);
				if (sg < 0 || seen[sg]) continue;
				seen[sg] = true;
				const Eigen::VectorXd qj = agent_q(fa.X, row_of[sg], j);
				if (q[sg][j].size() == 0) q[sg][j] = qj;
				else if (!q[sg][j].isApprox(qj, 1e-9))
					out.log.push_back(fmt::format("node {} agent {}: assignments place it differently; using the "
								      "first's configuration",
								      in.node_of[sg + 1], j));
			}
			for (int sg = 0; sg < n_V; ++sg)
				if (seen[sg]) in.option_visits[f][j].push_back(sg + 1);
		}
	}
	// The rows' rules: allowed agents, commitments, pairs that differ.
	in.allowed_agents.assign(in.n_vars, {});
	in.committed.assign(in.n_vars, -1);
	for (const auto& [var, allowed] : graph.var_candidates)
		if (const int row = subgraph.subgraph_variable_id(var); row >= 0) in.allowed_agents[row] = allowed;
	for (const auto& [var, agent] : graph.committed_assignments)
		if (const int row = subgraph.subgraph_variable_id(var); row >= 0) in.committed[row] = agent;
	for (const auto& [v1, v2] : graph.var_ineq_pairs) {
		const int r1 = subgraph.subgraph_variable_id(v1), r2 = subgraph.subgraph_variable_id(v2);
		if (r1 >= 0 && r2 >= 0) in.distinct_rows.push_back({r1, r2});
	}

	// Per agent: arcs between the nodes it can visit, each priced (arcs into
	// the sink cost nothing).
	in.arcs.assign(n_A, {});
	for (int j = 0; j < n_A; ++j) {
		const int d = graph.robot_ambient_dim(j);
		const Eigen::VectorXd start = x0.segment(graph.agent_col_offset(j), d);
		std::vector<int> can;  // routing indices of nodes the agent may visit
		for (int sg = 0; sg < n_V; ++sg)
			if (q[sg][j].size() > 0) can.push_back(sg + 1);
		auto config = [&](int ri) -> const Eigen::VectorXd& { return ri == 0 ? start : q[ri - 1][j]; };
		std::vector<int> tails = can, heads = can;
		tails.insert(tails.begin(), 0);
		heads.push_back(sink);
		std::vector<RouteArc>& mine = in.arcs[j];
		for (int a : tails)
			for (int b : heads)
				if (a != b && presolve.arc_allowed(j, a, b)) mine.push_back({a, b, 0.0});
		// Every priced arc's cost in one call.
		std::vector<int> priced;
		for (size_t k = 0; k < mine.size(); ++k)
			if (mine[k].b != sink) priced.push_back(static_cast<int>(k));
		if (!priced.empty()) {
			Eigen::MatrixXd from(priced.size(), d), to(priced.size(), d);
			for (size_t r = 0; r < priced.size(); ++r) {
				from.row(r) = config(mine[priced[r]].a).transpose();
				to.row(r) = config(mine[priced[r]].b).transpose();
			}
			const Eigen::VectorXd c = arc_cost(j, from, to);
			if (c.size() != static_cast<int>(priced.size()) || !c.allFinite())
				throw std::runtime_error(fmt::format("SolveRoutes: agent {}'s arc costs are malformed", j));
			for (size_t r = 0; r < priced.size(); ++r) mine[priced[r]].length = c(r);
		}
	}

	// Orderings, as AddOrderingConstraints reads them: t(v) >= t(u) +
	// dwell(u) + the edge's minimum time delta, hard or while its condition
	// holds; one into a node already done (u remaining) forbids its condition.
	auto separation = [&](int u, int v) {
		const auto it = graph.edge_to_min_tau_map.find({u, v});
		return graph.get_node_dwell(u) + (it == graph.edge_to_min_tau_map.end() ? 0.0 : it->second);
	};
	for (const auto& edge : subgraph.structure.edges()) {
		const int su = subgraph.subgraph_id(edge.u), sv = subgraph.subgraph_id(edge.e->to);
		if (su >= 0 && sv >= 0) in.orderings.push_back({su + 1, sv + 1, separation(edge.u, edge.e->to), false, {}});
	}
	// An ordering out of a completed node releases its target: from the
	// depot (time 0), the separation counted from the completion.
	for (const auto& [u, done] : options.completed_at) {
		if (u < 0 || u >= graph.structure.num_nodes() || subgraph.subgraph_id(u) >= 0) continue;
		for (const auto& edge : graph.structure.neighbors(u)) {
			const int sv = subgraph.subgraph_id(edge.to);
			const double after = done + separation(u, edge.to);
			if (sv >= 0 && after > 0.0) in.orderings.push_back({0, sv + 1, after, false, {}});
		}
	}
	for (const auto& [uv, formula] : graph._conditional_ordering_map) {
		const int su = subgraph.subgraph_id(uv.first), sv = subgraph.subgraph_id(uv.second);
		if (su >= 0 && sv >= 0)
			in.orderings.push_back({su + 1, sv + 1, separation(uv.first, uv.second), true,
						TranslateGuard(formula, graph, subgraph)});
		else if (su >= 0 && Resolvable(formula, graph, subgraph))
			in.forbidden.push_back(TranslateGuard(formula, graph, subgraph));
	}
	// `horizon` bounds every timestamp: each stop's costliest incoming arc
	// and dwell, plus every delta.
	{
		std::vector<double> costliest_in(n_N, 0.0);
		for (const auto& mine : in.arcs)
			for (const RouteArc& arc : mine)
				costliest_in[arc.b] = std::max(costliest_in[arc.b], std::max(arc.length, kMinStep));
		in.horizon = 1.0;
		for (int ri = 1; ri < n_N; ++ri) in.horizon += costliest_in[ri] + in.dwell[ri];
		for (const auto& [uv, delta] : graph.edge_to_min_tau_map) in.horizon += delta;
	}
	// Occupancy: every pair of agents' configurations at different nodes
	// closer than the margin.
	if (options.occupancy_margin >= 0.0) {
		if (checker == nullptr) throw std::invalid_argument("SolveRoutes: occupancy needs a collision checker");
		if (options.backend != RouteBackend::kCpSat)
			throw std::invalid_argument("SolveRoutes: occupancy needs the CP-SAT backend");
		const auto check0 = std::chrono::steady_clock::now();
		std::vector<std::vector<int>> at(n_A);  // per agent: the routing indices it may visit
		std::vector<std::vector<Eigen::VectorXd>> qs(n_A);
		for (int j = 0; j < n_A; ++j)
			for (int sg = 0; sg < n_V; ++sg)
				if (q[sg][j].size() > 0) at[j].push_back(sg + 1), qs[j].push_back(q[sg][j]);
		for (int a = 0; a < n_A; ++a)
			for (int b = a + 1; b < n_A; ++b) {
				if (qs[a].empty() || qs[b].empty()) continue;
				const Eigen::MatrixXd gaps = checker->AgentGaps(graph, a, qs[a], b, qs[b]);
				for (size_t i = 0; i < at[a].size(); ++i)
					for (size_t k = 0; k < at[b].size(); ++k)
						if (at[a][i] != at[b][k] && gaps(i, k) < options.occupancy_margin)
							in.conflicts.push_back({a, at[a][i], b, at[b][k]});
			}
		// Until the next arrival, each start is occupied too: against the other agents' nodes.
		if (options.occupancy_until_next)
			for (int a = 0; a < n_A; ++a)
				for (int b = 0; b < n_A; ++b) {
					if (a == b || qs[b].empty()) continue;
					const std::vector<Eigen::VectorXd> start = {
						x0.segment(graph.agent_col_offset(a), graph.robot_ambient_dim(a))};
					const Eigen::MatrixXd gaps = checker->AgentGaps(graph, a, start, b, qs[b]);
					for (size_t k = 0; k < at[b].size(); ++k)
						if (gaps(0, k) < options.occupancy_margin) in.conflicts.push_back({a, 0, b, at[b][k]});
				}
		in.occupancy_until_next = options.occupancy_until_next;
		in.occupancy_assumptions = options.occupancy_no_good_rounds > 0;
		out.occupancy_conflicts = static_cast<int>(in.conflicts.size());
		out.occupancy_check_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - check0).count();
		// Each conflict can delay a stop by the other's dwell.
		for (const RouteConflict& c : in.conflicts) in.horizon += in.dwell[c.u] + in.dwell[c.v];
	}
	int n_arcs = 0;
	for (const auto& mine : in.arcs) n_arcs += static_cast<int>(mine.size());
	out.arcs = n_arcs;

	// GOC_MPC_ROUTE_INSTANCE=<path>: write the routing instance there as JSON
	// (routing indices: depot 0, node sg + 1, sink n_V + 1), for solving it
	// with other solvers.
	if (const char* path = std::getenv("GOC_MPC_ROUTE_INSTANCE"); path != nullptr && *path) WriteInstance(path, in);

	std::optional<RouteStart> start;
	if (previous != nullptr && previous->success) start = StartFrom(*previous, in, choices, subgraph, out.log);
	if (options.fix_to_start) {
		if (options.backend != RouteBackend::kCpSat)
			throw std::invalid_argument("SolveRoutes: fix_to_start needs the CP-SAT backend");
		const bool applies = start && std::all_of(start->routes.begin(), start->routes.end(),
							  [](const std::vector<int>& r) { return !r.empty(); });
		if (!applies) {
			out.log.push_back("fix_to_start: the previous routing doesn't apply in full");
			out.time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			return out;
		}
	}

	// The solve: the chosen options, each agent's route, each routing index's time.
	std::vector<int> chosen;
	std::vector<std::vector<int>> routes;
	std::vector<double> times;
	std::string status;
	double optimizer_ms = std::numeric_limits<double>::quiet_NaN();
	const auto built = std::chrono::steady_clock::now();
	if (options.backend == RouteBackend::kCpSat) {
		RouteInstanceSolution solution = SolveRouteInstanceCpSat(in, options, start ? &*start : nullptr);
		out.solver = solution.solver;
		status = solution.status;
		out.log.insert(out.log.end(), solution.log.begin(), solution.log.end());
		if (!solution.success) {
			out.log.push_back(fmt::format("{}: {}", out.solver, status));
			if (!in.conflicts.empty() && status == "INFEASIBLE") {
				std::vector<int> core = solution.infeasible_conflicts;
				if (core.empty())
					for (size_t k = 0; k < in.conflicts.size(); ++k) core.push_back(static_cast<int>(k));
				std::vector<std::string> pairs;
				for (const int k : core) {
					const RouteConflict& c = in.conflicts[k];
					OccupancyConflict o;
					o.first_agent = c.a;
					o.first_node = in.node_of[c.u];
					o.first_configuration = c.u == 0 ? Eigen::VectorXd(x0.segment(graph.agent_col_offset(c.a),
												      graph.robot_ambient_dim(c.a)))
									 : q[c.u - 1][c.a];
					o.second_agent = c.b;
					o.second_node = in.node_of[c.v];
					o.second_configuration = q[c.v - 1][c.b];
					out.infeasible_occupancy.push_back(o);
					pairs.push_back(fmt::format("agent {} at {} / agent {} at {}", c.a,
								    c.u == 0 ? std::string("its start") : graph.get_node_name(o.first_node),
								    c.b, graph.get_node_name(o.second_node)));
				}
				out.log.push_back(fmt::format("occupancy conflicts sufficient for the infeasibility{}: {}",
							      solution.infeasible_conflicts.empty() ? " (all; none named)" : "",
							      fmt::join(pairs, "; ")));
			}
			out.time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			return out;
		}
		for (size_t k = 0, n = 0; k < in.conflicts.size(); ++k) {
			const RouteConflict& c = in.conflicts[k];
			if (solution.occupancy_first[k] < 0) continue;
			const RouteOrdering& o = solution.occupancy_orders[n++];
			const bool a_first = solution.occupancy_first[k] == 1;
			OccupancyOrder order;
			order.first_agent = a_first ? c.a : c.b;
			order.first_node = in.node_of[a_first ? c.u : c.v];
			order.second_agent = a_first ? c.b : c.a;
			order.second_node = in.node_of[a_first ? c.v : c.u];
			order.first_next_node = options.occupancy_until_next ? in.node_of[o.u] : -1;
			order.separation = o.separation;
			out.occupancy_orders.push_back(order);
		}
		chosen = std::move(solution.chosen);
		routes = std::move(solution.routes);
		times = std::move(solution.times);
	} else {
		MathematicalProgram prog;
		// Option selectors, one per group, and the assignment matrix they imply.
		const VectorXDecisionVariable s = prog.NewBinaryVariables(F, "s");
		{
			std::vector<Expression> per_group(n_groups);
			for (int f = 0; f < F; ++f) per_group[choices[f].group] += Expression(s(f));
			for (const Expression& e : per_group) prog.AddLinearEqualityConstraint(e, 1.0);
		}
		const MatrixXDecisionVariable A = prog.NewContinuousVariables(in.n_vars, n_A, "Assignments");
		{
			std::vector<std::vector<Expression>> given(in.n_vars, std::vector<Expression>(n_A));
			for (int f = 0; f < F; ++f)
				for (const auto& [row, j] : in.option_assignments[f]) given[row][j] += Expression(s(f));
			for (int k = 0; k < in.n_vars; ++k)
				for (int j = 0; j < n_A; ++j) prog.AddLinearEqualityConstraint(Expression(A(k, j)) - given[k][j], 0.0);
		}
		AddRoleExactlyOneAgent(prog, subgraph, A, n_A);
		AddCommittedAssignments(prog, graph, subgraph, A);
		AddAssignmentVariableConstraints(prog, graph, subgraph, A);

		// Node timestamps: a used arc a -> b has t(b) >= t(a) + its step
		// (RouteInstance::step); the orderings as above.
		const double M = 2.0 * in.horizon;
		const VectorXDecisionVariable t = prog.NewContinuousVariables(n_N, "t");
		prog.AddBoundingBoxConstraint(0.0, in.horizon, t);
		prog.AddBoundingBoxConstraint(0.0, 0.0, t(0));
		const std::vector<drake::symbolic::Variable> cond = AddConditionBinaryVars(prog, graph);
		const Eigen::VectorXi unassigned = Eigen::VectorXi::Constant(graph.num_variables, -1);
		AddOrderingConstraints(prog, graph, subgraph, t, M, A, unassigned, cond, separation);
		for (const RouteOrdering& o : in.orderings)
			if (o.u == 0) prog.AddLinearConstraint(t(o.v) >= o.separation);  // releases

		// Same-agent orderings: when every option visiting u and v (one
		// coupling group) has one agent at both, that agent travels from u to
		// v in between, so t(v) - t(u) >= dwell(u) + the chosen option's
		// agent's shortest u -> v path over its priced arcs. A valid
		// inequality: it puts the travel along a chain of such orderings into
		// the LP bound, which the arc rows' big-M lose.
		{
			std::vector<std::vector<std::vector<bool>>> visits(
				F, std::vector<std::vector<bool>>(n_A, std::vector<bool>(n_N, false)));
			for (int f = 0; f < F; ++f)
				for (int j = 0; j < n_A; ++j)
					for (int ri : in.option_visits[f][j]) visits[f][j][ri] = true;
			std::vector<Eigen::MatrixXd> sp(n_A, Eigen::MatrixXd::Constant(n_N, n_N, kInf));
			for (int j = 0; j < n_A; ++j) {
				Eigen::MatrixXd& D = sp[j];
				for (int ri = 0; ri < n_N; ++ri) D(ri, ri) = 0.0;
				for (const RouteArc& arc : in.arcs[j])
					if (arc.b != sink) D(arc.a, arc.b) = std::min(D(arc.a, arc.b), in.step(arc.a, arc.b, arc.length));
				for (int k = 0; k < n_N; ++k)
					for (int a2 = 0; a2 < n_N; ++a2)
						if (D(a2, k) < kInf)
							for (int b2 = 0; b2 < n_N; ++b2) D(a2, b2) = std::min(D(a2, b2), D(a2, k) + D(k, b2));
			}
			// The one agent option f puts at routing index ri, or -1 (none) or -2 (several).
			auto sole_agent = [&](int f, int ri) {
				int who = -1;
				for (int j = 0; j < n_A; ++j)
					if (visits[f][j][ri]) {
						if (who >= 0) return -2;
						who = j;
					}
				return who;
			};
			int added = 0;
			for (const auto& edge : subgraph.structure.edges()) {
				const int su = subgraph.subgraph_id(edge.u), sv = subgraph.subgraph_id(edge.e->to);
				if (su < 0 || sv < 0) continue;
				const int u = su + 1, v = sv + 1;
				int group = -1;
				bool ok = true;
				Expression travel;
				for (int f = 0; f < F && ok; ++f) {
					const int ju = sole_agent(f, u), jv = sole_agent(f, v);
					if (ju == -1 && jv == -1) continue;  // option covers neither
					ok = ju >= 0 && ju == jv && (group < 0 || group == choices[f].group);
					group = choices[f].group;
					if (ok) {
						// The path leaves u (its dwell counted once, below).
						const double path = sp[ju](u, v) - in.dwell[u];
						ok = path < kInf;
						travel += std::max(path, 0.0) * Expression(s(f));
					}
				}
				if (!ok || group < 0) continue;
				prog.AddLinearConstraint(Expression(t(v)) - Expression(t(u)) - travel, in.dwell[u], kInf);
				++added;
			}
			out.log.push_back(fmt::format("{} same-agent ordering rows", added));
		}

		// Per agent: flow = its visits; a used arc moves forward by its step.
		std::vector<VectorXDecisionVariable> Z(n_A);
		Expression total;
		for (int j = 0; j < n_A; ++j) {
			const std::vector<RouteArc>& mine = in.arcs[j];
			Z[j] = prog.NewBinaryVariables(mine.size(), fmt::format("Z_{}", j));
			std::vector<Expression> in_flow(n_N), out_flow(n_N);
			for (size_t k = 0; k < mine.size(); ++k) {
				const RouteArc& arc = mine[k];
				out_flow[arc.a] += Expression(Z[j](k));
				in_flow[arc.b] += Expression(Z[j](k));
				total += arc.length * Z[j](k);
				prog.AddLinearConstraint(Expression(t(arc.b)) - Expression(t(arc.a)) - in.step(arc.a, arc.b, arc.length) +
								 M * (1.0 - Z[j](k)),
							 0.0, kInf);
			}
			prog.AddLinearEqualityConstraint(out_flow[0], 1.0);
			prog.AddLinearEqualityConstraint(in_flow[sink], 1.0);
			std::vector<Expression> visit(n_N);
			for (int f = 0; f < F; ++f)
				for (int ri : in.option_visits[f][j]) visit[ri] += Expression(s(f));
			for (int ri = 1; ri < sink; ++ri) {
				prog.AddLinearEqualityConstraint(in_flow[ri] - visit[ri], 0.0);
				prog.AddLinearEqualityConstraint(out_flow[ri] - visit[ri], 0.0);
			}
		}
		// MIP start.
		if (start) {
			for (int f = 0; f < F; ++f) prog.SetInitialGuess(s(f), 0.0);
			for (int f : start->options) prog.SetInitialGuess(s(f), 1.0);
			int warm_routes = 0;
			for (int j = 0; j < n_A; ++j) {
				if (start->routes[j].empty()) continue;
				std::set<std::pair<int, int>> used;
				for (size_t i = 0; i + 1 < start->routes[j].size(); ++i)
					used.insert({start->routes[j][i], start->routes[j][i + 1]});
				Eigen::VectorXd z(in.arcs[j].size());
				for (size_t k = 0; k < in.arcs[j].size(); ++k) z(k) = used.contains({in.arcs[j][k].a, in.arcs[j][k].b});
				prog.SetInitialGuess(Z[j], z);
				++warm_routes;
			}
			out.log.push_back(fmt::format("MIP start: every group's option, {} of {} agents' routes", warm_routes, n_A));
		}

		if (min_max) {
			// The makespan: every route ends at the sink, so t(sink) is the
			// last agent's finish, waits for orderings and deltas included. It
			// is at least each agent's own route duration (travel and dwells),
			// a valid inequality the arc rows' big-M relaxation loses.
			for (int j = 0; j < n_A; ++j) {
				Expression busy;
				for (size_t k = 0; k < in.arcs[j].size(); ++k) {
					const RouteArc& arc = in.arcs[j][k];
					busy += in.step(arc.a, arc.b, arc.length) * Z[j](k);
				}
				prog.AddLinearConstraint(Expression(t(sink)) - busy, 0.0, kInf);
			}
			prog.AddLinearCost(Expression(t(sink)) + length_weight * total);
		} else {
			prog.AddLinearCost(total);
		}

		drake::solvers::SolverOptions solver_options;
		solver_options.SetOption(drake::solvers::GurobiSolver::id(), "MIPGap", options.gap);
		solver_options.SetOption(drake::solvers::GurobiSolver::id(), "TimeLimit", options.time_limit);
		solver_options.SetOption(drake::solvers::GurobiSolver::id(), "OutputFlag", 0);
		// GOC_MPC_ROUTE_GUROBI_LOG=<path>: append Gurobi's log of every routing solve there.
		if (const char* log_path = std::getenv("GOC_MPC_ROUTE_GUROBI_LOG"); log_path != nullptr && *log_path) {
			solver_options.SetOption(drake::solvers::GurobiSolver::id(), "OutputFlag", 1);
			solver_options.SetOption(drake::solvers::GurobiSolver::id(), "LogFile", std::string(log_path));
		}
		const auto result = drake::solvers::Solve(prog, std::nullopt, solver_options);
		out.solver = result.get_solver_id().name();
		status = fmt::format("{}", result.get_solution_result());
		if (!result.is_success()) {
			out.log.push_back(fmt::format("{}: {}", out.solver, status));
			out.time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
			return out;
		}
		if (result.get_solver_id() == drake::solvers::GurobiSolver::id())
			optimizer_ms = 1e3 * result.get_solver_details<drake::solvers::GurobiSolver>().optimizer_time;
		for (int f = 0; f < F; ++f)
			if (result.GetSolution(s(f)) > 0.5) chosen.push_back(f);
		// Each agent's route: follow its used arcs from the depot.
		routes.assign(n_A, {});
		for (int j = 0; j < n_A; ++j) {
			const Eigen::VectorXd z = result.GetSolution(Z[j]);
			for (int at = 0; at != sink;) {
				int next = -1;
				for (size_t k = 0; k < in.arcs[j].size(); ++k)
					if (in.arcs[j][k].a == at && z(k) > 0.5) {
						next = in.arcs[j][k].b;
						break;
					}
				if (next < 0) throw std::runtime_error("SolveRoutes: a route breaks off");
				if (next != sink) routes[j].push_back(next);
				at = next;
			}
		}
		times.resize(n_N);
		for (int ri = 0; ri < n_N; ++ri) times[ri] = result.GetSolution(t(ri));
	}
	const auto solved = std::chrono::steady_clock::now();

	out.success = true;
	// The chosen options: their assignments, and their columns of X: each
	// agent's where it visits, each object's from the option placing it
	// (else the guess's, x0 for an object nothing references).
	out.X = guess.X;
	for (int j = 0; j < n_A; ++j)
		out.X.middleCols(graph.agent_col_offset(j), graph.robot_ambient_dim(j))
			.setConstant(std::numeric_limits<double>::quiet_NaN());
	for (int f : chosen) {
		const AssignmentGuess& o = *choices[f].guess;
		out.assignments.insert(o.assignments.begin(), o.assignments.end());
		if (choices[f].objects == nullptr) {
			out.X = o.X;
			continue;
		}
		for (const auto& [obj, node] : *choices[f].objects) {
			const auto r = std::find(nodes.begin(), nodes.end(), node);
			if (r == nodes.end()) continue;
			const int off = graph.object_col_offset(obj), w = graph.object_ambient_dim(obj), row = r - nodes.begin();
			out.X.row(row).segment(off, w) = o.X.row(row).segment(off, w);
		}
		for (int j = 0; j < n_A; ++j) {
			const int off = graph.agent_col_offset(j), w = graph.robot_ambient_dim(j);
			for (int node : o.routes.at(j)) {
				const int sg = subgraph.subgraph_id(node);
				if (sg >= 0) out.X.row(row_of[sg]).segment(off, w) = o.X.row(row_of[sg]).segment(off, w);
			}
		}
	}
	out.routes.assign(n_A, {});
	out.agent_costs.assign(n_A, 0.0);
	for (int j = 0; j < n_A; ++j) {
		std::map<std::pair<int, int>, double> length;
		for (const RouteArc& arc : in.arcs[j]) length[{arc.a, arc.b}] = arc.length;
		int at = 0;
		for (int ri : routes[j]) {
			out.routes[j].push_back(in.node_of[ri]);
			out.agent_costs[j] += length.at({at, ri});
			at = ri;
		}
	}
	for (double c : out.agent_costs) out.cost += c;
	out.makespan = times[sink];
	out.objective = min_max ? out.makespan + length_weight * out.cost : out.cost;
	out.times.assign(nodes.size(), std::numeric_limits<double>::quiet_NaN());
	for (int sg = 0; sg < n_V; ++sg) out.times[row_of[sg]] = times[sg + 1];
	std::vector<std::pair<double, int>> by_time;
	{
		std::vector<bool> visited(n_N, false);
		for (const auto& route : routes)
			for (int ri : route) visited[ri] = true;
		for (int ri = 1; ri < sink; ++ri)
			if (visited[ri]) by_time.push_back({times[ri], in.node_of[ri]});
	}
	std::sort(by_time.begin(), by_time.end());
	for (const auto& [time, node] : by_time) out.order.push_back(node);
	std::vector<std::string> named;
	for (const auto& [var, j] : out.assignments) named.push_back(fmt::format("var {} -> agent {}", var, j));
	out.log.push_back(fmt::format("{} ({}): {} options in {} group(s), {} arcs; chose [{}], cost {:.4f}, makespan {:.4f}; "
				      "built in {:.1f} ms, solved in {:.1f} ms (optimizer {:.1f} ms)",
				      out.solver, status, F, n_groups, out.arcs, fmt::join(named, ", "), out.cost, out.makespan,
				      1e3 * std::chrono::duration<double>(built - t0).count(),
				      1e3 * std::chrono::duration<double>(solved - built).count(), optimizer_ms));
	if (options.occupancy_margin >= 0.0)
		out.log.push_back(fmt::format("occupancy (margin {:.3f} m): {} conflicting pairs, {} ordered; checked in {:.1f} ms",
					      options.occupancy_margin, out.occupancy_conflicts, out.occupancy_orders.size(),
					      1e3 * out.occupancy_check_time));
	out.time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	return out;
}

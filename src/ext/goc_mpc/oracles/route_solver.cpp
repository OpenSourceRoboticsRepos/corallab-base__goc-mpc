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

RouteSolution SolveRoutes(const GraphOfConstraints& graph, const InitialGuess& guess, const Eigen::VectorXd& x0,
			  const ArcCost& arc_cost, bool min_max, double length_weight, double mip_gap) {
	const auto t0 = std::chrono::steady_clock::now();
	constexpr double kInf = std::numeric_limits<double>::infinity();
	if (x0.size() != graph.total_dim)
		throw std::invalid_argument(fmt::format("SolveRoutes: x0 has {} entries, the graph's state {}", x0.size(),
							graph.total_dim));
	RouteSolution out;
	out.nodes = guess.nodes;
	const std::vector<int>& nodes = guess.nodes;
	const int n_A = graph.num_agents;

	// What the MILP selects from: one option per group. With per-coupling
	// choices (guess.couplings), a group per coupling, an option per
	// feasible assignment of its variables, covering the coupling's objects
	// and its agents' visits; otherwise one group of the whole feasible
	// assignments.
	struct Option {
		int group;
		const AssignmentGuess* guess;
		const std::vector<int>* objects;  // null: the option covers every column
	};
	std::vector<Option> choices;
	int n_groups = 0;
	if (!guess.couplings.empty()) {
		for (const CouplingOptions& c : guess.couplings) {
			if (c.feasible.empty()) {
				out.log.push_back(fmt::format("coupling of variables {} has no feasible option", c.variables));
				return out;
			}
			for (const AssignmentGuess& o : c.feasible) choices.push_back({n_groups, &o, &c.objects});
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
	std::vector<int> node_of(n_V, -1), row_of(n_V, -1);
	for (size_t r = 0; r < nodes.size(); ++r) {
		const int sg = subgraph.subgraph_id(nodes[r]);
		if (sg >= 0) node_of[sg] = nodes[r], row_of[sg] = static_cast<int>(r);
	}
	auto agent_q = [&](const Eigen::MatrixXd& X, int r, int j) -> Eigen::VectorXd {
		return X.row(r).segment(graph.agent_col_offset(j), graph.robot_ambient_dim(j)).transpose();
	};

	// One configuration per (node, agent): the first feasible assignment's
	// that has the agent there.
	std::vector<std::vector<Eigen::VectorXd>> q(n_V, std::vector<Eigen::VectorXd>(n_A));
	std::vector<std::vector<std::vector<bool>>> visits(F, std::vector<std::vector<bool>>(n_A, std::vector<bool>(n_V)));
	for (int f = 0; f < F; ++f) {
		const AssignmentGuess& fa = *choices[f].guess;
		if (fa.X.rows() != static_cast<int>(nodes.size()) || fa.X.cols() != graph.total_dim)
			throw std::invalid_argument("SolveRoutes: a feasible guess's X doesn't match the guess's nodes");
		for (int j = 0; j < n_A; ++j)
			for (int node : fa.routes.at(j)) {
				const int sg = subgraph.subgraph_id(node);
				if (sg < 0) continue;
				visits[f][j][sg] = true;
				const Eigen::VectorXd qj = agent_q(fa.X, row_of[sg], j);
				if (q[sg][j].size() == 0) q[sg][j] = qj;
				else if (!q[sg][j].isApprox(qj, 1e-9))
					out.log.push_back(fmt::format("node {} agent {}: assignments place it differently; using the "
								      "first's configuration",
								      node_of[sg], j));
			}
	}

	MathematicalProgram prog;
	// Option selectors, one per group, and the assignment matrix they imply.
	const VectorXDecisionVariable s = prog.NewBinaryVariables(F, "s");
	{
		std::vector<Expression> chosen(n_groups);
		for (int f = 0; f < F; ++f) chosen[choices[f].group] += Expression(s(f));
		for (const Expression& e : chosen) prog.AddLinearEqualityConstraint(e, 1.0);
	}
	const int n_vars = subgraph.num_variables();
	const MatrixXDecisionVariable A = prog.NewContinuousVariables(n_vars, n_A, "Assignments");
	std::vector<int> var_of_row(n_vars, -1);
	for (const auto& [var, row] : subgraph._variable_to_subgraph_variable_id) var_of_row[row] = var;
	for (int k = 0; k < n_vars; ++k)
		for (int j = 0; j < n_A; ++j) {
			Expression e = Expression(A(k, j));
			for (int f = 0; f < F; ++f) {
				const auto it = choices[f].guess->assignments.find(var_of_row[k]);
				if (it != choices[f].guess->assignments.end() && it->second == j) e -= Expression(s(f));
			}
			prog.AddLinearEqualityConstraint(e, 0.0);
		}
	AddRoleExactlyOneAgent(prog, subgraph, A, n_A);
	AddCommittedAssignments(prog, graph, subgraph, A);
	AddAssignmentVariableConstraints(prog, graph, subgraph, A);

	// Per agent: arcs between the nodes it can visit, each priced (arcs into
	// the sink cost nothing). Routing indices: depot 0, node sg + 1, sink
	// n_V + 1.
	const int n_N = n_V + 2;
	struct Arc {
		int j, a, b;  // routing indices
		double length;
	};
	std::vector<std::vector<Arc>> agent_arcs(n_A);
	for (int j = 0; j < n_A; ++j) {
		const int d = graph.robot_ambient_dim(j);
		const Eigen::VectorXd start = x0.segment(graph.agent_col_offset(j), d);
		std::vector<int> can;  // routing indices of nodes the agent may visit
		for (int sg = 0; sg < n_V; ++sg)
			if (q[sg][j].size() > 0) can.push_back(sg + 1);
		auto config = [&](int ri) -> const Eigen::VectorXd& { return ri == 0 ? start : q[ri - 1][j]; };
		std::vector<int> tails = can, heads = can;
		tails.insert(tails.begin(), 0);
		heads.push_back(n_N - 1);
		std::vector<Arc>& mine = agent_arcs[j];
		for (int a : tails)
			for (int b : heads)
				if (a != b && presolve.arc_allowed(j, a, b)) mine.push_back({j, a, b, 0.0});
		// Every priced arc's cost in one call.
		std::vector<int> priced;
		for (size_t k = 0; k < mine.size(); ++k)
			if (mine[k].b != n_N - 1) priced.push_back(static_cast<int>(k));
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

	// Node timestamps, in the arcs' cost units: a used arc a -> b has
	// t(b) >= t(a) + dwell(a) + duration, its cost (at least kMinStep, so
	// zero-cost arcs still order their stops); an ordering u -> v has
	// t(v) >= t(u) + dwell(u) + the edge's minimum time delta. `horizon`
	// bounds every timestamp: each stop's costliest incoming arc and dwell,
	// plus every delta.
	constexpr double kMinStep = 1e-3;
	auto dwell = [&](int ri) { return ri == 0 || ri == n_N - 1 ? 0.0 : graph.get_node_dwell(node_of[ri - 1]); };
	std::vector<double> costliest_in(n_N, 0.0);
	for (const auto& mine : agent_arcs)
		for (const Arc& arc : mine) costliest_in[arc.b] = std::max(costliest_in[arc.b], std::max(arc.length, kMinStep));
	double horizon = 1.0;
	for (int ri = 1; ri < n_N; ++ri) horizon += costliest_in[ri] + dwell(ri);
	for (const auto& [uv, delta] : graph.edge_to_min_tau_map) horizon += delta;
	const double M = 2.0 * horizon;
	const VectorXDecisionVariable t = prog.NewContinuousVariables(n_N, "t");
	prog.AddBoundingBoxConstraint(0.0, horizon, t);
	prog.AddBoundingBoxConstraint(0.0, 0.0, t(0));
	const std::vector<drake::symbolic::Variable> cond = AddConditionBinaryVars(prog, graph);
	const Eigen::VectorXi unassigned = Eigen::VectorXi::Constant(graph.num_variables, -1);
	AddOrderingConstraints(prog, graph, subgraph, t, M, A, unassigned, cond, [&](int u, int v) {
		const auto it = graph.edge_to_min_tau_map.find({u, v});
		return graph.get_node_dwell(u) + (it == graph.edge_to_min_tau_map.end() ? 0.0 : it->second);
	});

	// Same-agent orderings: when every option visiting u and v (one coupling
	// group) has one agent at both, that agent travels from u to v in
	// between, so t(v) - t(u) >= dwell(u) + the chosen option's agent's
	// shortest u -> v path over its priced arcs. A valid inequality: it puts
	// the travel along a chain of such orderings into the LP bound, which the
	// arc rows' big-M lose.
	{
		std::vector<Eigen::MatrixXd> sp(n_A, Eigen::MatrixXd::Constant(n_N, n_N, kInf));
		for (int j = 0; j < n_A; ++j) {
			Eigen::MatrixXd& D = sp[j];
			for (int ri = 0; ri < n_N; ++ri) D(ri, ri) = 0.0;
			for (const Arc& arc : agent_arcs[j])
				if (arc.b != n_N - 1)
					D(arc.a, arc.b) = std::min(D(arc.a, arc.b), dwell(arc.a) + std::max(arc.length, kMinStep));
			for (int k = 0; k < n_N; ++k)
				for (int a2 = 0; a2 < n_N; ++a2)
					if (D(a2, k) < kInf)
						for (int b2 = 0; b2 < n_N; ++b2) D(a2, b2) = std::min(D(a2, b2), D(a2, k) + D(k, b2));
		}
		// The one agent option f puts at sg, or -1 (none, or several).
		auto sole_agent = [&](int f, int sg) {
			int who = -1;
			for (int j = 0; j < n_A; ++j)
				if (visits[f][j][sg]) {
					if (who >= 0) return -2;
					who = j;
				}
			return who;
		};
		int added = 0;
		for (const auto& edge : subgraph.structure.edges()) {
			const int su = subgraph.subgraph_id(edge.u), sv = subgraph.subgraph_id(edge.e->to);
			if (su < 0 || sv < 0) continue;
			int group = -1;
			bool ok = true;
			Expression travel;
			for (int f = 0; f < F && ok; ++f) {
				const int ju = sole_agent(f, su), jv = sole_agent(f, sv);
				if (ju == -1 && jv == -1) continue;            // option covers neither
				ok = ju >= 0 && ju == jv && (group < 0 || group == choices[f].group);
				group = choices[f].group;
				if (ok) {
					// The path leaves u (its dwell counted once, below).
					const double path = sp[ju](su + 1, sv + 1) - dwell(su + 1);
					ok = path < kInf;
					travel += std::max(path, 0.0) * Expression(s(f));
				}
			}
			if (!ok || group < 0) continue;
			prog.AddLinearConstraint(Expression(t(sv + 1)) - Expression(t(su + 1)) - travel, dwell(su + 1), kInf);
			++added;
		}
		out.log.push_back(fmt::format("{} same-agent ordering rows", added));
	}

	// Per agent: flow = its visits; a used arc moves forward by its duration.
	std::vector<Arc> arcs;
	std::vector<VectorXDecisionVariable> Z(n_A);
	std::vector<Expression> agent_cost(n_A);
	for (int j = 0; j < n_A; ++j) {
		const std::vector<Arc>& mine = agent_arcs[j];
		Z[j] = prog.NewBinaryVariables(mine.size(), fmt::format("Z_{}", j));
		std::vector<Expression> in(n_N), outflow(n_N);
		for (size_t k = 0; k < mine.size(); ++k) {
			const Arc& arc = mine[k];
			outflow[arc.a] += Expression(Z[j](k));
			in[arc.b] += Expression(Z[j](k));
			agent_cost[j] += arc.length * Z[j](k);
			const double step = dwell(arc.a) + (arc.b == n_N - 1 ? 0.0 : std::max(arc.length, kMinStep));
			prog.AddLinearConstraint(Expression(t(arc.b)) - Expression(t(arc.a)) - step + M * (1.0 - Z[j](k)), 0.0,
						 kInf);
		}
		prog.AddLinearEqualityConstraint(outflow[0], 1.0);
		prog.AddLinearEqualityConstraint(in[n_N - 1], 1.0);
		for (int sg = 0; sg < n_V; ++sg) {
			// Visit indicator: the selected assignment has the agent here.
			Expression visit;
			for (int f = 0; f < F; ++f)
				if (visits[f][j][sg]) visit += Expression(s(f));
			prog.AddLinearEqualityConstraint(in[sg + 1] - visit, 0.0);
			prog.AddLinearEqualityConstraint(outflow[sg + 1] - visit, 0.0);
		}
		arcs.insert(arcs.end(), mine.begin(), mine.end());
	}
	// GOC_MPC_ROUTE_INSTANCE=<path>: write the routing instance there as JSON
	// (routing indices: depot 0, node sg + 1, sink n_V + 1), for solving it
	// with other solvers.
	if (const char* path = std::getenv("GOC_MPC_ROUTE_INSTANCE"); path != nullptr && *path) {
		std::FILE* fp = std::fopen(path, "w");
		if (fp == nullptr) throw std::runtime_error(fmt::format("SolveRoutes: can't write {}", path));
		std::vector<double> dwells(n_N);
		for (int ri = 0; ri < n_N; ++ri) dwells[ri] = dwell(ri);
		fmt::print(fp, "{{\"n_agents\": {}, \"n_routing\": {}, \"min_step\": {}, \"node_of\": [{}], \"dwell\": [{}],\n",
			   n_A, n_N, kMinStep, fmt::join(node_of, ", "), fmt::join(dwells, ", "));
		fmt::print(fp, " \"options\": [\n");
		for (int f = 0; f < F; ++f) {
			std::vector<std::string> asg, vis;
			for (const auto& [var, j] : choices[f].guess->assignments) asg.push_back(fmt::format("\"{}\": {}", var, j));
			for (int j = 0; j < n_A; ++j) {
				std::vector<int> v;
				for (int sg = 0; sg < n_V; ++sg)
					if (visits[f][j][sg]) v.push_back(sg + 1);
				vis.push_back(fmt::format("[{}]", fmt::join(v, ", ")));
			}
			fmt::print(fp, "  {{\"group\": {}, \"assignments\": {{{}}}, \"visits\": [{}]}}{}\n", choices[f].group,
				   fmt::join(asg, ", "), fmt::join(vis, ", "), f + 1 < F ? "," : "");
		}
		fmt::print(fp, " ],\n \"arcs\": [\n");
		for (int j = 0; j < n_A; ++j) {
			std::vector<std::string> a;
			for (const Arc& arc : agent_arcs[j]) a.push_back(fmt::format("[{}, {}, {}]", arc.a, arc.b, arc.length));
			fmt::print(fp, "  [{}]{}\n", fmt::join(a, ", "), j + 1 < n_A ? "," : "");
		}
		fmt::print(fp, " ]}}\n");
		std::fclose(fp);
	}
	Expression total;
	for (const Expression& c : agent_cost) total += c;
	if (min_max) {
		// The makespan: every route ends at the sink, so t(sink) is the last
		// agent's finish, waits for orderings and deltas included. It is at
		// least each agent's own route duration (travel and dwells), a valid
		// inequality the arc rows' big-M relaxation loses.
		size_t first_arc = 0;
		for (int j = 0; j < n_A; ++j) {
			Expression busy;
			for (size_t k = 0; k < agent_arcs[j].size(); ++k) {
				const Arc& arc = agent_arcs[j][k];
				busy += (dwell(arc.a) + (arc.b == n_N - 1 ? 0.0 : std::max(arc.length, kMinStep))) * Z[j](k);
			}
			first_arc += agent_arcs[j].size();
			prog.AddLinearConstraint(Expression(t(n_N - 1)) - busy, 0.0, kInf);
		}
		prog.AddLinearCost(Expression(t(n_N - 1)) + length_weight * total);
	} else {
		prog.AddLinearCost(total);
	}

	drake::solvers::SolverOptions options;
	options.SetOption(drake::solvers::GurobiSolver::id(), "MIPGap", mip_gap);
	options.SetOption(drake::solvers::GurobiSolver::id(), "OutputFlag", 0);
	// GOC_MPC_ROUTE_GUROBI_LOG=<path>: append Gurobi's log of every routing solve there.
	if (const char* log_path = std::getenv("GOC_MPC_ROUTE_GUROBI_LOG"); log_path != nullptr && *log_path) {
		options.SetOption(drake::solvers::GurobiSolver::id(), "OutputFlag", 1);
		options.SetOption(drake::solvers::GurobiSolver::id(), "LogFile", std::string(log_path));
	}
	const auto built = std::chrono::steady_clock::now();
	const auto result = drake::solvers::Solve(prog, std::nullopt, options);
	const auto solved = std::chrono::steady_clock::now();
	out.solver = result.get_solver_id().name();
	out.arcs = static_cast<int>(arcs.size());
	if (!result.is_success()) {
		out.log.push_back(fmt::format("{}: {}", out.solver, fmt::format("{}", result.get_solution_result())));
		out.time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		return out;
	}
	out.success = true;
	out.objective = result.get_optimal_cost();
	// The chosen options: their assignments, and their columns of X: each
	// agent's where it visits, each object's from the option placing it
	// (else the guess's, x0 for an object nothing references).
	std::vector<int> chosen;
	for (int f = 0; f < F; ++f)
		if (result.GetSolution(s(f)) > 0.5) chosen.push_back(f);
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
		for (int obj : *choices[f].objects) {
			const int off = graph.object_col_offset(obj), w = graph.object_ambient_dim(obj);
			out.X.middleCols(off, w) = o.X.middleCols(off, w);
		}
		for (int j = 0; j < n_A; ++j) {
			const int off = graph.agent_col_offset(j), w = graph.robot_ambient_dim(j);
			for (int node : o.routes.at(j)) {
				const int sg = subgraph.subgraph_id(node);
				if (sg >= 0) out.X.row(row_of[sg]).segment(off, w) = o.X.row(row_of[sg]).segment(off, w);
			}
		}
	}
	// Each agent's route: follow its used arcs from the depot.
	out.routes.assign(n_A, {});
	out.agent_costs.assign(n_A, 0.0);
	size_t first = 0;
	for (int j = 0; j < n_A; ++j) {
		const Eigen::VectorXd z = result.GetSolution(Z[j]);
		for (int at = 0; at != n_N - 1;) {
			int next = -1;
			for (size_t k = 0; k < static_cast<size_t>(z.size()); ++k) {
				const Arc& arc = arcs[first + k];
				if (arc.a == at && z(k) > 0.5) {
					next = arc.b;
					out.agent_costs[j] += arc.length;
					break;
				}
			}
			if (next < 0) throw std::runtime_error("SolveRoutes: a route breaks off");
			if (next != n_N - 1) out.routes[j].push_back(node_of[next - 1]);
			at = next;
		}
		first += z.size();
	}
	for (double c : out.agent_costs) out.cost += c;
	out.makespan = result.GetSolution(t(n_N - 1));
	out.times.assign(nodes.size(), std::numeric_limits<double>::quiet_NaN());
	for (int sg = 0; sg < n_V; ++sg) out.times[row_of[sg]] = result.GetSolution(t(sg + 1));
	std::vector<std::pair<double, int>> by_time;
	for (int sg = 0; sg < n_V; ++sg) {
		bool visited = false;
		for (int f : chosen)
			for (int j = 0; j < n_A; ++j) visited = visited || visits[f][j][sg];
		if (visited) by_time.push_back({result.GetSolution(t(sg + 1)), node_of[sg]});
	}
	std::sort(by_time.begin(), by_time.end());
	for (const auto& [time, node] : by_time) out.order.push_back(node);
	std::vector<std::string> named;
	for (const auto& [var, j] : out.assignments) named.push_back(fmt::format("var {} -> agent {}", var, j));
	out.log.push_back(fmt::format("{}: {} options in {} group(s), {} arcs; chose [{}], cost {:.4f}, makespan {:.4f}; built in {:.1f} ms, "
				      "solved in {:.1f} ms (optimizer {:.1f} ms)",
				      out.solver, F, n_groups, out.arcs, fmt::join(named, ", "), out.cost, out.makespan,
				      1e3 * std::chrono::duration<double>(built - t0).count(),
				      1e3 * std::chrono::duration<double>(solved - built).count(),
				      result.get_solver_id() == drake::solvers::GurobiSolver::id()
					      ? 1e3 * result.get_solver_details<drake::solvers::GurobiSolver>().optimizer_time
					      : std::numeric_limits<double>::quiet_NaN()));
	out.time = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	return out;
}

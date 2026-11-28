// SolveRouteInstanceCpSat (route_instance.hpp): the routing as a CP-SAT
// model. Kept apart from Drake: OR-Tools brings its own abseil and protobuf.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>

#include <ortools/sat/cp_model.h>
#include <ortools/sat/cp_model_solver.h>
#include <ortools/sat/model.h>
#include <ortools/sat/sat_parameters.pb.h>
#include <ortools/util/logging.h>

#include "route_instance.hpp"

namespace sat = operations_research::sat;

namespace {

// Builds the model's literals; each guard literal is equivalent to its guard.
struct Builder {
	const RouteInstance& in;
	sat::CpModelBuilder model;
	std::vector<sat::BoolVar> s;                  // per option
	std::vector<std::vector<sat::BoolVar>> A;     // [row][agent]
	std::vector<sat::BoolVar> binaries;
	std::map<std::pair<int, int>, sat::BoolVar> same_cache;

	explicit Builder(const RouteInstance& instance) : in(instance) {}

	// A literal equal to the sum of `lits` (false when empty).
	sat::BoolVar sum_literal(const std::vector<sat::BoolVar>& lits) {
		if (lits.empty()) return model.FalseVar();
		if (lits.size() == 1) return lits[0];
		const sat::BoolVar b = model.NewBoolVar();
		model.AddEquality(sat::LinearExpr::Sum(lits), b);
		return b;
	}

	sat::BoolVar same_agent(int a, int b) {
		if (a == b) return model.TrueVar();
		const auto key = std::minmax(a, b);
		if (const auto it = same_cache.find(key); it != same_cache.end()) return it->second;
		std::vector<sat::BoolVar> both;
		for (int j = 0; j < in.n_agents; ++j) {
			const sat::BoolVar c = model.NewBoolVar();
			model.AddBoolAnd({A[a][j], A[b][j]}).OnlyEnforceIf(c);
			model.AddBoolOr({A[a][j].Not(), A[b][j].Not()}).OnlyEnforceIf(c.Not());
			both.push_back(c);
		}
		const sat::BoolVar e = model.NewBoolVar();
		model.AddBoolOr(both).OnlyEnforceIf(e);
		for (const sat::BoolVar& c : both) model.AddImplication(c, e);
		same_cache.emplace(key, e);
		return e;
	}

	sat::BoolVar guard(const RouteGuard& g) {
		using Kind = RouteGuard::Kind;
		switch (g.kind) {
		case Kind::kSameAgent:
			return same_agent(g.a, g.b);
		case Kind::kBinary:
			return g.value ? binaries.at(g.a) : binaries.at(g.a).Not();
		case Kind::kNot:
			return guard(g.operands.at(0)).Not();
		case Kind::kAnd:
		case Kind::kOr: {
			std::vector<sat::BoolVar> ops, negs;
			for (const RouteGuard& o : g.operands) {
				ops.push_back(guard(o));
				negs.push_back(ops.back().Not());
			}
			const sat::BoolVar e = model.NewBoolVar();
			if (g.kind == Kind::kAnd) {
				model.AddBoolAnd(ops).OnlyEnforceIf(e);
				model.AddBoolOr(negs).OnlyEnforceIf(e.Not());
			} else {
				model.AddBoolOr(ops).OnlyEnforceIf(e);
				model.AddBoolAnd(negs).OnlyEnforceIf(e.Not());
			}
			return e;
		}
		}
		throw std::logic_error("SolveRouteInstanceCpSat: unknown guard kind");
	}
};

}  // namespace

RouteInstanceSolution SolveRouteInstanceCpSat(const RouteInstance& in, const RouteSolverOptions& options,
					      const RouteStart* start) {
	RouteInstanceSolution out;
	out.solver = "CP-SAT";
	const int n_A = in.n_agents, n_N = in.n_routing, sink = n_N - 1, F = static_cast<int>(in.option_group.size());
	// Times in ticks of time_resolution (at least min_step).
	const double scale = 1.0 / std::max(in.min_step, options.time_resolution);
	auto ticks = [&](double x) { return static_cast<int64_t>(std::llround(x * scale)); };

	Builder b(in);
	sat::CpModelBuilder& m = b.model;

	// Options, one per group; the agents they give the rows, and visits.
	for (int f = 0; f < F; ++f) b.s.push_back(m.NewBoolVar());
	{
		std::vector<std::vector<sat::BoolVar>> per_group(in.n_groups);
		for (int f = 0; f < F; ++f) per_group[in.option_group[f]].push_back(b.s[f]);
		for (const auto& g : per_group) m.AddExactlyOne(g);
	}
	{
		std::vector<std::vector<std::vector<sat::BoolVar>>> giving(in.n_vars, std::vector<std::vector<sat::BoolVar>>(n_A));
		for (int f = 0; f < F; ++f)
			for (const auto& [row, j] : in.option_assignments[f]) giving[row][j].push_back(b.s[f]);
		b.A.assign(in.n_vars, {});
		for (int row = 0; row < in.n_vars; ++row) {
			for (int j = 0; j < n_A; ++j) b.A[row].push_back(b.sum_literal(giving[row][j]));
			m.AddExactlyOne(b.A[row]);
			for (int j = 0; j < n_A; ++j) {
				const bool allowed = in.allowed_agents[row].empty() || in.allowed_agents[row].contains(j);
				const int c = in.committed[row];
				if (!allowed || (c >= 0 && c != j)) m.AddBoolAnd({b.A[row][j].Not()});
				if (c == j) m.AddBoolAnd({b.A[row][j]});
			}
		}
		for (const auto& [r1, r2] : in.distinct_rows)
			for (int j = 0; j < n_A; ++j) m.AddBoolOr({b.A[r1][j].Not(), b.A[r2][j].Not()});
	}
	for (int k = 0; k < in.n_binaries; ++k) b.binaries.push_back(m.NewBoolVar());

	// Times.
	const int64_t H = ticks(2.0 * in.horizon) + n_N;
	std::vector<sat::IntVar> t;
	for (int ri = 0; ri < n_N; ++ri) t.push_back(m.NewIntVar(operations_research::Domain(0, H)));
	m.FixVariable(t[0], 0);

	// Per agent: a circuit through the depot (merged with the sink) and the
	// nodes it visits, skipping the rest; a used arc moves time forward.
	std::vector<std::vector<sat::BoolVar>> z(n_A);
	// Per agent and routing index: whether it visits it, and whether it is
	// its last stop (the arc into the sink).
	std::vector<std::map<int, sat::BoolVar>> visits(n_A), last(n_A);
	// Per agent and routing index: its arcs out to other stops (not the sink).
	std::vector<std::map<int, std::vector<std::pair<int, sat::BoolVar>>>> next(n_A);
	sat::LinearExpr total;
	for (int j = 0; j < n_A; ++j) {
		std::vector<std::vector<sat::BoolVar>> visiting(n_N);
		for (int f = 0; f < F; ++f)
			for (int ri : in.option_visits[f][j]) visiting[ri].push_back(b.s[f]);
		std::map<int, int> circuit_node{{0, 0}, {sink, 0}};
		for (const RouteArc& arc : in.arcs[j])
			for (int ri : {arc.a, arc.b})
				if (!circuit_node.contains(ri)) circuit_node.emplace(ri, static_cast<int>(circuit_node.size()) - 1);
		sat::CircuitConstraint circuit = m.AddCircuitConstraint();
		// The route's time, and per stop its arcs in and out (bound_constraints).
		sat::LinearExpr route_time;
		std::map<int, std::vector<sat::BoolVar>> arcs_in, arcs_out;
		for (const RouteArc& arc : in.arcs[j]) {
			const sat::BoolVar lit = m.NewBoolVar();
			z[j].push_back(lit);
			circuit.AddArc(circuit_node.at(arc.a), circuit_node.at(arc.b), lit);
			if (arc.b == sink) last[j].emplace(arc.a, lit);
			else next[j][arc.a].push_back({arc.b, lit});
			const int64_t duration =
				std::max<int64_t>(arc.b == sink ? 0 : 1, ticks(in.step(arc.a, arc.b, arc.length)));
			m.AddGreaterOrEqual(t[arc.b], t[arc.a] + duration).OnlyEnforceIf(lit);
			route_time += sat::LinearExpr::Term(lit, duration);
			arcs_out[arc.a].push_back(lit);
			arcs_in[arc.b].push_back(lit);
			if (arc.b != sink) {
				total += sat::LinearExpr::Term(lit, ticks(arc.length));
			}
		}
		for (int ri = 1; ri < sink; ++ri) {
			const sat::BoolVar visit = b.sum_literal(visiting[ri]);
			visits[j].emplace(ri, visit);
			if (circuit_node.contains(ri)) circuit.AddArc(circuit_node.at(ri), circuit_node.at(ri), visit.Not());
			else if (!visiting[ri].empty()) m.AddBoolAnd({visit.Not()});
		}
		// Redundant: the circuit as linear degree constraints (a stop visited
		// has one arc in and one out), the makespan at least the route's time
		// and each visited stop's time plus its dwell.
		if (options.bound_constraints) {
			m.AddLessOrEqual(route_time, t[sink]);
			for (int ri = 1; ri < sink; ++ri) {
				if (!circuit_node.contains(ri) || visiting[ri].empty()) continue;
				const sat::BoolVar visit = visits[j].at(ri);
				m.AddEquality(sat::LinearExpr::Sum(arcs_in[ri]), visit);
				m.AddEquality(sat::LinearExpr::Sum(arcs_out[ri]), visit);
				m.AddGreaterOrEqual(t[sink], t[ri] + ticks(in.dwell[ri])).OnlyEnforceIf(visit);
			}
		}
	}

	// Orderings, and guards that must not hold.
	std::vector<sat::BoolVar> active;
	for (const RouteOrdering& o : in.orderings) {
		const sat::BoolVar lit = o.guarded ? b.guard(o.guard) : m.TrueVar();
		active.push_back(lit);
		auto c = m.AddGreaterOrEqual(t[o.v], t[o.u] + ticks(o.separation));
		if (o.guarded) c.OnlyEnforceIf(lit);
	}
	for (const RouteGuard& g : in.forbidden) m.AddBoolAnd({b.guard(g).Not()});

	// Occupancy: per conflict both agents visit, one of them first, its
	// occupancy over before the other's starts (so it can't be its last stop).
	std::vector<sat::BoolVar> first;  // per conflict: a's u first
	auto visit_of = [&](int j, int ri) -> std::optional<sat::BoolVar> {
		if (ri == 0) return m.TrueVar();
		const auto it = visits[j].find(ri);
		if (it == visits[j].end()) return std::nullopt;
		return it->second;
	};
	// With occupancy_assumptions, each conflict holds under its own
	// assumption, so an infeasible solve names the conflicts sufficient for
	// it; otherwise unconditionally.
	std::vector<sat::BoolVar> holds;
	for (const RouteConflict& c : in.conflicts) {
		const sat::BoolVar x = m.NewBoolVar(), h = in.occupancy_assumptions ? m.NewBoolVar() : m.TrueVar();
		first.push_back(x);
		holds.push_back(h);
		const auto va = visit_of(c.a, c.u), vb = visit_of(c.b, c.v);
		if (!va || !vb) continue;
		const std::vector<sat::BoolVar> both = {*va, *vb, h};
		if (c.u == 0) m.AddBoolAnd({x}).OnlyEnforceIf(h);
		if (in.occupancy_until_next) {
			// The first's occupancy ends at its next arrival, one tick before the second's starts.
			for (const auto& [w, lit] : next[c.a][c.u])
				m.AddGreaterOrEqual(t[c.v], t[w] + 1).OnlyEnforceIf({x, lit, *vb, h});
			for (const auto& [w, lit] : next[c.b][c.v])
				m.AddGreaterOrEqual(t[c.u], t[w] + 1).OnlyEnforceIf({x.Not(), lit, *va, h});
		} else {
			m.AddGreaterOrEqual(t[c.v], t[c.u] + ticks(in.dwell[c.u])).OnlyEnforceIf({x, *va, *vb, h});
			m.AddGreaterOrEqual(t[c.u], t[c.v] + ticks(in.dwell[c.v])).OnlyEnforceIf({x.Not(), *va, *vb, h});
		}
		if (const auto l = last[c.a].find(c.u); l != last[c.a].end())
			m.AddBoolOr({x.Not(), l->second.Not()}).OnlyEnforceIf(both);
		if (const auto l = last[c.b].find(c.v); l != last[c.b].end())
			m.AddBoolOr({x, l->second.Not()}).OnlyEnforceIf(both);
	}
	if (in.occupancy_assumptions && !holds.empty()) m.AddAssumptions(holds);

	if (in.min_max) {
		if (in.length_weight > 0.0) {
			sat::DoubleLinearExpr objective(t[sink]);
			for (int j = 0; j < n_A; ++j)
				for (size_t k = 0; k < in.arcs[j].size(); ++k)
					if (in.arcs[j][k].b != sink) objective.AddTerm(z[j][k], in.length_weight * scale * in.arcs[j][k].length);
			m.Minimize(objective);
		} else {
			m.Minimize(t[sink]);
		}
	} else {
		m.Minimize(total);
	}

	// Hints from `start`.
	int hinted_routes = 0;
	// A hint, or with fix_to_start a constraint.
	auto fix = [&](const sat::BoolVar& lit, bool value) {
		if (options.fix_to_start) m.AddBoolAnd({value ? lit : lit.Not()});
		else m.AddHint(lit, value);
	};
	if (start != nullptr) {
		for (int option : start->options)
			if (option >= 0)
				for (int f = 0; f < F; ++f)
					if (in.option_group[f] == in.option_group[option]) fix(b.s[f], f == option);
		for (int j = 0; j < n_A && j < static_cast<int>(start->routes.size()); ++j) {
			const std::vector<int>& seq = start->routes[j];
			if (seq.empty()) continue;
			std::set<std::pair<int, int>> used;
			for (size_t i = 0; i + 1 < seq.size(); ++i) used.insert({seq[i], seq[i + 1]});
			for (size_t k = 0; k < in.arcs[j].size(); ++k)
				fix(z[j][k], used.contains({in.arcs[j][k].a, in.arcs[j][k].b}));
			++hinted_routes;
		}
		out.log.push_back(std::string(options.fix_to_start ? "fixed" : "hints") + ": every group's option, " + std::to_string(hinted_routes) + " of " +
				   std::to_string(n_A) + " agents' routes");
	}

	sat::SatParameters params;
	// One worker searches deterministically; several race a portfolio.
	params.set_num_workers(options.deterministic ? 1 : std::max(1, options.workers));
	params.set_max_time_in_seconds(options.time_limit);
	params.set_relative_gap_limit(options.gap);
	params.set_random_seed(options.seed);
	params.set_log_to_stdout(false);
	sat::Model model;
	// GOC_MPC_ROUTE_CPSAT_LOG=<path>: append CP-SAT's log of every routing solve there.
	std::shared_ptr<std::ofstream> log_file;
	if (const char* path = std::getenv("GOC_MPC_ROUTE_CPSAT_LOG"); path != nullptr && *path) {
		params.set_log_search_progress(true);
		log_file = std::make_shared<std::ofstream>(path, std::ios::app);
		model.GetOrCreate<operations_research::SolverLogger>()->AddInfoLoggingCallback(
			[log_file](const std::string& message) { *log_file << message << '\n'; });
	}
	model.Add(sat::NewSatParameters(params));
	const sat::CpSolverResponse response = sat::SolveCpModel(m.Build(), &model);
	out.status = sat::CpSolverStatus_Name(response.status());
	if (in.occupancy_assumptions && response.status() == sat::CpSolverStatus::INFEASIBLE)
		for (const int var : response.sufficient_assumptions_for_infeasibility())
			for (size_t k = 0; k < holds.size(); ++k)
				if (holds[k].index() == var) out.infeasible_conflicts.push_back(static_cast<int>(k));
	if (response.status() != sat::CpSolverStatus::OPTIMAL && response.status() != sat::CpSolverStatus::FEASIBLE)
		return out;

	out.success = true;
	for (int f = 0; f < F; ++f)
		if (sat::SolutionBooleanValue(response, b.s[f])) out.chosen.push_back(f);
	out.routes.assign(n_A, {});
	for (int j = 0; j < n_A; ++j) {
		std::map<int, int> next;
		for (size_t k = 0; k < in.arcs[j].size(); ++k)
			if (sat::SolutionBooleanValue(response, z[j][k])) next[in.arcs[j][k].a] = in.arcs[j][k].b;
		for (int at = 0;;) {
			const auto it = next.find(at);
			if (it == next.end()) throw std::runtime_error("SolveRouteInstanceCpSat: a route breaks off");
			if (it->second == sink) break;
			out.routes[j].push_back(it->second);
			at = it->second;
		}
	}
	std::vector<bool> applies;
	for (const sat::BoolVar& lit : active) applies.push_back(sat::SolutionBooleanValue(response, lit));
	// An agent's stop after ri on its route (the sink after its last).
	auto after = [&](int j, int ri) {
		if (ri == 0) return out.routes[j].empty() ? sink : out.routes[j].front();
		const auto it = std::find(out.routes[j].begin(), out.routes[j].end(), ri);
		return it + 1 == out.routes[j].end() ? sink : *(it + 1);
	};
	auto on_route = [&](int j, int ri) {
		return ri == 0 || std::find(out.routes[j].begin(), out.routes[j].end(), ri) != out.routes[j].end();
	};
	for (size_t k = 0; k < in.conflicts.size(); ++k) {
		const RouteConflict& c = in.conflicts[k];
		const bool both = on_route(c.a, c.u) && on_route(c.b, c.v);
		out.occupancy_first.push_back(both ? sat::SolutionBooleanValue(response, first[k]) : -1);
		if (!both) continue;
		const bool a_first = out.occupancy_first.back() == 1;
		const int j1 = a_first ? c.a : c.b, r1 = a_first ? c.u : c.v, r2 = a_first ? c.v : c.u;
		if (in.occupancy_until_next) out.occupancy_orders.push_back({after(j1, r1), r2, in.min_step, false, {}});
		else out.occupancy_orders.push_back({r1, r2, in.dwell[r1], false, {}});
	}
	out.times = EarliestTimes(in, out.routes, applies, out.occupancy_orders);
	return out;
}

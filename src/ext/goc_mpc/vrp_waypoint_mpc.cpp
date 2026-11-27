#include "vrp_waypoint_mpc.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

#include <fmt/format.h>

#include "oracles/propagation_oracle.hpp"

namespace {

bool IsTravelTime(WaypointObjective o) {
	return o == WaypointObjective::kMinMaxTravelTime || o == WaypointObjective::kAvgTravelTime;
}

bool IsMinMax(WaypointObjective o) {
	return o == WaypointObjective::kMinMaxL1 || o == WaypointObjective::kMinMaxL2 ||
	       o == WaypointObjective::kMinMaxTravelTime;
}

}  // namespace

VRPWaypointMPC::VRPWaypointMPC(GraphOfConstraints& graph, std::vector<CubicConfigurationSpline> splines,
			       std::shared_ptr<InitializationOracle> initialization_oracle, WaypointObjective objective,
			       std::vector<std::shared_ptr<ArcTravelTimeModel>> travel_time_models, double length_weight,
			       RouteSolverOptions route_solver)
	: GraphWaypointMPC(graph, std::move(splines), objective),
	  _initialization_oracle(std::move(initialization_oracle)),
	  _travel_time_models(std::move(travel_time_models)), _length_weight(length_weight),
	  _route_solver(route_solver) {
	if (!_initialization_oracle) throw std::invalid_argument("VRPWaypointMPC: needs an initialization oracle");
	if (IsTravelTime(objective) != !_travel_time_models.empty())
		throw std::invalid_argument("VRPWaypointMPC: travel_time_models go with (only) a travel-time objective");
	if (!_travel_time_models.empty() && static_cast<int>(_travel_time_models.size()) != graph.num_agents)
		throw std::invalid_argument(fmt::format("VRPWaypointMPC: {} travel-time models for {} agents",
							_travel_time_models.size(), graph.num_agents));
	for (const auto& model : _travel_time_models)
		if (!model) throw std::invalid_argument("VRPWaypointMPC: a travel-time model is None");
	if (length_weight < 0.0) throw std::invalid_argument("VRPWaypointMPC: length_weight must be >= 0");
}

bool VRPWaypointMPC::Solve(const std::vector<int>& remaining_vertices, const Eigen::VectorXd& x0) {
	return SolveImpl(remaining_vertices, x0, false);
}

bool VRPWaypointMPC::SolveKeepingRoute(const std::vector<int>& remaining_vertices, const Eigen::VectorXd& x0) {
	if (!_route_solution || !_route_solution->success) return false;
	return SolveImpl(remaining_vertices, x0, true);
}

bool VRPWaypointMPC::SolveImpl(const std::vector<int>& remaining_vertices, const Eigen::VectorXd& x0,
			       bool keep_route) {
	BeginSolve(remaining_vertices, x0);
	RouteSolverOptions route_solver = _route_solver;
	route_solver.fix_to_start = keep_route;
	GraphOfConstraints& g = *_graph;

	ArcCost arc_cost = DistanceArcCost(_objective == WaypointObjective::kMinMaxL1 ||
					   _objective == WaypointObjective::kAvgL1);
	if (IsTravelTime(_objective)) {
		arc_cost = [this](int j, const Eigen::MatrixXd& from, const Eigen::MatrixXd& to) -> Eigen::VectorXd {
			const ArcTravelTimeModel& model = *_travel_time_models[j];
			const int m = model.dim();
			for (const Eigen::MatrixXd* P : {&from, &to})
				for (int r = 0; r < P->rows(); ++r)
					if ((P->row(r).head(m).transpose().array() < model.lower.array() - 1e-9).any() ||
					    (P->row(r).head(m).transpose().array() > model.upper.array() + 1e-9).any())
						throw std::runtime_error(fmt::format(
							"VRPWaypointMPC: agent {}'s configuration lies outside its travel-time "
							"model's domain",
							j));
			return std::get<0>(model.Linearize(from.leftCols(m), to.leftCols(m)));
		};
	}
	// Alternative groups with two or more members still remaining: plan with
	// one member of each kept, trying the choices in priority order (the
	// first group's choice varies slowest) and keeping the first that routes.
	auto remains = [&](int n) {
		return std::find(remaining_vertices.begin(), remaining_vertices.end(), n) != remaining_vertices.end();
	};
	std::vector<std::vector<int>> groups;
	for (const auto& group : g.alternative_groups) {
		std::vector<int> live;
		for (int n : group)
			if (remains(n)) live.push_back(n);
		if (live.size() >= 2) groups.push_back(std::move(live));
	}
	// The routes start at x0; under a travel-time objective each agent's
	// start is priced clamped into its model's domain, which an agent moving
	// between nodes can leave (the nodes' configurations must lie in it).
	Eigen::VectorXd x_depot = x0;
	for (size_t j = 0; j < _travel_time_models.size(); ++j) {
		const ArcTravelTimeModel& model = *_travel_time_models[j];
		auto q = x_depot.segment(g.agent_col_offset(static_cast<int>(j)), model.dim());
		q = q.cwiseMax(model.lower).cwiseMin(model.upper);
	}
	// Occupancy checks the oracle's own collision checker.
	const CollisionChecker* checker = nullptr;
	if (const auto* oracle = dynamic_cast<const PropagationOracle*>(_initialization_oracle.get()))
		checker = oracle->collision_checker().get();
	std::vector<size_t> choice(groups.size(), 0);
	std::vector<int> active;
	std::optional<InitialGuess> guess;
	RouteSolution routes;
	// Configuration no-goods from infeasible occupancy, kept for every later
	// attempt of this solve, and what each round added.
	std::vector<ConfigurationAvoidance> avoid;
	std::vector<std::string> no_good_log;
	int rounds = 0;
	for (;;) {
		std::set<int> drop;
		for (size_t k = 0; k < groups.size(); ++k)
			for (size_t i = 0; i < groups[k].size(); ++i)
				if (i != choice[k]) drop.insert(groups[k][i]);
		active.clear();
		for (int v : remaining_vertices)
			if (!drop.contains(v)) active.push_back(v);

		InitializationRequest request;
		request.graph = &g;
		request.nodes = active;
		request.x0 = x0;
		request.previous_assignments = _var_assignments;
		request.previous = _initial_guess ? &*_initial_guess : nullptr;
		request.avoid = avoid;
		guess = _initialization_oracle->Initialize(request);
		routes = SolveRoutes(g, *guess, x_depot, arc_cost, IsMinMax(_objective), _length_weight, route_solver,
				     _route_solution && _route_solution->success ? &*_route_solution : nullptr, checker);
		if (routes.success) break;
		// Occupancy made the routing infeasible: a conflict sufficient for it
		// becomes a no-good (one agent's configuration at its node kept clear
		// of the other agent's, there or at its start), tried one at a time
		// until the oracle keeps it and the routing either solves or names a
		// new infeasible set; up to occupancy_no_good_rounds rounds.
		while (!routes.success && !routes.infeasible_occupancy.empty() &&
		       rounds < route_solver.occupancy_no_good_rounds) {
			++rounds;
			const double margin = std::max(0.0, route_solver.occupancy_margin);
			std::vector<ConfigurationAvoidance> candidates;
			for (const OccupancyConflict& c : routes.infeasible_occupancy) {
				candidates.push_back({c.second_node, c.second_agent, c.first_agent, c.first_configuration, margin});
				if (c.first_node >= 0)
					candidates.push_back({c.first_node, c.first_agent, c.second_agent, c.second_configuration, margin});
			}
			bool kept = false;
			for (size_t k = 0; k < candidates.size() && !kept; ++k) {
				request.avoid = avoid;
				request.avoid.push_back(candidates[k]);
				InitialGuess tried = _initialization_oracle->Initialize(request);
				RouteSolution routed = SolveRoutes(g, tried, x_depot, arc_cost, IsMinMax(_objective), _length_weight,
								   route_solver,
								   _route_solution && _route_solution->success ? &*_route_solution : nullptr,
								   checker);
				const ConfigurationAvoidance& a = candidates[k];
				if (!routed.success && routed.infeasible_occupancy.empty()) {
					no_good_log.push_back(fmt::format("occupancy no-good round {}: agent {} at {} clear of agent {}: "
									  "the oracle or routing fails with it",
									  rounds, a.agent, g.get_node_name(a.node), a.other));
					continue;
				}
				avoid.push_back(a);
				guess = std::move(tried);
				routes = std::move(routed);
				kept = true;
				no_good_log.push_back(fmt::format("occupancy no-good round {}: agent {} at {} kept clear of agent {}; "
								  "routing {}",
								  rounds, a.agent, g.get_node_name(a.node), a.other,
								  routes.success ? "solved" : "still infeasible"));
			}
			if (!kept) break;
		}
		if (routes.success) break;

		int k = static_cast<int>(groups.size()) - 1;
		for (; k >= 0; --k) {
			if (++choice[k] < groups[k].size()) break;
			choice[k] = 0;
		}
		if (k < 0) break;  // every choice tried
	}
	routes.log.insert(routes.log.begin(), no_good_log.begin(), no_good_log.end());
	if (keep_route && !routes.success) {
		_last_solve_time = _timer.Tick();
		return false;
	}
	_initial_guess = std::move(guess);
	_route_solution = routes;
	if (!routes.success) {
		_last_solve_time = _timer.Tick();
		return false;
	}
	_excluded_nodes.clear();
	for (int v : remaining_vertices)
		if (std::find(active.begin(), active.end(), v) == active.end()) _excluded_nodes.push_back(v);

	// Assignments.
	for (int i = 0; i < g.num_phis; ++i) {
		_assignments(i) = -1;
		const auto var = g.phi_to_variable_map.find(i);
		if (var == g.phi_to_variable_map.end()) continue;
		const auto it = routes.assignments.find(var->second);
		if (it != routes.assignments.end()) _assignments(i) = it->second;
	}
	for (const auto& [var, j] : routes.assignments) _var_assignments(var) = j;

	// Times, objects, and each agent's visited rows; its other rows
	// interpolated between its visits.
	const std::vector<int>& nodes = routes.nodes;
	auto row = [&](int node) { return static_cast<int>(std::find(nodes.begin(), nodes.end(), node) - nodes.begin()); };
	_t_by_node_id.setZero();
	for (int v : active) _t_by_node_id(v) = routes.times[row(v)];
	for (int v : active)
		for (int o = 0; o < g.num_objects; ++o) {
			const int off = g.object_col_offset(o), d = g.object_ambient_dim(o);
			_waypoints.row(v).segment(off, d) = routes.X.row(row(v)).segment(off, d);
		}
	_routes = routes.routes;
	for (int j = 0; j < g.num_agents; ++j) {
		const int off = g.agent_col_offset(j), d = g.robot_ambient_dim(j);
		std::vector<double> times = {0.0};
		std::vector<Eigen::VectorXd> pts = {x0.segment(off, d)};
		std::set<int> visited;
		for (int node : _routes[j]) {
			const Eigen::VectorXd q = routes.X.row(row(node)).segment(off, d).transpose();
			_waypoints.row(node).segment(off, d) = q;
			visited.insert(node);
			if (_t_by_node_id(node) > times.back() + 1e-9) {
				times.push_back(_t_by_node_id(node));
				pts.push_back(q);
			}
		}
		if (pts.size() == 1) {
			for (int v : active)
				if (!visited.contains(v)) _waypoints.row(v).segment(off, d) = pts[0];
			continue;
		}
		CubicConfigurationSpline interp(_splines->at(j).spec_);
		interp.set_linear(true);
		Eigen::MatrixXd P(pts.size(), d);
		for (size_t k = 0; k < pts.size(); ++k) P.row(k) = pts[k];
		interp.set(P, Eigen::MatrixXd::Zero(pts.size(), interp.tan_dim_),
			   Eigen::Map<const Eigen::VectorXd>(times.data(), times.size()));
		for (int v : active)
			if (!visited.contains(v)) _waypoints.row(v).segment(off, d) = interp.eval(_t_by_node_id(v)).q_ambient;
	}
	_last_solve_time = _timer.Tick();
	return true;
}

#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "arc_travel_time.hpp"
#include "graph_waypoint_mpc.hpp"
#include "oracles/initialization_oracle.hpp"
#include "oracles/route_solver.hpp"

// Waypoint solver that takes its configurations from an initialization
// oracle and solves only the routing.
//
// Each solve asks the oracle for its guess over the remaining nodes (the
// previous guess as its warm start), then solves the routing (SolveRoutes, by
// CP-SAT or a MILP per route_solver, the last routing as its start) over the
// guess's feasible assignments: which assignment, and each
// agent's route through its nodes, with every configuration fixed at the
// oracle's. Arcs cost the configurations' L1/L2 distance, or under
// kMinMaxTravelTime/kAvgTravelTime agent j's ArcTravelTimeModel's travel
// time; the kMinMax* objectives minimize the longest route (plus
// length_weight times the total), the kAvg* ones the total.
//
// view_waypoints() reports each visiting agent's oracle configuration and
// every object's oracle state at each remaining node; an agent's row at a
// node it doesn't visit is interpolated per block in time between its
// neighbouring visits (holding after its last), as GCSWaypointMPC does.
// With route_solver.occupancy_margin, the routing keeps conflicting node
// configurations of different agents apart in time, checked by the oracle's
// collision checker (a PropagationOracle's). When occupancy makes the
// routing infeasible, route_solver.occupancy_no_good_rounds rounds re-run the
// oracle with the conflicts CP-SAT found sufficient as configuration no-goods
// (InitializationRequest::avoid), then route again. Solve() returns false when
// the oracle finds no feasible assignment or the routing fails.
struct VRPWaypointMPC : public GraphWaypointMPC {
	std::shared_ptr<InitializationOracle> _initialization_oracle;
	// Per agent (travel-time objectives only).
	std::vector<std::shared_ptr<ArcTravelTimeModel>> _travel_time_models;
	double _length_weight;
	RouteSolverOptions _route_solver;
	std::optional<InitialGuess> _initial_guess;
	std::optional<RouteSolution> _route_solution;
	std::vector<std::vector<int>> _routes;
	// Remaining alternative nodes (GraphOfConstraints::alternative_groups)
	// the last successful solve dropped.
	std::vector<int> _excluded_nodes;

	VRPWaypointMPC(GraphOfConstraints& graph, std::vector<CubicConfigurationSpline> splines,
		       std::shared_ptr<InitializationOracle> initialization_oracle,
		       WaypointObjective objective = WaypointObjective::kAvgL2,
		       std::vector<std::shared_ptr<ArcTravelTimeModel>> travel_time_models = {},
		       double length_weight = 0.0, RouteSolverOptions route_solver = {});

	bool Solve(const std::vector<int>& remaining_vertices, const Eigen::VectorXd& x0) override;
	// As Solve, with the last successful solve's routing kept (its
	// assignment, each agent's order through the nodes still remaining): the
	// oracle re-solves the configurations, and the routing only its times.
	// Returns false, keeping the last solve's state, when that routing no
	// longer applies or its assignment has no feasible guess.
	bool SolveKeepingRoute(const std::vector<int>& remaining_vertices, const Eigen::VectorXd& x0);

	// Completed nodes and when (seconds, relative to the next solve: <= 0),
	// for the orderings out of them (RouteSolverOptions::completed_at).
	void set_completion_times(const std::map<int, double>& completed_at) { _route_solver.completed_at = completed_at; }

	const std::vector<std::vector<int>>& view_routes() const { return _routes; }
	// The last solve's oracle guess and routing solution (null before any).
	const InitialGuess* view_initial_guess() const { return _initial_guess ? &*_initial_guess : nullptr; }
	const RouteSolution* view_route_solution() const { return _route_solution ? &*_route_solution : nullptr; }
	const std::vector<int>& view_excluded_nodes() const { return _excluded_nodes; }

    private:
	bool SolveImpl(const std::vector<int>& remaining_vertices, const Eigen::VectorXd& x0, bool keep_route);
};

#pragma once

#include <Eigen/Core>

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "collision_checker.hpp"
#include "initialization_oracle.hpp"
#include "route_instance.hpp"

struct GraphOfConstraints;

// Routes over an initialization oracle's configurations, with CP-SAT or a
// MILP (RouteSolverOptions::backend).
//
// The solve chooses options: with per-coupling options (guess.couplings),
// one feasible assignment of each coupling's variables (a selector binary
// per option, one chosen per coupling), so any combination of the
// couplings' options; otherwise one of the whole feasible assignments
// (guess.feasible). The chosen options give the role assignment and which
// agent visits each node. Each (node, agent) an option places has one
// configuration, the first option's that has the agent there. Per agent, a
// route runs from the depot (its x0 configuration) through exactly the
// nodes it visits (arc binaries, flow conservation), ending at a free sink. A
// timestamp per node, shared by every agent visiting it, schedules the
// routes in the arcs' cost units (travel time under a travel-time arc cost):
// a used arc a -> b puts t(b) at least the node dwell at a
// (set_node_dwell) plus the arc's cost after t(a), and each of the graph's
// orderings u -> v (hard, and conditional through the shared routing
// helpers) puts t(v) at least u's dwell plus the edge's minimum time delta
// (add_edge_min_tau_constraint) after t(u). Each agent's route costs the sum
// of its arcs' costs (arcs into the sink cost nothing); the objective is the
// sum over agents, or with min_max the makespan (the sink's timestamp, waits
// included) plus length_weight times the sum.
//
// CP-SAT (route_solver_cpsat.cpp) takes the problem as a RouteInstance: a
// circuit per agent, times in integer ticks of the minimum step, reified
// orderings; its node times are then each node's earliest under the chosen
// routes. The MILP (Drake's best available solver, Gurobi when licensed)
// uses big-M time rows with same-agent path rows and per-agent makespan rows
// as valid inequalities.
// Agent first_agent leaves first_node (-1: its start) before second_agent
// arrives at second_node: their configurations there conflict
// (RouteSolverOptions::occupancy_margin). Leaving is its arrival plus the
// node's dwell, or with occupancy_until_next its arrival at
// first_next_node; second_node's arrival is at least `separation` later.
struct OccupancyOrder {
	int first_agent = -1, first_node = -1, second_agent = -1, second_node = -1;
	int first_next_node = -1;
	double separation = 0.0;
};

// Two agents' configurations whose occupancies conflict: first_agent's at
// first_node (-1: its start) and second_agent's at second_node.
struct OccupancyConflict {
	int first_agent = -1, first_node = -1, second_agent = -1, second_node = -1;
	Eigen::VectorXd first_configuration, second_configuration;
};

struct RouteSolution {
	bool success = false;
	std::string solver;
	std::map<int, int> assignments;
	// Every node, by its timestamp; nodes several agents visit are one stop.
	std::vector<int> order;
	// Per agent, the graph nodes it visits, in order.
	std::vector<std::vector<int>> routes;
	// guess.nodes, and each visiting agent's configuration there (NaN
	// elsewhere), from the chosen assignment.
	std::vector<int> nodes;
	Eigen::MatrixXd X;
	// Sum of the agents' route costs, and each one's.
	double cost = 0.0;
	std::vector<double> agent_costs;
	// Per row of nodes, its timestamp (depot 0), and the last route's finish.
	std::vector<double> times;
	double makespan = 0.0;
	// The objective's value.
	double objective = 0.0;
	// Arcs in the routing (one priced cost each).
	int arcs = 0;
	// Occupancy: the conflicting (agent, node) pairs found, the order the
	// solve chose for each pair both agents visit, and the seconds the
	// clearance checks took.
	int occupancy_conflicts = 0;
	std::vector<OccupancyOrder> occupancy_orders;
	double occupancy_check_time = 0.0;
	// When the routing is infeasible under occupancy: conflicts sufficient
	// for it (every conflict when CP-SAT named none).
	std::vector<OccupancyConflict> infeasible_occupancy;
	double time = 0.0;
	std::vector<std::string> log;
};

// An arc cost per row of (from, to), both (n x the agent's ambient dim).
using ArcCost = std::function<Eigen::VectorXd(int agent, const Eigen::MatrixXd& from, const Eigen::MatrixXd& to)>;

// The L2 (or, with l1, L1) distance between configurations.
ArcCost DistanceArcCost(bool l1 = false);

// x0: the current state (graph layout), the routes' start. previous: an
// earlier solution, the start (CP-SAT hints, the MILP's MIP start) where it
// still applies: per group, the option agreeing with its assignment, and per
// agent, its route through the nodes still to visit when those are exactly
// the nodes that option has it visit and every arc of it remains. checker:
// the agents' clearances, for options.occupancy_margin.
RouteSolution SolveRoutes(const GraphOfConstraints& graph, const InitialGuess& guess, const Eigen::VectorXd& x0,
			  const ArcCost& arc_cost = DistanceArcCost(), bool min_max = false, double length_weight = 0.0,
			  const RouteSolverOptions& options = {}, const RouteSolution* previous = nullptr,
			  const CollisionChecker* checker = nullptr);

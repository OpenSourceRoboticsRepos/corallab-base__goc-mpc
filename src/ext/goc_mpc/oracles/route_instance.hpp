#pragma once

#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

// The routing problem SolveRoutes solves, as plain data, for its backends
// (route_solver.cpp builds it from the graph and the oracle's guess).
//
// Routing indices: the depot 0 (every agent's start), node sg + 1 for the
// subgraph's node sg, the sink n_routing - 1 (every route's end). Times are in
// the arcs' cost units.

// Which backend solves the routing.
enum class RouteBackend {
	kCpSat,  // OR-Tools CP-SAT
	kMilp,   // Drake's best available MILP solver (Gurobi when licensed)
};

struct RouteSolverOptions {
	RouteBackend backend = RouteBackend::kCpSat;
	// Relative gap at which the solve stops.
	double gap = 1e-4;
	// Seconds; at the limit the solve returns the best routing found, if any.
	double time_limit = 1e9;
	// CP-SAT search workers, racing in parallel: the fastest, but among
	// equally good routings which one is returned can vary between runs.
	int workers = 8;
	// CP-SAT: the same routing for the same instance (one worker, `seed`),
	// unless the time limit is hit. Slower than several workers on larger
	// instances.
	bool deterministic = false;
	int seed = 0;
	// CP-SAT: the seconds per tick of its integer times (at least the
	// instance's min_step). The returned times are recomputed exactly from
	// the routes; coarser ticks only round the arc durations the search uses.
	double time_resolution = 0.05;
	// CP-SAT: redundant linear constraints bounding the makespan (each
	// agent's route time, each visited node's time plus its dwell), which
	// give the search a lower bound.
	bool bound_constraints = true;
	// Keep the previous solution's routing (SolveRoutes' `previous`): every
	// group's option and every agent's route are fixed to it, leaving only
	// the times; the solve fails when it doesn't apply in full. CP-SAT only.
	bool fix_to_start = false;
	// Node occupancy (>= 0: on): two agents' configurations at different
	// nodes whose collision spheres come closer than this (meters) occupy
	// them at disjoint times; an agent occupies a node from its arrival
	// through its dwell, and its last node until the end. SolveRoutes needs
	// a collision checker for it; CP-SAT only.
	double occupancy_margin = -1.0;
	// Occupancy until the next arrival instead: an agent occupies a node
	// (and its start, the depot, from 0) until it arrives at its next one,
	// so the transit counts as still there; the later of two conflicting
	// occupancies starts at least one min_step after the earlier ends.
	// Executing the routes one motion at a time, in the order of their
	// arrival times, then never waits on a conflict.
	bool occupancy_until_next = false;
	// VRPWaypointMPC: when the routing is infeasible under occupancy, rounds
	// of re-running the oracle with the conflicts CP-SAT found sufficient for
	// the infeasibility as configuration no-goods, then routing again.
	int occupancy_no_good_rounds = 0;
	// Nodes already completed (not in the solve), each with when (seconds,
	// relative to this solve: <= 0): an ordering u -> v out of one into a
	// node in the solve still puts t(v) at least u's dwell plus its minimum
	// time delta after u's completion (a release time). An ordering out of a
	// completed node not listed is dropped.
	std::map<int, double> completed_at;
};

// A condition over the routing's choices, which gates an ordering.
struct RouteGuard {
	enum class Kind {
		kSameAgent,  // variable rows a and b have the same agent
		kBinary,     // binary condition variable a equals value
		kAnd,
		kOr,
		kNot,
	};
	Kind kind = Kind::kAnd;
	int a = -1, b = -1;
	bool value = true;
	std::vector<RouteGuard> operands;
};

struct RouteArc {
	int a = 0, b = 0;    // routing indices
	double length = 0.0;  // the arc's cost (0 into the sink)
};

// t(v) >= t(u) + separation, always or while the guard holds.
struct RouteOrdering {
	int u = 0, v = 0;  // routing indices
	double separation = 0.0;
	bool guarded = false;
	RouteGuard guard;
};

// Agent a at routing index u and agent b at v occupy them at disjoint
// times: [t(u), t(u) + dwell(u)] and [t(v), t(v) + dwell(v)], or with
// occupancy_until_next each until its agent's next arrival; each through the
// end when it is its agent's last stop. u = 0: a's start (the depot), which
// then goes first.
struct RouteConflict {
	int a = 0, u = 0, b = 0, v = 0;
};

struct RouteInstance {
	int n_agents = 0;
	int n_routing = 0;
	int n_groups = 0;
	// Assignable variables of the subgraph (rows), and the graph's binary
	// condition variables.
	int n_vars = 0;
	int n_binaries = 0;
	// Graph node at each routing index (-1 at the depot and the sink).
	std::vector<int> node_of;
	// Graph variable -> row.
	std::map<int, int> var_row;
	// Per routing index: the time spent there before leaving.
	std::vector<double> dwell;
	// A used arc's duration is its dwell plus at least min_step (into the
	// sink: the dwell alone), so zero-cost arcs still order their stops.
	double min_step = 1e-3;
	// Bounds every timestamp.
	double horizon = 1.0;

	// Options, one chosen per group: each sets some variables' agents and
	// has agents visit routing indices.
	std::vector<int> option_group;
	std::vector<std::vector<std::pair<int, int>>> option_assignments;  // (row, agent)
	std::vector<std::vector<std::vector<int>>> option_visits;          // [option][agent]

	// Per agent: the arcs it may use.
	std::vector<std::vector<RouteArc>> arcs;
	std::vector<RouteOrdering> orderings;
	std::vector<RouteConflict> conflicts;
	bool occupancy_until_next = false;
	// Each conflict under its own assumption, so an infeasible solve names
	// the conflicts sufficient for it (for occupancy no-goods).
	bool occupancy_assumptions = false;
	// Guards that must not hold (an ordering into a node already done).
	std::vector<RouteGuard> forbidden;
	// Per row: the agents it may take (empty: any), or the agent it is
	// committed to (-1: none). Pairs of rows with different agents.
	std::vector<std::set<int>> allowed_agents;
	std::vector<int> committed;
	std::vector<std::pair<int, int>> distinct_rows;

	// Objective: with min_max the makespan t(sink) plus length_weight times
	// the routes' total cost, else the total cost.
	bool min_max = false;
	double length_weight = 0.0;

	double step(int a, int b, double length) const;
};

// A starting routing: per group, an option (-1: none), and per agent, its
// route as routing indices from the depot to the sink (empty: none).
struct RouteStart {
	std::vector<int> options;
	std::vector<std::vector<int>> routes;
};

struct RouteInstanceSolution {
	bool success = false;
	std::string solver;
	std::string status;
	std::vector<int> chosen;  // one option per group
	// Per agent, the routing indices it visits, in order (no depot or sink).
	std::vector<std::vector<int>> routes;
	// Per routing index, its time (the depot's 0, the sink's the makespan).
	std::vector<double> times;
	// Per conflict both agents visit: which goes first, as t(v) >= t(u) +
	// dwell(u), or with occupancy_until_next t(v) >= t(u's next) + min_step
	// (unguarded orderings).
	std::vector<RouteOrdering> occupancy_orders;
	// Per instance conflict: 1 when a's u went first, 0 when b's v did, -1
	// when not both agents visit.
	std::vector<int> occupancy_first;
	// When infeasible with occupancy_assumptions: instance conflicts
	// sufficient for the infeasibility, empty when it holds without them.
	std::vector<int> infeasible_conflicts;
	std::vector<std::string> log;
};

// Each node as early as the routes and the orderings whose guard holds
// allow: the longest path from the depot. `active[k]`: whether
// instance.orderings[k] applies; `extra` apply too. Throws on a cycle.
std::vector<double> EarliestTimes(const RouteInstance& instance, const std::vector<std::vector<int>>& routes,
				  const std::vector<bool>& active, const std::vector<RouteOrdering>& extra = {});

// Solves the instance with CP-SAT: a circuit per agent, its unvisited nodes
// skipped, times as integers in min_step ticks. `start`: solution hints.
RouteInstanceSolution SolveRouteInstanceCpSat(const RouteInstance& instance, const RouteSolverOptions& options,
					      const RouteStart* start = nullptr);

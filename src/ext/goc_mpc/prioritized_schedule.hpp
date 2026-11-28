#pragma once

// Prioritized scheduling of the agents' motions, for TracedTimingMPC's
// schedule="prioritized" (goc_mpc/prioritized.py wraps it).
//
// The agents' motions (each a path from one of its nodes to the next) are
// committed one at a time, in the order the waypoint layer has them arrive,
// each at the earliest finish of:
//   - its free path (planned against the scene alone) from the earliest time
//     its own previous motion, its node's dwell and the orderings allow, or
//     from a later time another agent's motion starts or ends, if it, and
//     then the agent parked at its goal, stays `clear_margin` from every
//     motion committed before it (the collision checker's PairedGaps, every
//     `check_dt` s);
//   - once every other agent is parked, a path among them parked there: its
//     free path if that is clear of them (`clear_around`), else one planned
//     around them (`plan_around`).
// A motion whose fallback can't be planned (or whose goal isn't clear of
// the parked agents) waits for another agent's motion to be committed first.
//
// Motions that must arrive together (`together`: agents meeting at a shared
// node, as for a handoff, or nodes constrained to equal times) are committed
// as one group, at the earliest arrival every member can make: a member that
// would arrive early waits at its previous node before leaving (or, for less
// than `min_dt`, has its whole path slowed uniformly). An agent leaves a node
// no sooner than its dwell, or `min_hold`, after reaching it. The members are
// checked against the motions committed before them, and against each other
// except within `sync_window` of their meeting. Every ordering and minimum
// delay is met by waiting; upper bounds on times can't be.
//
// Each motion is its path timed as a polyline: each segment at constant
// velocity, the fastest joint at `vmax`, starting and ending at rest, so it
// traces the planner's segments exactly. As knots of a C1 cubic Hermite (the
// timing layer's dense solution): at each velocity change a knot with the
// incoming velocity and one `blend` s later on the next segment with its
// velocity; between knots of equal velocity the Hermite is that segment.

#include <Eigen/Dense>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

struct GraphOfConstraints;
class CollisionChecker;

struct ScheduleKnot {
	double t = 0.0;
	Eigen::VectorXd q;
	Eigen::VectorXd v;
	// The node reached here, or -1.
	int node = -1;
};

struct ScheduledMotion {
	int agent = -1;
	int node = -1;
	double start = 0.0;
	double end = 0.0;
	// "concurrent", "waited" or "serialized".
	std::string kind;
};

struct PrioritizedScheduleResult {
	// Per agent its knots, from its current configuration (t = 0, at rest).
	std::vector<std::vector<ScheduleKnot>> knots;
	std::vector<ScheduledMotion> motions;
	// Why no further motion could be committed, empty when all were.
	std::string blocked;
};

struct PrioritizedProblem {
	// Per agent: its current configuration, its remaining nodes in order,
	// the configuration at each, and the free path to each from the previous
	// one (nullopt: none found; rows are waypoints, start and goal included).
	std::vector<Eigen::VectorXd> x0s;
	std::vector<std::vector<int>> agent_nodes;
	std::vector<std::vector<Eigen::VectorXd>> goals;
	std::vector<std::vector<std::optional<Eigen::MatrixXd>>> free_paths;
	// The waypoint layer's arrival time at each node: the commit order.
	std::map<int, double> arrival;
	// Per node the orderings into it: (u, separation), v at least the
	// separation after u.
	std::map<int, std::vector<std::pair<int, double>>> into;
	std::map<int, double> dwell;
	// Groups of (agent, node) reached at the same time.
	std::vector<std::vector<std::pair<int, int>>> together;
	// When a node no longer remaining was reached (s, relative to now: <= 0);
	// one not listed was reached now.
	std::map<int, double> done;
};

struct PrioritizedOptions {
	double vmax = 1.0;
	double clear_margin = 0.01;
	double check_dt = 0.02;
	double min_dt = 0.02;
	double sync_window = 1.0;
	double blend = 1e-4;
	// An agent stays at each node it reaches at least this long (s) before
	// its next motion, its dwell if longer: e.g. a control step, so a
	// controller sampling the state each step sees it there.
	double min_hold = 0.0;
};

using Parked = std::vector<std::pair<int, Eigen::VectorXd>>;
// agent, start, goal, the parked agents -> a path around them, or nullopt.
using PlanAround =
	std::function<std::optional<Eigen::MatrixXd>(int, const Eigen::VectorXd&, const Eigen::VectorXd&, const Parked&)>;
// agent, path, the parked agents -> whether the path is clear of them.
using ClearAround = std::function<bool(int, const Eigen::MatrixXd&, const Parked&)>;

PrioritizedScheduleResult PrioritizedSchedule(const PrioritizedProblem& problem, const GraphOfConstraints& graph,
					      const CollisionChecker& checker, const PlanAround& plan_around,
					      const ClearAround& clear_around, const PrioritizedOptions& options = {});

// Configurations at sorted times `ts` of the C1 Hermite through `knots`, held
// outside their span: one row per time.
Eigen::MatrixXd EvaluateKnots(const std::vector<ScheduleKnot>& knots, const std::vector<double>& ts);

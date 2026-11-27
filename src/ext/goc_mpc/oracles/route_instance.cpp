#include "route_instance.hpp"

#include <algorithm>
#include <stdexcept>

double RouteInstance::step(int a, int b, double length) const {
	return dwell[a] + (b == n_routing - 1 ? 0.0 : std::max(length, min_step));
}

std::vector<double> EarliestTimes(const RouteInstance& instance, const std::vector<std::vector<int>>& routes,
				  const std::vector<bool>& active, const std::vector<RouteOrdering>& extra) {
	const int n = instance.n_routing;
	struct Edge {
		int a, b;
		double delay;
	};
	std::vector<Edge> edges;
	for (int j = 0; j < instance.n_agents; ++j) {
		std::map<std::pair<int, int>, double> length;
		for (const RouteArc& arc : instance.arcs[j]) length[{arc.a, arc.b}] = arc.length;
		std::vector<int> seq{0};
		seq.insert(seq.end(), routes[j].begin(), routes[j].end());
		seq.push_back(n - 1);
		for (size_t i = 0; i + 1 < seq.size(); ++i) {
			const auto it = length.find({seq[i], seq[i + 1]});
			if (it == length.end()) throw std::invalid_argument("EarliestTimes: a route uses an arc it doesn't have");
			edges.push_back({seq[i], seq[i + 1], instance.step(seq[i], seq[i + 1], it->second)});
		}
	}
	for (size_t k = 0; k < instance.orderings.size(); ++k)
		if (active[k]) {
			const RouteOrdering& o = instance.orderings[k];
			edges.push_back({o.u, o.v, o.separation});
		}
	for (const RouteOrdering& o : extra) edges.push_back({o.u, o.v, o.separation});
	// Longest paths by relaxation; a path has at most n - 1 edges, so a
	// change on the n-th pass means a positive cycle.
	std::vector<double> t(n, 0.0);
	for (int pass = 0; pass <= n; ++pass) {
		bool changed = false;
		for (const Edge& e : edges)
			if (t[e.a] + e.delay > t[e.b] + 1e-12) {
				t[e.b] = t[e.a] + e.delay;
				changed = true;
			}
		if (!changed) return t;
	}
	throw std::runtime_error("EarliestTimes: the routes and orderings form a cycle");
}

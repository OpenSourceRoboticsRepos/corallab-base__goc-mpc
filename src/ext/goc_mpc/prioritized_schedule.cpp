#include "prioritized_schedule.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

#include <fmt/format.h>

#include "graph_of_constraints.hpp"
#include "oracles/collision_checker.hpp"

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kEps = 1e-9;

// A path timed as a polyline: per segment its duration and velocity.
struct Timed {
	Eigen::MatrixXd path;
	std::vector<double> h;
	std::vector<Eigen::VectorXd> s;
	double duration = 0.0;
};

// Each segment at constant velocity, its fastest joint at vmax, at least
// 3 blends long (so its blend knots fit); zero-length segments dropped. A
// path that doesn't move takes min_dt at rest.
Timed TimePolyline(const Eigen::MatrixXd& path, const PrioritizedOptions& o) {
	Timed out;
	std::vector<Eigen::VectorXd> rows = {path.row(0).transpose()};
	for (Eigen::Index k = 1; k < path.rows(); ++k)
		if ((path.row(k).transpose() - rows.back()).cwiseAbs().maxCoeff() > 1e-12) rows.push_back(path.row(k).transpose());
	if (rows.size() == 1) rows.push_back(rows[0]);
	out.path.resize(static_cast<Eigen::Index>(rows.size()), path.cols());
	for (size_t k = 0; k < rows.size(); ++k) out.path.row(static_cast<Eigen::Index>(k)) = rows[k].transpose();
	for (size_t k = 0; k + 1 < rows.size(); ++k) {
		const Eigen::VectorXd d = rows[k + 1] - rows[k];
		const double moving = d.cwiseAbs().maxCoeff();
		const double h = moving <= 1e-12 ? o.min_dt : std::max(moving / o.vmax, 3 * o.blend);
		out.h.push_back(h);
		out.s.push_back(d / h);
		out.duration += h;
	}
	return out;
}

// The knots after the start (which is at rest, at path row 0, at t0): at
// each velocity change one with the incoming velocity and one `blend` later
// on the next segment, its velocity; with every segment's duration scaled
// by `scale`. The last knot reaches `node`.
std::vector<ScheduleKnot> PolylineKnots(double t0, const Timed& timed, double scale, int node, double blend) {
	std::vector<ScheduleKnot> out;
	const int K = static_cast<int>(timed.h.size());
	const Eigen::VectorXd zero = Eigen::VectorXd::Zero(timed.path.cols());
	double t = t0;
	for (int j = 0; j < K; ++j) {
		const double h = timed.h[j] * scale;
		const Eigen::VectorXd s = timed.s[j] / scale, q = timed.path.row(j).transpose();
		if (j > 0) out.push_back({t, q, timed.s[j - 1] / scale, -1});
		out.push_back({t + blend, q + blend * s, s, -1});
		if (j == K - 1) {
			const Eigen::VectorXd goal = timed.path.row(j + 1).transpose();
			out.push_back({t + h - blend, goal - blend * s, s, -1});
			out.push_back({t + h, goal, zero, node});
		}
		t += h;
	}
	return out;
}

std::vector<double> Arange(double begin, double end, double step) {
	std::vector<double> ts;
	for (long k = 0;; ++k) {
		const double t = begin + k * step;
		if (t >= end) break;
		ts.push_back(t);
	}
	return ts;
}

}  // namespace

Eigen::MatrixXd EvaluateKnots(const std::vector<ScheduleKnot>& knots, const std::vector<double>& ts) {
	const Eigen::Index d = knots.at(0).q.size();
	Eigen::MatrixXd out(static_cast<Eigen::Index>(ts.size()), d);
	if (knots.size() == 1) {
		for (size_t k = 0; k < ts.size(); ++k) out.row(static_cast<Eigen::Index>(k)) = knots[0].q.transpose();
		return out;
	}
	size_t i = 0;
	for (size_t k = 0; k < ts.size(); ++k) {
		const double t = ts[k];
		// The last knot at or before t, at most the second to last.
		while (i + 2 < knots.size() && knots[i + 1].t <= t) ++i;
		const ScheduleKnot &a = knots[i], &b = knots[i + 1];
		const double h = std::max(b.t - a.t, 1e-12);
		const double u = std::clamp((t - a.t) / h, 0.0, 1.0);
		const double u2 = u * u, u3 = u2 * u;
		out.row(static_cast<Eigen::Index>(k)) =
			((2 * u3 - 3 * u2 + 1) * a.q + (u3 - 2 * u2 + u) * h * a.v + (-2 * u3 + 3 * u2) * b.q +
			 (u3 - u2) * h * b.v)
				.transpose();
	}
	return out;
}

PrioritizedScheduleResult PrioritizedSchedule(const PrioritizedProblem& problem, const GraphOfConstraints& graph,
					      const CollisionChecker& checker, const PlanAround& plan_around,
					      const ClearAround& clear_around, const PrioritizedOptions& o) {
	const int n = static_cast<int>(problem.x0s.size());
	if (static_cast<int>(problem.agent_nodes.size()) != n || static_cast<int>(problem.goals.size()) != n ||
	    static_cast<int>(problem.free_paths.size()) != n)
		throw std::invalid_argument("PrioritizedSchedule: expected one entry per agent");
	PrioritizedScheduleResult result;
	auto& tl = result.knots;
	for (int a = 0; a < n; ++a) tl.push_back({{0.0, problem.x0s[a], Eigen::VectorXd::Zero(problem.x0s[a].size()), -1}});
	std::vector<std::vector<double>> bounds(n);
	std::vector<double> ready(n, 0.0);
	std::vector<size_t> idx(n, 0);
	std::map<int, double> arrived;
	std::set<int> pending;
	for (const auto& nodes : problem.agent_nodes) pending.insert(nodes.begin(), nodes.end());
	std::map<std::pair<int, int>, std::vector<std::pair<int, int>>> group_of;
	for (const auto& group : problem.together) {
		std::vector<std::pair<int, int>> members(group.begin(), group.end());
		std::sort(members.begin(), members.end());
		members.erase(std::unique(members.begin(), members.end()), members.end());
		for (const auto& m : members) group_of[m] = members;
	}
	// (a, b) -> windows their gap isn't checked in.
	std::map<std::pair<int, int>, std::vector<std::pair<double, double>>> exempt;

	auto dwell = [&](int v) {
		const auto it = problem.dwell.find(v);
		return it == problem.dwell.end() ? 0.0 : it->second;
	};
	auto into = [&](int v) -> const std::vector<std::pair<int, double>>& {
		static const std::vector<std::pair<int, double>> none;
		const auto it = problem.into.find(v);
		return it == problem.into.end() ? none : it->second;
	};
	auto arrival = [&](int v) {
		const auto it = problem.arrival.find(v);
		return it == problem.arrival.end() ? kInf : it->second;
	};
	auto snap = [&](double t, double end) { return t - end <= kEps ? t : std::max(t, end + o.min_dt); };

	// The least gap of a at Qa to b at Qb over the samples at ts outside
	// their exempt windows.
	auto least = [&](int a, const Eigen::MatrixXd& Qa, int b, const Eigen::MatrixXd& Qb, const std::vector<double>& ts) {
		std::vector<Eigen::Index> keep;
		const auto ex = exempt.find({a, b});
		for (size_t k = 0; k < ts.size(); ++k) {
			bool in = false;
			if (ex != exempt.end())
				for (const auto& [t0, t1] : ex->second) in = in || (ts[k] >= t0 && ts[k] <= t1);
			if (!in) keep.push_back(static_cast<Eigen::Index>(k));
		}
		if (keep.empty()) return kInf;
		Eigen::MatrixXd A(static_cast<Eigen::Index>(keep.size()), Qa.cols()), B(A.rows(), Qb.cols());
		for (size_t k = 0; k < keep.size(); ++k) {
			A.row(static_cast<Eigen::Index>(k)) = Qa.row(keep[k]);
			B.row(static_cast<Eigen::Index>(k)) = Qb.row(keep[k]);
		}
		return checker.PairedGaps(graph, a, A, b, B).minCoeff();
	};
	// The least gap of a along `ks` (after `start`), then parked at its end,
	// to every other agent's committed timeline but `skip`'s.
	auto gap = [&](int a, const std::vector<ScheduleKnot>& ks, const ScheduleKnot& start, const std::set<int>& skip) {
		double horizon = ks.back().t;
		for (int b = 0; b < n; ++b)
			if (b != a && !skip.contains(b)) horizon = std::max(horizon, tl[b].back().t);
		const std::vector<double> ts = Arange(start.t, horizon + o.check_dt, o.check_dt);
		std::vector<ScheduleKnot> mine = {start};
		mine.insert(mine.end(), ks.begin(), ks.end());
		const Eigen::MatrixXd Qa = EvaluateKnots(mine, ts);
		double worst = kInf;
		for (int b = 0; b < n; ++b)
			if (b != a && !skip.contains(b)) worst = std::min(worst, least(a, Qa, b, EvaluateKnots(tl[b], ts), ts));
		return worst;
	};

	struct Member {
		int a, v;
		ScheduleKnot last;
		const std::optional<Eigen::MatrixXd>* free;
		Eigen::VectorXd goal;
		double t_min;
		Timed timed;
	};
	// `timed` from `last`, arriving at t_arrive: a hold at `last` until it
	// leaves, or, when that hold would be shorter than min_dt, the whole
	// path slowed to take the time. nullopt if it can't arrive that early.
	auto aligned = [&](const ScheduleKnot& last, double t_arrive, const Timed& timed,
			   int node) -> std::optional<std::vector<ScheduleKnot>> {
		double start = t_arrive - timed.duration, scale = 1.0;
		if (start < last.t - kEps) return std::nullopt;
		if (kEps < start - last.t && start - last.t < o.min_dt) {
			scale = (t_arrive - last.t) / timed.duration;
			start = last.t;
		}
		std::vector<ScheduleKnot> ks;
		if (start - last.t > kEps) ks.push_back({start, last.q, Eigen::VectorXd::Zero(last.q.size()), -1});
		const auto moving = PolylineKnots(start, timed, scale, node, o.blend);
		ks.insert(ks.end(), moving.begin(), moving.end());
		return ks;
	};
	// The least gap between a group's members along their new knots, outside
	// sync_window of their joint arrival.
	auto mutual = [&](const std::vector<Member>& members, const std::vector<std::vector<ScheduleKnot>>& kss,
			  double t_arrive) {
		double worst = kInf;
		for (size_t i = 0; i < members.size(); ++i)
			for (size_t j = i + 1; j < members.size(); ++j) {
				const Member &mi = members[i], &mj = members[j];
				const std::vector<double> ts =
					Arange(std::min(mi.last.t, mj.last.t), t_arrive - o.sync_window, o.check_dt);
				if (ts.empty()) continue;
				std::vector<ScheduleKnot> ki = {mi.last}, kj = {mj.last};
				ki.insert(ki.end(), kss[i].begin(), kss[i].end());
				kj.insert(kj.end(), kss[j].begin(), kss[j].end());
				worst = std::min(worst, checker.PairedGaps(graph, mi.a, EvaluateKnots(ki, ts), mj.a,
									   EvaluateKnots(kj, ts))
								.minCoeff());
			}
		return worst;
	};

	std::vector<std::string> why;
	auto remaining = [&] {
		for (int a = 0; a < n; ++a)
			if (idx[a] < problem.agent_nodes[a].size()) return true;
		return false;
	};
	while (remaining()) {
		std::vector<int> heads;
		for (int a = 0; a < n; ++a)
			if (idx[a] < problem.agent_nodes[a].size()) heads.push_back(a);
		std::stable_sort(heads.begin(), heads.end(), [&](int a, int b) {
			return arrival(problem.agent_nodes[a][idx[a]]) < arrival(problem.agent_nodes[b][idx[b]]);
		});
		why.clear();
		bool committed = false;
		for (int a : heads) {
			const int head = problem.agent_nodes[a][idx[a]];
			const auto g = group_of.find({a, head});
			const std::vector<std::pair<int, int>> group =
				g == group_of.end() ? std::vector<std::pair<int, int>>{{a, head}} : g->second;
			bool partners = true;
			for (const auto& [b, w] : group)
				partners = partners && idx[b] < problem.agent_nodes[b].size() && problem.agent_nodes[b][idx[b]] == w;
			if (!partners) {
				why.push_back(fmt::format("agent {} -> node {}: waits for its partners", a, head));
				continue;
			}
			std::set<int> group_nodes;
			for (const auto& [b, w] : group) group_nodes.insert(w);
			std::vector<Member> members;
			bool waiting = false;
			for (const auto& [b, w] : group) {
				double t_min = ready[b];
				for (const auto& [u, sep] : into(w)) {
					if (pending.contains(u)) {
						if (group_nodes.contains(u)) continue;
						const auto it = arrived.find(u);
						if (it == arrived.end()) {
							waiting = true;
							break;
						}
						t_min = std::max(t_min, it->second + sep);
					} else {
						const auto it = problem.done.find(u);
						t_min = std::max(t_min, (it == problem.done.end() ? 0.0 : it->second) + sep);
					}
				}
				if (waiting) break;
				const ScheduleKnot& last = tl[b].back();
				members.push_back({b, w, last, &problem.free_paths[b][idx[b]], problem.goals[b][idx[b]],
						   snap(t_min, last.t), {}});
			}
			if (waiting) {
				why.push_back(fmt::format("agent {} -> node {}: waits for an ordering", a, head));
				continue;
			}
			std::set<int> ids;
			for (const Member& m : members) ids.insert(m.a);
			std::vector<int> others;
			double other_end = 0.0;
			for (int c = 0; c < n; ++c)
				if (!ids.contains(c)) {
					others.push_back(c);
					other_end = std::max(other_end, tl[c].back().t);
				}
			auto checked = [&](const std::vector<std::vector<ScheduleKnot>>& kss, double t_arrive) {
				if (mutual(members, kss, t_arrive) < o.clear_margin) return false;
				for (size_t i = 0; i < members.size(); ++i)
					if (gap(members[i].a, kss[i], members[i].last, ids) < o.clear_margin) return false;
				return true;
			};
			struct Option {
				std::vector<std::vector<ScheduleKnot>> kss;
				std::string kind;
			};
			std::vector<Option> options;
			bool all_free = true;
			for (const Member& m : members) all_free = all_free && m.free->has_value();
			if (all_free) {
				double first = -kInf, latest = -kInf;
				for (Member& m : members) {
					m.timed = TimePolyline(**m.free, o);
					first = std::max(first, m.t_min + m.timed.duration);
					latest = std::max(latest, std::max(m.t_min, other_end) + m.timed.duration);
				}
				std::set<double> events;
				for (int c : others)
					for (double e : bounds[c])
						for (const Member& m : members)
							if (first < e + m.timed.duration && e + m.timed.duration <= latest)
								events.insert(e + m.timed.duration);
				std::vector<double> arrivals = {first};
				arrivals.insert(arrivals.end(), events.begin(), events.end());
				for (double t_arrive : arrivals) {
					std::vector<std::vector<ScheduleKnot>> kss;
					bool all = true;
					for (const Member& m : members) {
						auto ks = aligned(m.last, t_arrive, m.timed, m.v);
						if (!ks) {
							all = false;
							break;
						}
						kss.push_back(std::move(*ks));
					}
					if (all && checked(kss, t_arrive)) {
						options.push_back({std::move(kss), t_arrive == first ? "concurrent" : "waited"});
						break;
					}
				}
			}
			double lower = -kInf;
			for (const Member& m : members)
				lower = std::max(lower, std::max(m.t_min, other_end) + (m.goal - m.last.q).cwiseAbs().maxCoeff() / o.vmax);
			if (options.empty() || options[0].kss[0].back().t > lower) {
				Parked parked;
				for (int c : others) parked.push_back({c, tl[c].back().q});
				std::vector<Timed> paths;
				for (const Member& m : members) {
					bool clear = true;
					for (const auto& [c, q] : parked)
						clear = clear && checker.PairedGaps(graph, m.a, m.goal.transpose(), c, q.transpose())(0) >= 0.0;
					if (!clear) {
						why.push_back(fmt::format("agent {} -> node {}: its goal is not clear of a parked agent", m.a, m.v));
						break;
					}
					// The free path when it is already clear of the parked agents, else one planned around them.
					std::optional<Eigen::MatrixXd> path;
					if (m.free->has_value() && (parked.empty() || clear_around(m.a, **m.free, parked))) path = **m.free;
					else path = plan_around(m.a, m.last.q, m.goal, parked);
					if (!path) {
						why.push_back(fmt::format("agent {} -> node {}: no path with the others parked", m.a, m.v));
						break;
					}
					paths.push_back(TimePolyline(*path, o));
				}
				if (paths.size() == members.size()) {
					double t_arrive = -kInf;
					for (size_t i = 0; i < members.size(); ++i)
						t_arrive = std::max(t_arrive, std::max(members[i].t_min, other_end) + paths[i].duration);
					std::vector<std::vector<ScheduleKnot>> kss;
					for (size_t i = 0; i < members.size(); ++i)
						kss.push_back(*aligned(members[i].last, t_arrive, paths[i], members[i].v));
					// The others are parked: a group's members are still checked against each other.
					if (members.size() == 1 || mutual(members, kss, t_arrive) >= o.clear_margin)
						options.push_back({std::move(kss), "serialized"});
					else
						why.push_back(fmt::format("agents of node {}: no clear joint approach", group[0].second));
				}
			}
			if (options.empty()) continue;
			const Option& chosen = *std::min_element(options.begin(), options.end(), [](const Option& x, const Option& y) {
				return x.kss[0].back().t < y.kss[0].back().t;
			});
			const double t_arrive = chosen.kss[0].back().t;
			double max_dwell = 0.0;
			for (size_t i = 0; i < members.size(); ++i) {
				const Member& m = members[i];
				const auto& ks = chosen.kss[i];
				const double start = ks[0].node == -1 && ks[0].q.isApprox(tl[m.a].back().q, 1e-12) &&
							     ks[0].v.isZero(0.0)
							     ? ks[0].t
							     : tl[m.a].back().t;
				tl[m.a].insert(tl[m.a].end(), ks.begin(), ks.end());
				bounds[m.a].push_back(start);
				bounds[m.a].push_back(t_arrive);
				arrived[m.v] = t_arrive;
				ready[m.a] = t_arrive + std::max(dwell(m.v), o.min_hold);
				++idx[m.a];
				result.motions.push_back({m.a, m.v, start, t_arrive, chosen.kind});
				max_dwell = std::max(max_dwell, dwell(m.v));
			}
			for (size_t i = 0; i < members.size(); ++i)
				for (size_t j = i + 1; j < members.size(); ++j) {
					const std::pair<double, double> window = {t_arrive - o.sync_window,
										  t_arrive + max_dwell + o.sync_window};
					exempt[{members[i].a, members[j].a}].push_back(window);
					exempt[{members[j].a, members[i].a}].push_back(window);
				}
			committed = true;
			break;
		}
		if (!committed) {
			std::string blocked;
			for (size_t k = 0; k < why.size(); ++k) blocked += (k ? "; " : "") + why[k];
			result.blocked = blocked.empty() ? "no motion could be committed" : blocked;
			return result;
		}
	}
	return result;
}

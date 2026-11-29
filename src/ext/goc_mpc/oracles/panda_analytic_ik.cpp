#include "panda_analytic_ik.hpp"

#include "third_party/frantik/ik.hh"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

using Solver = Franka<double>;

// The Panda's modified-DH chain (a_{i-1}, alpha_{i-1}, d_i): link i is
// Rx(alpha) Tx(a) Rz(q_i) Tz(d) after link i-1.
constexpr double kA[7] = {0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088};
constexpr double kAlpha[7] = {0.0, -M_PI_2, M_PI_2, M_PI_2, -M_PI_2, M_PI_2, M_PI_2};
constexpr double kD[7] = {0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0};

// base_T_hand: link7, then the hand frame the solver uses (0.2104 m along z,
// -45 degrees about it).
Eigen::Isometry3d HandFK(const Eigen::VectorXd& q) {
	Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
	for (int i = 0; i < 7; ++i) {
		T = T * Eigen::AngleAxisd(kAlpha[i], Eigen::Vector3d::UnitX()) * Eigen::Translation3d(kA[i], 0.0, 0.0) *
		    Eigen::AngleAxisd(q(i), Eigen::Vector3d::UnitZ()) * Eigen::Translation3d(0.0, 0.0, kD[i]);
	}
	return T * Eigen::Translation3d(0.0, 0.0, Solver::d7e) * Eigen::AngleAxisd(-M_PI_4, Eigen::Vector3d::UnitZ());
}

const PandaArm& ArmOf(const std::map<int, PandaArm>& arms, int agent) {
	const auto it = arms.find(agent);
	if (it == arms.end()) throw std::out_of_range(fmt::format("PandaAnalyticIK: no arm for agent {}", agent));
	return it->second;
}

}  // namespace

PandaAnalyticIK::PandaAnalyticIK(std::map<int, PandaArm> arms, int q7_samples)
    : _arms(std::move(arms)), _q7_samples(q7_samples) {
	if (_q7_samples < 1) throw std::invalid_argument("PandaAnalyticIK: q7_samples must be at least 1");
	for (const auto& [agent, arm] : _arms)
		if (arm.lower.size() != 7 || arm.upper.size() != 7)
			throw std::invalid_argument(
				fmt::format("PandaAnalyticIK: agent {}: joint limits need 7 entries", agent));
}

Eigen::Isometry3d PandaAnalyticIK::ForwardKinematics(int agent, const Eigen::VectorXd& q) const {
	const PandaArm& arm = ArmOf(_arms, agent);
	return arm.world_T_base * HandFK(q) * arm.hand_T_link;
}

std::vector<Eigen::VectorXd> PandaAnalyticIK::Solve(int agent, const Eigen::Isometry3d& world_T_link,
						    const Eigen::VectorXd& reference, const Eigen::VectorXd& lower,
						    const Eigen::VectorXd& upper) const {
	const PandaArm& arm = ArmOf(_arms, agent);
	if (reference.size() != 7)
		throw std::invalid_argument(
			fmt::format("PandaAnalyticIK: agent {}: reference has {} entries, not 7", agent, reference.size()));
	Eigen::VectorXd lo = arm.lower, hi = arm.upper;
	if (lower.size() == 7) lo = lo.cwiseMax(lower);
	if (upper.size() == 7) hi = hi.cwiseMin(upper);
	const Eigen::Matrix4d base_T_hand =
		(arm.world_T_base.inverse() * world_T_link * arm.hand_T_link.inverse()).matrix();

	std::vector<double> q7s;
	if (reference(6) >= lo(6) && reference(6) <= hi(6)) q7s.push_back(reference(6));
	for (int k = 0; k < _q7_samples; ++k)
		q7s.push_back(_q7_samples == 1 ? 0.5 * (lo(6) + hi(6)) : lo(6) + (hi(6) - lo(6)) * k / (_q7_samples - 1));

	std::vector<Eigen::VectorXd> valid;
	for (const double q7 : q7s) {
		for (const Solver::Array& raw : Solver::ik(base_T_hand, q7, reference.data())) {
			Eigen::VectorXd q = Eigen::Map<const Eigen::VectorXd>(raw.data(), 7);
			if (!q.allFinite() || (q.array() < lo.array()).any() || (q.array() > hi.array()).any()) continue;
			const Eigen::Isometry3d fk = ForwardKinematics(agent, q);
			if ((fk.translation() - world_T_link.translation()).lpNorm<Eigen::Infinity>() > kTolerance ||
			    (fk.linear() - world_T_link.linear()).lpNorm<Eigen::Infinity>() > kTolerance)
				continue;
			const bool duplicate = std::any_of(valid.begin(), valid.end(), [&](const Eigen::VectorXd& v) {
				return (v - q).lpNorm<Eigen::Infinity>() < 1e-9;
			});
			if (!duplicate) valid.push_back(std::move(q));
		}
	}
	std::stable_sort(valid.begin(), valid.end(), [&](const Eigen::VectorXd& x, const Eigen::VectorXd& y) {
		return (x - reference).squaredNorm() < (y - reference).squaredNorm();
	});
	return valid;
}

std::vector<Eigen::VectorXd> PandaAnalyticIK::Solve(const IkRequest& request) const {
	const auto arm_it = _arms.find(request.agent);
	if (arm_it == _arms.end() || arm_it->second.link != request.link) return {};
	return Solve(request.agent, request.world_T_link, request.reference, request.lower, request.upper);
}

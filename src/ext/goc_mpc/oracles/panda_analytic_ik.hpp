#pragma once

#include "initialization_oracle.hpp"

#include <Eigen/Geometry>

#include <map>
#include <string>
#include <vector>

// One Franka Panda as the oracle sees it: world_T_base places link0,
// hand_T_link puts `link` (the graph's FK link) relative to the Franka Hand
// end-effector frame the analytic solver works in (link7, then 0.2104 m along
// its z and -45 degrees about it), and [lower, upper] bounds the joints.
struct PandaArm {
	Eigen::Isometry3d world_T_base = Eigen::Isometry3d::Identity();
	Eigen::Isometry3d hand_T_link = Eigen::Isometry3d::Identity();
	std::string link;
	Eigen::VectorXd lower, upper;
};

// He and Liu's analytic Panda inverse kinematics (frantik's header,
// third_party/frantik): for each sampled value of joint 7 (the reference's
// first, then `q7_samples` evenly over its range), every branch (up to 4)
// that this arm's own FK reproduces and that fits the joint limits -- the
// arm's and the request's both -- nearest the reference first, duplicates
// removed. Joint 7 is sampled, so an empty answer proves nothing
// (complete() is false). A request for another link, or for an agent with no
// arm, gets none.
class PandaAnalyticIK : public IkSolver {
public:
	// Per agent id.
	explicit PandaAnalyticIK(std::map<int, PandaArm> arms, int q7_samples = 16);

	std::vector<Eigen::VectorXd> Solve(const IkRequest& request) const override;
	bool complete() const override { return false; }

	// The valid solutions for `agent`'s link at world_T_link within the
	// arm's limits and [lower, upper] (when given), nearest `reference`
	// first.
	std::vector<Eigen::VectorXd> Solve(int agent, const Eigen::Isometry3d& world_T_link,
					   const Eigen::VectorXd& reference, const Eigen::VectorXd& lower = {},
					   const Eigen::VectorXd& upper = {}) const;

	// world_T_link at q under the oracle's model of `agent`.
	Eigen::Isometry3d ForwardKinematics(int agent, const Eigen::VectorXd& q) const;

	const std::map<int, PandaArm>& arms() const { return _arms; }
	int q7_samples() const { return _q7_samples; }

	// A branch is kept when its FK reproduces the target to within this
	// (metres, and max rotation-matrix entry).
	static constexpr double kTolerance = 1e-6;

private:
	std::map<int, PandaArm> _arms;
	int _q7_samples;
};

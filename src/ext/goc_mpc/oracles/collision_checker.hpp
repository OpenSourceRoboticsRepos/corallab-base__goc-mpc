#pragma once

#include <array>

#include <Eigen/Core>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "../agent_collision_model.hpp"
#include "../obstacle_set.hpp"

struct GraphOfConstraints;

// Collision checking for an initialization oracle: whether an agent's
// configuration at a node collides with the environment or with the other
// agents already placed there.

// The other agents at the node: (agent, configuration).
struct CollisionScene {
	int node = -1;
	std::vector<std::pair<int, Eigen::VectorXd>> others;
};

struct CollisionResult {
	bool free = true;
	// What it hit, when not free.
	std::string hit;
};

class CollisionChecker {
public:
	virtual ~CollisionChecker() = default;

	// One result per configuration of `agent`, each against the scene.
	// Called concurrently from several threads when the oracle runs with
	// threads > 1.
	virtual std::vector<CollisionResult> CheckBatch(const GraphOfConstraints& graph, int agent,
							const std::vector<Eigen::VectorXd>& configurations,
							const CollisionScene& scene) const = 0;

	// Per (configuration of `agent`, configuration of `other`): the smallest
	// gap between their collision spheres (negative: overlapping). Throws
	// unless implemented.
	virtual Eigen::MatrixXd AgentGaps(const GraphOfConstraints& graph, int agent,
					  const std::vector<Eigen::VectorXd>& configurations, int other,
					  const std::vector<Eigen::VectorXd>& other_configurations) const;

	// Per row k: the smallest gap between `agent`'s spheres at
	// configurations.row(k) and `other`'s at other_configurations.row(k)
	// (configurations at the same instants). By default AgentGaps per row.
	virtual Eigen::VectorXd PairedGaps(const GraphOfConstraints& graph, int agent, const Eigen::MatrixXd& configurations,
					   int other, const Eigen::MatrixXd& other_configurations) const;
};

class VampEnvironment;
class VampRobot;
struct VampFrame;

// Collision checks through VAMP. An agent named in `robots` (agent -> a
// compiled VAMP robot, see VampRobot::Names()) is checked by that robot's
// generated kernel in its base frame (the pose its agent_collision_spec
// welds it at): its spheres against the obstacle set's spheres and boxes,
// each grown by its margin, and against the scene agents' spheres, plus its
// own self-collision. That robot's spheres must be the spec's (checked on
// first use). Any other agent with a spec has its spheres -- through the
// same Drake-plant sphere model GraphShortPathMPC uses -- queried against
// the same shapes, without self-collision. An agent with neither has no
// spheres and never collides. `inflation` grows every sphere.
//
// The obstacles are held in a VAMP environment built once (per agent, in its
// robot's base frame); the scene agents' spheres are checked against the
// agent's spheres directly. With `explain`, a colliding result's `hit` says
// what collided (a link and the obstacle, agent link or own link it hit);
// without, it is just "collision", which skips naming the shapes.
class VampCollisionChecker : public CollisionChecker {
public:
	// Copies the obstacle set's spheres and boxes.
	explicit VampCollisionChecker(const ObstacleSet& obstacles, double inflation = 0.0,
				      std::map<int, std::string> robots = {}, bool explain = false);
	~VampCollisionChecker() override;

	std::vector<CollisionResult> CheckBatch(const GraphOfConstraints& graph, int agent,
						const std::vector<Eigen::VectorXd>& configurations,
						const CollisionScene& scene) const override;
	// The spheres grown by `inflation`, as CheckBatch checks agents.
	Eigen::MatrixXd AgentGaps(const GraphOfConstraints& graph, int agent,
				  const std::vector<Eigen::VectorXd>& configurations, int other,
				  const std::vector<Eigen::VectorXd>& other_configurations) const override;
	// An agent with a VAMP robot's spheres from its kernel's batched sphere
	// forward kinematics; grown by `inflation`, as AgentGaps.
	Eigen::VectorXd PairedGaps(const GraphOfConstraints& graph, int agent, const Eigen::MatrixXd& configurations,
				   int other, const Eigen::MatrixXd& other_configurations) const override;

	double inflation() const { return _inflation; }
	const std::map<int, std::string>& robots() const { return _robots; }
	bool explain() const { return _explain; }

private:
	struct Sphere {
		Eigen::Vector3d center;
		double radius;
		int index;
	};
	// A VAMP robot placed for one (graph, agent).
	struct Placed {
		std::shared_ptr<const VampRobot> robot;
		std::shared_ptr<const VampFrame> base_from_world;
		// The obstacles in the robot's base frame.
		std::shared_ptr<const VampEnvironment> obstacles;
		// The spec sphere each kernel sphere is.
		std::vector<int> spec_index;
	};
	std::vector<Sphere> Spheres(const GraphOfConstraints& graph, int agent, const Eigen::VectorXd& q) const;
	// World-frame (x, y, z, r) of every sphere of `agent` at each row of
	// `configurations`, row-major: the same count per row.
	std::vector<std::array<double, 4>> WorldSpheres(const GraphOfConstraints& graph, int agent,
							const Eigen::MatrixXd& configurations, int* per_row) const;
	const Placed& Place(const GraphOfConstraints& graph, int agent) const;

	struct Shapes;
	std::unique_ptr<Shapes> _shapes;
	double _inflation;
	std::map<int, std::string> _robots;
	bool _explain;
	// The obstacles in the world frame, for agents without a VAMP robot.
	std::shared_ptr<const VampEnvironment> _world;
	mutable std::mutex _mutex;
	// Idle sphere models per (graph, agent): a model's Eval isn't
	// reentrant, so each concurrent caller takes its own.
	mutable std::map<std::pair<const GraphOfConstraints*, int>,
			 std::vector<std::unique_ptr<sqp_short_path::AgentCollisionModel>>>
		_pool;
	mutable std::map<std::pair<const GraphOfConstraints*, int>, Placed> _placed;
};

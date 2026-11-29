#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>

#include <drake/bindings/pydrake/symbolic_types_pybind.h>
#include <fmt/format.h>

#include "graph_of_constraints.hpp"
#include "graph_waypoint_mpc.hpp"
#include "milp_waypoint_mpc.hpp"
#include "gcs_waypoint_mpc.hpp"
#include "scip_waypoint_mpc.hpp"
#include "vrp_waypoint_mpc.hpp"
#include "oracles/initialization_oracle.hpp"
#include "oracles/propagation_oracle.hpp"
#include "oracles/route_solver.hpp"
#include "oracles/ur_analytic_ik.hpp"
#include "oracles/panda_analytic_ik.hpp"
#include "oracles/variable_couplings.hpp"
#include "oracles/vamp_environment.hpp"
#include "graph_timing_mpc.hpp"
#include "prioritized_schedule.hpp"
#include "graph_short_path_mpc.hpp"
#include "repulsive_refiner.hpp"
#include "spacetime_repulsion.hpp"

using drake::symbolic::Expression;
namespace py = pybind11;

class PyArcTravelTimeModel : public ArcTravelTimeModel {
public:
	using ArcTravelTimeModel::ArcTravelTimeModel;
	std::tuple<Eigen::VectorXd, Eigen::MatrixXd, Eigen::MatrixXd> Linearize(
		const Eigen::MatrixXd& X, const Eigen::MatrixXd& Y) const override {
		using Result = std::tuple<Eigen::VectorXd, Eigen::MatrixXd, Eigen::MatrixXd>;
		PYBIND11_OVERRIDE_PURE_NAME(Result, ArcTravelTimeModel, "linearize", Linearize, X, Y);
	}
	Eigen::VectorXd TravelTime(const Eigen::MatrixXd& X, const Eigen::MatrixXd& Y) const override {
		PYBIND11_OVERRIDE_NAME(Eigen::VectorXd, ArcTravelTimeModel, "travel_time", TravelTime, X, Y);
	}
};

class PyIkSolver : public IkSolver {
public:
	using IkSolver::IkSolver;
	std::vector<Eigen::VectorXd> Solve(const IkRequest& request) const override {
		PYBIND11_OVERRIDE_PURE_NAME(std::vector<Eigen::VectorXd>, IkSolver, "solve", Solve, request);
	}
	bool complete() const override { PYBIND11_OVERRIDE(bool, IkSolver, complete); }
};

class PyCollisionChecker : public CollisionChecker {
public:
	using CollisionChecker::CollisionChecker;
	std::vector<CollisionResult> CheckBatch(const GraphOfConstraints& graph, int agent,
						const std::vector<Eigen::VectorXd>& configurations,
						const CollisionScene& scene) const override {
		PYBIND11_OVERRIDE_PURE_NAME(std::vector<CollisionResult>, CollisionChecker, "check_batch", CheckBatch,
					    graph, agent, configurations, scene);
	}
};

class PyInitializationOracle : public InitializationOracle {
public:
	using InitializationOracle::InitializationOracle;
	InitialGuess Initialize(const InitializationRequest& request) const override {
		PYBIND11_OVERRIDE_PURE_NAME(InitialGuess, InitializationOracle, "initialize", Initialize, request);
	}
};

Eigen::Isometry3d IsometryFrom(const Eigen::Matrix4d& T) {
	Eigen::Isometry3d out = Eigen::Isometry3d::Identity();
	out.linear() = T.topLeftCorner<3, 3>();
	out.translation() = T.topRightCorner<3, 1>();
	return out;
}

/*
 * PYBIND11 MODULE
 */

void init_submodule_goc_mpc(py::module_& m) {
        py::module_ goc_mpc = m.def_submodule("goc_mpc", "GoC-MPC module.");

	// Canonical hold registry record -- see HoldDeclaration's own docstring
	// (graph_of_constraints.hpp). Exactly one of robot_ag/var_id is set.
	py::class_<HoldDeclaration>(goc_mpc, "HoldDeclaration")
		.def_readonly("id", &HoldDeclaration::id)
		.def_readonly("u_node", &HoldDeclaration::u_node)
		.def_readonly("v_node", &HoldDeclaration::v_node)
		.def_readonly("held_point_ids", &HoldDeclaration::held_point_ids)
		.def_readonly("robot_ag", &HoldDeclaration::robot_ag)
		.def_readonly("var_id", &HoldDeclaration::var_id)
		.def_readonly("rigid", &HoldDeclaration::rigid);

	py::class_<AgentInteraction> agent_interaction(goc_mpc, "AgentInteraction");
	agent_interaction
		.def(py::init<int, int, int, int, int, int, AgentInteraction::Type>(),
		     py::arg("agent_i"), py::arg("agent_i_depth"),
		     py::arg("agent_j"), py::arg("agent_j_depth"),
		     py::arg("node_u"), py::arg("node_v"), py::arg("type"))
		.def_readwrite("agent_i", &AgentInteraction::agent_i)
		.def_readwrite("agent_i_depth", &AgentInteraction::agent_i_depth)
		.def_readwrite("agent_j", &AgentInteraction::agent_j)
		.def_readwrite("agent_j_depth", &AgentInteraction::agent_j_depth)
		.def_readwrite("node_u", &AgentInteraction::node_u)
		.def_readwrite("node_v", &AgentInteraction::node_v)
		.def_readwrite("type", &AgentInteraction::type);
	py::enum_<AgentInteraction::Type>(agent_interaction, "Type")
		.value("LESS_THAN", AgentInteraction::Type::LESS_THAN)
		.value("EQUAL", AgentInteraction::Type::EQUAL)
		.export_values();

	py::class_<PhiAgentSource>(goc_mpc, "PhiAgentSource")
		// "none" | "var" | "fixed" | "formula" -- see the C++ PhiAgentSource
		// doc comment.
		.def_property_readonly("kind", [](const PhiAgentSource& s) -> const char* {
			switch (s.kind) {
				case PhiAgentSource::kNone:    return "none";
				case PhiAgentSource::kVar:     return "var";
				case PhiAgentSource::kFixed:   return "fixed";
				case PhiAgentSource::kFormula: return "formula";
			}
			return "none";
		})
		.def_readonly("var_id", &PhiAgentSource::var_id)
		.def_property_readonly("agents", [](const PhiAgentSource& s) {
			return std::vector<int>(s.agents.begin(), s.agents.end());
		})
		.def("__repr__", [](const PhiAgentSource& s) {
			const char* k = s.kind == PhiAgentSource::kNone ? "none"
			              : s.kind == PhiAgentSource::kVar ? "var"
			              : s.kind == PhiAgentSource::kFixed ? "fixed" : "formula";
			std::string agents = "{";
			bool first = true;
			for (int a : s.agents) { if (!first) agents += ","; agents += std::to_string(a); first = false; }
			agents += "}";
			return "PhiAgentSource(kind=" + std::string(k) +
			       ", var_id=" + std::to_string(s.var_id) + ", agents=" + agents + ")";
		});

	py::class_<GraphOfConstraints>(goc_mpc, "GraphOfConstraints")
		.def(py::init<const std::vector<CubicConfigurationSpline::Spec>&,
		              const std::vector<CubicConfigurationSpline::Spec>&,
		              double,
		              double,
		              const std::vector<std::string>&,
		              const std::vector<std::string>&,
		              int>(),
		     py::arg("robot_specs"),
		     py::arg("object_specs"),
		     py::arg("state_lower_bound"),
		     py::arg("state_upper_bound"),
		     py::arg("robot_names") = std::vector<std::string>{},
		     py::arg("object_names") = std::vector<std::string>{},
		     // Ambient Cartesian workspace dimensionality (2 or 3) --
		     // see GraphOfConstraints::workspace_dim's doc comment.
		     py::arg("workspace_dim") = 3)
		.def_readonly("workspace_dim", &GraphOfConstraints::workspace_dim)
		.def_readonly("_robot_specs", &GraphOfConstraints::_robot_specs)
		// The global state box every waypoint row lies in (total_dim each).
		.def_readonly("_global_x_lb", &GraphOfConstraints::_global_x_lb)
		.def_readonly("_global_x_ub", &GraphOfConstraints::_global_x_ub)
		.def_readonly("structure", &GraphOfConstraints::structure)
		.def_readonly("num_agents", &GraphOfConstraints::num_agents)
		.def_readonly("num_objects", &GraphOfConstraints::num_objects)
		.def_readonly("num_phis", &GraphOfConstraints::num_phis)
		.def_readonly("num_variables", &GraphOfConstraints::num_variables)
		.def_readonly("total_dim", &GraphOfConstraints::total_dim)
		// Per-agent/per-object ambient width and CUMULATIVE column offset
		// into the flat state row (x/MILP's W) -- see GraphOfConstraints::
		// agent_col_offset/object_col_offset's own doc comment. Agents/
		// objects need not share a width with each other; there is no
		// single graph-wide `dim`/`non_robot_dim` any more.
		.def("robot_ambient_dim", &GraphOfConstraints::robot_ambient_dim, py::arg("agent_id"))
		.def("robot_tangent_dim", &GraphOfConstraints::robot_tangent_dim, py::arg("agent_id"))
		.def("object_ambient_dim", &GraphOfConstraints::object_ambient_dim, py::arg("object_id"))
		.def("constrained_columns", &GraphOfConstraints::constrained_columns,
		     py::arg("node"), py::arg("var_assignments") = Eigen::VectorXi())
		.def("agent_col_offset", &GraphOfConstraints::agent_col_offset, py::arg("agent_id"))
		.def("object_col_offset", &GraphOfConstraints::object_col_offset, py::arg("object_id"))
		// Whole-array form of the above (agent_col_offset(i) for i in
		// 0..num_agents inclusive, etc.) -- more ergonomic than a Python
		// loop of per-index calls for callers that need the full table.
		.def_readonly("agent_col_offsets", &GraphOfConstraints::_agent_col_offsets)
		.def_readonly("object_col_offsets", &GraphOfConstraints::_object_col_offsets)
		.def_readonly("unpassable_nodes", &GraphOfConstraints::unpassable_nodes)
		.def_readonly("backtrack_map", &GraphOfConstraints::backtrack_map)
		.def_readonly("alternative_groups", &GraphOfConstraints::alternative_groups)
		.def_readonly("repeat_reopen", &GraphOfConstraints::repeat_reopen)
		// Node phi ids flagged add_constraint(..., routes=False) -- excluded
		// from get_agent_paths' agent-node ownership resolution.
		.def_readonly("phi_routing_exempt", &GraphOfConstraints::_phi_routing_exempt)
		// Canonical hold registry (see HoldDeclaration) -- populated by
		// add_robot_holding_cube_constraint/add_assignable_robot_holding_
		// point_constraint. Single source of truth for "which edges hold
		// which objects" for the waypoint solvers, the initialization
		// oracle and GraphOfConstraintsMPC's hold-drift check.
		.def_readonly("hold_ops", &GraphOfConstraints::hold_ops)
		// add_variable_constraint / add_variable_ineq_constraint records:
		// {var: allowed agents} (absent == every agent) and [(var1, var2)].
		.def_readonly("var_candidates", &GraphOfConstraints::var_candidates)
		.def_readonly("var_ineq_pairs", &GraphOfConstraints::var_ineq_pairs)
		// Raw Formula records for the unified symbolic constraint API
		// (add_constraint / add_assignable_constraint / add_edge_constraint),
		// keyed by phi id — introspectable from Python (e.g. to report or
		// re-evaluate a constraint) without duplicating it by hand.
		.def_property_readonly("phi_to_formula_map", [](const GraphOfConstraints& self) {
			std::map<int, drake::symbolic::Formula> out;
			for (const auto& [id, rec] : self.symbolic_ops) out[id] = rec.formula;
			return out;
		})
		.def("add_variable", &GraphOfConstraints::add_variable)
		.def("add_grasp_change", &GraphOfConstraints::add_grasp_change)
		.def("add_assignable_grasp_change", &GraphOfConstraints::add_assignable_grasp_change)
		.def("get_grasp_changes", &GraphOfConstraints::get_grasp_changes)
		.def("make_node_unpassable", &GraphOfConstraints::make_node_unpassable)
		// symbolic_fk_fn: optionally the same FK written over symbolic
		// inputs (e.g. numpy object arrays with pydrake.symbolic sin/cos),
		// called once here with agent_q(agent_id) and returning
		// (position, rotation) expressions -- what SCIPWaypointMPC compiles
		// agent_link_pos/agent_link_rot constraints from.
		.def("set_robot_fk",
		     [](GraphOfConstraints& g, int agent_id, const std::string& link_name, py::function fk_fn,
			py::object symbolic_fk_fn) {
			     g.set_robot_fk(agent_id, link_name, std::move(fk_fn));
			     if (symbolic_fk_fn.is_none()) return;
			     const py::tuple result = symbolic_fk_fn(g.agent_q(agent_id));
			     if (result.size() != 2)
				     throw std::runtime_error("set_robot_fk: symbolic_fk_fn must return (position, rotation)");
			     static const py::object asarray = py::module_::import("numpy").attr("asarray");
			     auto flat = [](py::handle h) {
				     const py::list items = asarray(h).attr("reshape")(-1).attr("tolist")();
				     drake::VectorX<drake::symbolic::Expression> out(items.size());
				     for (size_t k = 0; k < items.size(); ++k)
					     out(k) = py::isinstance<py::float_>(items[k]) || py::isinstance<py::int_>(items[k])
							      ? drake::symbolic::Expression(items[k].cast<double>())
							      : items[k].cast<drake::symbolic::Expression>();
				     return out;
			     };
			     g.set_robot_symbolic_fk(agent_id, link_name, flat(result[0]), flat(result[1]));
		     },
		     py::arg("agent_id"), py::arg("link_name"), py::arg("fk_fn"), py::arg("symbolic_fk_fn") = py::none())
		// Register a configuration-dependent workspace-sphere collision
		// body for an agent of GraphShortPathMPC (v2 plan Stage 3):
		// `model_path` is a URDF/MJCF/SDF parsed once into a Drake
		// MultibodyPlant, `base_link` is welded to the world at
		// `base_translation` + `base_quaternion_wxyz` (wxyz), and `spheres`
		// is a list of `(body_name, offset_xyz, radius)` in that body's
		// local frame. The agent must be a fixed-base all-revolute arm
		// registered as one Block::R(n_joints) with n_joints ==
		// plant.num_positions(). Consumed by GraphShortPathMPC's
		// constructor, so register BEFORE constructing the solver.
		.def("set_agent_collision_model",
		     [](GraphOfConstraints& g, int agent_id, const std::string& model_path,
			const std::string& base_link, const Eigen::Vector3d& base_translation,
			const Eigen::Vector4d& base_quaternion_wxyz,
			const std::vector<std::tuple<std::string, Eigen::Vector3d, double>>& spheres) {
			     sqp_short_path::AgentCollisionSpec spec;
			     spec.model_path = model_path;
			     spec.base_link = base_link;
			     spec.base_translation = base_translation;
			     spec.base_quaternion_wxyz = base_quaternion_wxyz;
			     for (const auto& [body, offset, radius] : spheres) {
				     sqp_short_path::CollisionSphereSpec s;
				     s.body = body;
				     s.offset = offset;
				     s.radius = radius;
				     spec.spheres.push_back(std::move(s));
			     }
			     g.agent_collision_specs[agent_id] = std::move(spec);
		     },
		     py::arg("agent_id"), py::arg("model_path"), py::arg("base_link"),
		     py::arg("base_translation") = Eigen::Vector3d::Zero(),
		     py::arg("base_quaternion_wxyz") = Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
		     py::arg("spheres") =
			     std::vector<std::tuple<std::string, Eigen::Vector3d, double>>{})
		// Raw (agent_id, link_name) -> fk_fn registry (see set_robot_fk's
		// doc comment), exposed read-only -- e.g. to list an agent's
		// registered links.
		.def_readonly("robot_fk_registry", &GraphOfConstraints::robot_fk_registry)
		.def("link_pose", &GraphOfConstraints::link_pose,
		     py::arg("agent_id"), py::arg("x"), py::arg("link_name") = "ee")
		.def("point_position", &GraphOfConstraints::point_position,
		     py::arg("point_id"), py::arg("x"))
		.def("add_node", &GraphOfConstraints::add_node,
		     py::arg("name") = py::none())
		.def("add_nodes", &GraphOfConstraints::add_nodes,
		     py::arg("n"), py::arg("names") = py::none())
		.def("set_node_name", &GraphOfConstraints::set_node_name,
		     py::arg("k"), py::arg("name"))
		.def("set_node_names", &GraphOfConstraints::set_node_names,
		     py::arg("ks"), py::arg("names"))
		.def("get_node_name", &GraphOfConstraints::get_node_name,
		     py::arg("k"))
		.def_readonly("node_names", &GraphOfConstraints::node_names)
		.def("get_phi_ids", &GraphOfConstraints::get_phi_ids)
		.def("get_next_edge_phis", &GraphOfConstraints::get_next_edge_phis)
		.def("get_agent_paths", &GraphOfConstraints::get_agent_paths,
		     py::arg("remaining_vertices"), py::arg("var_assignments"), py::arg("t_by_node"))
		.def_static("reindex_agent_interactions", &GraphOfConstraints::reindex_agent_interactions,
		     py::arg("agent_interactions"), py::arg("agent_node_ids"))
		.def("evaluate_phi", &GraphOfConstraints::evaluate_phi)
		.def("evaluate_phi_value", &GraphOfConstraints::evaluate_phi_value)
		.def("evaluate_edge_phi", &GraphOfConstraints::evaluate_edge_phi)
		.def("get_edge_phi_agent", &GraphOfConstraints::get_edge_phi_agent)
		.def("add_backtrack_links", &GraphOfConstraints::add_backtrack_links)
		.def("add_manual_backtrack_links", &GraphOfConstraints::add_manual_backtrack_links)
		.def("add_alternatives", &GraphOfConstraints::add_alternatives, py::arg("nodes"))
		.def("add_repeat", &GraphOfConstraints::add_repeat, py::arg("node"), py::arg("reopen"))
		.def("set_agent_park", &GraphOfConstraints::set_agent_park, py::arg("agent"), py::arg("q"),
		     py::arg("speed") = 0.5)
		.def_readonly("agent_park", &GraphOfConstraints::agent_park)
		// ASSIGNMENT COMMIT  //////////////////////////////////////////
		// Declares that completing `node` pins variable `var`'s resolved
		// agent for as long as anything downstream still references it --
		// see commit_trigger_node_to_var/committed_assignments.
		// GraphOfConstraintsMPC drives the runtime pin/unpin via
		// commit_variable_assignment/clear_variable_commitment as `node`
		// completes or gets reopened by backtracking.
		.def("add_variable_commit", &GraphOfConstraints::add_variable_commit,
		     py::arg("var"), py::arg("node"))
		.def("commit_variable_assignment", &GraphOfConstraints::commit_variable_assignment,
		     py::arg("var"), py::arg("agent"))
		.def("clear_variable_commitment", &GraphOfConstraints::clear_variable_commitment,
		     py::arg("var"))
		.def("get_commit_trigger_var", &GraphOfConstraints::get_commit_trigger_var,
		     py::arg("node"))
		// HOLD DECLARATIONS  //////////////////////////////////////////
		// Canonical way to declare that held_point_ids are rigidly held by
		// a robot over edge (u -> v) -- see HoldDeclaration/hold_ops above.
		.def("add_hold", &GraphOfConstraints::add_hold,
		     py::arg("u"),
		     py::arg("v"),
		     py::arg("robot_ag"),
		     py::arg("held_point_ids"),
		     py::arg("rigid") = false)
		.def("add_assignable_hold", &GraphOfConstraints::add_assignable_hold,
		     py::arg("u"),
		     py::arg("v"),
		     py::arg("var"),
		     py::arg("held_point_ids"),
		     py::arg("rigid") = false)
		// Holds currently in progress given remaining_vertices -- see
		// get_current_holds's own doc comment.
		.def("get_current_holds", &GraphOfConstraints::get_current_holds,
		     py::arg("remaining_vertices"))
		// EDGE TIMING CONSTRAINTS  ///////////////////////////////////
		.def("add_edge_min_tau_constraint", &GraphOfConstraints::add_edge_min_tau_constraint,
		     py::arg("u"),
		     py::arg("v"),
		     py::arg("minimum_time_delta"))
		// {(u, v): minimum time delta} for every add_edge_min_tau_constraint.
		.def_readonly("edge_min_tau_map", &GraphOfConstraints::edge_to_min_tau_map)
		.def("set_node_dwell", &GraphOfConstraints::set_node_dwell,
		     py::arg("node"), py::arg("seconds"))
		.def("get_node_dwell", &GraphOfConstraints::get_node_dwell, py::arg("node"))
		.def_readonly("node_dwell_map", &GraphOfConstraints::node_dwell_map)
		// VARIABLE CONSTRAINTS ///////////////////////////////////////
		.def("add_variable_constraint", &GraphOfConstraints::add_variable_constraint)
		.def("add_variable_ineq_constraint", &GraphOfConstraints::add_variable_ineq_constraint)
		// SYMBOLIC UNIFIED CONSTRAINT API ////////////////////////////
		.def("object_q", &GraphOfConstraints::object_q, py::arg("object_q"))
		.def("agent_q", &GraphOfConstraints::agent_q, py::arg("agent_q"))
		// An agent's velocity at a node (tangent space) -- add_constraint
		// on it constrains the timing solve's knot velocity there (see
		// GraphOfConstraints::add_velocity_constraint).
		.def("agent_v", &GraphOfConstraints::agent_v, py::arg("agent_id"))
		.def("var_agent_q", &GraphOfConstraints::var_agent_q, py::arg("var"))
		// Runtime-editable scalar parameters -- see GraphOfConstraints::_param's
		// doc comment. add_param declares one (returning its id); param(id)
		// is the placeholder Expression to reference inside a Formula;
		// set_param overwrites its value in place (no Formula re-authoring).
		.def("add_param", &GraphOfConstraints::add_param, py::arg("initial_value") = 0.0)
		.def("param", &GraphOfConstraints::param, py::arg("id"))
		.def("set_param", &GraphOfConstraints::set_param, py::arg("id"), py::arg("value"))
		.def("view_param_values", &GraphOfConstraints::view_param_values,
		     py::return_value_policy::reference_internal)
		.def("num_params", &GraphOfConstraints::num_params)
		.def("agent_link_pos", &GraphOfConstraints::agent_link_pos,
		     py::arg("agent_id"), py::arg("link_name"))
		.def("agent_link_rot", &GraphOfConstraints::agent_link_rot,
		     py::arg("agent_id"), py::arg("link_name"))
		.def("var_agent_link_pos", &GraphOfConstraints::var_agent_link_pos,
		     py::arg("var"), py::arg("link_name"))
		.def("var_agent_link_rot", &GraphOfConstraints::var_agent_link_rot,
		     py::arg("var"), py::arg("link_name"))
		.def("u_object_q", &GraphOfConstraints::u_object_q, py::arg("object_q"))
		.def("u_agent_q", &GraphOfConstraints::u_agent_q, py::arg("agent_q"))
		.def("v_object_q", &GraphOfConstraints::v_object_q, py::arg("object_q"))
		.def("v_agent_q", &GraphOfConstraints::v_agent_q, py::arg("agent_q"))
		.def("u_var_agent_q", &GraphOfConstraints::u_var_agent_q, py::arg("var"))
		.def("v_var_agent_q", &GraphOfConstraints::v_var_agent_q, py::arg("var"))
		// accept either a single Formula or a numpy array of Formulas (from
		// element-wise == on object arrays) and reduce with conjunction.
		// routes: pass false for a constraint that bounds where an agent may
		// be without implying it must route through this node (a global
		// validity bound -- e.g. a joint-limit box stamped on every node);
		// get_agent_paths then won't treat it as agent-node ownership. See
		// GraphOfConstraints::_phi_routing_exempt.
		.def("add_constraint", [](GraphOfConstraints& self, int node,
		                          py::object formula_obj, bool routes) -> int {
			drake::symbolic::Formula f;
			try {
				f = py::cast<drake::symbolic::Formula>(formula_obj);
			} catch (const py::cast_error&) {
				bool first = true;
				for (auto h : formula_obj) {
					auto fh = py::cast<drake::symbolic::Formula>(h);
					if (first) { f = fh; first = false; }
					else        f = f && fh;
				}
			}
			// A velocity constraint (agent_v) isn't a phi, so routes doesn't
			// apply -- add_constraint returns its velocity_ops id.
			const bool velocity = self._agent_v.ReferencesAny(f.GetFreeVariables());
			if (velocity && !routes)
				throw std::invalid_argument("add_constraint: routes doesn't apply to agent_v (velocity) constraints");
			int phi_id = self.add_constraint(node, f);
			if (velocity) return phi_id;
			if (!routes) self._phi_routing_exempt.insert(phi_id);
			return phi_id;
		}, py::arg("node"), py::arg("formula"), py::arg("routes") = true)
		.def("add_edge_constraint", [](GraphOfConstraints& self, int u, int v,
					       py::object formula_obj) -> int {
			drake::symbolic::Formula f;
			try {
				f = py::cast<drake::symbolic::Formula>(formula_obj);
			} catch (const py::cast_error&) {
				bool first = true;
				for (auto h : formula_obj) {
					auto fh = py::cast<drake::symbolic::Formula>(h);
					if (first) { f = fh; first = false; }
					else        f = f && fh;
				}
			}
			return self.add_edge_constraint(u, v, f);
		}, py::arg("u"), py::arg("v"), py::arg("formula"))
		// CONDITIONAL ORDERING API ////////////////////////////
		.def("assignment_sym", &GraphOfConstraints::assignment_sym, py::arg("var"))
		.def("add_binary_cond_var", &GraphOfConstraints::add_binary_cond_var)
		.def("add_edge", [](GraphOfConstraints& self, int u, int v, py::object cond) {
			if (py::isinstance<py::bool_>(cond) || cond.is(py::none())) {
				self.structure.add_edge(u, v, cond);
			} else {
				drake::symbolic::Formula f = drake::symbolic::Formula::True();
				try {
					f = py::cast<drake::symbolic::Formula>(cond);
				} catch (const py::cast_error&) {
					bool first = true;
					for (auto h : cond) {
						auto fh = py::cast<drake::symbolic::Formula>(h);
						if (first) { f = fh; first = false; }
						else        f = f && fh;
					}
				}
				self.add_conditional_edge_ordering(u, v, f);
			}
		}, py::arg("u"), py::arg("v"), py::arg("cond") = py::cast(true));

	py::enum_<WaypointSolver>(goc_mpc, "WaypointSolver")
		.value("kGurobi", WaypointSolver::kGurobi)
		.value("kMosek",  WaypointSolver::kMosek)
		.value("kIPOPT",  WaypointSolver::kIPOPT)
		.export_values();

	py::enum_<WaypointObjective>(goc_mpc, "WaypointObjective")
		.value("kMinMaxL1",      WaypointObjective::kMinMaxL1)
		.value("kAvgL1",         WaypointObjective::kAvgL1)
		.value("kMinMaxL2",      WaypointObjective::kMinMaxL2)
		.value("kAvgL2",         WaypointObjective::kAvgL2)
		.value("kMinMaxTravelTime", WaypointObjective::kMinMaxTravelTime)
		.value("kAvgTravelTime",    WaypointObjective::kAvgTravelTime)
		.export_values();

	py::class_<GraphWaypointMPC, std::shared_ptr<GraphWaypointMPC>>(goc_mpc, "GraphWaypointMPC")
		.def("solve", &GraphWaypointMPC::Solve)
		.def("view_waypoints", &GraphWaypointMPC::view_waypoints, py::return_value_policy::reference_internal)
		.def("view_assignments", &GraphWaypointMPC::view_assignments, py::return_value_policy::reference_internal)
		.def("view_var_assignments", &GraphWaypointMPC::view_var_assignments, py::return_value_policy::reference_internal)
		.def("view_t_by_node", &GraphWaypointMPC::view_t_by_node, py::return_value_policy::reference_internal)
		.def("get_last_solve_time", &GraphWaypointMPC::get_last_solve_time);

	py::enum_<SubtourElimination>(goc_mpc, "SubtourElimination")
		.value("kMCF",  SubtourElimination::kMCF)
		.value("kNone", SubtourElimination::kNone);

        py::class_<MILPWaypointMPC, GraphWaypointMPC, std::shared_ptr<MILPWaypointMPC>>(goc_mpc, "MILPWaypointMPC")
                .def(py::init<GraphOfConstraints&,
			      std::vector<CubicConfigurationSpline>,
			      WaypointSolver,
			      bool,
			      WaypointObjective,
			      SubtourElimination,
			      double>(),
		     py::keep_alive<1, 2>(),
		     py::arg("graph"),
		     py::arg("splines"),
		     py::arg("solver")            = WaypointSolver::kGurobi,
		     py::arg("enforce_rigidity")  = false,
		     py::arg("objective")         = WaypointObjective::kMinMaxL1,
		     py::arg("subtour")           = SubtourElimination::kNone,
		     py::arg("length_weight")     = 0.0)
		.def("view_t", &MILPWaypointMPC::view_t, py::return_value_policy::reference_internal)
		.def("view_Z", &MILPWaypointMPC::view_Z, py::return_value_policy::reference_internal);

	// Subclass in Python and override linearize(X, Y) -> (T, dT/dX, dT/dY).
	py::class_<ArcTravelTimeModel, PyArcTravelTimeModel, std::shared_ptr<ArcTravelTimeModel>>(
		goc_mpc, "ArcTravelTimeModel")
		.def(py::init<Eigen::VectorXd, Eigen::VectorXd, double>(),
		     py::arg("lower"), py::arg("upper"), py::arg("max_travel_time"))
		.def_readonly("lower", &ArcTravelTimeModel::lower)
		.def_readonly("upper", &ArcTravelTimeModel::upper)
		.def_readonly("max_travel_time", &ArcTravelTimeModel::max_travel_time)
		.def("dim", &ArcTravelTimeModel::dim)
		.def("linearize", &ArcTravelTimeModel::Linearize, py::arg("X"), py::arg("Y"))
		// T alone (default: linearize's times); a model may override it to skip the gradients.
		.def("travel_time", &ArcTravelTimeModel::TravelTime, py::arg("X"), py::arg("Y"));

        // Initialization oracles (oracles/): a starting point for a whole
        // waypoint solve, and the IK solvers they use.
        py::class_<IkRequest>(goc_mpc, "IkRequest")
                .def(py::init<>())
                .def_readwrite("agent", &IkRequest::agent)
                .def_readwrite("link", &IkRequest::link)
                // As a 4x4 homogeneous matrix.
                .def_property("world_T_link",
                              [](const IkRequest& r) { return Eigen::Matrix4d(r.world_T_link.matrix()); },
                              [](IkRequest& r, const Eigen::Matrix4d& T) { r.world_T_link = IsometryFrom(T); })
                .def_readwrite("reference", &IkRequest::reference)
                .def_readwrite("lower", &IkRequest::lower)
                .def_readwrite("upper", &IkRequest::upper);
        py::class_<IkSolver, PyIkSolver, std::shared_ptr<IkSolver>>(goc_mpc, "IkSolver")
                .def(py::init<>())
                .def("solve", &IkSolver::Solve, py::arg("request"))
                .def("complete", &IkSolver::complete);
        py::class_<CandidateSet>(goc_mpc, "CandidateSet")
                .def(py::init<>())
                .def_readwrite("node", &CandidateSet::node)
                .def_readwrite("agent", &CandidateSet::agent)
                .def_readwrite("link", &CandidateSet::link)
                .def_property("world_T_link",
                              [](const CandidateSet& c) { return Eigen::Matrix4d(c.world_T_link.matrix()); },
                              [](CandidateSet& c, const Eigen::Matrix4d& T) { c.world_T_link = IsometryFrom(T); })
                .def_readwrite("assignments", &CandidateSet::assignments)
                .def_readwrite("ik_solutions", &CandidateSet::ik_solutions)
                .def_readwrite("configurations", &CandidateSet::configurations)
                .def_readwrite("rejected", &CandidateSet::rejected)
                .def_readwrite("chosen", &CandidateSet::chosen)
                .def("__repr__", [](const CandidateSet& c) {
                        return fmt::format("<CandidateSet node {} agent {} {}: {} of {} IK solutions collision-free, chosen {}>",
                                           c.node, c.agent, c.link, c.configurations.size(), c.ik_solutions, c.chosen);
                });
        py::class_<AssignmentGuess>(goc_mpc, "AssignmentGuess")
                .def(py::init<>())
                .def_readwrite("assignments", &AssignmentGuess::assignments)
                .def_readwrite("X", &AssignmentGuess::X)
                .def_readwrite("routes", &AssignmentGuess::routes);
        py::enum_<RouteBackend>(goc_mpc, "RouteBackend")
                .value("kCpSat", RouteBackend::kCpSat)
                .value("kMilp", RouteBackend::kMilp);
        // How SolveRoutes solves the routing (route_instance.hpp).
        py::class_<RouteSolverOptions>(goc_mpc, "RouteSolverOptions")
                .def(py::init([](RouteBackend backend, double gap, double time_limit, int workers, bool deterministic,
                                 int seed) {
                             return RouteSolverOptions{backend, gap, time_limit, workers, deterministic, seed};
                     }),
                     py::arg("backend") = RouteBackend::kCpSat, py::arg("gap") = 1e-4, py::arg("time_limit") = 1e9,
                     py::arg("workers") = 8, py::arg("deterministic") = false, py::arg("seed") = 0)
                .def_readwrite("backend", &RouteSolverOptions::backend)
                .def_readwrite("gap", &RouteSolverOptions::gap)
                .def_readwrite("time_limit", &RouteSolverOptions::time_limit)
                .def_readwrite("workers", &RouteSolverOptions::workers)
                .def_readwrite("deterministic", &RouteSolverOptions::deterministic)
                .def_readwrite("seed", &RouteSolverOptions::seed)
                .def_readwrite("time_resolution", &RouteSolverOptions::time_resolution)
                .def_readwrite("bound_constraints", &RouteSolverOptions::bound_constraints)
                .def_readwrite("fix_to_start", &RouteSolverOptions::fix_to_start)
                .def_readwrite("occupancy_margin", &RouteSolverOptions::occupancy_margin)
                .def_readwrite("occupancy_until_next", &RouteSolverOptions::occupancy_until_next)
                .def_readwrite("occupancy_no_good_rounds", &RouteSolverOptions::occupancy_no_good_rounds)
                .def_readwrite("completed_at", &RouteSolverOptions::completed_at);
        py::class_<OccupancyOrder>(goc_mpc, "OccupancyOrder")
                .def_readonly("first_agent", &OccupancyOrder::first_agent)
                .def_readonly("first_node", &OccupancyOrder::first_node)
                .def_readonly("second_agent", &OccupancyOrder::second_agent)
                .def_readonly("second_node", &OccupancyOrder::second_node)
                .def_readonly("first_next_node", &OccupancyOrder::first_next_node)
                .def_readonly("separation", &OccupancyOrder::separation);
        py::class_<RouteSolution>(goc_mpc, "RouteSolution")
                .def(py::init<>())
                .def_readonly("success", &RouteSolution::success)
                .def_readonly("solver", &RouteSolution::solver)
                .def_readonly("assignments", &RouteSolution::assignments)
                .def_readonly("order", &RouteSolution::order)
                .def_readonly("routes", &RouteSolution::routes)
                .def_readonly("nodes", &RouteSolution::nodes)
                .def_readonly("X", &RouteSolution::X)
                .def_readonly("cost", &RouteSolution::cost)
                .def_readonly("objective", &RouteSolution::objective)
                .def_readonly("times", &RouteSolution::times)
                .def_readonly("makespan", &RouteSolution::makespan)
                .def_readonly("agent_costs", &RouteSolution::agent_costs)
                .def_readonly("arcs", &RouteSolution::arcs)
                .def_readonly("occupancy_conflicts", &RouteSolution::occupancy_conflicts)
                .def_readonly("occupancy_orders", &RouteSolution::occupancy_orders)
                .def_readonly("occupancy_check_time", &RouteSolution::occupancy_check_time)
                .def_readonly("time", &RouteSolution::time)
                .def_readonly("log", &RouteSolution::log);
        // The routing MILP over guess.feasible (see route_solver.hpp); x0 the current state.
        goc_mpc.def(
                "solve_routes",
                [](const GraphOfConstraints& graph, const InitialGuess& guess, const Eigen::VectorXd& x0, bool l1,
                   bool min_max, double length_weight, const RouteSolverOptions& route_solver,
                   const RouteSolution* previous) {
                        return SolveRoutes(graph, guess, x0, DistanceArcCost(l1), min_max, length_weight, route_solver,
                                           previous);
                },
                py::arg("graph"), py::arg("guess"), py::arg("x0"), py::arg("l1") = false, py::arg("min_max") = false,
                py::arg("length_weight") = 0.0, py::arg("route_solver") = RouteSolverOptions(),
                py::arg("previous") = nullptr);
        py::class_<VariableCoupling>(goc_mpc, "VariableCoupling")
                .def_readonly("variables", &VariableCoupling::variables)
                .def_readonly("objects", &VariableCoupling::objects)
                .def_readonly("agents", &VariableCoupling::agents)
                .def_readonly("nodes", &VariableCoupling::nodes)
                .def_readonly("links", &VariableCoupling::links);
        // The couplings among `nodes`' assignable variables, objects and fixed agents (variable_couplings.hpp).
        goc_mpc.def(
                "detect_variable_couplings",
                [](GraphOfConstraints& graph, const std::vector<int>& nodes) {
                        const SubgraphOfConstraints subgraph(&graph, nodes);
                        return DetectVariableCouplings(graph, subgraph);
                },
                py::arg("graph"), py::arg("nodes"));
        py::class_<CouplingOptions>(goc_mpc, "CouplingOptions")
                .def(py::init<>())
                .def_readwrite("variables", &CouplingOptions::variables)
                .def_readwrite("objects", &CouplingOptions::objects)
                .def_readwrite("object_nodes", &CouplingOptions::object_nodes)
                .def_readwrite("agents", &CouplingOptions::agents)
                .def_readwrite("nodes", &CouplingOptions::nodes)
                .def_readwrite("feasible", &CouplingOptions::feasible)
                .def_readwrite("infeasible_assignments", &CouplingOptions::infeasible_assignments)
                .def_readwrite("assignments_tried", &CouplingOptions::assignments_tried);
        py::class_<InitialGuess>(goc_mpc, "InitialGuess")
                .def(py::init<>())
                .def_readwrite("success", &InitialGuess::success)
                .def_readwrite("nodes", &InitialGuess::nodes)
                .def_readwrite("X", &InitialGuess::X)
                .def_readwrite("assignments", &InitialGuess::assignments)
                .def_readwrite("routes", &InitialGuess::routes)
                .def_readwrite("infeasible_assignments", &InitialGuess::infeasible_assignments)
                .def_readwrite("candidates", &InitialGuess::candidates)
                .def_readwrite("feasible", &InitialGuess::feasible)
                .def_readwrite("couplings", &InitialGuess::couplings)
                .def_readwrite("log", &InitialGuess::log)
                .def_readwrite("violations", &InitialGuess::violations)
                .def_readwrite("unresolved", &InitialGuess::unresolved)
                .def_readwrite("assignments_tried", &InitialGuess::assignments_tried)
                .def_readwrite("time", &InitialGuess::time);
        py::class_<InitializationRequest>(goc_mpc, "InitializationRequest")
                .def_property_readonly("graph", [](const InitializationRequest& r) { return r.graph; },
                                       py::return_value_policy::reference)
                .def_readonly("nodes", &InitializationRequest::nodes)
                .def_readonly("x0", &InitializationRequest::x0)
                .def_readonly("previous_assignments", &InitializationRequest::previous_assignments)
                .def_property_readonly("previous", [](const InitializationRequest& r) { return r.previous; },
                                       py::return_value_policy::reference);
        py::class_<InitializationOracle, PyInitializationOracle, std::shared_ptr<InitializationOracle>>(
                goc_mpc, "InitializationOracle")
                .def(py::init<>())
                .def("initialize", &InitializationOracle::Initialize, py::arg("request"))
                // One guess outside a solve: `previous_assignments` per global
                // assignable variable id (-1: none), `previous` a warm start.
                .def("initialize_graph",
                     [](const InitializationOracle& self, const GraphOfConstraints& graph, std::vector<int> nodes,
                        Eigen::VectorXd x0, Eigen::VectorXi previous_assignments, const InitialGuess* previous) {
                             InitializationRequest request;
                             request.graph = &graph;
                             request.nodes = std::move(nodes);
                             request.x0 = std::move(x0);
                             request.previous_assignments = std::move(previous_assignments);
                             request.previous = previous;
                             return self.Initialize(request);
                     },
                     py::arg("graph"), py::arg("nodes"), py::arg("x0"),
                     py::arg("previous_assignments") = Eigen::VectorXi(), py::arg("previous") = nullptr);
        py::class_<CollisionScene>(goc_mpc, "CollisionScene")
                .def(py::init<>())
                .def_readwrite("node", &CollisionScene::node)
                .def_readwrite("others", &CollisionScene::others);
        py::class_<CollisionResult>(goc_mpc, "CollisionResult")
                .def(py::init<>())
                .def(py::init([](bool free, std::string hit) { return CollisionResult{free, std::move(hit)}; }),
                     py::arg("free"), py::arg("hit") = "")
                .def_readwrite("free", &CollisionResult::free)
                .def_readwrite("hit", &CollisionResult::hit);
        py::class_<CollisionChecker, PyCollisionChecker, std::shared_ptr<CollisionChecker>>(goc_mpc, "CollisionChecker")
                .def(py::init<>())
                .def("check_batch", &CollisionChecker::CheckBatch, py::arg("graph"), py::arg("agent"),
                     py::arg("configurations"), py::arg("scene"))
                .def("paired_gaps", &CollisionChecker::PairedGaps, py::arg("graph"), py::arg("agent"),
                     py::arg("configurations"), py::arg("other"), py::arg("other_configurations"));
        py::class_<VampCollisionChecker, CollisionChecker, std::shared_ptr<VampCollisionChecker>>(
                goc_mpc, "VampCollisionChecker")
                // robots: agent -> compiled VAMP robot (robot_names()). explain:
                // name what each colliding configuration hit (slower).
                .def(py::init<const ObstacleSet&, double, std::map<int, std::string>, bool>(), py::arg("obstacles"),
                     py::arg("inflation") = 0.0, py::arg("robots") = std::map<int, std::string>{},
                     py::arg("explain") = false)
                .def_property_readonly("inflation", &VampCollisionChecker::inflation)
                .def_property_readonly("explain", &VampCollisionChecker::explain)
                .def_property_readonly("robots", &VampCollisionChecker::robots)
                .def_static("robot_names", &VampRobot::Names);
        py::class_<ScheduleKnot>(goc_mpc, "ScheduleKnot")
                .def_readonly("t", &ScheduleKnot::t)
                .def_readonly("q", &ScheduleKnot::q)
                .def_readonly("v", &ScheduleKnot::v)
                .def_readonly("node", &ScheduleKnot::node);
        py::class_<ScheduledMotion>(goc_mpc, "ScheduledMotion")
                .def_readonly("agent", &ScheduledMotion::agent)
                .def_readonly("node", &ScheduledMotion::node)
                .def_readonly("start", &ScheduledMotion::start)
                .def_readonly("end", &ScheduledMotion::end)
                .def_readonly("kind", &ScheduledMotion::kind);
        py::class_<PrioritizedScheduleResult>(goc_mpc, "PrioritizedScheduleResult")
                .def_readonly("knots", &PrioritizedScheduleResult::knots)
                .def_readonly("motions", &PrioritizedScheduleResult::motions)
                .def_readonly("blocked", &PrioritizedScheduleResult::blocked);
        // The prioritized schedule (prioritized_schedule.hpp); goc_mpc.prioritized.prioritize wraps it.
        goc_mpc.def(
                "prioritized_schedule",
                [](std::vector<Eigen::VectorXd> x0s, std::vector<std::vector<int>> agent_nodes,
                   std::vector<std::vector<Eigen::VectorXd>> goals,
                   std::vector<std::vector<std::optional<Eigen::MatrixXd>>> free_paths, std::map<int, double> arrival,
                   std::map<int, std::vector<std::pair<int, double>>> into, std::map<int, double> dwell,
                   std::vector<std::vector<std::pair<int, int>>> together, std::map<int, double> done,
                   const GraphOfConstraints& graph, const CollisionChecker& checker, PlanAround plan_around,
                   ClearAround clear_around, double vmax, double clear_margin, double check_dt, double min_dt,
                   double sync_window, double blend, double min_hold) {
                        PrioritizedProblem problem{std::move(x0s),   std::move(agent_nodes), std::move(goals),
                                                   std::move(free_paths), std::move(arrival), std::move(into),
                                                   std::move(dwell), std::move(together),  std::move(done)};
                        return PrioritizedSchedule(problem, graph, checker, plan_around, clear_around,
                                                   {vmax, clear_margin, check_dt, min_dt, sync_window, blend, min_hold});
                },
                py::arg("x0s"), py::arg("agent_nodes"), py::arg("goals"), py::arg("free_paths"), py::arg("arrival"),
                py::arg("into"), py::arg("dwell"), py::arg("together"), py::arg("done"), py::arg("graph"),
                py::arg("checker"), py::arg("plan_around"), py::arg("clear_around"), py::arg("vmax") = 1.0,
                py::arg("clear_margin") = 0.01, py::arg("check_dt") = 0.02, py::arg("min_dt") = 0.02,
                py::arg("sync_window") = 1.0, py::arg("blend") = 1e-4, py::arg("min_hold") = 0.0);
        py::enum_<LocalNLPSolver>(goc_mpc, "LocalNLPSolver")
                .value("kPenalizedLM", LocalNLPSolver::kPenalizedLM)
                .value("kProxQPLM", LocalNLPSolver::kProxQPLM)
                .value("kSl1LP", LocalNLPSolver::kSl1LP);

        py::class_<PropagationOracle, InitializationOracle, std::shared_ptr<PropagationOracle>>(
                goc_mpc, "PropagationOracle")
                // ik_solvers per agent id; threads > 1 needs C++ IK solvers and checker.
                // local_agents: the agents solved by a local NLP (local_solver) when no
                // full link pose is known for IK. orientation_samples/_batches: the
                // rotations sampled per batch, and the batches, for a link whose
                // position is known and rotation only constrained.
                .def(py::init<std::map<int, std::shared_ptr<IkSolver>>, std::shared_ptr<CollisionChecker>, int, int,
                              int, int, double, std::set<int>, LocalNLPSolver, bool, bool, int, int>(),
                     py::arg("ik_solvers"), py::arg("collision_checker") = nullptr, py::arg("max_assignments") = 64,
                     py::arg("samples") = 64, py::arg("propagations") = 1024, py::arg("threads") = 1,
                     py::arg("tolerance") = 1e-6, py::arg("local_agents") = std::set<int>{},
                     py::arg("local_solver") = LocalNLPSolver::kProxQPLM, py::arg("per_coupling") = false,
                     py::arg("dependency_couplings") = true, py::arg("orientation_samples") = 64,
                     py::arg("orientation_batches") = 8,
                     py::keep_alive<1, 2>(),
                     py::keep_alive<1, 3>())
                .def_property_readonly("ik_solvers", &PropagationOracle::ik_solvers)
                .def_property_readonly("collision_checker", &PropagationOracle::collision_checker)
                .def_property_readonly("max_assignments", &PropagationOracle::max_assignments)
                .def_property_readonly("samples", &PropagationOracle::samples)
                .def_property_readonly("propagations", &PropagationOracle::propagations)
                .def_property_readonly("threads", &PropagationOracle::threads)
                .def_property_readonly("local_agents", &PropagationOracle::local_agents)
                .def_property_readonly("local_solver", &PropagationOracle::local_solver)
                .def_property_readonly("per_coupling", &PropagationOracle::per_coupling)
                .def_property_readonly("dependency_couplings", &PropagationOracle::dependency_couplings)
                .def_property_readonly("orientation_samples", &PropagationOracle::orientation_samples)
                .def_property_readonly("orientation_batches", &PropagationOracle::orientation_batches)
                .def_property_readonly("tolerance", &PropagationOracle::tolerance);
        py::class_<UrDhParameters>(goc_mpc, "UrDhParameters")
                .def(py::init([](double d1, double a2, double a3, double d4, double d5, double d6) {
                        return UrDhParameters{d1, a2, a3, d4, d5, d6};
                     }),
                     py::arg("d1"), py::arg("a2"), py::arg("a3"), py::arg("d4"), py::arg("d5"), py::arg("d6"))
                .def_readwrite("d1", &UrDhParameters::d1)
                .def_readwrite("a2", &UrDhParameters::a2)
                .def_readwrite("a3", &UrDhParameters::a3)
                .def_readwrite("d4", &UrDhParameters::d4)
                .def_readwrite("d5", &UrDhParameters::d5)
                .def_readwrite("d6", &UrDhParameters::d6);
        py::class_<UrArm>(goc_mpc, "UrArm")
                // world_T_base / flange_T_link as 4x4 homogeneous matrices.
                .def(py::init([](const UrDhParameters& dh, const Eigen::Matrix4d& world_T_base,
                                 const Eigen::Matrix4d& flange_T_link, const std::string& link,
                                 const Eigen::VectorXd& lower, const Eigen::VectorXd& upper) {
                        return UrArm{dh, IsometryFrom(world_T_base), IsometryFrom(flange_T_link), link, lower, upper};
                     }),
                     py::arg("dh"), py::arg("world_T_base"), py::arg("flange_T_link"), py::arg("link"),
                     py::arg("lower"), py::arg("upper"))
                .def_readonly("dh", &UrArm::dh)
                .def_readonly("link", &UrArm::link)
                .def_readonly("lower", &UrArm::lower)
                .def_readonly("upper", &UrArm::upper);
        py::class_<UrAnalyticIK, IkSolver, std::shared_ptr<UrAnalyticIK>>(goc_mpc, "UrAnalyticIK")
                // Per agent id.
                .def(py::init<std::map<int, UrArm>>(), py::arg("arms"))
                .def("solve",
                     [](const UrAnalyticIK& self, int agent, const Eigen::Matrix4d& world_T_link,
                        const Eigen::VectorXd& reference) {
                             return self.Solve(agent, IsometryFrom(world_T_link), reference);
                     },
                     py::arg("agent"), py::arg("world_T_link"), py::arg("reference"))
                .def("solve", py::overload_cast<const IkRequest&>(&UrAnalyticIK::Solve, py::const_), py::arg("request"))
                .def("forward_kinematics",
                     [](const UrAnalyticIK& self, int agent, const Eigen::VectorXd& q) {
                             return Eigen::Matrix4d(self.ForwardKinematics(agent, q).matrix());
                     },
                     py::arg("agent"), py::arg("q"));

        py::class_<PandaArm>(goc_mpc, "PandaArm")
                // world_T_base / hand_T_link as 4x4 homogeneous matrices.
                .def(py::init([](const Eigen::Matrix4d& world_T_base, const Eigen::Matrix4d& hand_T_link,
                                 const std::string& link, const Eigen::VectorXd& lower, const Eigen::VectorXd& upper) {
                        return PandaArm{IsometryFrom(world_T_base), IsometryFrom(hand_T_link), link, lower, upper};
                     }),
                     py::arg("world_T_base"), py::arg("hand_T_link"), py::arg("link"), py::arg("lower"),
                     py::arg("upper"))
                .def_readonly("link", &PandaArm::link)
                .def_readonly("lower", &PandaArm::lower)
                .def_readonly("upper", &PandaArm::upper);
        py::class_<PandaAnalyticIK, IkSolver, std::shared_ptr<PandaAnalyticIK>>(goc_mpc, "PandaAnalyticIK")
                // Per agent id.
                .def(py::init<std::map<int, PandaArm>, int>(), py::arg("arms"), py::arg("q7_samples") = 16)
                .def_property_readonly("q7_samples", &PandaAnalyticIK::q7_samples)
                .def("solve",
                     [](const PandaAnalyticIK& self, int agent, const Eigen::Matrix4d& world_T_link,
                        const Eigen::VectorXd& reference) {
                             return self.Solve(agent, IsometryFrom(world_T_link), reference);
                     },
                     py::arg("agent"), py::arg("world_T_link"), py::arg("reference"))
                .def("solve", py::overload_cast<const IkRequest&>(&PandaAnalyticIK::Solve, py::const_),
                     py::arg("request"))
                .def("forward_kinematics",
                     [](const PandaAnalyticIK& self, int agent, const Eigen::VectorXd& q) {
                             return Eigen::Matrix4d(self.ForwardKinematics(agent, q).matrix());
                     },
                     py::arg("agent"), py::arg("q"));

        py::class_<GCSWaypointMPC, GraphWaypointMPC, std::shared_ptr<GCSWaypointMPC>>(goc_mpc, "GCSWaypointMPC")
                .def(py::init<GraphOfConstraints&,
			      std::vector<CubicConfigurationSpline>,
			      WaypointSolver,
			      bool,
			      WaypointObjective,
			      SubtourElimination,
			      double,
			      double,
			      bool,
			      std::vector<std::shared_ptr<ArcTravelTimeModel>>,
			      double>(),
		     py::keep_alive<1, 2>(),
		     // Keeps the list (and so any Python-subclassed models in it) alive.
		     py::keep_alive<1, 11>(),
		     py::arg("graph"),
		     py::arg("splines"),
		     py::arg("solver")            = WaypointSolver::kGurobi,
		     py::arg("enforce_rigidity")  = false,
		     py::arg("objective")         = WaypointObjective::kMinMaxL1,
		     py::arg("subtour")           = SubtourElimination::kMCF,
		     py::arg("length_weight")     = 0.0,
		     py::arg("mip_gap")           = 1e-4,
		     py::arg("warm_start")        = true,
		     py::arg("travel_time_models") = std::vector<std::shared_ptr<ArcTravelTimeModel>>{},
		     py::arg("max_tangent_halfwidth") = std::numeric_limits<double>::infinity())
		.def("view_t", &GCSWaypointMPC::view_t, py::return_value_policy::reference_internal)
		// Per agent: graph node ids visited, in order.
		.def("view_routes", &GCSWaypointMPC::view_routes)
		// Seeds the local solves' vertex copies that carry FK pins (None: x0).
		.def_readwrite("initialization_oracle", &GCSWaypointMPC::_initialization_oracle)
		// The last initialization oracle guess (None before any), and the
		// last problem build's build / oracle seconds.
		.def("view_initial_guess", &GCSWaypointMPC::view_initial_guess, py::return_value_policy::reference_internal)
		.def("view_build_time", &GCSWaypointMPC::view_build_time)
		.def("view_oracle_time", &GCSWaypointMPC::view_oracle_time);

        py::class_<VRPWaypointMPC, GraphWaypointMPC, std::shared_ptr<VRPWaypointMPC>>(goc_mpc, "VRPWaypointMPC")
                .def(py::init<GraphOfConstraints&, std::vector<CubicConfigurationSpline>,
                              std::shared_ptr<InitializationOracle>, WaypointObjective,
                              std::vector<std::shared_ptr<ArcTravelTimeModel>>, double, RouteSolverOptions>(),
                     py::keep_alive<1, 2>(),
                     // Keeps a Python-subclassed oracle and the models' list alive.
                     py::keep_alive<1, 4>(), py::keep_alive<1, 6>(), py::arg("graph"), py::arg("splines"),
                     py::arg("initialization_oracle"), py::arg("objective") = WaypointObjective::kAvgL2,
                     py::arg("travel_time_models") = std::vector<std::shared_ptr<ArcTravelTimeModel>>{},
                     py::arg("length_weight") = 0.0, py::arg("route_solver") = RouteSolverOptions())
                // The routing's options, for the next solves (a copy on read).
                .def_readwrite("route_solver", &VRPWaypointMPC::_route_solver)
                // Per agent: graph node ids visited, in order.
                .def("view_routes", &VRPWaypointMPC::view_routes)
                // The last solve's oracle guess and routing solution (None before any).
                .def("view_initial_guess", &VRPWaypointMPC::view_initial_guess,
                     py::return_value_policy::reference_internal)
                .def("view_route_solution", &VRPWaypointMPC::view_route_solution,
                     py::return_value_policy::reference_internal)
                // Remaining alternative nodes the last successful solve dropped.
                .def("view_excluded_nodes", &VRPWaypointMPC::view_excluded_nodes)
                // As solve, keeping the last successful solve's routing (False: it no longer applies).
                .def("solve_keeping_route", &VRPWaypointMPC::SolveKeepingRoute, py::arg("remaining_vertices"),
                     py::arg("x0"))
                // Completed nodes and when (s, relative to the next solve: <= 0): the orderings out of them
                // release their targets (RouteSolverOptions.completed_at).
                .def("set_completion_times", &VRPWaypointMPC::set_completion_times, py::arg("completed_at"));

        py::class_<LocalSolveRecord>(goc_mpc, "LocalSolveRecord")
                .def_readonly("success", &LocalSolveRecord::success)
                .def_readonly("stalled", &LocalSolveRecord::stalled)
                .def_readonly("vars", &LocalSolveRecord::vars)
                .def_readonly("rows", &LocalSolveRecord::rows)
                .def_readonly("outer", &LocalSolveRecord::outer)
                .def_readonly("inner", &LocalSolveRecord::inner)
                .def_readonly("trials", &LocalSolveRecord::trials)
                .def_readonly("rho", &LocalSolveRecord::rho)
                .def_readonly("build_time", &LocalSolveRecord::build_time)
                .def_readonly("eval_time", &LocalSolveRecord::eval_time)
                .def_readonly("factor_time", &LocalSolveRecord::factor_time)
                .def_readonly("total_time", &LocalSolveRecord::total_time);

        py::class_<SCIPSolveStats>(goc_mpc, "SCIPSolveStats")
                .def_readonly("status", &SCIPSolveStats::status)
                .def_readonly("nodes", &SCIPSolveStats::nodes)
                .def_readonly("primal_bound", &SCIPSolveStats::primal_bound)
                .def_readonly("dual_bound", &SCIPSolveStats::dual_bound)
                .def_readonly("gap", &SCIPSolveStats::gap)
                .def_readonly("solving_time", &SCIPSolveStats::solving_time)
                .def_readonly("solution_times", &SCIPSolveStats::solution_times)
                .def_readonly("solution_objectives", &SCIPSolveStats::solution_objectives)
                .def_readonly("local_solves", &SCIPSolveStats::local_solves)
                .def_readonly("local_failures", &SCIPSolveStats::local_failures)
                .def_readonly("local_solve_time", &SCIPSolveStats::local_solve_time)
                .def_readonly("last_local_failure", &SCIPSolveStats::last_local_failure)
                .def_readonly("fallback", &SCIPSolveStats::fallback)
                .def_readonly("fallback_violation", &SCIPSolveStats::fallback_violation)
                .def_readonly("local_log", &SCIPSolveStats::local_log)
                .def_readonly("node_log", &SCIPSolveStats::node_log)
                .def_readonly("feasible_leaves", &SCIPSolveStats::feasible_leaves)
                .def_readonly("infeasible_leaves", &SCIPSolveStats::infeasible_leaves)
                .def_readonly("objlim_leaves", &SCIPSolveStats::objlim_leaves);

        py::class_<SCIPNodeRecord>(goc_mpc, "SCIPNodeRecord")
                .def_readonly("number", &SCIPNodeRecord::number)
                .def_readonly("parent", &SCIPNodeRecord::parent)
                .def_readonly("depth", &SCIPNodeRecord::depth)
                .def_readonly("focus_time", &SCIPNodeRecord::focus_time)
                .def_readonly("branchings", &SCIPNodeRecord::branchings)
                .def_readonly("assignments", &SCIPNodeRecord::assignments)
                .def_readonly("local_solves", &SCIPNodeRecord::local_solves)
                .def_readonly("relaxation", &SCIPNodeRecord::relaxation)
                .def_readonly("lower_bound", &SCIPNodeRecord::lower_bound)
                .def_readonly("events", &SCIPNodeRecord::events);

        py::class_<SCIPWaypointMPC, GCSWaypointMPC, std::shared_ptr<SCIPWaypointMPC>>(goc_mpc, "SCIPWaypointMPC")
                .def(py::init<GraphOfConstraints&,
			      std::vector<CubicConfigurationSpline>,
			      bool,
			      WaypointObjective,
			      SubtourElimination,
			      double,
			      double,
			      bool,
			      std::vector<std::shared_ptr<ArcTravelTimeModel>>,
			      double,
			      double,
			      std::map<std::string, SCIPWaypointMPC::ParamValue>,
			      double,
			      bool,
			      bool,
			      LocalNLPSolver,
			      std::shared_ptr<InitializationOracle>>(),
		     py::keep_alive<1, 2>(),
		     // Keeps the list (and so any Python-subclassed models in it) alive.
		     py::keep_alive<1, 10>(),
		     py::arg("graph"),
		     py::arg("splines"),
		     py::arg("enforce_rigidity")  = false,
		     py::arg("objective")         = WaypointObjective::kMinMaxL1,
		     py::arg("subtour")           = SubtourElimination::kMCF,
		     py::arg("length_weight")     = 0.0,
		     py::arg("mip_gap")           = 1e-4,
		     py::arg("warm_start")        = true,
		     py::arg("travel_time_models") = std::vector<std::shared_ptr<ArcTravelTimeModel>>{},
		     py::arg("max_tangent_halfwidth") = std::numeric_limits<double>::infinity(),
		     // Seconds per solve; infinity for none.
		     py::arg("time_limit")        = std::numeric_limits<double>::infinity(),
		     // SCIP parameter name -> value, converted to the parameter's own type.
		     py::arg("params")            = std::map<std::string, SCIPWaypointMPC::ParamValue>{},
		     py::arg("feasibility_tol")   = 1e-5,
		     py::arg("verbose")           = false,
		     // No feasible solution: return the least-violated failed leaf local solve (see stats().fallback).
		     py::arg("fallback_to_least_violated") = true,
		     py::arg("local_solver")      = LocalNLPSolver::kPenalizedLM,
		     // Seeds each vertex copy carrying FK pins (None: the agents' x0).
		     py::arg("initialization_oracle") = std::shared_ptr<InitializationOracle>{})
		.def("view_stats", &SCIPWaypointMPC::view_stats, py::return_value_policy::reference_internal);

        py::class_<GraphTimingMPC>(goc_mpc, "GraphTimingMPC")
                .def(py::init([](const GraphOfConstraints& graph,
                                  std::vector<CubicConfigurationSpline> splines,
                                  double time_cost, double time_cost2, double acceleration_cost,
                                  double energy_cost, double arclength_cost,
                                  py::object max_vel, py::object max_acc, py::object max_jerk,
                                  int max_iterations, double initial_trust_radius,
                                  double max_trust_radius, double min_trust_radius,
                                  double grad_tol, double interaction_penalty_weight) {
                        // max_vel/max_acc/max_jerk: a bare float broadcasts to every block in
                        // splines[0]'s spec (back-compat with every existing caller, including
                        // goc-mpc's own raw examples that construct this with plain floats); a
                        // list[float] must have exactly one entry per block. Broadcasting lives
                        // here, at the pybind boundary, rather than in goc_mpc.py/
                        // traced_timing_mpc.py, since it's the only place that covers every
                        // caller. (max_vel/max_acc must still resolve to <= 0/empty -- an actual
                        // bound throws inside the constructor, see GraphTimingMPC's own doc
                        // comment for why.)
                        const size_t num_blocks = splines.at(0).block_offsets_.size();
                        auto broadcast_bound = [num_blocks](const py::object& val, const char* name) {
                                if (val.is_none()) return std::vector<double>();
                                if (py::isinstance<py::float_>(val) || py::isinstance<py::int_>(val)) {
                                        return std::vector<double>(num_blocks, val.cast<double>());
                                }
                                std::vector<double> v;
                                try {
                                        v = val.cast<std::vector<double>>();
                                } catch (const py::cast_error&) {
                                        throw std::runtime_error(
                                                std::string(name) + " must be a float (broadcast to every "
                                                "block) or a list[float] of length matching the spline's "
                                                "block count");
                                }
                                if (!v.empty() && v.size() != num_blocks) {
                                        throw std::runtime_error(
                                                std::string(name) + ": expected " + std::to_string(num_blocks)
                                                + " values (one per spec block), got " + std::to_string(v.size()));
                                }
                                return v;
                        };
                        return GraphTimingMPC(graph, std::move(splines), time_cost, time_cost2,
                                acceleration_cost, energy_cost, arclength_cost,
                                broadcast_bound(max_vel, "max_vel"),
                                broadcast_bound(max_acc, "max_acc"),
                                broadcast_bound(max_jerk, "max_jerk"),
                                max_iterations, initial_trust_radius, max_trust_radius,
                                min_trust_radius, grad_tol, interaction_penalty_weight);
                     }), py::keep_alive<1, 3>(),
                     py::arg("graph"), py::arg("splines"),
                     py::arg("time_cost") = 1e0, py::arg("time_cost2") = 0e0,
                     py::arg("acceleration_cost") = 1.0, py::arg("energy_cost") = 0.0,
                     py::arg("arclength_cost") = 0.0,
                     py::arg("max_vel") = py::float_(-1.0), py::arg("max_acc") = py::float_(-1.0),
                     py::arg("max_jerk") = py::float_(-1.0),
                     py::arg("max_iterations") = 50,
                     py::arg("initial_trust_radius") = 1.0,
                     py::arg("max_trust_radius") = 50.0,
                     py::arg("min_trust_radius") = 1e-6,
                     py::arg("grad_tol") = 1e-6,
                     py::arg("interaction_penalty_weight") = 1.0e3)
		.def("solve", &GraphTimingMPC::solve,
		     py::arg("x0"), py::arg("v0"), py::arg("remaining_vertices"),
		     py::arg("waypoints"), py::arg("var_assignments"),
		     py::arg("t_by_node") = Eigen::VectorXd())
		.def("solve_dense", &GraphTimingMPC::solve_dense,
		     py::arg("x0"), py::arg("v0"), py::arg("agent_dense_wps"),
		     py::arg("agent_dense_node_ids"), py::arg("agent_interactions"),
		     py::arg("var_assignments") = Eigen::VectorXi())
		.def("set_dense_solution", &GraphTimingMPC::set_dense_solution,
		     py::arg("agent_wps"), py::arg("agent_vs"), py::arg("agent_time_deltas"),
		     py::arg("agent_node_ids"), py::arg("var_assignments") = Eigen::VectorXi())
		.def("get_agent_spline_length", &GraphTimingMPC::get_agent_spline_length)
		.def("get_agent_spline_nodes", &GraphTimingMPC::get_agent_spline_nodes)
		.def("set_progressed_time", &GraphTimingMPC::set_progressed_time)
		.def("fill_cubic_splines", &GraphTimingMPC::fill_cubic_splines)
		.def("get_next_taus", &GraphTimingMPC::get_next_taus)
		.def("get_next_nodes", &GraphTimingMPC::get_next_nodes)
		.def("view_wps_list", &GraphTimingMPC::view_wps_list)
		.def("view_vs_list", &GraphTimingMPC::view_vs_list)
		.def("view_time_deltas_list", &GraphTimingMPC::view_time_deltas_list)
		.def("view_agent_dwells_list", &GraphTimingMPC::view_agent_dwells_list)
		.def("view_agent_nodes_list", &GraphTimingMPC::view_agent_nodes_list)
		.def("view_agent_spline_length_map", &GraphTimingMPC::view_agent_spline_length_map)
		.def("get_last_solve_time", &GraphTimingMPC::get_last_solve_time)
		.def("get_last_iterations", &GraphTimingMPC::get_last_iterations)
		.def("get_last_trust_radius", &GraphTimingMPC::get_last_trust_radius);

	// Extensible obstacle registry passed into GraphShortPathMPC -- see
	// obstacle_set.hpp's own doc comment for why this is one open-ended
	// class (kept alive by the Python caller, held by pointer on the C++
	// side) rather than a per-primitive-kind array parameter.
	py::enum_<ObstacleKind>(goc_mpc, "ObstacleKind")
		.value("kSphere", ObstacleKind::kSphere)
		.value("kBox", ObstacleKind::kBox);

	py::class_<Obstacle>(goc_mpc, "Obstacle")
		.def_readonly("kind", &Obstacle::kind)
		.def_readonly("params", &Obstacle::params)
		.def_readonly("margin", &Obstacle::margin);

	// Caller-supplied, backend-agnostic signed-distance grid for one
	// agent's own local vicinity -- see AgentSdfGrid's own doc comment
	// (obstacle_set.hpp) for the buffer layout/convention. Read-only from
	// Python: built via ObstacleSet.set_agent_sdf_grid below, this
	// binding only exists so a caller can read back what's registered
	// (mirrors Obstacle's own read-only binding just above).
	py::class_<AgentSdfGrid>(goc_mpc, "AgentSdfGrid")
		.def_readonly("origin", &AgentSdfGrid::origin)
		.def_readonly("resolution", &AgentSdfGrid::resolution)
		.def_readonly("shape", &AgentSdfGrid::shape)
		.def_readonly("values", &AgentSdfGrid::values)
		.def_readonly("gradient", &AgentSdfGrid::gradient)
		.def_readonly("margin", &AgentSdfGrid::margin);

	py::class_<ObstacleSet>(goc_mpc, "ObstacleSet")
		.def(py::init<>())
		.def("add_sphere", &ObstacleSet::add_sphere,
		     py::arg("center"), py::arg("radius"), py::arg("margin") = 0.0)
		.def("add_box", &ObstacleSet::add_box,
		     py::arg("center"), py::arg("half_extents"), py::arg("margin") = 0.0)
		.def("clear", &ObstacleSet::clear)
		.def("set_point_cloud", &ObstacleSet::set_point_cloud,
		     py::arg("points"), py::arg("margin") = 0.0)
		.def("query_point_cloud_radius", &ObstacleSet::query_point_cloud_radius,
		     py::arg("center"), py::arg("radius"))
		.def("point_cloud", &ObstacleSet::point_cloud, py::return_value_policy::reference_internal)
		.def("point_cloud_margin", &ObstacleSet::point_cloud_margin)
		.def("has_point_cloud", &ObstacleSet::has_point_cloud)
		.def("obstacles", &ObstacleSet::obstacles, py::return_value_policy::reference_internal)
		// GraphShortPathMPC's Stage-3 replacement: one local SDF grid PER
		// AGENT (not shared like every obstacle kind above), wholesale-
		// replaced each call like set_point_cloud -- see
		// ObstacleSet::set_agent_sdf_grid's own doc comment. `gradient`
		// defaults to empty (derive from `values`, the consistency-first
		// default); pass a non-empty array to hand over a backend-native
		// gradient field instead.
		.def("set_agent_sdf_grid", &ObstacleSet::set_agent_sdf_grid,
		     py::arg("agent"), py::arg("origin"), py::arg("resolution"), py::arg("shape"),
		     py::arg("values"), py::arg("gradient") = Eigen::VectorXd(), py::arg("margin") = 0.0)
		.def("clear_agent_sdf_grid", &ObstacleSet::clear_agent_sdf_grid, py::arg("agent"))
		.def("agent_sdf_grid", &ObstacleSet::agent_sdf_grid, py::arg("agent"),
		     py::return_value_policy::reference_internal);

	// Space-time repulsion (spacetime_repulsion.hpp) and the spline refiner
	// built on it (repulsive_refiner.hpp).
	{
		namespace st = spacetime_repulsion;
		namespace rr = repulsive_refinement;
		py::class_<st::Kernel>(goc_mpc, "SpaceTimeKernel")
			.def(py::init([](double alpha, double beta, double time_scale, double cutoff, double relax,
					 double reference_gap) {
				     st::Kernel k{alpha, beta, time_scale, cutoff, relax, reference_gap};
				     st::CheckKernel(k);
				     return k;
			     }),
			     py::arg("alpha") = 2.0, py::arg("beta") = 4.5, py::arg("time_scale") = 1.0,
			     py::arg("cutoff") = 0.3, py::arg("relax") = 0.05, py::arg("reference_gap") = 0.1)
			.def_readwrite("alpha", &st::Kernel::alpha)
			.def_readwrite("beta", &st::Kernel::beta)
			.def_readwrite("time_scale", &st::Kernel::time_scale)
			.def_readwrite("cutoff", &st::Kernel::cutoff)
			.def_readwrite("relax", &st::Kernel::relax)
			.def_readwrite("reference_gap", &st::Kernel::reference_gap);
		py::class_<st::Clearance>(goc_mpc, "SpaceTimeClearance")
			.def_readonly("inter_agent", &st::Clearance::inter_agent)
			.def_readonly("obstacle", &st::Clearance::obstacle);
		// Energies and their gradients w.r.t. the sampled sphere centres and
		// sample times: per agent, `times[a]` its samples, `centers[a]`
		// (samples * spheres) x workspace_dim, `radii[a]` its spheres.
		auto make_agents = [](const std::vector<Eigen::VectorXd>& times, const std::vector<Eigen::MatrixXd>& centers,
				      const std::vector<Eigen::VectorXd>& radii) {
			if (centers.size() != radii.size() || times.size() != radii.size())
				throw std::invalid_argument("spacetime_repulsion: times, centers and radii differ in length");
			std::vector<st::AgentSamples> agents(centers.size());
			for (size_t a = 0; a < centers.size(); ++a) agents[a] = {times[a], centers[a], radii[a]};
			return agents;
		};
		goc_mpc.def(
			"spacetime_repulsion",
			[make_agents](const std::vector<Eigen::VectorXd>& times, const std::vector<Eigen::MatrixXd>& centers,
				      const std::vector<Eigen::VectorXd>& radii, const ObstacleSet* obstacles,
				      const st::Kernel& kernel, double obstacle_weight, bool gradient) {
				const st::Result r = st::Evaluate(make_agents(times, centers, radii), obstacles, kernel,
								  obstacle_weight, gradient);
				return py::make_tuple(r.inter_agent, r.obstacle, r.gradient, r.time_gradient, r.pairs);
			},
			py::arg("times"), py::arg("centers"), py::arg("radii"), py::arg("obstacles") = nullptr,
			py::arg("kernel") = st::Kernel{}, py::arg("obstacle_weight") = 1.0, py::arg("gradient") = true);
		goc_mpc.def(
			"spacetime_clearance",
			[make_agents](const std::vector<Eigen::VectorXd>& times, const std::vector<Eigen::MatrixXd>& centers,
				      const std::vector<Eigen::VectorXd>& radii, const ObstacleSet* obstacles) {
				return st::MeasureClearance(make_agents(times, centers, radii), obstacles);
			},
			py::arg("times"), py::arg("centers"), py::arg("radii"), py::arg("obstacles") = nullptr);

		py::class_<rr::AgentKnots>(goc_mpc, "RefinerKnots")
			.def(py::init([](Eigen::VectorXd times, Eigen::MatrixXd wps, Eigen::MatrixXd vs, Eigen::MatrixXi active,
					 Eigen::Matrix<bool, Eigen::Dynamic, 1> wps_free,
					 Eigen::Matrix<bool, Eigen::Dynamic, 1> vs_free,
					 Eigen::Matrix<bool, Eigen::Dynamic, 1> times_free) {
				     return rr::AgentKnots{times, wps, vs, active, wps_free, vs_free, times_free};
			     }),
			     py::arg("times"), py::arg("wps"), py::arg("vs"), py::arg("active"), py::arg("wps_free"),
			     py::arg("vs_free"), py::arg("times_free"))
			.def_readonly("times", &rr::AgentKnots::times)
			.def_readonly("wps", &rr::AgentKnots::wps)
			.def_readonly("vs", &rr::AgentKnots::vs)
			.def_readonly("active", &rr::AgentKnots::active)
			.def_readonly("wps_free", &rr::AgentKnots::wps_free)
			.def_readonly("vs_free", &rr::AgentKnots::vs_free)
			.def_readonly("times_free", &rr::AgentKnots::times_free);
		py::class_<rr::Options>(goc_mpc, "RefinerOptions")
			.def(py::init<>())
			.def_readwrite("kernel", &rr::Options::kernel)
			.def_readwrite("repulsion_weight", &rr::Options::repulsion_weight)
			.def_readwrite("obstacle_weight", &rr::Options::obstacle_weight)
			.def_readwrite("speed_weight", &rr::Options::speed_weight)
			.def_readwrite("max_speed", &rr::Options::max_speed)
			.def_readwrite("sample_dt", &rr::Options::sample_dt)
			.def_readwrite("horizon_margin", &rr::Options::horizon_margin)
			.def_readwrite("max_iterations", &rr::Options::max_iterations)
			.def_readwrite("target_clearance", &rr::Options::target_clearance)
			.def_readwrite("max_step", &rr::Options::max_step)
			.def_readwrite("metric_scale", &rr::Options::metric_scale)
			.def_readwrite("min_knot_dt", &rr::Options::min_knot_dt)
			.def_readwrite("memory", &rr::Options::memory)
			.def_readwrite("max_backtracks", &rr::Options::max_backtracks)
			.def_readwrite("armijo", &rr::Options::armijo)
			.def_readwrite("agent_radii", &rr::Options::agent_radii);
		py::class_<rr::Report>(goc_mpc, "RefinerReport")
			.def_readonly("moved", &rr::Report::moved)
			.def_readonly("iterations", &rr::Report::iterations)
			.def_readonly("evaluations", &rr::Report::evaluations)
			.def_readonly("energy_initial", &rr::Report::energy_initial)
			.def_readonly("energy_final", &rr::Report::energy_final)
			.def_readonly("clearance_initial", &rr::Report::clearance_initial)
			.def_readonly("clearance_final", &rr::Report::clearance_final)
			.def_readonly("pairs_initial", &rr::Report::pairs_initial)
			.def_readonly("pairs_final", &rr::Report::pairs_final)
			.def_readonly("time", &rr::Report::time)
			.def_readonly("time_sampling", &rr::Report::time_sampling)
			.def_readonly("time_energy", &rr::Report::time_energy)
			.def_readonly("time_pullback", &rr::Report::time_pullback)
			.def_readonly("time_clearance", &rr::Report::time_clearance)
			.def_readonly("stop_reason", &rr::Report::stop_reason);
		py::class_<rr::Refiner>(goc_mpc, "RepulsiveRefiner")
			.def(py::init<const GraphOfConstraints&, const ObstacleSet*, rr::Options>(), py::arg("graph"),
			     py::arg("obstacles"), py::arg("options"), py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
			.def("options", &rr::Refiner::options, py::return_value_policy::reference_internal)
			.def("energy_and_gradient", &rr::Refiner::EnergyAndGradient, py::arg("knots"))
			// Returns (refined knots, report); the inputs are left alone.
			.def("refine", [](const rr::Refiner& self, std::vector<rr::AgentKnots> knots) {
				rr::Report report;
				{
					py::gil_scoped_release release;
					report = self.Refine(knots);
				}
				return py::make_tuple(knots, report);
			}, py::arg("knots"));
	}

	py::class_<GraphShortPathMPC>(goc_mpc, "GraphShortPathMPC")
		.def(py::init<const GraphOfConstraints&, unsigned int, unsigned int, double,
		     const ObstacleSet&, Eigen::VectorXd, double, double, double, double, int, double, double,
		     double, double, double, int, int>(),
		     // No `dim` argument (Stage 5, graph_short_path_mpc.hpp) -- every
		     // agent's tangent_dim/ambient_dim comes straight from `graph`'s
		     // own per-agent robot specs, agents are no longer required to
		     // agree on either.
		     py::arg("graph"), py::arg("num_steps"), py::arg("num_agents"),
		     py::arg("time_per_step"), py::arg("obstacles"),
		     py::arg("agent_radii") = Eigen::VectorXd(),
		     py::arg("tracking_weight") = 1.0, py::arg("velocity_tracking_weight") = 1.0,
		     py::arg("acceleration_weight") = 1.0,
		     py::arg("penalty_weight") = 1.0e3,
		     py::arg("max_iterations") = 30, py::arg("initial_trust_radius") = 0.5,
		     py::arg("max_trust_radius") = 5.0, py::arg("min_trust_radius") = 1.0e-6,
		     py::arg("grad_tol") = 1.0e-6, py::arg("constraint_prune_margin") = 1.0,
		     py::arg("max_collision_pairs_per_step") = 0,
		     py::arg("max_obstacle_pairs_per_step") = 0,
		     // `graph` and `obstacles` are both stored by the C++ side as raw
		     // pointers (see GraphShortPathMPC::_graph/_obstacles) -- keep
		     // both Python arguments alive at least as long as this
		     // GraphShortPathMPC instance (pybind's own default `_graph`
		     // handling has always relied on the Python-side caller doing
		     // this too, e.g. GraphOfConstraintsMPC.self.graph; keep_alive
		     // makes the `obstacles` half of that contract explicit and
		     // safe even if a caller forgets to hold its own reference).
		     // Arg index 6 (was 7 before `dim` was dropped): self=1, graph=2,
		     // num_steps=3, num_agents=4, time_per_step=5, obstacles=6.
		     py::keep_alive<1, 2>(), py::keep_alive<1, 6>())
		.def("solve", &GraphShortPathMPC::solve)
		.def("view_points", &GraphShortPathMPC::view_points, py::return_value_policy::reference_internal)
		.def("view_vels", &GraphShortPathMPC::view_vels, py::return_value_policy::reference_internal)
		.def("view_times", &GraphShortPathMPC::view_times, py::return_value_policy::reference_internal)
		.def("view_obstacles", &GraphShortPathMPC::view_obstacles, py::return_value_policy::reference_internal)
		.def("get_last_solve_time", &GraphShortPathMPC::get_last_solve_time)
		.def("get_last_iterations", &GraphShortPathMPC::get_last_iterations)
		.def("get_last_trust_radius", &GraphShortPathMPC::get_last_trust_radius)
		.def("eval_agent_collision_spheres", &GraphShortPathMPC::eval_agent_collision_spheres,
		     py::arg("agent_id"), py::arg("q_agent"))
		.def("eval_agent_collision_jacobians", &GraphShortPathMPC::eval_agent_collision_jacobians,
		     py::arg("agent_id"), py::arg("q_agent"));
}

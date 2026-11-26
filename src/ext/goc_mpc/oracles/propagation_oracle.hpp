#pragma once

#include "collision_checker.hpp"
#include "initialization_oracle.hpp"
#include "../local_nlp_solver.hpp"

#include <map>
#include <memory>
#include <set>

// An initialization oracle that solves the graph's constraints by
// propagation, one assignment at a time.
//
// For an assignment, every remaining node's constraints, the holds and the
// objects' stationarity become relations over scalar unknowns: each
// object's state components, each visiting agent's configuration
// components and its FK links' pose components (position, then the
// row-major rotation) at each node. Affine equalities and single-unknown
// inequalities (bounds) are read; anything else is only checked. Then,
// until nothing is left to set:
//   1. an equality with one unknown left sets it; a checked constraint that
//      is affine in its unknowns once the cells it reads are known becomes
//      such a relation;
//   2. an agent at a node with one FK link's full pose known and an
//      IkSolver gets one of that solver's configurations that is
//      collision-free (collision_checker, against the environment and the
//      agents already placed at the node) -- a branch choice, nearest the
//      agent's reference first -- and its other links follow by FK; every
//      collision-free solution goes to the guess's candidates. With the
//      link's position known but its rotation only constrained (by
//      equalities of any smooth form and inequalities on its entries alone,
//      e.g. an approach cone, a free roll sign), and the agent not in
//      `local_agents`: batches of `orientation_samples` rotations in that
//      set (RotationSetSampler), each solved by IK, give the choice's
//      options -- each batch's collision-free configurations nearest the
//      reference first, up to `orientation_batches` batches (never
//      exhaustive). The reference is the agent's configuration at the
//      node's forced predecessor -- the latest node before it in the hard
//      orderings that the agent visits the same way (required at both, or
//      through the same assignable variable) and already has a
//      configuration for -- else its x0;
//   2b. otherwise the earliest node's agent in `local_agents` whose
//      configuration is unknown and constrained is solved by a local NLP
//      (`local_solver`): its unknowns are the configuration and the node's
//      unknown object components the constraints on the agent read, its
//      rows every constraint on only those unknowns, FK links written as
//      the agent's symbolic FK; it starts from the agent's configuration at
//      its previous node, its reference, then x0. The collision-free
//      solutions are a choice like IK branches (never exhaustive), the
//      agent's links are set by FK, and they go to the candidates;
//   3. otherwise the earliest node's object still entangled in an
//      equality gets a region choice for its unknown components: its
//      previous-guess or x0 value clamped a little inside their bounds,
//      then `samples` Halton points in those bounds, nearest that value
//      first; failing that, an agent whose links are entangled is set to its
//      reference (the previous guess there, else x0).
// Whatever is still unset takes its reference value.
//
// A failure -- no IK or local solution, or every one colliding -- is traced
// to the choices it was derived from, and the search backjumps
// (conflict-directed): the most recent such choice takes its next option
// (region options in parallel batches of `threads`), an exhausted one passes
// its accumulated conflict on to the next most recent. A failure derived
// from no choice and through exact relations only, with a complete IK
// solver, or one left after exhausting only branch choices, proves its
// (variable, agent) pairs infeasible together; those become cuts.
//
// Assignments are enumerated in preference order (previous solve's agent,
// then the previous guess's, then by agent id) within the graph's candidate,
// committed and inequality restrictions and one role per agent per node, up
// to max_assignments; the first one whose guess violates nothing is
// returned, else the least violated.
//
// With per_coupling, the remaining nodes' variables are split into their
// couplings (variable_couplings.hpp) and each coupling's assignments are
// enumerated and propagated on their own, reading only the coupling's
// relations, up to max_assignments per coupling; InitialGuess::couplings
// gets each coupling's feasible options. The guess itself joins each
// coupling's first feasible option (else its least violated), and is the one
// entry of `feasible` when every coupling has a feasible option and the
// joined assignment keeps the graph's inequality restrictions.
class PropagationOracle : public InitializationOracle {
public:
	// ik_solvers per agent id (an agent without one is never set by IK);
	// collision_checker null: nothing collides. propagations bounds the runs
	// per assignment. threads > 1 needs C++ (GIL-free) IK solvers and
	// checker. local_agents: the agents step 2b solves. With per_coupling,
	// dependency_couplings couples variables by what their values depend on
	// (else by the entities each relation references).
	explicit PropagationOracle(std::map<int, std::shared_ptr<IkSolver>> ik_solvers,
				   std::shared_ptr<CollisionChecker> collision_checker = nullptr, int max_assignments = 64,
				   int samples = 64, int propagations = 1024, int threads = 1, double tolerance = 1e-6,
				   std::set<int> local_agents = {},
				   LocalNLPSolver local_solver = LocalNLPSolver::kProxQPLM, bool per_coupling = false,
				   bool dependency_couplings = true, int orientation_samples = 64, int orientation_batches = 8);

	InitialGuess Initialize(const InitializationRequest& request) const override;

	const std::map<int, std::shared_ptr<IkSolver>>& ik_solvers() const { return _ik_solvers; }
	const std::shared_ptr<CollisionChecker>& collision_checker() const { return _collision_checker; }
	int max_assignments() const { return _max_assignments; }
	int samples() const { return _samples; }
	int propagations() const { return _propagations; }
	int threads() const { return _threads; }
	double tolerance() const { return _tolerance; }
	const std::set<int>& local_agents() const { return _local_agents; }
	LocalNLPSolver local_solver() const { return _local_solver; }
	bool per_coupling() const { return _per_coupling; }
	bool dependency_couplings() const { return _dependency_couplings; }
	int orientation_samples() const { return _orientation_samples; }
	int orientation_batches() const { return _orientation_batches; }

private:
	std::map<int, std::shared_ptr<IkSolver>> _ik_solvers;
	std::shared_ptr<CollisionChecker> _collision_checker;
	int _max_assignments, _samples, _propagations, _threads;
	// Equalities hold to within this; a static hold's to its 1e-3 band.
	double _tolerance;
	std::set<int> _local_agents;
	LocalNLPSolver _local_solver;
	bool _per_coupling;
	bool _dependency_couplings;
	int _orientation_samples, _orientation_batches;
};

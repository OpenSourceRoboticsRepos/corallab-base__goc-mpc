#pragma once

#include <set>
#include <string>
#include <vector>

#include "../graph_of_constraints.hpp"
#include "../waypoint_common.hpp"

// The assignable variables, objects and fixed agents a relation references.
struct CouplingEntities {
	std::set<int> variables, objects, agents;
};

// A set of assignable variables whose configurations an oracle has to
// choose together, with the objects and fixed agents that tie them.
//
// The entities are the subgraph's assignable variables, objects and fixed
// agents. Two are coupled when one of the relations an oracle reads
// references both: a node or edge constraint, a hold (its holder and held
// objects), or a node they both visit (agents at a node are checked against
// each other). A routing-exempt node constraint (one binding whichever agent
// visits) puts no fixed agent at its node. Couplings are transitive.
// Stationarity, which relates one object to itself across an edge, couples
// nothing.
//
// So for one coupling, the configurations of its variables at their nodes
// depend only on which agents the coupling's own variables get, never on
// another coupling's.
struct VariableCoupling {
	std::vector<int> variables, objects, agents;
	// The graph nodes any of its entities is at, ascending.
	std::vector<int> nodes;
	// Each relation that joined two of its entities, in reading order.
	std::vector<std::string> links;

	// Whether every entity of `e` is in this coupling.
	bool covers(const CouplingEntities& e) const;
};

// What each relation an oracle reads references.
CouplingEntities NodeConstraintEntities(const GraphOfConstraints& graph, int phi_id,
					const SymbolicNodeConstraint& rec);
CouplingEntities EdgeConstraintEntities(const GraphOfConstraints& graph, const SymbolicEdgeConstraint& rec);
CouplingEntities HoldEntities(const HoldDeclaration& hold);

// The couplings of `subgraph`'s entities, by smallest variable, then object,
// then agent. Every entity is in exactly one, alone when nothing couples it.
// `presolve`: the subgraph's, if already built.
std::vector<VariableCoupling> DetectVariableCouplings(const GraphOfConstraints& graph,
						      const SubgraphOfConstraints& subgraph,
						      const RoutingPresolve* presolve = nullptr);

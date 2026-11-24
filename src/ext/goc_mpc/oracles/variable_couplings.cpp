#include "variable_couplings.hpp"

#include <algorithm>
#include <climits>
#include <tuple>
#include <map>
#include <numeric>
#include <set>

#include <fmt/format.h>

#include "../graph_of_constraints.hpp"
#include "../waypoint_common.hpp"

namespace {

// Entities: variable v -> v, object o -> V + o, agent j -> V + O + j.
class Entities {
public:
	Entities(int n_vars, int n_objects, int n_agents)
		: V(n_vars), O(n_objects), parent(n_vars + n_objects + n_agents) {
		std::iota(parent.begin(), parent.end(), 0);
	}
	int var(int v) const { return v; }
	int object(int o) const { return V + o; }
	int agent(int j) const { return V + O + j; }
	int find(int e) {
		while (parent[e] != e) e = parent[e] = parent[parent[e]];
		return e;
	}
	// Joins every entity of `set`; whether that joined two separate ones.
	bool join(const std::set<int>& set) {
		bool joined = false;
		for (int e : set) {
			const int a = find(*set.begin()), b = find(e);
			if (a != b) {
				parent[std::max(a, b)] = std::min(a, b);
				joined = true;
			}
		}
		return joined;
	}
	const int V, O;

private:
	std::vector<int> parent;
};

CouplingEntities Referenced(const GraphOfConstraints& graph, const drake::symbolic::Variables& free_vars) {
	CouplingEntities out;
	for (const auto* family : {&graph._object_q, &graph._object_q_u, &graph._object_q_v})
		for (int o : family->KeysReferencedBy(free_vars)) out.objects.insert(o);
	for (const auto* family : {&graph._var_agent_q, &graph._var_agent_q_u, &graph._var_agent_q_v})
		for (int v : family->KeysReferencedBy(free_vars)) out.variables.insert(v);
	for (const auto* family : {&graph._agent_q, &graph._agent_q_u, &graph._agent_q_v})
		for (int j : family->KeysReferencedBy(free_vars)) out.agents.insert(j);
	for (const auto* family : {&graph._var_agent_link_pos, &graph._var_agent_link_rot})
		for (const auto& key : family->KeysReferencedBy(free_vars)) out.variables.insert(key.first);
	for (const auto* family : {&graph._agent_link_pos, &graph._agent_link_rot})
		for (const auto& key : family->KeysReferencedBy(free_vars)) out.agents.insert(key.first);
	return out;
}

}  // namespace

bool VariableCoupling::covers(const CouplingEntities& e) const {
	auto within = [](const std::set<int>& set, const std::vector<int>& sorted) {
		return std::all_of(set.begin(), set.end(),
				   [&](int x) { return std::binary_search(sorted.begin(), sorted.end(), x); });
	};
	return within(e.variables, variables) && within(e.objects, objects) && within(e.agents, agents);
}

CouplingEntities NodeConstraintEntities(const GraphOfConstraints& graph, int phi_id,
					const SymbolicNodeConstraint& rec) {
	CouplingEntities out = Referenced(graph, rec.formula.GetFreeVariables());
	// A routing-exempt constraint (e.g. a joint-limit box) binds whichever
	// agent visits; it puts no fixed agent at the node.
	if (graph._phi_routing_exempt.count(phi_id)) out.agents.clear();
	if (const auto it = graph._phi_to_static_assignment_map.find(phi_id);
	    it != graph._phi_to_static_assignment_map.end())
		out.agents.insert(it->second);
	return out;
}

CouplingEntities EdgeConstraintEntities(const GraphOfConstraints& graph, const SymbolicEdgeConstraint& rec) {
	return Referenced(graph, rec.formula.GetFreeVariables());
}

CouplingEntities HoldEntities(const HoldDeclaration& hold) {
	CouplingEntities out;
	if (hold.var_id) out.variables.insert(*hold.var_id);
	if (hold.robot_ag) out.agents.insert(*hold.robot_ag);
	out.objects.insert(hold.held_point_ids.begin(), hold.held_point_ids.end());
	return out;
}

std::vector<VariableCoupling> DetectVariableCouplings(const GraphOfConstraints& graph,
						      const SubgraphOfConstraints& subgraph,
						      const RoutingPresolve* given) {
	const int n_objects = graph.num_objects, n_agents = graph.num_agents;
	Entities ent(graph.num_variables, n_objects, n_agents);
	const RoutingPresolve built = given ? RoutingPresolve{} : BuildRoutingPresolve(graph, subgraph);
	const RoutingPresolve& presolve = given ? *given : built;
	std::vector<int> node_of(subgraph.num_nodes(), -1);
	for (int u = 0; u < graph.structure.num_nodes(); ++u)
		if (subgraph.structure.contains_node(u)) node_of[subgraph.subgraph_id(u)] = u;

	std::set<int> present;  // entities in the subgraph
	for (const auto& [var, row] : subgraph._variable_to_subgraph_variable_id) present.insert(ent.var(var));
	for (int o = 0; o < n_objects; ++o) present.insert(ent.object(o));
	std::map<int, std::set<int>> at_node;  // graph node -> entities there
	std::vector<std::pair<int, std::string>> joins;  // an entity of the joined set, the relation

	auto ids = [&](const CouplingEntities& e) {
		std::set<int> out;
		for (int v : e.variables) out.insert(ent.var(v));
		for (int o : e.objects) out.insert(ent.object(o));
		for (int j : e.agents) out.insert(ent.agent(j));
		return out;
	};
	auto relate = [&](const std::set<int>& set, const std::vector<int>& nodes, const std::string& where) {
		if (set.empty()) return;
		present.insert(set.begin(), set.end());
		for (int u : nodes)
			if (u >= 0 && subgraph.structure.contains_node(u)) at_node[u].insert(set.begin(), set.end());
		if (ent.join(set)) joins.emplace_back(*set.begin(), where);
	};

	for (const auto& [phi_id, rec] : subgraph.get_subgraph_symbolic_ops())
		relate(ids(NodeConstraintEntities(graph, phi_id, rec)), {rec.node},
		       fmt::format("node constraint {} at node {}", phi_id, rec.node));
	for (const auto& [phi_id, rec] : subgraph.get_subgraph_symbolic_edge_ops())
		relate(ids(EdgeConstraintEntities(graph, rec)), {rec.u_node, rec.v_node},
		       fmt::format("edge constraint {} on ({}, {})", phi_id, rec.u_node, rec.v_node));
	for (const auto& [hold_id, hold] : subgraph.get_subgraph_hold_ops())
		relate(ids(HoldEntities(hold)), {hold.u_node, hold.v_node},
		       fmt::format("hold {} on ({}, {})", hold_id, hold.u_node, hold.v_node));
	for (int sg = 0; sg < subgraph.num_nodes(); ++sg) {
		std::set<int> set;
		for (int v : presolve.roles_at[sg]) set.insert(ent.var(v));
		for (int j : presolve.required_at[sg]) set.insert(ent.agent(j));
		relate(set, {node_of[sg]}, fmt::format("agents at node {}", node_of[sg]));
	}

	// Group by root.
	std::map<int, VariableCoupling> by_root;
	for (int e : present) {
		VariableCoupling& c = by_root[ent.find(e)];
		if (e < ent.V) c.variables.push_back(e);
		else if (e < ent.V + ent.O) c.objects.push_back(e - ent.V);
		else c.agents.push_back(e - ent.V - ent.O);
	}
	for (const auto& [u, set] : at_node)
		for (int e : set) by_root[ent.find(e)].nodes.push_back(u);
	for (auto& [root, c] : by_root) {
		std::sort(c.nodes.begin(), c.nodes.end());
		c.nodes.erase(std::unique(c.nodes.begin(), c.nodes.end()), c.nodes.end());
	}
	for (const auto& [e, where] : joins) by_root[ent.find(e)].links.push_back(where);
	std::vector<VariableCoupling> out;
	for (auto& [root, c] : by_root) out.push_back(std::move(c));
	std::sort(out.begin(), out.end(), [](const VariableCoupling& a, const VariableCoupling& b) {
		auto key = [](const VariableCoupling& c) {
			return std::make_tuple(c.variables.empty() ? INT_MAX : c.variables.front(),
					       c.objects.empty() ? INT_MAX : c.objects.front(),
					       c.agents.empty() ? INT_MAX : c.agents.front());
		};
		return key(a) < key(b);
	});
	return out;
}

"""Multi-agent block stacking with GoC-MPC (OSRR replication scenario).

The repository ships only a single point-mass example; the paper's Drake
experiments (disturbance setting, Table III; scalability, Table IV) use two UR5e
arms whose models and scripts are not released. This script builds the closest
analogue with the repository's own API and simulator (SimpleDrakeGym):
point-mass "grippers" (as in the repo's descriptions/) stack N cubes into a tower
on top of cube 0.

Graph of constraints (for each cube i = 1..N-1):
  P_i  pick:  assignable agent v_i is 5 cm above cube i, then "grab" cube i
  L_i  place: cube i is 5.2 cm above cube i-1 and agent v_i is 5 cm above cube i,
              then "release"
  edges P_i -> L_i (with an assignable holding edge constraint: the cube must stay
  within 8 cm of the agent, otherwise the pick stage is backtracked),
  L_{i-1} -> L_i (tower order), L_{i-2} -> P_i, and v_i != v_{i-1}.
Agent assignment v_i is decided by the waypoint MPC (exact enumeration of all
assignments + IPOPT, the open alternative to the upstream Gurobi MIQP).

Disturbance mode (paper Sec. IV-B): the first time a cube has been carried for
DIST_STEPS cycles it is knocked out of the gripper (grasp released, cube moved to a
random spot on the table); GoC-MPC must backtrack that agent's pick stage.

Metrics as in the paper: success, max/avg wall-clock time per MPC cycle, total path
length of all agents. Prints one line per trial and a summary JSON line.
"""
import argparse
import json
import os
import sys
import time
import numpy as np

from pydrake.geometry import Meshcat

from goc_mpc import GraphOfConstraints, GraphOfConstraintsMPC, WaypointSolver, WaypointObjective
from goc_mpc.splines import Block
from goc_mpc.simple_drake_env import SimpleDrakeGym

H_GRASP = 0.05   # agent height above the cube centre when holding it
H_STACK = 0.052  # cube-to-cube vertical displacement in the tower


def build(n_cubes, n_agents, solver, phi_tol=0.01):
    robot_spec = [Block.R(3)]
    obj_spec = [Block.R(3)]
    robots = [f"point_mass_{a}" for a in range(n_agents)]
    cubes = [f"cube_{c}" for c in range(n_cubes)]
    g = GraphOfConstraints([robot_spec] * n_agents, [obj_spec] * n_cubes, -3.0, 3.0,
                           robot_names=robots, object_names=cubes)
    n_moves = n_cubes - 1
    g.structure.add_nodes(2 * n_moves)
    P = {i: 2 * (i - 1) for i in range(1, n_cubes)}
    L = {i: 2 * (i - 1) + 1 for i in range(1, n_cubes)}
    var = {}
    for i in range(1, n_cubes):
        var[i] = g.add_variable()
    for i in range(1, n_cubes):
        g.structure.add_edge(P[i], L[i], True)
        if i >= 2:
            g.structure.add_edge(L[i - 1], L[i], True)
        if i >= 3:
            g.structure.add_edge(L[i - 2], P[i], True)
    for i in range(1, n_cubes):
        phi = g.add_assignable_robot_to_point_displacement_constraint(
            P[i], var[i], i, np.array([0.0, 0.0, -H_GRASP]))
        g.add_assignable_grasp_change(phi, "grab", i)
        g.add_point_to_point_displacement_constraint(
            L[i], i - 1, i, np.array([0.0, 0.0, H_STACK]), 0.005)
        phi = g.add_assignable_robot_to_point_displacement_constraint(
            L[i], var[i], i, np.array([0.0, 0.0, -H_GRASP]))
        g.add_assignable_grasp_change(phi, "release", i)
        g.add_assignable_robot_holding_point_constraint(P[i], L[i], var[i], i, 0.08, False)
        if i >= 2 and n_agents >= 2:
            g.add_variable_ineq_constraint(var[i - 1], var[i])
    mpc = GraphOfConstraintsMPC(g, robot_spec,
                                waypoint_solver=solver,
                                waypoint_objective=WaypointObjective.kSquaredDistance,
                                waypoint_enforce_rigidity=False,
                                time_delta_cutoff=0.3,
                                short_path_time_per_step=0.1,
                                phi_tolerance=phi_tol,
                                max_acc=1.0,
                                linear_interpolation=True)
    return g, mpc, robots, cubes, P, L


def random_layout(rng, n_cubes, n_agents):
    """Cubes resting on the table at random, mutually separated xy positions."""
    pts = []
    while len(pts) < n_cubes:
        p = rng.uniform([-0.4, -0.4], [0.4, 0.4])
        if all(np.linalg.norm(p - q) > 0.15 for q in pts):
            pts.append(p)
    agents = [np.array([-0.5 + a * (1.0 / max(1, n_agents - 1)), -0.6, 0.4]) for a in range(n_agents)]
    return agents, [np.array([p[0], p[1], 0.025]) for p in pts]


def run_trial(args, seed, meshcat, record_html=None):
    rng = np.random.default_rng(seed)
    solver = getattr(WaypointSolver, args.solver)
    g, mpc, robots, cubes, P, L = build(args.cubes, args.agents, solver, args.phi_tol)
    env = SimpleDrakeGym(robots, cubes, meshcat=meshcat)
    agents0, cubes0 = random_layout(rng, args.cubes, args.agents)
    q0 = np.concatenate(agents0 + cubes0)
    v0 = np.zeros_like(q0)
    obs, _ = env.reset(q0, v0)
    mpc.reset()
    mpc.completed_phases = set()
    mpc.unpause() if hasattr(mpc, "unpause") else None
    if record_html:
        meshcat.StartRecording(frames_per_second=30.0, set_visualizations_while_recording=False)

    na3 = 3 * args.agents
    t, step = 0.0, 1
    xi_h = times_h = None
    cycle_times, length, errors = [], 0.0, 0
    disturbed, backtracks, carry_steps = False, 0, 0
    passed_pick = set()
    finished = False
    wall0 = time.perf_counter()
    for k in range(args.max_cycles):
        x, x_dot = obs
        t0 = time.perf_counter()
        try:
            xi_h, _, times_h = mpc.step(t, x, x_dot)
        except (RuntimeError, TypeError) as e:
            errors += 1
            if xi_h is None:
                break
        cycle_times.append(time.perf_counter() - t0)

        # track backtracking of pick stages
        for i, p in P.items():
            if p in mpc.completed_phases:
                passed_pick.add(i)
            elif i in passed_pick and p in mpc.remaining_phases:
                passed_pick.discard(i)
                backtracks += 1
                print(f"  [trial {seed}] cycle {k}: pick stage of cube {i} backtracked")

        q_prev = x[:na3].copy()
        obs, *_ = env.step(xi_h[step], grasp_cmds=mpc.last_grasp_commands)
        length += float(sum(np.linalg.norm(obs[0][3 * a:3 * a + 3] - q_prev[3 * a:3 * a + 3])
                            for a in range(args.agents)))
        t += float(times_h[step])

        # disturbance: knock the first carried cube out of the gripper
        if args.disturb and not disturbed and env._grasps:
            carry_steps += 1
            if carry_steps >= args.dist_steps:
                cname = next(iter(env._grasps))
                env.release_grasp(cname)
                ci = cubes.index(cname)
                old = obs[0][na3 + 3 * ci: na3 + 3 * ci + 3].copy()
                while True:
                    p = rng.uniform([-0.4, -0.4], [0.4, 0.4])
                    others = [obs[0][na3 + 3 * j: na3 + 3 * j + 2] for j in range(args.cubes) if j != ci]
                    if all(np.linalg.norm(p - o) > 0.15 for o in others):
                        break
                # (SimpleDrakeGym._set_cube_xyz_fast calls a non-existent Drake API; set q/v directly)
                mi = env.plant.GetModelInstanceByName(cname)
                env.plant.SetPositions(env.plant_context, mi, np.array([p[0], p[1], 0.025]))
                env.plant.SetVelocities(env.plant_context, mi, np.zeros(3))
                env.render()
                obs = env._observe()
                disturbed = True
                print(f"  [trial {seed}] cycle {k}: DISTURBANCE {cname} knocked from gripper "
                      f"{np.round(old, 3).tolist()} -> {np.round([p[0], p[1], 0.025], 3).tolist()}")

        if len(mpc.remaining_phases) == 0:
            finished = True
            break

    # let physics settle a little and check the tower geometrically
    hold = obs[0][:na3].copy()
    for _ in range(30):
        obs, *_ = env.step(hold)
    if record_html:
        meshcat.StopRecording()
        meshcat.PublishRecording()
        with open(record_html, "w") as f:
            f.write(meshcat.StaticHtml())
    cp = obs[0][na3:].reshape(args.cubes, 3)
    # each cube rests on the one below (z) with its centre of mass over the lower cube's
    # 5 cm footprint (|dx|,|dy| < 2.5 cm)
    tower_ok = all(np.max(np.abs(cp[i, :2] - cp[i - 1, :2])) < 0.025 and abs(cp[i, 2] - cp[i - 1, 2] - 0.05) < 0.01
                   for i in range(1, args.cubes))
    success = finished and tower_ok
    return dict(seed=seed, success=bool(success), finished=finished, tower_ok=bool(tower_ok),
                cycles=len(cycle_times), errors=errors, backtracks=backtracks, disturbed=disturbed,
                max_time=float(max(cycle_times)) if cycle_times else float("nan"),
                avg_time=float(np.mean(cycle_times)) if cycle_times else float("nan"),
                length=length, sim_time=t, wall=time.perf_counter() - wall0,
                cube_z=np.round(cp[:, 2], 3).tolist(), cube_xy_err=float(np.max(np.abs(cp[1:, :2] - cp[:-1, :2]))),
                assignments=[int(a) for a in mpc.last_cycle_var_assignments] if mpc.last_cycle_var_assignments is not None else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubes", type=int, default=3)
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--trials", type=int, default=int(os.environ.get("DEMO_TRIALS", "10")))
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--disturb", action="store_true")
    ap.add_argument("--dist-steps", type=int, default=8)
    ap.add_argument("--max-cycles", type=int, default=600)
    ap.add_argument("--solver", default="kIPOPT")
    ap.add_argument("--phi-tol", type=float, default=0.01)
    ap.add_argument("--name", default="stack")
    ap.add_argument("--out", default=os.environ.get("DEMO_OUT", "/out"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    meshcat = Meshcat(port=int(os.environ.get("MESHCAT_PORT", "7001")))
    res = []
    for s in range(args.seed0, args.seed0 + args.trials):
        html = os.path.join(args.out, f"{args.name}_meshcat.html") if s == args.seed0 else None
        r = run_trial(args, s, meshcat, record_html=html)
        res.append(r)
        print(f"[{args.name}] trial seed={s} success={r['success']} finished={r['finished']} tower={r['tower_ok']} cycles={r['cycles']} "
              f"max={r['max_time']:.3f}s avg={r['avg_time']:.3f}s length={r['length']:.2f}m "
              f"backtracks={r['backtracks']} errors={r['errors']} cube_z={r['cube_z']} xy_err={r['cube_xy_err']:.3f} assign={r['assignments']} wall={r['wall']:.1f}s",
              flush=True)
    ok = [r for r in res if r["success"]]
    summ = dict(name=args.name, cubes=args.cubes, agents=args.agents, disturb=args.disturb,
                solver=args.solver, success=f"{len(ok)}/{len(res)}",
                max_time=[float(np.mean([r['max_time'] for r in res])), float(np.std([r['max_time'] for r in res]))],
                avg_time=[float(np.mean([r['avg_time'] for r in res])), float(np.std([r['avg_time'] for r in res]))],
                length=[float(np.mean([r['length'] for r in res])), float(np.std([r['length'] for r in res]))],
                backtracks=int(sum(r['backtracks'] for r in res)))
    with open(os.path.join(args.out, f"{args.name}_results.json"), "w") as f:
        json.dump(dict(summary=summ, trials=res), f, indent=1)
    print(f"[{args.name}] SUMMARY {json.dumps(summ)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

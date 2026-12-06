"""Headless version of examples/pointmass_example.py (OSRR replication).

Same graph (3 nodes: +y goal, -y goal, home above origin), same GoC-MPC
hyper-parameters, same SimpleDrakeGym loop, but:
  * no input()/breakpoint(), the episode runs once and terminates;
  * WaypointSolver.kGurobi is tried first and, when Gurobi is not available
    (Drake binary releases are built without it), the repository's open
    alternative WaypointSolver.kIPOPT is used;
  * the Meshcat scene is recorded and saved as a static HTML file, the trajectory
    as a PNG plot.
Prints "[pointmass] RESULT: PASS|FAIL".
"""
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pydrake.geometry import Meshcat

from goc_mpc import GraphOfConstraints, GraphOfConstraintsMPC, WaypointSolver, WaypointObjective
from goc_mpc.splines import Block
from goc_mpc.simple_drake_env import SimpleDrakeGym

OUT = os.environ.get("DEMO_OUT", "/out")


def setup(solver):
    robot_spec = [Block.R(3)]
    graph = GraphOfConstraints([robot_spec], [], -10.0, 10.0,
                               robot_names=["point_mass"], object_names=[])
    d = graph.num_agents * graph.dim
    graph.structure.add_nodes(3)
    graph.structure.add_edge(0, 1, True)
    graph.structure.add_edge(1, 2, True)
    origin = np.zeros(3)
    goals = [origin + [0.0, 0.1, 0.0], origin + [0.0, -0.1, 0.0], origin + [0.0, 0.0, 0.1]]
    for k, g in enumerate(goals):
        graph.add_robots_linear_eq(k, np.eye(d), g)
    mpc = GraphOfConstraintsMPC(graph, robot_spec,
                                waypoint_solver=solver,
                                waypoint_objective=WaypointObjective.kSquaredDistance,
                                waypoint_enforce_rigidity=False,
                                time_delta_cutoff=0.3,
                                short_path_time_per_step=0.1,
                                phi_tolerance=0.05,
                                max_acc=1.00,
                                linear_interpolation=True)
    return graph, mpc, goals


def run(solver, meshcat, record=False):
    env = SimpleDrakeGym(["point_mass"], [], meshcat=meshcat)
    graph, mpc, goals = setup(solver)
    obs, _ = env.reset()
    mpc.reset()
    if record:
        meshcat.StartRecording(frames_per_second=30.0, set_visualizations_while_recording=False)
    t, step = 0.0, 1
    traj, cycle_times, completed_at = [obs[0].copy()], [], {}
    xi_h = times_h = None
    finished = False
    for k in range(0, 2000, step):
        x, x_dot = obs
        t0 = time.perf_counter()
        try:
            xi_h, xi_dot_h, times_h = mpc.step(t, x, x_dot)
        except (RuntimeError, TypeError) as e:
            print(f"{type(e).__name__}: {e}")
            if xi_h is None:
                return dict(ok=False, error=str(e))
        cycle_times.append(time.perf_counter() - t0)
        before = set(mpc.remaining_phases)
        obs, *_ = env.step(xi_h[step], grasp_cmds=mpc.last_grasp_commands)
        traj.append(obs[0].copy())
        t += times_h[step]
        if len(mpc.remaining_phases) == 0:
            finished = True
            break
    if record:
        meshcat.StopRecording()
        meshcat.PublishRecording()
        with open(os.path.join(OUT, "pointmass_meshcat.html"), "w") as f:
            f.write(meshcat.StaticHtml())
    traj = np.array(traj)
    final_err = float(np.max(np.abs(traj[-1] - goals[-1])))
    return dict(ok=finished, cycles=len(cycle_times), t=t, traj=traj, goals=goals,
                max_time=max(cycle_times), avg_time=float(np.mean(cycle_times)),
                length=float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1))),
                final_err=final_err)


def main():
    os.makedirs(OUT, exist_ok=True)
    meshcat = Meshcat(port=int(os.environ.get("MESHCAT_PORT", "7000")))
    # 1) upstream default: Gurobi
    try:
        from pydrake.solvers import GurobiSolver
        print(f"[pointmass] Drake GurobiSolver available={GurobiSolver().available()} enabled={GurobiSolver().enabled()}")
    except Exception as e:  # noqa
        print(f"[pointmass] GurobiSolver check failed: {e}")
    try:
        r = run(WaypointSolver.kGurobi, meshcat)
        print(f"[pointmass] kGurobi run: ok={r['ok']} {r.get('error', '')}")
    except Exception as e:
        print(f"[pointmass] kGurobi run raised: {type(e).__name__}: {str(e).splitlines()[0]}")
    # 2) open substitute
    r = run(WaypointSolver.kIPOPT, meshcat, record=True)
    if "traj" in r:
        tr = r["traj"]
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, lab in enumerate("xyz"):
            ax.plot(tr[:, i], label=lab)
        ax.set_xlabel("MPC cycle"); ax.set_ylabel("position [m]"); ax.legend()
        ax.set_title("GoC-MPC point mass (kIPOPT)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "pointmass_traj.png"), dpi=100)
        print(f"[pointmass] kIPOPT: finished={r['ok']} cycles={r['cycles']} sim_t={r['t']:.2f}s "
              f"max_cycle={r['max_time']*1e3:.1f}ms avg_cycle={r['avg_time']*1e3:.1f}ms "
              f"path={r['length']:.3f}m final_err={r['final_err']:.3f}m")
    ok = r["ok"] and r.get("final_err", 1.0) < 0.06
    print(f"[pointmass] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

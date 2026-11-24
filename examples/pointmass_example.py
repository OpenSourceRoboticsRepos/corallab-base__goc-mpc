import os
import time
import imageio
import numpy as np
import mujoco as mj
import matplotlib.pyplot as plt

from goc_mpc import (
    GraphOfConstraints,
    GraphOfConstraintsMPC,
    WaypointSolver,
    WaypointObjective,
)
from goc_mpc.splines import Block

# main() imports Meshcat and goc_mpc.simple_drake_env itself: the latter
# pulls in optional asset/rendering dependencies (e.g. corallab_assets).


# ---------------------------------------------------------------------------
# Problem geometry: 3-node sequential task for a single 3-D point mass.
# ---------------------------------------------------------------------------
ORIGIN = np.array([0.0, 0.0, 0.0])
NODE_TARGETS = {
    0: ORIGIN + np.array([0.0, 0.1, 0.0]),
    1: ORIGIN + np.array([0.0, -0.1, 0.0]),
    2: ORIGIN + np.array([0.0, 0.0, 0.1]),
}


def build_graph() -> GraphOfConstraints:
    """The point-mass task graph: the agent pinned at each node's target."""
    robot_spec = [Block.R(3)]
    graph = GraphOfConstraints([robot_spec], [],
                               state_lower_bound=-10.0, state_upper_bound=10.0,
                               robot_names=["point_mass"],
                               object_names=[])

    graph.structure.add_nodes(3)
    graph.structure.add_edge(0, 1, True)
    graph.structure.add_edge(1, 2, True)

    for node, target in NODE_TARGETS.items():
        graph.add_robot_linear_eq(node, 0, np.eye(graph.robot_ambient_dim(0)), target)

    return graph


def pointmass_example_setup():
    graph = build_graph()

    # GoC-MPC
    goc_mpc = GraphOfConstraintsMPC(graph,
                                    # for waypoint solver:
                                    waypoint_solver = WaypointSolver.kGurobi,
                                    waypoint_objective = WaypointObjective.kMinMaxL2,
                                    waypoint_enforce_rigidity = False,
                                    # for timing solver:
                                    short_path_time_per_step = 0.1,
                                    phi_tolerance = 0.05,
                                    # max_vel/max_acc/max_jerk hard bounds are not supported by
                                    # GraphTimingMPC's current (trust-region SQP) implementation --
                                    # see graph_timing_mpc.hpp's own doc comment.
                                    linear_interpolation = True)

    # goc_mpc.reset()

    return graph, goc_mpc


def main():
    from pydrake.geometry import Meshcat
    from goc_mpc.simple_drake_env import SimpleDrakeGym

    meshcat = Meshcat(port=7000)
    env = SimpleDrakeGym(["point_mass"], [], meshcat=meshcat)

    graph, goc_mpc = pointmass_example_setup()

    input("Continue?")

    while True:
        obs, _ = env.reset()

        breakpoint()

        goc_mpc.reset()

        goc_mpc.unpause()

        t = 0.0
        teleport = False

        step = 1
        for k in range(0, 2000, step):
            x, x_dot = obs

            try:
                xi_h, xi_dot_h, times_h = goc_mpc.step(t, x, x_dot, teleport=teleport)
            except RuntimeError as e:
                # print(e)
                # xi_h, _, _ = goc_mpc.last_cycle_short_path
                # if xi_h.shape[0] > 1:
                #     xi_h = xi_h[1:]
                print("RuntimeError, not overwriting xi_h")
                pass
            except TypeError as e:
                # print(e)
                # xi_h, _, _ = goc_mpc.last_cycle_short_path
                # if xi_h.shape[0] > 1:
                #     xi_h = xi_h[1:]
                print("TypeError, not overwriting xi_h")
                pass


            # get target point on xi_h and associated time
            qpos = xi_h[step]
            time_delta = times_h[step]

            # jump to target point
            obs, rew, done, trunc, info = env.step(qpos, grasp_cmds=goc_mpc.last_grasp_commands)

            # advance time by the associated time delta
            t += time_delta

            if len(goc_mpc.remaining_phases) == 0:
                print("Finished!")
                goc_mpc.pause()
                break

            if teleport:
                time.sleep(1.0)
            else:
                time.sleep(0.1)

        resp = input("Repeat?")
        if resp == 'q':
            break


if __name__ == "__main__":
    main()

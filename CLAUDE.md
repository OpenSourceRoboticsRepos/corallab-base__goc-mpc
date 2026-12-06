# CLAUDE.md

## What this is

GoC-MPC (Graph-of-Constraints Model Predictive Control), code for "Graph-of-Constraints Model
Predictive Control for Reactive Multi-agent Task and Motion Planning" (Manganaris, Lu, Qureshi,
Jagannathan, ICRA 2026). A task is a DAG of nodes (stages); each node carries constraints
("phis") on agents and tracked keypoints/objects, edges may carry path constraints (e.g. "keep
holding cube i"), and constraints may be *assignable* to a variable (which agent does it).
Each MPC cycle solves three problems:

1. **Waypoint MPC** (`GraphWaypointMPC`): waypoints for all remaining nodes plus agent
   assignments (binary). Upstream default is Gurobi (`NonConvex=2`, MIQP/MIQCP); alternatives
   `kMosek` (licensed) and `kIPOPT` (open: enumerates all assignment combinations and solves
   a relaxed NLP with IPOPT for each, keeps the best).
2. **Timing MPC** (`GraphTimingMPC`): time allocation along per-agent cubic splines (IPOPT).
3. **Short-path MPC** (`GraphShortPathMPC`): short horizon of points/velocities/times for the
   controller.

Node progression: when the timing MPC says a node's time has passed and its phis are satisfied
(tolerance `phi_tolerance`), the node is completed and its grasp changes are emitted.
Backtracking: if an edge constraint into the remaining subgraph is violated, the source node
(or the `backtrack_map` set) is put back into `remaining_phases`.

## Layout

- `src/ext/` C++17 pybind11 extension `goc_mpc._ext` (links `drake::drake`):
  `goc_mpc/graph_of_constraints.cpp` (constraint API), `graph_waypoint_mpc.cpp`,
  `graph_timing_mpc.cpp`, `graph_short_path_mpc.cpp`, `splines.cpp`,
  `configuration_spline.cpp`, `graphs.cpp`. `sec_mpc/` is legacy (not compiled except
  `timing_mpc_problem.cpp`).
- `src/goc_mpc/goc_mpc.py` `GraphOfConstraintsMPC` Python driver (step/backtrack/progression).
- `src/goc_mpc/simple_drake_env.py` `SimpleDrakeGym`: Drake MultibodyPlant with teleported
  robots (`point_mass*`, `free_body*`, `ur5e*`) and physical cubes, grasp by rigid attachment,
  Meshcat visualisation. Imports `corallab_assets` (unpublished; only for the UR5e URDF).
- `src/goc_mpc/systems/` MuJoCo point-mass envs (unused by the example).
- `examples/pointmass_example.py` the only example: one point mass, 3-node chain; interactive
  (`input()`, `breakpoint()`, Meshcat on port 7000).

## Build (native)

Needs Drake C++ (CMake `find_package(drake)`, Drake's bundled pybind11 2.13.6), gcc-11,
Python >= 3.10: `CMAKE_PREFIX_PATH=/opt/drake python -m pip install . --no-deps`
(py-build-cmake backend; `pyproject.toml` passes an unbounded `-j`).

## Docker (OSRR replication)

- `Dockerfile`: Ubuntu 22.04 + Drake 1.43.0 jammy binary tarball (poetry.lock version) in
  `/opt/drake`, builds the extension with 3 jobs, stubs `corallab_assets`
  (`docker/corallab_assets_stub`).
- `docker/demo/run_demo.sh` (default CMD): headless point-mass example
  (`pointmass_headless.py`, tries kGurobi then kIPOPT), then `block_stacking.py` scenarios
  (2 point-mass agents stacking 3 cubes: static and with a knock-out disturbance; 5 cubes for
  scalability). Prints `[demo] RESULT: PASS|FAIL`; JSON/logs/Meshcat HTML/PNG in `/out`.

```
docker build --progress=plain -t osrr/corallab-base__goc-mpc:demo .
mkdir -p out && docker run --rm --cpus=3 --name osrr_gocmpc -v $PWD/out:/out osrr/corallab-base__goc-mpc:demo
```

CPU only; no GPU needed. Gurobi is not available in Drake binary releases (and is licensed),
so all demos use `WaypointSolver.kIPOPT`.

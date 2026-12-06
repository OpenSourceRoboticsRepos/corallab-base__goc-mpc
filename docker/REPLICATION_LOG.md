---
venue: ICRA
year: 2026
repo: corallab-base__goc-mpc
url: https://github.com/corallab-base/goc-mpc
commit: c3d62f4
paper: Graph-of-Constraints Model Predictive Control for Reactive Multi-agent Task and Motion Planning
languages: C++, Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/demo/run_demo.sh, docker/demo/pointmass_headless.py, docker/demo/block_stacking.py, docker/corallab_assets_stub/
base_image: ubuntu:22.04
gpu_required: "no"
data: synthetic
demo: "Headless upstream point-mass example plus 2-agent block-stacking GoC-MPC scenarios in the repo's Drake env (3 cubes static, 3 cubes with knock-out disturbance, 5 cubes)"
run_command: docker build --progress=plain -t osrr/corallab-base__goc-mpc:demo . && docker run --rm --cpus=3 -v $PWD/out:/out osrr/corallab-base__goc-mpc:demo
result: partial
result_detail: "point-mass example finishes 3/3 nodes (avg cycle 6 ms); 2-agent stacking 3 cubes 10/10 (avg 0.049 s, max 0.117 s/cycle), with disturbance 10/10 with 10 backtracks (avg 0.058 s, max 0.138 s), 5 cubes 5/5 (avg 0.277 s); Gurobi replaced by repo's open kIPOPT"
fixes: build against Drake 1.43.0 jammy binary tarball; fetch pydrake headers symbolic_types_pybind.h and pydrake_pybind.h missing from binary Drake; stub unpublished corallab_assets package; limit unbounded -j to -j3 in the image copy of pyproject; Gurobi not in Drake binaries so WaypointSolver.kIPOPT used; example made non-interactive; avoid broken SimpleDrakeGym._set_cube_xyz_fast (non-existent Drake API) in the disturbance script
image_size: 2.35 GB
build_minutes: 12
work_minutes: 40
date: "2026-12-06"
---

## Summary

GoC-MPC (C++17 pybind11 extension on Drake + Python driver) builds in Docker on Ubuntu 22.04 against
the Drake 1.43.0 binary release (the version in `poetry.lock`) and runs CPU-only. The only upstream
example (`examples/pointmass_example.py`, interactive) runs headless to completion. Because the
repository contains none of the paper's experiment scripts (UR5e block stacking / pick-and-pour in
IsaacSim+OmniGibson and Drake, ReKep baseline), I wrote a block-stacking scenario with the
repository's own constraint API and Drake simulator (`SimpleDrakeGym`, point-mass agents): two
agents with GoC-chosen assignments stack 3 cubes (10/10 success), recover from a cube knocked out
of the gripper by backtracking the pick stage (10/10, 10 backtracks), and stack 5 cubes (5/5).
Per-cycle times are in the same range as the paper (Table III: avg 0.052 s, max 0.161 s; Table IV
(5,2): avg 0.319 s). The upstream waypoint solver Gurobi is not available (commercial, and not
compiled into Drake binaries): the repo's open alternative `WaypointSolver.kIPOPT` (enumerate every
agent assignment, solve each with IPOPT, keep the best) was used everywhere.

## Repository

- `src/ext/` C++ (~9k lines): `GraphOfConstraints` constraint API, waypoint MPC (MIQP via
  Gurobi/Mosek, or enumeration+IPOPT), timing MPC (IPOPT), short-path MPC; pybind11 module `_ext`
  linked to `drake::drake`; build with `py-build-cmake` (gcc-11 pinned).
- `src/goc_mpc/` Python: `GraphOfConstraintsMPC` (progression, backtracking), `SimpleDrakeGym`
  (Drake MultibodyPlant with teleported robots and physical cubes, grasps as rigid attachments,
  Meshcat), MuJoCo point-mass envs.
- `examples/pointmass_example.py`: one point mass visiting 3 goals; uses `input()`,
  `breakpoint()`, Meshcat port 7000, `WaypointSolver.kGurobi`.
- No tests, no data, no Dockerfile, no paper experiment scripts, no UR5e assets (`corallab_assets`
  is imported but not public).

## Steps

1. Read the code. Paper (arXiv 2603.18400): experiments with 2 UR5e arms; static setting in
   IsaacSim/OmniGibson vs ReKep (Tables I-II), disturbance and scalability in Drake (Tables III-IV),
   real robot (Table V). Metrics: success, max/avg wall time per MPC cycle, total path length.
2. `Dockerfile`: ubuntu:22.04, gcc-11, Drake 1.43.0 jammy tarball in `/opt/drake` +
   `install_prereqs`, pip `numpy<2` (pydrake jammy ABI), mujoco 3.3.5, meshcat 0.3.2, imageio,
   py-build-cmake 0.4.3. The apt mirror was slow (~8 min for the Drake prerequisites).
3. First build failed in the extension:
   `goc_mpc.cpp:5:10: fatal error: drake/bindings/pydrake/symbolic_types_pybind.h: No such file or directory`
   (the authors must have built against a Drake source tree). Fix: download
   `bindings/pydrake/symbolic_types_pybind.h` and `pydrake_pybind.h` from the `v1.43.0` tag into
   `/opt/drake_pydrake_headers` and add it to `CPLUS_INCLUDE_PATH`. Second build OK (compile ~1 min
   with `-j3`; `pyproject.toml` passes an unbounded `-j`, rewritten to `-j3` only in the image copy).
4. `corallab_assets` (UR5e URDF) is imported by `simple_drake_env.py` and only checked for
   existence for point-mass scenes: installed a stub package with a placeholder URDF
   (`docker/corallab_assets_stub`). UR5e scenes are not supported.
5. `docker/demo/pointmass_headless.py`: the upstream example without `input()`/`breakpoint()`.
   With `kGurobi`: `ValueError: GurobiSolver cannot Solve because GurobiSolver::available() is false`.
   With `kIPOPT`: all 3 nodes completed. Meshcat recording saved as static HTML, trajectory PNG.
6. `docker/demo/block_stacking.py`: graph per cube i: pick node (assignable agent 5 cm above cube
   i, `grab`), place node (cube i 5.2 cm above cube i-1, agent above it, `release`), assignable
   holding edge constraint pick->place (8 cm), tower ordering edges; agents' assignments are
   decision variables of the waypoint MPC. Random cube layouts per seed. Disturbance: after a cube
   has been carried 8 cycles, its grasp is released and it is teleported to a random table spot.
   Success = all nodes completed and, after settling, every cube resting on the one below with its
   centre within the lower cube's 5 cm footprint. First try with `phi_tolerance=0.03` left 2/3 towers
   offset by up to 4.4 cm (tolerances add up through grasp and place), so 0.01 is used.
   `SimpleDrakeGym._set_cube_xyz_fast` crashes (`MultibodyPlant` has no
   `SetPositionsForModelInstance`), so the script sets the cube q/v with `SetPositions`.
7. Full run with `docker run --cpus=3` (one core actually used): ~10 min.

## Result

Full default run (host load average 9.6 at start, 7.6 at end; 16-core host, container capped at 3
CPUs, uses ~1):

```
[pointmass] Drake GurobiSolver available=False enabled=False
[pointmass] kGurobi run raised: ValueError: GurobiSolver cannot Solve because GurobiSolver::available() is false, ...
[pointmass] kIPOPT: finished=True cycles=55 sim_t=5.50s max_cycle=13.6ms avg_cycle=6.3ms path=1.367m final_err=0.018m
[pointmass] RESULT: PASS
  [trial 8] cycle 29: DISTURBANCE cube_2 knocked from gripper [0.268, -0.056, 0.031] -> [-0.05, -0.102, 0.025]
violated path constraint on 2->3 (edge phi id: 1)! backtracking.
  [trial 8] cycle 30: pick stage of cube 2 backtracked
[stack3_disturb] trial seed=8 success=True finished=True tower=True cycles=120 max=0.135s avg=0.050s length=3.27m backtracks=1 ...
[demo] scenario            success  max_time(s)      avg_time(s)      length(m)      backtracks
[demo] stack3_disturb       10/10  0.138+-0.046  0.058+-0.006  3.82+-0.84  10
[demo] stack3_static        10/10  0.117+-0.047  0.049+-0.004  2.89+-0.55  0
[demo] stack5_static          5/5  0.960+-0.133  0.277+-0.011  5.19+-1.04  0
[demo] RESULT: PASS
```

Comparison with the paper (GoC-MPC rows; different robots and scenes, so only the order of
magnitude is comparable):

| setting | paper | this replication (point-mass agents, kIPOPT) |
|---|---|---|
| block stacking, static (Table I, IsaacSim, UR5e) | 10/10, max 0.520 s, avg 0.108 s, 2.54 m | 3 cubes: 10/10, max 0.117 s, avg 0.049 s, 2.89 m |
| block stacking, disturbance (Table III, Drake) | 10/10, max 0.161 s, avg 0.052 s, 6.89 m | 3 cubes, 1 knock-out: 10/10, max 0.138 s, avg 0.058 s, 3.82 m, 10 backtracks |
| scalability (5 obj, 2 agents) (Table IV) | 5/5, avg 0.319 s, 10.95 m | 5 cubes: 5/5, avg 0.277 s (max 0.96 s), 5.19 m |

Reactivity: in every disturbed trial the holding edge constraint was detected as violated on the
next cycle, the affected agent's pick stage was put back (agent-independent backtracking, as in
the paper's Fig. 4), and the tower was completed. Outputs (in `/out`): `*_results.json`, per
scenario logs, Meshcat static HTML replays of the first trial, `pointmass_traj.png`.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/corallab-base__goc-mpc.git
cd corallab-base__goc-mpc
docker build --progress=plain -t osrr/corallab-base__goc-mpc:demo .
mkdir -p out && docker run --rm --cpus=3 --name osrr_gocmpc -v $PWD/out:/out osrr/corallab-base__goc-mpc:demo
# options: -e DEMO_TRIALS=10 -e DEMO_SCAL_TRIALS=5 -e DEMO_SKIP_SCAL=1
# single scenario:
docker run --rm --cpus=3 -v $PWD/out:/out osrr/corallab-base__goc-mpc:demo \
  python3 /src/goc-mpc/docker/demo/block_stacking.py --cubes 3 --agents 2 --trials 3 --disturb --name my_run
```

## Limitations / notes

- The paper's experiments are not in the repository (no UR5e/IsaacSim/OmniGibson/Drake task
  scripts, no keypoint tracking, `corallab_assets` unpublished). The block-stacking scenarios are
  my own construction with the repo's API and simulator, with point-mass agents instead of UR5e arms;
  numbers are indicative, not a reproduction of Tables I-V.
- Baseline ReKep (open source) was not run: it needs OmniGibson/IsaacSim on a GPU and a GPT-4o
  API for constraint generation; the GPU on this host is down and the paper's ReKep task setups are
  not released.
- Solver substitution: upstream default `WaypointSolver.kGurobi` (MIQP with `NonConvex=2`) is
  commercial and Drake binary releases are built without it. `WaypointSolver.kIPOPT` (already in the
  repo) enumerates all agent assignments and solves the relaxed continuous problem per assignment;
  for these linear-constraint/quadratic-cost waypoint problems that is exact over the discrete
  choices, but the enumeration grows as agents^variables (5-cube runs: max cycle ~1 s). Mosek
  (`kMosek`) also needs a license and was not tried.
- Every trial reports `errors=1`: after the last node is completed the same cycle's timing MPC has
  nothing left to solve and raises `TimingMPC Failed!`; benign (the upstream loop also catches it).
- `add_variable_ineq_constraint` (consecutive cubes by different agents) did not appear to be
  enforced by the kIPOPT path in 5-cube runs (final assignments such as `[0, 0, 0, 1]`); the
  towers were still built correctly.
- CPU only; GPU not needed. The single-agent example's Meshcat server runs inside the container
  (no browser needed); replays are saved as static HTML.
- Reviewer note (result changed from success to partial): the method runs and per-cycle times are in the paper's range, but the paper's experiments (two UR5e arms in IsaacSim/OmniGibson and Drake, comparison with ReKep) are not in the repository; the block-stacking scenario here was written for this replication. In addition, the upstream waypoint/assignment solver (Gurobi) was replaced by the repository's enumeration + IPOPT option, which is not guaranteed to find the same global optimum. The paper's quantitative results and the baseline comparison were therefore not checked.

#### CPU-only, headless replication image for GoC-MPC (Graph-of-Constraints MPC, ICRA 2026).
####
#### Ubuntu 22.04 (gcc-11, as pinned in pyproject.toml) + Drake 1.43.0 binary tarball (the
#### version in poetry.lock; provides drake::drake C++ CMake config, its patched pybind11 and
#### pydrake for Python 3.10). The C++ extension goc_mpc._ext is built with py-build-cmake.
####
#### Solver note: the upstream example uses WaypointSolver.kGurobi (commercial; Drake binary
#### releases are not built with Gurobi). The demos use the repository's own open alternative
#### WaypointSolver.kIPOPT (exhaustive enumeration of all discrete agent assignments + IPOPT
#### per assignment, i.e. exact over the discrete choices). Timing/short-path MPC use
#### Drake's open solvers (IPOPT / OSQP / Clarabel) as upstream.
####
#### Build (from the repository root; compile limited to 3 jobs):
####   docker build --progress=plain -t osrr/corallab-base__goc-mpc:demo .
####
#### Run the headless demo (prints "[demo] RESULT: PASS|FAIL", writes plots/HTML to /out):
####   mkdir -p out && docker run --rm --cpus=3 --name osrr_gocmpc \
####     -v $PWD/out:/out osrr/corallab-base__goc-mpc:demo
#### Options: -e DEMO_TRIALS=N (randomised trials per scenario, default 10)
####
#### Interactive shell:
####   docker run --rm -it --cpus=3 --name osrr_gocmpc_sh osrr/corallab-base__goc-mpc:demo bash
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8
ARG DRAKE_VERSION=1.43.0

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential g++-11 gcc-11 cmake ninja-build \
        python3 python3-dev python3-pip python3-venv ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Drake binary release (C++ + pydrake) and its runtime/dev prerequisites
RUN curl -fsSL -o /tmp/drake.tar.gz \
        https://github.com/RobotLocomotion/drake/releases/download/v${DRAKE_VERSION}/drake-${DRAKE_VERSION}-jammy.tar.gz \
    && tar -xzf /tmp/drake.tar.gz -C /opt && rm /tmp/drake.tar.gz \
    && apt-get update && /opt/drake/share/drake/setup/install_prereqs -y \
    && rm -rf /var/lib/apt/lists/*

# goc_mpc.cpp includes drake/bindings/pydrake/symbolic_types_pybind.h, which the Drake binary
# release does not install: fetch it (and pydrake_pybind.h) from the matching Drake source tag.
RUN H=/opt/drake_pydrake_headers/drake/bindings/pydrake && mkdir -p $H \
    && for f in symbolic_types_pybind.h pydrake_pybind.h; do \
         curl -fsSL -o $H/$f https://raw.githubusercontent.com/RobotLocomotion/drake/v${DRAKE_VERSION}/bindings/pydrake/$f; done

ENV PYTHONPATH=/opt/drake/lib/python3.10/site-packages \
    CPLUS_INCLUDE_PATH=/opt/drake_pydrake_headers \
    CMAKE_PREFIX_PATH=/opt/drake \
    LD_LIBRARY_PATH=/opt/drake/lib

# Python deps (versions from poetry.lock); keep numpy < 2 for the pydrake 1.43 jammy build
RUN python3 -m pip install --no-cache-dir --upgrade "pip<25" \
    && python3 -m pip install --no-cache-dir "numpy<2" "mujoco==3.3.5" "imageio[ffmpeg]==2.37.0" \
        "meshcat==0.3.2" "matplotlib<3.9" "py-build-cmake==0.4.3" "pybind11-stubgen==2.5.4"

# corallab_assets (UR5e description, an unpublished lab package) is only checked for
# existence by SimpleDrakeGym; install a stub so point-mass/free-body scenes work.
COPY docker/corallab_assets_stub /opt/corallab_assets_stub
RUN python3 -m pip install --no-cache-dir /opt/corallab_assets_stub

COPY CMakeLists.txt pyproject.toml README.md LICENSE /src/goc-mpc/
COPY cmake /src/goc-mpc/cmake
COPY src /src/goc-mpc/src
COPY examples /src/goc-mpc/examples
WORKDIR /src/goc-mpc
# pyproject passes an unbounded "-j" to the build: limit it to 3 jobs in the image copy only
RUN sed -i 's/build_args = \["-j"\]/build_args = ["-j3"]/' pyproject.toml \
    && python3 -m pip install --no-cache-dir --no-deps --no-build-isolation -v . \
    && python3 -c "import goc_mpc, pydrake; print('goc_mpc', goc_mpc.__version__)"

COPY docker /src/goc-mpc/docker
ENV DEMO_TRIALS=10 MPLBACKEND=Agg
CMD ["bash", "/src/goc-mpc/docker/demo/run_demo.sh"]

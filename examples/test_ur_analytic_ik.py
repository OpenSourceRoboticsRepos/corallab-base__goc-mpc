"""UrAnalyticIK round trip: for random configurations of a UR5e with its
real DH parameters (d5 != d6), the IK of the arm's own FK pose returns the
configuration among its branches, and every branch reproduces the pose.

Run: python examples/test_ur_analytic_ik.py
"""

import numpy as np

from goc_mpc import UrAnalyticIK, UrArm, UrDhParameters

DH = dict(d1=0.1625, a2=-0.425, a3=-0.3922, d4=0.1333, d5=0.0997, d6=0.0996)
LIMIT = 2 * np.pi - 0.05


def main():
    arm = UrArm(dh=UrDhParameters(**DH), world_T_base=np.eye(4), flange_T_link=np.eye(4), link="ee",
                lower=np.full(6, -LIMIT), upper=np.full(6, LIMIT))
    ik = UrAnalyticIK({0: arm})
    rng = np.random.default_rng(0)
    for q in rng.uniform(-np.pi, np.pi, (50, 6)):
        T = ik.forward_kinematics(0, q)
        sols = ik.solve(0, T, q)
        assert sols, q
        assert np.allclose(sols[0], q, atol=1e-6), (sols[0], q)
        for s in sols:
            assert np.allclose(ik.forward_kinematics(0, s), T, atol=1e-6), s
    print("ALL OK")


if __name__ == "__main__":
    main()

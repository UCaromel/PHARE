#!/usr/bin/env python3
#
# refinement_limiter in a run with MHD on level 0 and hybrid on level 1. The MHD state refined onto
# level 1, which its B and ions are made from, takes the limiter: rho, rhoV and B1 as between two
# MHD levels, and the ion pressure Pi = P - Pe, from which Etot1 is rebuilt. Checked on a state with
# jumps of one coarse cell, inside level 1 (filled when the level is made) and on its level ghosts
# (filled again at each step, interpolated in time). The third fill, that of the cells level 2 reads
# beyond level 1, is checked against the level ghosts in test_mhd_hybrid_three_levels.cpp.

import subprocess
import sys
import unittest

import numpy as np

from pyphare.core.box import Box
from pyphare.simulator.simulator import Simulator, startMPI
from tests.simulator import coupled_utils as cu

level1 = (16, 47)  # cells of level 1 in both directions (level 0 box [8, 23])


def band(s, inside, outside):
    return np.where(np.abs(s - 8.0) < 2.1, inside, outside)


# jumps along x and y that cross the border of level 1; Bx(y) and By(x) are divergence free
def cross(inside, outside):
    return lambda x, y: (
        outside + (inside - outside) * 0.5 * (band(x, 1, 0) + band(y, 1, 0))
    )


jumps = {
    "rho": cross(1.0, 0.4),
    # of the ions: 1 and 0.5 with the electrons
    "p": lambda x, y: cross(1.0, 0.5)(x, y) - cu.Te * cross(1.0, 0.4)(x, y),
    "profiles": {
        "vx": cross(0.4, -0.3),
        "vy": cross(-0.2, 0.2),
        "vz": cross(0.3, 0.0),
        "bx": lambda x, y: band(y, 1.0, 0.5),
        "by": lambda x, y: band(x, 0.4, -0.2),
        "bz": cross(0.6, 0.0),
    },
}


def Pi(patch, i, j):
    return cu.cell_state(patch, i, j, cu.populations(1))[2]


def cells(patch, ghosts):
    rho = patch["rho"]
    return [(i, j) for i in rho.amr_range(0, ghosts) for j in rho.amr_range(1, ghosts)]


def in_level(i, j):
    return all(level1[0] <= k <= level1[1] for k in (i, j))


def max_overshoot(fine, coarse, value, ghosts, ghost_cells):
    """the most a fine value goes beyond the values of the 3 x 3 coarse cells around it"""
    overshoot = 0
    for patch in fine:
        for i, j in cells(patch, ghosts):
            if in_level(i, j) == ghost_cells:
                continue
            I, J = i // 2, j // 2
            around = [
                value(coarse, I + k, J + l) for k in (-1, 0, 1) for l in (-1, 0, 1)
            ]
            v = value(patch, i, j)
            overshoot = max(overshoot, v - max(around), min(around) - v)
    return overshoot


class CoupledRefinementLimiterTest(unittest.TestCase):
    def setUp(self):
        startMPI()
        self.simulator = None

    def tearDown(self):
        if self.simulator is not None:
            self.simulator.reset()

    def initialized(self, **kwargs):
        if self.simulator is not None:
            self.simulator.reset()
        self.simulator = Simulator(cu.config(ppc=10, **(jumps | kwargs)))
        self.simulator.initialize()
        return self.simulator.data_wrangler()

    def test_the_fills_of_level_1_are_limited(self):
        """rho, rhoV and B of level 1 as those of an MHD level 1, in its cells and on its level
        ghosts; Pi within the values of the coarse cells around; neither holds without the
        limiter"""
        limited = {"refinement_limiter": "mc_gate", "refinement_limiter_param": 0.0}
        quantities = ["rho", "rhoVx", "rhoVy", "rhoVz", "Bx", "By", "Bz"]
        mhd = cu.mhd_state(self.initialized(coupled=False, **limited), 1)
        self.assertEqual(len(mhd), 1)

        unlimited = {"refinement_limiter": "none"}
        for options in (limited, unlimited):
            dw = self.initialized(**options)
            coarse = cu.mhd_state(dw, 0)
            shadow = cu.mhd_state(dw, 1)
            self.assertEqual(len(shadow), 1)
            for ghosts in (False, True):
                for q in quantities:
                    fine, ref = shadow[0][q], mhd[0][q]
                    diff = 0.0
                    for i in fine.amr_range(0):
                        for j in fine.amr_range(1):
                            # the nodes of the border of the level belong to its interior
                            inside = all(
                                level1[0] <= k <= level1[1] + (c == "primal")
                                for k, c in zip((i, j), fine.centering)
                            )
                            if inside != ghosts:
                                diff = max(diff, abs(fine.at(i, j) - ref.at(i, j)))
                    where = (
                        f"{q}, {'level ghosts' if ghosts else 'interior'}, {options}"
                    )
                    if options is limited:
                        self.assertLess(diff, 1e-13, where)
                    else:
                        self.assertGreater(diff, 1e-3, where)

                # one patch of level 0, or the coarse stencil is not in it
                self.assertEqual(len(coarse), 1)
                over = max_overshoot(shadow, coarse[0], Pi, 4, ghosts)
                if options is limited:
                    self.assertLess(over, 1e-13)
                else:
                    self.assertGreater(over, 1e-2)

    def assertOneDivergenceFreeB(self, dw, coarse_faces):
        """B of level 1, shadow and hybrid, divergence free on the ghost box of its patches, the
        same in the two patches that hold a face, and the mean of the fine faces of the border the
        coarse face when asked"""
        shadow = [{c: p["B" + c] for c in "xyz"} for p in cu.mhd_state(dw, 1)]
        for name, patches in (("shadow", shadow), ("hybrid", cu.hybrid_B(dw, 1))):
            self.assertEqual(len(patches), 2)
            for B in patches:
                bx, by = B["x"], B["y"]
                div = [
                    (bx.at(i + 1, j) - bx.at(i, j)) / (cu.dl[0] / 2)
                    + (by.at(i, j + 1) - by.at(i, j)) / (cu.dl[1] / 2)
                    for i in bx.amr_range(0)[:-1]
                    for j in bx.amr_range(1)
                ]
                self.assertLess(np.max(np.abs(div)), 1e-11, name)
            shared = 0
            for c in "xyz":
                a, b = (B[c] for B in patches)
                for i in set(a.amr_range(0)) & set(b.amr_range(0)):
                    for j in set(a.amr_range(1)) & set(b.amr_range(1)):
                        self.assertAlmostEqual(
                            a.at(i, j), b.at(i, j), delta=1e-13, msg=(name, c, i, j)
                        )
                        shared += 1
            self.assertGreater(shared, 0)

            if not coarse_faces:
                continue
            (coarse,) = cu.mhd_state(dw, 0)
            for B in patches:
                for side in (level1[0], level1[1] + 1):
                    if side not in B["x"].amr_range(0, 0):
                        continue
                    for J in range(level1[0] // 2, (level1[1] + 1) // 2):
                        fine = 0.5 * (
                            B["x"].at(side, 2 * J) + B["x"].at(side, 2 * J + 1)
                        )
                        self.assertAlmostEqual(
                            fine, coarse["Bx"].at(side // 2, J), delta=1e-13
                        )

    def test_B_is_single_valued_and_divergence_free(self):
        """two patches, when the levels are made and after two coarse steps"""
        boxes = {"B0": Box((8, 8), (15, 23)), "B1": Box((16, 8), (23, 23))}
        dw = self.initialized(boxes=boxes, time_step_nbr=2)
        self.assertOneDivergenceFreeB(dw, coarse_faces=True)
        for _ in range(2):
            self.simulator.advance()
        self.assertOneDivergenceFreeB(dw, coarse_faces=False)


# the ions of a front of one coarse cell, as steep as that of a perpendicular shock of Alfven Mach
# number 5.7: negative ion pressure without the limiter. One process per deck, see
# test_coupled_spawn_errors.py
front = """
import numpy as np
from pyphare.simulator.simulator import Simulator, startMPI
from tests.simulator import coupled_utils as cu
startMPI()
cu.Te = 0.2
jump = lambda x: 0.25 * (1 - np.tanh((x - 8.0) / 0.25)) * (1 + np.tanh((x - 1.0) / 0.25))
n = lambda x, y: 1 + 1.709148 * jump(x) + 0 * y
T = lambda x: 0.33 + 6.061577 * jump(x)
simulator = Simulator(cu.config(
    ppc=20, rho=n, p=lambda x, y: n(x, y) * T(x), time_step_nbr=3,
    profiles=dict(vx=lambda x, y: -5.7 / n(x, y), vy=lambda x, y: 0 * x, vz=lambda x, y: 0 * x,
                  bx=lambda x, y: 0 * x, by=lambda x, y: 0 * x, bz=n), {kwargs}))
simulator.initialize()
print("initialized", flush=True)
for _ in range(3):
    simulator.advance()
print("advanced", flush=True)
"""


def run(deck):
    return subprocess.run(
        [sys.executable, "-c", deck], capture_output=True, text=True, check=False
    )


class CoupledSteepFrontTest(unittest.TestCase):
    def test_starts_with_the_limiter_the_default(self):
        result = run(front.replace("{kwargs}", ""))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("advanced", result.stdout)

    def test_stops_without_the_limiter(self):
        result = run(front.replace("{kwargs}", "refinement_limiter='none'"))
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("initialized", result.stdout)
        self.assertIn("MHD-hybrid particle spawn: level 1, cell", result.stderr)
        self.assertIn("ion pressure Pi = P - Pe =", result.stderr)
        self.assertNotIn("coarse", result.stderr)


if __name__ == "__main__":
    unittest.main()

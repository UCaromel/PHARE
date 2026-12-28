#!/usr/bin/env python3
#
# MHD on levels 0 and 1, hybrid on level 2. The cells of level 1 under level 2 take the moments of
# its ions: a cell of level 0 under level 1 must have the average of its four cells, which does not
# follow from the fluxes of the levels alone. In a periodic box, next to a body with faces around
# the box, and with tagged levels that move:
# - after each step, level 0 is the average of level 1 where covered, to round-off;
# - B1 is not averaged, level 0 redoes its Faraday step with the E of level 1: on each face under
#   level 1 or on its border it is nevertheless the average of the finer faces, to round-off;
# - in the periodic boxes, the mass of the composite state (level 0 not covered, level 1 not covered,
#   ions) is kept, also when cells leave the levels;
# - the result does not depend on the ranks.
# Each run is a process of its own: its ranks save what they hold, compared here.

import itertools
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

quantities = ("rho", "rhoVx", "rhoVy", "rhoVz", "Etot1")
fields = ("Bx", "By", "Bz")
nbr_steps = {"periodic": 5, "body": 5, "moving": 16}
body_x, body_y, body_radius = 12.0, 6.0, 2.0
dl = 0.5

scheme = {
    "max_mhd_level": 2,
    "model_options": ["MHDModel", "HybridModel"],
    "interp_order": 1,
    "smallest_patch_size": 6,
    "largest_patch_size": 16,
    "reconstruction": "WENOZ",
    "limiter": "None",
    "riemann": "Rusanov",
    "mhd_timestepper": "TVDRK3",
    "hall": True,
}


def deck(case):
    import pyphare.pharein as ph
    from pyphare.core.box import Box
    from tests.simulator import coupled_utils as cu
    from tests.simulator import test_coupled_faces as faces

    if case == "body":
        return faces.config(
            {**faces.open_faces, **faces.wind_faces},
            time_step_nbr=nbr_steps[case],
            ppc=20,
            inner_boundary=faces.body_at(body_x),
            refinement_boxes={
                "L0": {"B0": Box((4, 3), (28, 20))},
                "L1": {"B0": Box((12, 10), (31, 37))},
            },
            mass_density_floor=0.1,
            pressure_floor=0.05,
            max_mhd_level=2,
            largest_patch_size=16,
        )

    if case == "periodic":
        sim = ph.Simulation(
            time_step=0.002,
            time_step_nbr=nbr_steps[case],
            cells=cu.cells,
            dl=cu.dl,
            refinement_boxes={
                "L0": {"B0": Box((6, 6), (25, 25))},
                "L1": {"B0": Box((20, 20), (43, 43))},
            },
            **scheme,
        )
        state = {
            "density": cu.density,
            "p": cu.ion_pressure,
            "vx": cu.vx,
            "vy": cu.vy,
            "vz": cu.vz,
            "bx": cu.bx,
            "by": cu.by,
            "bz": cu.bz,
        }
    else:
        sim = ph.Simulation(
            time_step=0.002,
            time_step_nbr=nbr_steps[case],
            cells=(96, 64),
            dl=(dl, dl),
            refinement="tagging",
            regrid="always",
            # level 1, on a wide band of By(x), keeps level 2 far from its border: level 2 needs the
            # electric field of the MHD state, which level 1 alone has
            tagging={
                "method": "default",
                "quantities": {
                    "By": {"threshold": 0.02, "finest_level": 1},
                    "Bz": {"threshold": 0.25},
                },
            },
            max_nbr_levels=3,
            **scheme,
        )
        state = {
            "density": lambda x, y: 1.0 + 0.2 * np.sin(2 * np.pi * y / 32.0),
            "p": 1.0,
            "vx": 40.0,
            "vy": 0.0,
            "vz": 0.2,
            "bx": 0.2,
            "by": lambda x, y: 0.1 + faces.bump(x, 0 * y, 19.0, 0.0, 1.0, radius=12.0),
            "bz": lambda x, y: 0.3 + 2 * faces.bump(x, y, 17.2, 16.0, amplitude=1.0),
        }
    ph.MHDModel(**state, protons={"nbr_part_per_cell": 20, "init": {"seed": 2026}})
    ph.ElectronModel(closure="isothermal", Te=cu.Te)
    return sim


def run(out, case):
    from pyphare.cpp import mpi_rank
    from pyphare.simulator.simulator import Simulator, startMPI
    from tests.simulator import coupled_utils as cu

    startMPI()
    sim = deck(case)
    simulator = Simulator(sim)
    simulator.initialize()

    def save(step):
        """the MHD levels and the ions per cell of level 2, zero where this rank has none, NaN
        for B1"""
        dw = simulator.data_wrangler()
        cells = np.array(sim.cells)
        values = {}
        for level in range(2):
            shape = tuple(cells * 2**level)
            for q in (*quantities, "mine"):
                values[f"{q}{level}"] = np.zeros(shape)
            for q in fields:
                faces = [
                    n + (c == "primal") for n, c in zip(shape, cu.B_centerings[q[1]])
                ]
                values[f"{q}{level}"] = np.full(faces, np.nan)
            for patch in cu.mhd_state(dw, level):
                for q in quantities:
                    a = patch[q]
                    inside = tuple(slice(l, u + 1) for l, u in zip(a.lower, a.upper))
                    g = a.ghosts
                    values[f"{q}{level}"][inside] = a.data[g:-g, g:-g]
                values[f"mine{level}"][inside] = 1
                for q in fields:
                    a = patch[q]
                    ranges = (a.amr_range(d, ghosts=0) for d in range(2))
                    faces = tuple(slice(r.start, r.stop) for r in ranges)
                    g = a.ghosts
                    values[f"{q}{level}"][faces] = a.data[g:-g, g:-g]
        shape = tuple(cells * 4)
        values["mine2"], values["weight"] = np.zeros(shape), np.zeros(shape)
        hybrid = dw.getPatchLevel(2)
        for patch in hybrid.getDensity():
            lower, upper = np.array(patch.lower, int), np.array(patch.upper, int)
            values["mine2"][lower[0] : upper[0] + 1, lower[1] : upper[1] + 1] = 1
        (kinds,) = hybrid.getParticles().values()
        for patch in kinds["domain"]:
            cell = np.asarray(patch.data.iCell).reshape(-1, 2)
            np.add.at(values["weight"], tuple(cell.T), np.asarray(patch.data.weight))
        np.savez(Path(out) / f"step{step}_rank{mpi_rank()}.npz", **values)

    for step in range(nbr_steps[case] + 1):
        if step:
            simulator.advance()
        save(step)
    simulator.reset()


def coarsened_faces(fine, component):
    """the average of the finer faces on each coarse face, NaN where there are none"""
    if component == "Bz":
        return coarsened(fine)
    along = 0 if component == "Bx" else 1
    kept = np.take(fine, np.arange(0, fine.shape[along], 2), axis=along)
    pairs = np.moveaxis(kept, 1 - along, 0)
    return np.moveaxis(0.5 * (pairs[::2] + pairs[1::2]), 0, 1 - along)


def coarsened(fine):
    return 0.25 * (
        fine[::2, ::2] + fine[1::2, ::2] + fine[::2, 1::2] + fine[1::2, 1::2]
    )


class CoupledTwoMHDLevelsTest(unittest.TestCase):
    def steps_of(self, case, nbr_ranks=1):
        """per step, the values of the whole box"""
        with tempfile.TemporaryDirectory() as out:
            call = f"import {Path(__file__).stem} as t; t.run({out!r}, {case!r})"
            mpirun = ["mpirun", "--oversubscribe", "-n", str(nbr_ranks)]
            result = subprocess.run(
                [*mpirun, sys.executable, "-c", call],
                capture_output=True,
                text=True,
                check=False,
                cwd=Path(__file__).parent,
            )
            self.assertEqual(
                result.returncode, 0, result.stdout[-2000:] + result.stderr[-2000:]
            )
            steps = []
            for step in range(nbr_steps[case] + 1):
                files = list(Path(out).glob(f"step{step}_rank*.npz"))
                self.assertEqual(len(files), nbr_ranks)
                ranks = [dict(np.load(file)) for file in files]
                steps.append(
                    {
                        # a face may be that of two ranks
                        q: np.fmax.reduce([rank[q] for rank in ranks])
                        if q[:-1] in fields
                        else sum(rank[q] for rank in ranks)
                        for q in ranks[0]
                    }
                )
            return steps

    def assertAveraged(self, step, away_from_the_body=False):
        covered = coarsened(step["mine1"]) == 1
        self.assertTrue(np.any(covered))
        if away_from_the_body:
            # the cells the body cuts are the business of its boundary condition
            x, y = np.meshgrid(
                *((np.arange(n) + 0.5) * dl for n in covered.shape), indexing="ij"
            )
            covered &= np.hypot(x - body_x, y - body_y) > body_radius + 2 * dl
        for q in quantities:
            np.testing.assert_allclose(
                step[f"{q}0"][covered],
                coarsened(step[f"{q}1"])[covered],
                rtol=0,
                atol=1e-13 * np.max(np.abs(step[f"{q}1"])),
                err_msg=q,
            )

    def assertBFollowsTheFinerFaces(self, step, away_from_the_body=False):
        """returns the largest difference relative to the largest value"""
        largest = 0.0
        for q in fields:
            expected = coarsened_faces(step[f"{q}1"], q)
            covered = np.isfinite(expected)
            self.assertTrue(np.any(covered))
            if away_from_the_body:
                centers = [
                    (np.arange(n) + (0.0 if q == face else 0.5)) * dl
                    for n, face in zip(covered.shape, ("Bx", "By"))
                ]
                x, y = np.meshgrid(*centers, indexing="ij")
                covered &= np.hypot(x - body_x, y - body_y) > body_radius + 2 * dl
            difference = np.max(np.abs(step[f"{q}0"][covered] - expected[covered]))
            largest = max(largest, difference / np.max(np.abs(expected[covered])))
        self.assertLess(largest, 1e-12)
        return largest

    def composite_mass(self, step):
        """in cells of level 0"""
        level0 = np.sum(step["rho0"][coarsened(step["mine1"]) == 0])
        level1 = np.sum(
            step["rho1"][(step["mine1"] == 1) & (coarsened(step["mine2"]) == 0)]
        )
        return level0 + level1 / 4 + np.sum(step["weight"]) / 16

    def assertMassKept(self, steps):
        masses = np.array([self.composite_mass(step) for step in steps])
        np.testing.assert_allclose(masses, masses[0], rtol=1e-13)

    def assertSame(self, steps, others):
        for step, other in zip(steps, others):
            for q in step:
                np.testing.assert_allclose(
                    other[q],
                    step[q],
                    rtol=0,
                    atol=1e-11 * max(1.0, np.nanmax(np.abs(step[q]))),
                    err_msg=q,
                )

    def test_periodic_box(self):
        steps = self.steps_of("periodic")
        for step in steps[1:]:
            self.assertAveraged(step)
        largest = max(self.assertBFollowsTheFinerFaces(step) for step in steps)
        print(f"periodic: B1 of level 0 against its finer faces {largest:.1e}")
        self.assertMassKept(steps[1:])
        for nbr_ranks in (2, 4):
            with self.subTest(ranks=nbr_ranks):
                self.assertSame(steps, self.steps_of("periodic", nbr_ranks))

    def test_with_a_body(self):
        steps = self.steps_of("body")
        for step in steps[1:]:
            self.assertAveraged(step, away_from_the_body=True)
        largest = max(
            self.assertBFollowsTheFinerFaces(step, True) for step in steps[1:]
        )
        print(f"body: B1 of level 0 against its finer faces {largest:.1e}")
        self.assertSame(steps, self.steps_of("body", 4))

    def test_levels_that_move(self):
        steps = self.steps_of("moving")
        for level in (1, 2):
            left = sum(
                np.sum((a[f"mine{level}"] == 1) & (b[f"mine{level}"] == 0))
                for a, b in itertools.pairwise(steps)
            )
            self.assertGreater(left, 0, f"no cell left level {level}")
        for step in steps[1:]:
            self.assertAveraged(step)
        self.assertMassKept(steps[1:])
        largest = max(self.assertBFollowsTheFinerFaces(step) for step in steps[1:])
        print(f"moving: B1 of level 0 against its finer faces {largest:.1e}")
        self.assertSame(steps, self.steps_of("moving", 4))


if __name__ == "__main__":
    unittest.main()

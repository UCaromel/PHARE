#!/usr/bin/env python3
#
# Runs with MHD on level 0 and hybrid on level 1, in 3D:
# - a level that follows a tube of Bz carried by the plasma, all directions periodic: the mass of the
#   box is kept at every step and at the regrids that remove hybrid cells, and div(B1) stays 0;
# - a wind on a ball held by the MHD level, in the field of a dipole, with faces in every direction
#   and every cell tagged: level 1 is made of all the tiles far enough from the ball and the faces,
#   the state stays finite, and a restarted run ends as the uninterrupted one;
# - both give the same result on 1 and 4 ranks.
# Each run is a process of its own: its ranks save what they hold, compared here.

import math
import subprocess
import sys
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

import numpy as np

dl = 0.5
time_step = 0.002
tile, margin = 8, 3  # cells of level 0: see test_coupled_tags.py

tube_cells, tube_steps, tube_speed = (32, 16, 16), 14, 40.0
ball_cells, ball_steps, ball_center, ball_radius = (
    (40, 32, 32),
    4,
    (13.1, 7.9, 8.2),
    2.0,
)

common = {
    "time_step": time_step,
    "dl": (dl,) * 3,
    "refinement": "tagging",
    "regrid": "always",
    "tagging_threshold": 0.05,
    "max_nbr_levels": 2,
    "max_mhd_level": 1,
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


def constant(value):
    return lambda x, y, z: value + 0.0 * x


def tube_deck(ph):
    """the trailing edge of the tube leaves the first tiles after a few steps"""

    def bz(x, y, z):
        r2 = ((x - 5.2) ** 2 + (y - 4.0) ** 2) / 1.5**2
        return 0.3 + 2.0 * np.where(r2 < 1, (1 - r2) ** 3, 0.0)

    sim = ph.Simulation(
        cells=tube_cells,
        final_time=time_step * tube_steps,
        **{**common, "tagging_threshold": 0.25},
    )
    ph.MHDModel(
        density=lambda x, y, z: 1.0 + 0.2 * np.sin(2 * np.pi * (y + z) / 8.0),
        p=1.0,
        vx=tube_speed,
        vy=lambda x, y, z: 0.3 * np.sin(2 * np.pi * z / 8.0),
        vz=0.2,
        bx=0.2,
        by=0.1,
        bz=bz,
        protons={"nbr_part_per_cell": 8, "init": {"seed": 2026}},
    )
    ph.ElectronModel(closure="isothermal", Te=0.1)
    return sim


def ball_deck(ph, start, stop, restarts):
    state = {"density": 1.0, "pressure": 0.9}
    wind = {**state, "velocity": (4.0, 0.0, 0.0), "B": (0.1, 0.2, 0.3)}
    faces = {
        f"{d}{side}": {"type": "open"} for d in "xyz" for side in ("lower", "upper")
    }
    faces["xlower"] = {"type": "super-magnetofast-inflow", **wind}
    sim = ph.Simulation(
        cells=ball_cells,
        final_time=time_step * stop,
        domain_boundaries=faces,
        inner_boundary={
            "name": "planet",
            "shape": "sphere",
            "center": ball_center,
            "radius": ball_radius,
            **state,
        },
        mass_density_floor=0.1,
        pressure_floor=0.05,
        restart_options={
            "dir": restarts,
            "mode": "overwrite",
            "timestamps": [time_step * stop],
            **({"restart_time": time_step * start} if start else {}),
        },
        **{**common, "tagging_threshold": 1e-9},
    )
    ph.DipoleExternalField(position=ball_center, moment=(0.0, 0.0, 200.0), radius=0.3)
    ph.MHDModel(
        density=state["density"],
        p=state["pressure"],
        vx=wind["velocity"][0],
        vy=0.0,
        vz=0.0,
        b1x=wind["B"][0],
        b1y=wind["B"][1],
        # varies everywhere, so that every cell is above the threshold
        b1z=lambda x, y, z: 0.3 + 0.1 * np.sin(1.1 * x + 0.3) * np.cos(0.9 * y),
        protons={"nbr_part_per_cell": 5, "init": {"seed": 2026}},
    )
    ph.ElectronModel(closure="isothermal", Te=0.1, hall_limiter=True)
    return sim


def domain_values(patch_data, primal=()):
    """the values of a patch without its ghosts, and its lower AMR index"""
    lower, upper = (
        np.asarray(v, dtype=int) for v in (patch_data.lower, patch_data.upper)
    )
    ghosts = int(patch_data.nGhosts)
    size = upper - lower + 1 + np.isin(np.arange(3), primal)
    values = np.asarray(patch_data.data).reshape(size + 2 * ghosts)
    return values[(slice(ghosts, -ghosts),) * 3], lower


def largest_div(components, mesh, outside):
    """of the face field of each patch, times the mesh size, over the cells whose center is `outside`"""
    largest = 0.0
    for patches in zip(*components):
        faces = [domain_values(pd, (d,)) for d, pd in enumerate(patches)]
        div = sum(np.diff(b, axis=d) for d, (b, _) in enumerate(faces))
        centers = [
            (np.arange(n) + lo + 0.5) * mesh for n, lo in zip(div.shape, faces[0][1])
        ]
        checked = outside(*np.meshgrid(*centers, indexing="ij"))
        largest = max(largest, np.max(np.abs(div), initial=0.0, where=checked))
    return largest


def out_of_the_ball(x, y, z):
    """B1 is not kept in the core of the dipole, where nothing evolves"""
    distance = np.sqrt(sum((c - c0) ** 2 for c, c0 in zip((x, y, z), ball_center)))
    return distance > ball_radius


def rows(patch_datas):
    """(AMR cell, value) of the cells of this rank"""
    out = [np.empty((0, 4))]
    for pd in patch_datas:
        values, lower = domain_values(pd)
        cells = np.indices(values.shape).reshape(3, -1).T + lower
        out.append(np.column_stack([cells, values.ravel()]))
    return np.concatenate(out)


def run(out, case, start=0, stop=0, restarts=""):
    import pyphare.pharein as ph
    from pyphare.cpp import mpi_rank
    from pyphare.simulator.simulator import Simulator, startMPI

    startMPI()
    steps = tube_steps if case == "tube" else stop
    tube_deck(ph) if case == "tube" else ball_deck(ph, start, stop, restarts)
    simulator = Simulator(ph.global_vars.sim)
    simulator.initialize()
    dw = simulator.data_wrangler()
    mass, level0, div, boxes = [], [], [], []

    outside = (lambda x, y, z: x == x) if case == "tube" else out_of_the_ball

    def named(suffix, vector):
        (key,) = (k for k in state if k.endswith(suffix) and ("rhoV" in k) == vector)
        return state[key]

    for step in range(start, steps + 1):
        if step > start:
            simulator.advance()
        state, level1 = dw.getMHDState(0), dw.getPatchLevel(1)
        (kinds,) = level1.getParticles().values()
        mass.append(sum(np.asarray(pd.data.weight).sum() for pd in kinds["domain"]) / 8)
        level0.append(
            np.column_stack([np.full(len(r := rows(named("rho", False))), step), r])
        )
        fields = (
            [named(f"_{c}", False) for c in "xyz"],
            [level1.getB1x(), level1.getB1y(), level1.getB1z()],
        )
        div.append(
            [largest_div(field, dl / 2**i, outside) for i, field in enumerate(fields)]
        )
        found = [[step, *pd.lower, *pd.upper] for pd in level1.getDensity()]
        boxes.append(np.array(found, dtype=int).reshape(-1, 7))
    ions = [np.empty((0, 7))]
    for pd in kinds["domain"]:
        ions.append(
            np.column_stack(
                [
                    np.asarray(pd.data.iCell).reshape(-1, 3),
                    np.asarray(pd.data.weight),
                    np.asarray(pd.data.v).reshape(-1, 3),
                ]
            )
        )
    np.savez(
        Path(out) / f"rank{mpi_rank()}.npz",
        mass=mass,
        level0=np.concatenate(level0),
        div=div,
        boxes=np.concatenate(boxes),
        rho=rows(named("rho", False)),
        Etot1=rows(named("Etot1", False)),
        rhoVx=rows(named("_x", True)),
        ions=np.concatenate(ions),
    )
    simulator.reset()


def covered_by(boxes, cells, step):
    covered = np.zeros(cells, dtype=bool)
    for box in boxes[boxes[:, 0] == step, 1:] // 2:
        # tiles cut by a periodic border may have cells beyond it
        index = [
            np.arange(lo, up + 1) % n for lo, up, n in zip(box[:3], box[3:], cells)
        ]
        covered[np.ix_(*index)] = True
    return covered


def in_order(values):
    return values[np.lexsort(values.T[::-1])]


class Coupled3DTest(unittest.TestCase):
    def ranks_of(self, nbr_ranks, *args):
        """what the ranks of a run hold, put together"""
        with tempfile.TemporaryDirectory() as out:
            call = f"import {Path(__file__).stem} as t; t.run{(out, *args)!r}"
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
            files = sorted(Path(out).glob("rank*.npz"))
            self.assertEqual(len(files), nbr_ranks)
            ranks = [dict(np.load(file)) for file in files]
        together = {
            q: in_order(np.concatenate([rank[q] for rank in ranks]))
            for q in ("boxes", "level0", "rho", "Etot1", "rhoVx", "ions")
        }
        together["mass"] = np.sum([rank["mass"] for rank in ranks], axis=0)
        together["div"] = np.max([rank["div"] for rank in ranks], axis=0)
        return together

    def assertSameRuns(self, a, b, tolerance):
        for quantity in ("rho", "Etot1", "rhoVx", "ions"):
            self.assertEqual(a[quantity].shape, b[quantity].shape, quantity)
            size = max(
                1.0, np.abs(a[quantity]).max()
            )  # the energy of the tube is near 900
            np.testing.assert_allclose(
                a[quantity],
                b[quantity],
                rtol=0,
                atol=tolerance * size,
                err_msg=quantity,
            )

    def mass_of(self, together, levels):
        """at each step: that of the ions, and of the MHD cells level 1 does not cover. (The covered
        ones hold moments, a smoothing of the ions that also spreads over the border)"""
        step, i, j, k = together["level0"][:, :4].astype(int).T
        uncovered = ~np.array(levels)[step, i, j, k]
        rho = together["level0"][:, 4]
        mass = [
            math.fsum([ions, *rho[uncovered & (step == n)]])
            for n, ions in enumerate(together["mass"])
        ]
        return mass

    def test_a_moving_level_keeps_the_mass_on_any_number_of_ranks(self):
        one, four = (self.ranks_of(n, "tube") for n in (1, 4))
        levels = [
            covered_by(one["boxes"], tube_cells, step) for step in range(tube_steps + 1)
        ]
        leaving = sum(np.any(old & ~new) for old, new in pairwise(levels))
        self.assertGreater(leaving, 0, "no cell stopped being hybrid")
        for together in (one, four):
            mass = self.mass_of(together, levels)
            change = np.abs(np.diff(mass)) / mass[0]
            print("mass", change.max(), "div", together["div"].max(), "moves", leaving)
            self.assertLess(change.max(), 1e-14)
            self.assertLess(together["div"].max(), 1e-12)
        self.assertSameRuns(one, four, 1e-11)

    def expected_cells(self):
        covered = np.zeros(ball_cells, dtype=bool)
        for corner in np.ndindex(*(n // tile for n in ball_cells)):
            lower = np.array(corner) * tile
            upper = lower + tile
            if np.any((lower < margin) | (upper > np.array(ball_cells) - margin)):
                continue
            nearest = np.clip(ball_center, (lower - margin) * dl, (upper + margin) * dl)
            if np.linalg.norm(nearest - np.array(ball_center)) > ball_radius:
                covered[tuple(slice(lo, up) for lo, up in zip(lower, upper))] = True
        return covered

    def test_a_ball_in_a_wind_with_every_cell_tagged(self):
        with tempfile.TemporaryDirectory() as restarts:
            half = ball_steps // 2
            whole = self.ranks_of(4, "ball", 0, ball_steps, f"{restarts}/whole")
            self.ranks_of(4, "ball", 0, half, f"{restarts}/parts")
            again = self.ranks_of(4, "ball", half, ball_steps, f"{restarts}/parts")
        expected = self.expected_cells()
        self.assertGreater(expected.sum(), 0)
        for step in range(ball_steps + 1):
            covered = covered_by(whole["boxes"], ball_cells, step)
            np.testing.assert_array_equal(covered, expected)
        for quantity in ("rho", "Etot1", "rhoVx", "ions"):
            self.assertTrue(np.isfinite(whole[quantity]).all(), quantity)
        print("ball: ions", len(whole["ions"]), "div", whole["div"].max())
        self.assertLess(whole["div"].max(), 1e-11)
        self.assertSameRuns(whole, again, 1e-11)
        self.assertSameRuns(
            whole, self.ranks_of(1, "ball", 0, ball_steps, "one"), 1e-11
        )


if __name__ == "__main__":
    unittest.main()

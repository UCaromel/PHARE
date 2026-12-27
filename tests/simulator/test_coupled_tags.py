#!/usr/bin/env python3
#
# Tagged runs with MHD on level 0 and hybrid on level 1, with a body and physical faces in every
# direction. Every cell is tagged, the body and those at the faces included: level 1 is made of all
# the tiles of the clustering that are far enough from them, and stays so over several regrids,
# on any number of ranks. With y periodic and not a whole number of tiles, the last tiles are cut,
# and may grow. Each run is a process of its own: its ranks save their boxes.

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

dl = 0.5
open_y, periodic_y = (48, 40), (48, 42)  # cells of the two cases
center, radius = (12.3, 9.8), 2.0
tile = 8  # cells of level 0 that the clustering refines together
margin = 3  # cells of level 0 between level 1 and a face or the body
nbr_regrids = 5


def run(out, cells):
    import pyphare.pharein as ph
    from pyphare.cpp import mpi_rank
    from pyphare.simulator.simulator import Simulator, startMPI
    from tests.simulator import test_coupled_faces as faces

    startMPI()
    sim = faces.config(
        {**faces.open_faces, **faces.wind_faces}
        if cells == open_y
        else faces.wind_faces,
        time_step_nbr=nbr_regrids,
        ppc=5,
        inner_boundary={**faces.body_at(center[0]), "center": center, "radius": radius},
        # varies everywhere, so that every cell is above the threshold
        bz=lambda x, y: 0.3 + 0.2 * np.sin(1.1 * x + 0.3) * np.cos(0.9 * y),
        refinement="tagging",
        regrid="always",
        tagging_threshold=1e-9,
        cells=cells,
        largest_patch_size=16,
    )
    assert isinstance(sim, ph.Simulation)
    simulator = Simulator(sim)
    simulator.initialize()
    for step in range(nbr_regrids + 1):
        if step:
            simulator.advance()
        level1 = simulator.data_wrangler().getPatchLevel(1)
        boxes = [[*patch.lower, *patch.upper] for patch in level1.getDensity()]
        np.save(
            Path(out) / f"step{step}_rank{mpi_rank()}.npy",
            np.array(boxes, dtype=int).reshape(-1, 4),
        )
    simulator.reset()


def expected_cells(cells):
    """the cells of level 0 that level 1 may cover"""
    faces = np.array([True, cells == open_y])
    covered = np.zeros(cells, dtype=bool)
    for i in range(0, cells[0], tile):
        for j in range(0, cells[1], tile):
            lower, upper = np.array([i, j]), np.minimum([i + tile, j + tile], cells)
            if np.any(faces & ((lower < margin) | (upper > np.array(cells) - margin))):
                continue
            around = (lower - margin) * dl, (upper + margin) * dl
            nearest = np.clip(center, *around)
            if np.linalg.norm(nearest - np.array(center)) > radius:
                covered[i : i + tile, j : j + tile] = True
    return covered


class CoupledTagsTest(unittest.TestCase):
    def covered_cells(self, nbr_ranks, cells):
        """per regrid, the cells of level 0 that level 1 covers"""
        with tempfile.TemporaryDirectory() as out:
            call = f"import {Path(__file__).stem} as t; t.run({out!r}, {cells})"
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
            covered = []
            for step in range(nbr_regrids + 1):
                covered.append(np.zeros(cells, dtype=bool))
                files = list(Path(out).glob(f"step{step}_rank*.npy"))
                self.assertEqual(len(files), nbr_ranks)
                for box in np.concatenate([np.load(file) for file in files]):
                    i0, j0, i1, j1 = box // 2
                    covered[-1][i0 : i1 + 1, j0 : j1 + 1] = True
            return covered

    def test_level1_covers_what_it_may_and_nothing_else(self):
        expected = expected_cells(open_y)
        self.assertGreater(expected.sum(), 0)
        for nbr_ranks in (1, 2, 4):
            for step, covered in enumerate(self.covered_cells(nbr_ranks, open_y)):
                with self.subTest(ranks=nbr_ranks, step=step):
                    np.testing.assert_array_equal(covered, expected)

    def test_a_tile_cut_by_a_periodic_border_may_grow(self):
        """by a cell, towards the body too: the run does not stop"""
        expected = expected_cells(periodic_y)
        self.assertTrue(expected[:, -1].any())
        for covered in self.covered_cells(2, periodic_y):
            np.testing.assert_array_equal(covered & expected, expected)


if __name__ == "__main__":
    unittest.main()

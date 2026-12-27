#!/usr/bin/env python3
#
# A wind through a hybrid level onto a body that the MHD level holds, with floors that act: the same
# result whatever the number of ranks and the patches. The patches cut the body and the hybrid
# level, and four ranks share both. Without and with the electrons apart in the MHD energy.
# Each run is a process of its own: its ranks save what they hold, compared here.

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

time_step_nbr = 20
floors = {"mass_density_floor": 0.9, "pressure_floor": 0.8}
moments = ("getDensity", "getVix", "getViy", "getViz")


def run(out, largest_patch_size, Te):
    from pyphare.core.box import Box
    from pyphare.cpp import mpi_rank
    from pyphare.simulator.simulator import Simulator, startMPI
    from tests.simulator import coupled_utils as cu
    from tests.simulator import test_coupled_faces as faces

    startMPI()
    sim = faces.config(
        {**faces.open_faces, **faces.wind_faces},
        time_step_nbr=time_step_nbr,
        inner_boundary=faces.body_at(12.0),
        refinement_boxes={"L0": {"B0": Box((4, 4), (15, 19))}},
        largest_patch_size=largest_patch_size,
        Te=Te,
        **floors,
    )
    simulator = Simulator(sim)
    simulator.initialize()
    for _ in range(time_step_nbr):
        simulator.advance()

    dw = simulator.data_wrangler()
    values = {}  # quantity -> rows (AMR index, value) of the cells or nodes of this rank
    for patch in cu.mhd_state(dw, 0):
        for quantity, array in patch.items():
            values.setdefault(quantity, []).extend(
                (i, j, array.at(i, j))
                for i in array.amr_range(0, ghosts=0)
                for j in array.amr_range(1, ghosts=0)
            )
    level1 = dw.getPatchLevel(1)
    for name in moments:
        values[name] = []
        for patch_data in getattr(level1, name)():
            array = cu.PatchArray(patch_data, ("primal", "primal"))
            values[name].extend(
                (i, j, array.at(i, j))
                for i in array.amr_range(0, ghosts=0)
                for j in array.amr_range(1, ghosts=0)
            )
    (kinds,) = level1.getParticles().values()
    values["ions"] = [
        (*cell, *particle)
        for cell, holder in cu.particles_by_cell(kinds["domain"]).items()
        for particle in cu.sorted_particles(*holder)
    ]
    np.savez(
        Path(out) / f"rank{mpi_rank()}.npz",
        **{q: np.array(v) for q, v in values.items()},
    )
    simulator.reset()


class CoupledPlanetRanksTest(unittest.TestCase):
    def ranks_of(self, nbr_ranks, largest_patch_size, Te):
        """what each rank of a run holds at its end"""
        with tempfile.TemporaryDirectory() as out:
            call = f"import {Path(__file__).stem} as t; t.run({out!r}, {largest_patch_size}, {Te})"
            command = [
                "mpirun",
                "--oversubscribe",
                "-n",
                str(nbr_ranks),
                sys.executable,
                "-c",
                call,
            ]
            result = subprocess.run(
                command,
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
            return [dict(np.load(file)) for file in files]

    def gathered(self, ranks, quantity):
        """rows sorted by cell (then as the particles of the cell were), those of all ranks; a node
        that two patches share once, the two agreeing"""
        rows = np.concatenate([rank[quantity] for rank in ranks if rank[quantity].size])
        if quantity == "ions":
            return rows[np.lexsort(rows.T[::-1])]
        rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
        again = np.all(rows[1:, :2] == rows[:-1, :2], axis=1)
        np.testing.assert_allclose(
            rows[1:][again], rows[:-1][again], rtol=0, atol=1e-12
        )
        return rows[np.concatenate([[True], ~again])]

    def assertSharedByRanks(self, ranks):
        """of two ranks, one may hold the whole body"""
        holding_the_body, holding_level1 = 0, 0
        for rank in ranks:
            i, j = rank["rho"][:, 0], rank["rho"][:, 1]
            inside = ((i + 0.5) * 0.5 - 12.0) ** 2 + ((j + 0.5) * 0.5 - 6.0) ** 2 < 4.0
            holding_the_body += bool(np.any(inside))
            holding_level1 += rank["ions"].size > 0
        if len(ranks) > 2:
            self.assertGreater(holding_the_body, 1)
        self.assertGreater(holding_level1, 1)

    def test_the_result_does_not_depend_on_the_ranks_nor_on_the_patches(self):
        for Te in (0.0, 0.1):
            reference = self.ranks_of(1, 24, Te)
            rho = self.gathered(reference, "rho")[:, 2]
            self.assertTrue(
                np.any(rho == floors["mass_density_floor"]), "the floors do not act"
            )
            for nbr_ranks, largest_patch_size in ((2, 8), (4, 6)):
                with self.subTest(Te=Te, ranks=nbr_ranks, patches=largest_patch_size):
                    ranks = self.ranks_of(nbr_ranks, largest_patch_size, Te)
                    self.assertSharedByRanks(ranks)
                    for quantity in reference[0]:
                        expected = self.gathered(reference, quantity)
                        actual = self.gathered(ranks, quantity)
                        self.assertEqual(expected.shape, actual.shape, quantity)
                        np.testing.assert_allclose(
                            actual, expected, rtol=0, atol=1e-11, err_msg=quantity
                        )


if __name__ == "__main__":
    unittest.main()

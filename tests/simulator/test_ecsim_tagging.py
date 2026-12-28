#!/usr/bin/env python3
"""
FullyKineticModel with ECsim, levels refined by tagging on B (gradient-scale).

- A uniform plasma, whose B is only noise, is not refined.
- Two current sheets are, on three levels, whatever regrid ("always", "auto"): each on the finest
  level all along, which leaves the plasma between them on level 0. All the particles are there,
  each on the finest level where it is, div B = 0, the coarse B is the mean of the fine one, and
  total energy only changes at a regrid that changes the boxes.
"""

import json
import os
import sys
import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.simulator.simulator import Simulator, startMPI

# the dimension, for the readers of the dumps
sys.argv = [sys.argv[0], "2"]
from tests.simulator import SimulatorTest
from tests.simulator import test_ecsim_levels as levels

ph.NO_GUI()

ndim, ppc = 2, 16
cells, dl = 64, 0.5
levels.cells, levels.dl = cells, dl
sheets = (18 * dl, 50 * dl)  # in the middle of tiles of level 1
length = cells * dl
half_width = 0.75
v_te = 0.05
mass = {"protons": 25.0, "electrons": 1.0}
nbr_steps = 6
time_step = 0.1


def run(name, sheet, regrid):
    ph.global_vars.sim = None
    ph.Simulation(
        time_step=time_step,
        time_step_nbr=nbr_steps,
        cells=[cells] * ndim,
        dl=[dl] * ndim,
        interp_order=1,
        model_options=["FullyKineticModel"],
        c_over_va=1.0,
        ecsim={"tolerance": 1e-13, "report_every": 1, "filter_bridge": 2},
        refinement="tagging",
        max_nbr_levels=3,
        tagging={
            "method": "gradient-scale",
            "quantities": {"B": {"threshold": 0.3, "ref_magnitude": 0.015}},
            "denoise": 0,
        },
        tag_buffer=2,
        nesting_buffer=4,
        regrid=regrid,
        smallest_patch_size=8,
        largest_patch_size=16,
        diag_options={
            "format": "phareh5",
            "options": {"dir": f"{levels.diag_dir}/{name}", "mode": "overwrite"},
        },
        strict=True,
    )

    def bx(x, y):
        if not sheet:
            return 0.05 + 0 * x
        profile = -1 + 0 * x
        for image in (-length, 0, length):
            lower, upper = ((y - s - image) / half_width for s in sheets)
            profile = profile + np.tanh(lower) - np.tanh(upper)
        return 0.05 * profile

    def species(charge, m, seed):
        return {
            "charge": charge,
            "mass": m,
            "density": lambda x, y: 1 + 0 * x,
            "nbr_part_per_cell": ppc,
            "init": {"seed": seed, "position_seed": 1},
            **{f"vth{k}": lambda x, y: v_te / np.sqrt(m) + 0 * x for k in "xyz"},
        }

    ph.MaxwellianFluidModel(
        bx=bx,
        by=lambda x, y: 0 * x,
        bz=lambda x, y: 0.01 + 0 * x,
        protons=species(1, mass["protons"], 2),
        electrons=species(-1, mass["electrons"], 3),
    )
    for quantity in "EB":
        ph.ElectromagDiagnostics(
            quantity=quantity, write_timestamps=[nbr_steps * time_step]
        )
    for pop in mass:
        ph.ParticleDiagnostics(
            quantity="domain",
            write_timestamps=[nbr_steps * time_step],
            population_name=pop,
        )
    Simulator(ph.global_vars.sim).run().reset()
    if cpp.mpi_rank():
        return None
    with open(".log/0.out") as log:
        lines = [line for line in log if line.startswith("ECSIM ")][-nbr_steps:]
    return [json.loads(line.removeprefix("ECSIM ")) for line in lines]


def refined_boxes(name):
    """as refinement_boxes, those of the last dump"""
    path = f"{levels.diag_dir}/{name}/EM_B.h5"
    time = nbr_steps * time_step
    hierarchy = levels.hierarchy_from(h5_filename=path, times=f"{time:.10f}")
    boxes = {}
    for ilvl, level in hierarchy.levels(time).items():
        if ilvl > 0:
            boxes[f"L{ilvl - 1}"] = {
                f"B{i}": [patch.box.lower // 2, (patch.box.upper + 1) // 2 - 1]
                for i, patch in enumerate(level.patches)
            }
    return boxes


class EcsimTaggingTest(SimulatorTest):
    def tearDown(self):
        super().tearDown()
        ph.global_vars.sim = None

    def test_noise_is_not_refined(self):
        reports = run("noise", sheet=False, regrid="always")
        if reports is None:
            return
        self.assertEqual(refined_boxes("noise"), {})
        self._check_energy(reports)

    def test_sheets_are_refined(self):
        for regrid in ("always", "auto"):
            with self.subTest(regrid=regrid):
                reports = run(regrid, sheet=True, regrid=regrid)
                if reports is None:
                    continue
                time = nbr_steps * time_step
                boxes = refined_boxes(regrid)
                self.assertEqual(len(boxes), 2)
                plasma = levels.Plasma(regrid, time, 3, boxes)
                x = (np.arange(cells) + 0.5).repeat(2)
                on_sheets = np.column_stack([x, np.tile(sheets, cells) / dl])
                self.assertTrue(np.all(plasma.finest_level_at(on_sheets) == 2))
                between = on_sheets + [0, cells / 4]
                self.assertTrue(np.all(plasma.finest_level_at(between) == 0))
                for particles in plasma.particles.values():
                    self.assertEqual(len(particles), ppc * cells**ndim)
                    np.testing.assert_array_equal(
                        particles[:, -1], plasma.finest_level_at(particles[:, :ndim])
                    )
                fields = levels.Fields(regrid, time, 3)
                largest_b = fields.largest("B")
                self.assertLess(fields.div_b(), 1e-13 * largest_b)
                difference, _ = fields.coarse_minus_mean_of_fine()
                self.assertLess(difference, 1e-14 * largest_b)
                self._check_energy(reports)

    def _check_energy(self, reports):
        kinds = ("electric_energy", "magnetic_energy", "kinetic_energy")
        energies = np.array([sum(report[kind] for kind in kinds) for report in reports])
        jumps = np.abs(np.diff(energies)) / energies[0]
        # offers after even steps; report i is that of step i + 1, before the regrid of the step
        self.assertLess(jumps[::2].max(), 1e-11)
        self.assertLess(jumps[1::2].max(), 1e-3)


if __name__ == "__main__":
    # PHARE logs in .log, read above: not with the other tests of the directory, run meanwhile
    startMPI()
    directory = f"ecsim_tagging_{cpp.mpi_size()}"
    os.makedirs(directory, exist_ok=True)
    os.chdir(directory)
    unittest.main(argv=sys.argv[:1])

#!/usr/bin/env python3
"""
FullyKineticModel with ECsim on several levels, advanced together with one time step, in vacuum:
light waves given by E and B at t = 0. Two levels, with an L shaped region and two boxes touching at
a corner in 2D, and three levels. At t = 0 and at the end, read with pharesee:

- the coarse B on refined cells is the mean of the fine one, and div B = 0 on all levels;
- all the copies a sample has on different patches are bitwise equal, all the ghosts have a value;
- a uniform B stays alone, at the corners of the refined region too.

Energy, and any number of ranks for any shape: tests/amr/fk_composite. Units: c = 1. Command line:
dimension (1 if omitted).
"""

import itertools
import sys
import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.pharesee.hierarchy import hierarchy_from
from pyphare.simulator.simulator import Simulator
from tests.simulator import SimulatorTest, parse_cli_args

ph.NO_GUI()

cli = parse_cli_args()
ndim = int(cli[0]) if cli else 1

cells = 32
dl = 0.25
nbr_steps = 6
k = 2 * np.pi / (cells * dl)
diag_dir = f"phare_outputs/ecsim_levels_{ndim}d"


def cube(lower, upper):
    """level 0 cells from lower, included, to upper, excluded"""
    return [(lower,) * ndim, (upper - 1,) * ndim]


regions = {
    "box": {"L0": {"B0": cube(8, 24)}},
    "three_levels": {"L0": {"B0": cube(8, 24)}, "L1": {"B0": cube(24, 40)}},
}
if ndim == 2:
    regions["L"] = {"L0": {"B0": [(8, 8), (15, 23)], "B1": [(16, 8), (23, 15)]}}
    regions["touching"] = {"L0": {"B0": cube(8, 16), "B1": cube(16, 24)}}


def waves():
    """B without divergence on each level"""
    if ndim == 1:
        return {
            "ey": lambda x: np.sin(3 * k * x),
            "bx": lambda x: 0.4 + 0 * x,
            "by": lambda x: np.cos(2 * k * x),
            "bz": lambda x: np.sin(k * x),
        }
    return {
        "ex": lambda x, y: np.sin(2 * k * x) * np.cos(3 * k * y),
        "ez": lambda x, y: np.cos(3 * k * x) * np.sin(k * y),
        "bx": lambda x, y: 0.4 + np.sin(2 * k * y),
        "by": lambda x, y: np.cos(3 * k * x),
        "bz": lambda x, y: np.cos(2 * k * x) * np.sin(2 * k * y),
    }


def uniform(value):
    return lambda *xyz: value + 0.0 * xyz[0]


def run(name, region, light, fields):
    """light = c dt / finest cell"""
    ph.global_vars.sim = None
    boxes = regions[region]
    time_step = light * dl / 2 ** len(boxes)
    ph.Simulation(
        time_step=time_step,
        time_step_nbr=nbr_steps,
        cells=[cells] * ndim,
        dl=[dl] * ndim,
        interp_order=1,
        model_options=["FullyKineticModel"],
        c_over_va=1.0,
        ecsim={"tolerance": 1e-13},
        refinement_boxes=boxes,
        nesting_buffer=4,
        smallest_patch_size=8,
        largest_patch_size=16,
        diag_options={
            "format": "phareh5",
            "options": {"dir": f"{diag_dir}/{name}", "mode": "overwrite"},
        },
    )

    def species(charge, mass):
        return {
            "charge": charge,
            "mass": mass,
            "density": uniform(0.0),
            "nbr_part_per_cell": 1,
            **{f"vth{d}": uniform(0.01) for d in "xyz"},
        }

    ph.MaxwellianFluidModel(
        **fields, protons=species(1, 25.0), electrons=species(-1, 1.0)
    )
    times = [0.0, nbr_steps * time_step]
    for quantity in "EB":
        ph.ElectromagDiagnostics(quantity=quantity, write_timestamps=times)
    Simulator(ph.global_vars.sim).run().reset()
    if cpp.mpi_rank() != 0:
        return None
    return [Fields(name, time, len(boxes) + 1) for time in times]


class Fields:
    """samples[component, level] = {sample in half cells of the level, periodic: its copies}"""

    def __init__(self, name, time, nbr_levels):
        self.samples = {}
        for quantity in "EB":
            path = f"{diag_dir}/{name}/EM_{quantity}.h5"
            levels = hierarchy_from(h5_filename=path, times=f"{time:.10f}").levels(time)
            assert len(levels) == nbr_levels
            for ilvl, level in levels.items():
                for patch in level.patches:
                    for c in "xyz":
                        self._add(patch, quantity + c, ilvl)

    def _add(self, patch, name, ilvl):
        copies = self.samples.setdefault((name, ilvl), {})
        pdata = patch.patch_datas[name]
        data = pdata.dataset[:]
        assert np.all(np.isfinite(data)), (name, ilvl)
        half = dl / 2**ilvl / 2
        axes = [
            np.rint(np.asarray(getattr(pdata, axis)) / half).astype(int)
            for axis in "xyz"[:ndim]
        ]
        inside = [
            np.nonzero((axis >= 2 * lower) & (axis <= 2 * upper + 2))[0]
            for axis, lower, upper in zip(axes, patch.box.lower, patch.box.upper)
        ]
        for index in itertools.product(*inside):
            key = tuple(axis[i] % (2 * cells * 2**ilvl) for axis, i in zip(axes, index))
            copies.setdefault(key, []).append(data[index])

    def largest(self, quantity):
        return max(
            abs(v[0])
            for (name, _), copies in self.samples.items()
            if name[0] == quantity
            for v in copies.values()
        )

    def div_b(self):
        """times the cell"""
        worst = 0.0
        for (name, ilvl), centers in self.samples.items():
            if name != "Bz":  # in the middle of the cells in 1D and 2D
                continue
            size = 2 * cells * 2**ilvl
            for center in centers:
                div = 0.0
                for d in range(ndim):
                    faces = self.samples["B" + "xyz"[d], ilvl]
                    for side in (-1, 1):
                        face = list(center)
                        face[d] = (face[d] + side) % size
                        div += side * faces[tuple(face)][0]
                worst = max(worst, abs(div))
        return worst

    def coarse_minus_mean_of_fine(self):
        worst, compared = 0.0, 0
        for (name, ilvl), coarse in self.samples.items():
            fine = self.samples.get((name, ilvl + 1))
            if name[0] != "B" or fine is None:
                continue
            for sample, copies in coarse.items():
                # a sample in the middle of a cell, along a direction, has two fine ones
                under = itertools.product(
                    *[[2 * i] if i % 2 == 0 else [2 * i - 1, 2 * i + 1] for i in sample]
                )
                values = [fine[s][0] for s in under if s in fine]
                if len(values) == 2 ** sum(i % 2 for i in sample):
                    worst = max(worst, abs(copies[0] - np.mean(values)))
                    compared += 1
        return worst, compared


class EcsimLevelsTest(SimulatorTest):
    def tearDown(self):
        super().tearDown()
        ph.global_vars.sim = None

    def test_waves(self):
        for region, light in itertools.product(regions, [0.5, 4]):
            with self.subTest(region=region, light=light):
                dumps = run(f"waves_{region}_{light}", region, light, waves())
                for fields in dumps or []:
                    self._check(fields)

    def test_uniform_b_stays_alone(self):
        b = {"bx": uniform(0.6), "by": uniform(0.5), "bz": uniform(0.3)}
        for region in regions:
            with self.subTest(region=region):
                dumps = run(f"uniform_{region}", region, 2, b)
                for fields in dumps or []:
                    self._check(fields)
                    self.assertLess(fields.largest("E"), 1e-13)

    def _check(self, fields):
        largest_b = fields.largest("B")
        self.assertLess(fields.div_b(), 1e-13 * largest_b)
        difference, compared = fields.coarse_minus_mean_of_fine()
        self.assertGreater(compared, 0)
        self.assertLess(difference, 1e-14 * largest_b)
        for (name, ilvl), samples in fields.samples.items():
            for copies in samples.values():
                self.assertTrue(all(v == copies[0] for v in copies), (name, ilvl))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])

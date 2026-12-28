#!/usr/bin/env python3
"""
FullyKineticModel with ECsim on levels that move, change shape, disappear and come back, on a given
schedule (tests/simulator/utilities/scheduled_boxes.py). A warm plasma in a uniform B, dumped just
after each regrid. Against the same run without that regrid, equal until then:

- all the particles are there, on the finest level where they are, with the same charge; positions
  and velocities are the same to the last bit on the level where they were, positions to round-off
  on another one;
- div B = 0 and the coarse B is the mean of the fine one on all levels, copies of a sample are
  equal, everything has a value;
- inside the finest level, where it was already, E and B are the same, except the normal B next to
  an old border: there, in a B that varies, it gets the slope of the coarse one.

Between regrids total energy is constant to the tolerance of the solve. In vacuum a uniform E and B
stay the same. Command line: dimension (1 if omitted), names of schedules (all if omitted).
"""

import itertools
import json
import os
import sys
import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.simulator.simulator import startMPI
from tests.simulator import SimulatorTest
from tests.simulator import test_ecsim_levels as levels
from tests.simulator.utilities.scheduled_boxes import scheduled_simulator

ph.NO_GUI()

ndim = levels.ndim  # it has read the command line
cells, dl = levels.cells, levels.dl
cube = levels.cube
uniform = levels.uniform
mass = levels.mass

box = {0: [cube(8, 20)]}
moved = {0: [cube(10, 22)]}
three = {0: [cube(6, 24)], 1: [cube(20, 36)]}
three_moved = {0: [cube(8, 26)], 1: [cube(22, 38)]}
# level 2 up to where level 1 ended before, level 1 wider in the same regrid
three_grown = {0: [cube(2, 24)], 1: [cube(12, 36)]}

# steps of the changes. The same boxes at another step: the levels are made again
schedules = {
    "moves": {0: box, 2: moved, 4: {0: [cube(12, 24)]}, 6: moved},
    "same_boxes": {0: box, 4: box},
    "leaves_and_comes_back": {0: box, 2: {}, 6: moved},
    "three_levels_move": {0: three, 2: three_moved, 4: three},
    "finest_grows_to_the_old_border": {0: three, 4: three_grown},
    "finest_leaves_and_comes_back": {0: three, 2: {0: three[0]}, 4: three_moved},
    "two_boxes_merge": {
        0: {0: [cube(6, 12), cube(18, 26)]},
        2: {0: [cube(6, 14), cube(16, 26)]},
        4: {0: [cube(6, 26)]},
    },
}
if ndim == 2:
    schedules["L"] = {
        0: box,
        2: {0: [[(8, 8), (13, 21)], [(14, 8), (23, 13)]]},
        4: {0: [[(10, 8), (15, 21)], [(16, 8), (25, 13)]]},
    }

if len(levels.cli) > 1:
    schedules = {name: schedules[name] for name in levels.cli[1:]}

# B with a gradient along the borders, that changes while the box rests
turning = {0: box, 6: {0: [cube(4, 24)]}}
turning_three = {0: three, 6: three_grown}

nbr_steps = 8
v_te = 0.02
ppc = {1: 100, 2: 16}[ndim]


def dumped_steps(name):
    """those of the changes, and the last one"""
    if name.startswith("turning"):
        return [6, nbr_steps]
    schedule = max((key for key in schedules if key in name), key=len)
    return [*sorted(schedules[schedule])[1:], nbr_steps]


def run(name, schedule, plasma=True, fields=None, filter_bridge=0):
    ph.global_vars.sim = None
    nbr_levels = 1 + max(len(boxes) for boxes in schedule.values())
    time_step = 2 * dl / 2 ** (nbr_levels - 1)
    ph.Simulation(
        time_step=time_step,
        time_step_nbr=nbr_steps,
        cells=[cells] * ndim,
        dl=[dl] * ndim,
        interp_order=1,
        model_options=["FullyKineticModel"],
        c_over_va=1.0,
        ecsim={
            "tolerance": 1e-13,
            "report_every": 1,
            "filter_bridge": filter_bridge,
        },
        refinement_boxes={
            f"L{ilvl}": {f"B{i}": b for i, b in enumerate(boxes)}
            for ilvl, boxes in schedule[0].items()
        },
        nesting_buffer=4,
        smallest_patch_size=8,
        largest_patch_size=16,
        diag_options={
            "format": "phareh5",
            "options": {"dir": f"{levels.diag_dir}/{name}", "mode": "overwrite"},
        },
        strict=True,
    )

    def species(charge, m, seed):
        return {
            "charge": charge,
            "mass": m,
            "density": uniform(1.0 if plasma else 0.0),
            "nbr_part_per_cell": ppc if plasma else 1,
            "init": {"seed": seed, "position_seed": 1},
            **{f"vth{k}": uniform(v_te / np.sqrt(m)) for k in "xyz"},
        }

    ph.MaxwellianFluidModel(
        **(fields or {"bx": uniform(0.02), "by": uniform(0.017), "bz": uniform(0.01)}),
        protons=species(1, mass["protons"], 2),
        electrons=species(-1, mass["electrons"], 3),
    )
    times = [step * time_step for step in dumped_steps(name)]
    for quantity in "EB":
        ph.ElectromagDiagnostics(quantity=quantity, write_timestamps=times)
    if plasma:
        for pop in mass:
            ph.ParticleDiagnostics(
                quantity="domain", write_timestamps=times, population_name=pop
            )
            ph.FluidDiagnostics(
                quantity="density", write_timestamps=times, population_name=pop
            )
    scheduled_simulator(ph.global_vars.sim, schedule).run().reset()
    return None if cpp.mpi_rank() else Run(name, schedule, time_step)


class Run:
    def __init__(self, name, schedule, time_step):
        self.name, self.schedule, self.time_step = name, schedule, time_step
        with open(".log/0.out") as log:
            lines = [line for line in log if line.startswith("ECSIM ")][-nbr_steps:]
        self.reports = [json.loads(line.removeprefix("ECSIM ")) for line in lines]

    def boxes(self, step):
        """after the regrid of the step, if any"""
        return self.schedule[max(s for s in self.schedule if s <= step)]

    def fields(self, step):
        return levels.Fields(
            self.name, step * self.time_step, 1 + len(self.boxes(step))
        )

    def plasma(self, step):
        boxes = {
            f"L{ilvl}": {f"B{i}": b for i, b in enumerate(b_)}
            for ilvl, b_ in self.boxes(step).items()
        }
        return levels.Plasma(self.name, step * self.time_step, 1 + len(boxes), boxes)

    def energies(self):
        """at the end of each step, before its regrid"""
        kinds = ("electric_energy", "magnetic_energy", "kinetic_energy")
        return np.array(
            [sum(report[kind] for kind in kinds) for report in self.reports]
        )


def largest_wrong_slope(fields, ilvl, old_box):
    """of the normal B on the fine faces where the border of old_box was, now inside: between two of
    the same coarse face, against a third of the distance between those around (linear B: 0)"""
    n, worst, compared = 2 * cells * 2**ilvl, 0.0, 0
    lower, upper = old_box  # coarse cells, included
    for name, normal in (("Bx", 0), ("By", 1)):
        samples = fields.samples[name, ilvl]
        along = 1 - normal
        for s, copies in samples.items():
            # positions in half cells: 4 to a coarse cell
            if s[normal] not in (4 * lower[normal], 4 * upper[normal] + 4):
                continue
            if s[along] % 4 != 1 or not lower[along] <= s[along] // 4 <= upper[along]:
                continue
            if any(
                cell not in fields.samples["Bz", ilvl] for cell in fields._around(s, n)
            ):
                continue
            line = [list(s) for _ in range(4)]
            for i, shift in enumerate((-2, 0, 2, 4)):
                line[i][along] = (s[along] + shift) % n
            line = [samples.get(tuple(at)) for at in line]
            if all(line):
                b = [at[0] for at in line]
                worst = max(worst, abs((b[2] - b[1]) - (b[3] - b[0]) / 3))
                compared += 1
    assert compared > 0
    return worst


def by_velocity(particles):
    """in an order that does not depend on positions nor levels"""
    return particles[np.lexsort(particles[:, ndim : ndim + 3].T)]


def without_change_at(schedule, step):
    return {s: boxes for s, boxes in schedule.items() if s < step}


class EcsimRegridTest(SimulatorTest):
    def tearDown(self):
        super().tearDown()
        ph.global_vars.sim = None

    def test_plasma(self):
        for (region, schedule), bridge in itertools.product(schedules.items(), [0, 2]):
            with self.subTest(schedule=region, filter_bridge=bridge):
                changes = sorted(schedule)[1:]
                name = f"{region}_{bridge}"
                last = run(name, schedule, filter_bridge=bridge)
                # before each change, the levels it finds
                before = {
                    step: run(
                        f"{name}_{step}",
                        without_change_at(schedule, step),
                        filter_bridge=bridge,
                    )
                    for step in changes
                }
                if last is None:
                    continue
                for step in changes:
                    self._check_regrid(before[step], last, step)
                self._check_energy(last, changes)

    def test_uniform_fields_stay_uniform_in_vacuum(self):
        value = {"ex": 0.3, "ey": -0.2, "ez": 0.1, "bx": 0.6, "by": 0.5, "bz": 0.4}
        for name, schedule in schedules.items():
            with self.subTest(schedule=name):
                vacuum = run(
                    f"uniform_{name}",
                    schedule,
                    plasma=False,
                    fields={k: uniform(v) for k, v in value.items()},
                )
                if vacuum is None:
                    continue
                for step in dumped_steps(name):
                    for (sample, _), copies in vacuum.fields(step).samples.items():
                        found = np.array([v for all_ in copies.values() for v in all_])
                        away = np.abs(found - value[sample.lower()]).max()
                        self.assertLess(away, 1e-13, (sample, step))

    @unittest.skipIf(ndim == 1, "one fine face in a coarse one")
    def test_old_borders_leave_no_step_in_b(self):
        k = 2 * np.pi / (cells * dl)
        wave = {
            "bx": lambda x, y: np.sin(k * y),
            "by": lambda x, y: np.cos(k * x),
            "bz": uniform(0.0),
        }
        for name, schedule in (("turning", turning), ("turning_three", turning_three)):
            with self.subTest(schedule=name):
                vacuum = run(name, schedule, plasma=False, fields=wave)
                if vacuum is None:
                    continue
                finest = len(schedule[0])
                for step in (6, nbr_steps):
                    fields = vacuum.fields(step)
                    largest_b = fields.largest("B")
                    self.assertLess(fields.div_b(), 1e-13 * largest_b)
                    difference, _ = fields.coarse_minus_mean_of_fine()
                    self.assertLess(difference, 1e-14 * largest_b)
                    for ilvl in range(1, finest + 1):
                        old = schedule[0][ilvl - 1][0]
                        # of the amplitude at the start, 1: B may go through 0
                        wrong = largest_wrong_slope(fields, ilvl, old)
                        print(
                            f"{name} step {step} level {ilvl}: wrong slope {wrong:.1e}"
                        )
                        self.assertLess(wrong, 0.01)

    def _check_regrid(self, before, after, step):
        self._check_particles(before.plasma(step), after.plasma(step))
        self._check_fields(before, after, step)

    def _check_particles(self, before, after):
        for pop in mass:
            old, new = (by_velocity(p.particles[pop]) for p in (before, after))
            self.assertEqual(len(new), ppc * cells**ndim)
            self._check_same(old[:, ndim:-1], new[:, ndim:-1])
            x, ilvl = new[:, :ndim], new[:, -1]
            np.testing.assert_array_equal(ilvl, after.finest_level_at(x))
            same = ilvl == old[:, -1]
            self.assertGreater(np.sum(same), 0)
            self._check_same(old[same, :ndim], x[same])
            self.assertLess(np.abs(old[:, :ndim] - x).max(), 1e-14)

    def _check_same(self, old, new):
        """to the last bit on one rank. On several, two runs already differ by round-off before any
        regrid: MPI may add the ranks in another order. See then tests/amr/fk_composite"""
        if cpp.mpi_size() == 1:
            np.testing.assert_array_equal(old, new)
        else:
            np.testing.assert_allclose(old, new, rtol=0, atol=1e-14)

    def _check_fields(self, before, after, step):
        fields = after.fields(step)
        largest_b = fields.largest("B")
        self.assertLess(fields.div_b(), 1e-13 * largest_b)
        if len(after.boxes(step)):
            difference, compared = fields.coarse_minus_mean_of_fine()
            self.assertGreater(compared, 0)
            self.assertLess(difference, 1e-14 * largest_b)
        old = before.fields(step)
        for (name, ilvl), samples in fields.samples.items():
            self.assertTrue(all(v == c[0] for c in samples.values() for v in c))
            if ilvl == 0:  # its values under finer levels follow them
                continue
            was = old.samples.get((name, ilvl), {})
            # inside the new border, where E follows the coarser level. The covered ones are averages
            finer = [s for s in (fields.samples, old.samples) if (name, ilvl + 1) in s]
            centers = fields.samples["Bz", ilvl]
            common = [
                s
                for s in ([] if finer else samples.keys() & was.keys())
                if all(
                    cell in centers for cell in fields._around(s, 2 * cells * 2**ilvl)
                )
            ]
            if name in ("Bx", "By")[:ndim]:
                # a coarse cell from the old border: test_old_borders_leave_no_step_in_b
                size, old_centers = (
                    2 * cells * 2**ilvl,
                    old.samples.get(("Bz", ilvl), {}),
                )
                common = [
                    s
                    for s in common
                    if all(
                        tuple((i + 2 * j) % size for i, j in zip(cell, shift))
                        in old_centers
                        for cell in fields._around(s, size)
                        for shift in itertools.product(range(-2, 3), repeat=ndim)
                    )
                ]
            worst = max((abs(samples[s][0] - was[s][0]) for s in common), default=0.0)
            self.assertLess(worst, 1e-14 * max(largest_b, old.largest("E")), name)

    def _check_energy(self, last, changes):
        energies = last.energies()
        kinetic = last.reports[0]["kinetic_energy"]
        for step in range(1, nbr_steps):
            jump = (energies[step] - energies[step - 1]) / kinetic
            if step in changes:  # the regrid was after the report of the step
                print(f"{ndim}D {last.name}: regrid at step {step}, energy {jump:.1e}")
                # noise of few particles, not a level of accuracy
                self.assertLess(abs(jump), 0.01)
            else:
                self.assertLess(abs(jump), 1e-11)


if __name__ == "__main__":
    # PHARE logs in .log, read above: not with the other tests of the directory, run meanwhile
    startMPI()
    directory = f"ecsim_regrid_{ndim}d_{cpp.mpi_size()}"
    os.makedirs(directory, exist_ok=True)
    os.chdir(directory)
    unittest.main(argv=sys.argv[:1])

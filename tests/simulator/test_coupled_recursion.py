#!/usr/bin/env python3
#
# MHD on levels 0 and 1, hybrid on level 2 (and 3), level 2 so close to the border of level 1 that
# level 1 does not cover what the ghosts of level 2 are refined from: SAMRAI then refines a
# temporary level 1 from level 0 (recursion). Level 0 must hold what the hybrid fills read, the E,
# B, ion density and flux of its MHD state at the two ends of its step.
# - level 2, one cell of level 1 from its border, is made and advances, also with a level 3 as close
#   to the border of level 2; a tagged level 2 is made anew up to the old border of level 1; the
#   result does not depend on the ranks;
# - what the ghosts of level 2 hold (B, E, ion density and flux), against a run where level 1 is
#   wide: the same to round-off with a uniform state, and at the creation where level 1 covers all
#   that the refinement reads; elsewhere E, the density and the flux are those of cells twice as
#   large, different at second order in the mesh;
# - the same ghosts at the substeps in the first quarter of the step of level 0, with a state linear
#   in space and time, which the refinement and the interpolation in time keep: an error on the times
#   of level 0 would show;
# - a cell of level 0 beyond a face or in a body has no E nor ion density to give: a level 2 whose
#   ghosts read one is refused, tags do not make it.
# Each run is a process of its own.

import itertools
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# in cells of the level below: level 2 is one cell from the border of level 1, cells 12..51, and
# level 3 one cell from that of level 2
level2_box = ((13, 13), (43, 43))
level3_box = ((27, 27), (50, 50))
nbr_steps = {"smooth": 2, "two_hybrid_levels": 2, "moving": 4}
coarse_step = 0.008  # of level 0, where the substeps of level 2 are compared
linear_speed = 4.0  # of the linear state
margin = 10  # more than the ghosts
wide_level1_box, close_level1_box = ((3, 3), (28, 28)), ((6, 6), (25, 25))


def linear_density(x):
    return 1.0 + 0.05 * (np.abs(np.asarray(x) - 8.0) - 4.0)


def linear_by(x):
    return 1e-3 * (np.abs(np.asarray(x) - 8.0) - 4.0)


def deck(name, **kwargs):
    import pyphare.pharein as ph
    from pyphare.core.box import Box
    from tests.simulator import coupled_utils as cu
    from tests.simulator import test_coupled_faces as faces
    from tests.simulator import test_coupled_two_mhd_levels as two

    if name == "moving":
        # the bump of Bz alone is tagged: level 1 follows level 2 closely
        ph.Simulation(
            time_step=0.002,
            time_step_nbr=nbr_steps[name],
            cells=(96, 64),
            dl=(0.5, 0.5),
            refinement="tagging",
            regrid="always",
            tagging={
                "method": "default",
                "quantities": {"Bz": {"threshold": 0.25}},
            },
            max_nbr_levels=3,
            **{**two.scheme, **kwargs},
        )
        state = {
            "density": lambda x, y: 1.0 + 0.2 * np.sin(2 * np.pi * y / 32.0),
            "p": 1.0,
            "vx": 40.0,
            "vy": 0.0,
            "vz": 0.2,
            "bx": 0.2,
            "by": 0.1,
            "bz": lambda x, y: 0.3 + 2 * faces.bump(x, y, 17.2, 16.0, amplitude=1.0),
        }
    else:
        finer = kwargs.pop("finer", 1)  # than the mesh above
        level1_box = wide_level1_box if kwargs.pop("wide", False) else close_level1_box
        lower, upper = level2_box
        if finer > 1:
            # still one cell from the border of level 1
            lower = tuple(finer * (i - 1) + 1 for i in lower)
            upper = tuple(finer * (i + 1) - 1 for i in upper)
        boxes = {
            "L0": [
                Box(
                    [finer * i for i in level1_box[0]],
                    [finer * (i + 1) - 1 for i in level1_box[1]],
                )
            ],
            "L1": [Box(lower, upper)],
        }
        if name == "two_hybrid_levels":
            boxes["L2"] = [Box(*level3_box)]
        ph.Simulation(
            **{
                "time_step": 0.002,
                "time_step_nbr": 1 if "diag_options" in kwargs else nbr_steps[name],
                "cells": [finer * n for n in cu.cells],
                "dl": [d / finer for d in cu.dl],
                "refinement_boxes": boxes,
                **two.scheme,
                **kwargs,
            }
        )
        if name == "uniform":
            state = {
                "density": 1.2,
                "p": 0.9,
                "vx": 0.4,
                "vy": -0.3,
                "vz": 0.2,
                "bx": 0.5,
                "by": 0.4,
                "bz": 0.7,
            }
        elif name == "linear":
            # carried along x, linear on both sides of the middle of the box: B has a slope small
            # enough not to push the plasma, the electrons and ions balance their pressures
            state = {
                "density": lambda x, y: linear_density(x) + 0 * y,
                "p": lambda x, y: 1.0 - cu.Te * linear_density(x) + 0 * y,
                "vx": linear_speed,
                "vy": 0.0,
                "vz": 0.0,
                "bx": 0.0,
                "by": lambda x, y: linear_by(x) + 0 * y,
                "bz": 0.3,
            }
        else:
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
    ph.MHDModel(**state, protons={"nbr_part_per_cell": 20, "init": {"seed": 2026}})
    ph.ElectronModel(closure="isothermal", Te=cu.Te)
    return ph.global_vars.sim


def advance(out, name, **kwargs):
    """saves per step and rank the domain values of the MHD state and of the hybrid B, and the
    ions per cell"""
    from pyphare.cpp import mpi_rank
    from pyphare.simulator.simulator import Simulator, startMPI
    from tests.simulator import coupled_utils as cu

    startMPI()
    sim = deck(name, **kwargs)
    simulator = Simulator(sim)
    simulator.initialize()

    def save(step):
        dw = simulator.data_wrangler()
        values = {}

        def put(key, field, shape):
            faces = [n + (c == "primal") for n, c in zip(shape, field.centering)]
            whole = values.setdefault(key, np.full(faces, np.nan))
            ranges = [field.amr_range(d, ghosts=0) for d in range(2)]
            g = field.ghosts
            whole[tuple(slice(r.start, r.stop) for r in ranges)] = field.data[
                g:-g, g:-g
            ]

        for level in range(dw.getNumberOfLevels()):
            shape = np.array(sim.cells) * 2**level
            mine = values[f"mine{level}"] = np.zeros(shape)
            is_mhd = level < sim.max_mhd_level
            patches = cu.mhd_state(dw, level) if is_mhd else cu.hybrid_B(dw, level)
            for patch in patches:
                for q, field in patch.items():
                    put(f"{q if is_mhd else 'B' + q}{level}", field, shape)
                field = next(iter(patch.values()))
                mine[
                    tuple(slice(l, u + 1) for l, u in zip(field.lower, field.upper))
                ] = 1
            if is_mhd:
                continue
            ions = np.zeros((*shape, 4))
            (kinds,) = dw.getPatchLevel(level).getParticles().values()
            for patch in kinds["domain"]:
                cell = tuple(np.asarray(patch.data.iCell).reshape(-1, 2).T)
                weight = np.asarray(patch.data.weight)
                v = np.asarray(patch.data.v).reshape(-1, 3)
                np.add.at(ions, cell, np.column_stack([weight, weight[:, None] * v]))
            values[f"ions{level}"] = ions
        np.savez(Path(out) / f"step{step}_rank{mpi_rank()}.npz", **values)

    save(0)
    for step in range(1, nbr_steps[name] + 1):
        simulator.advance()
        save(step)
    simulator.reset()


def dump_level2(out, name, creation_only=False, **kwargs):
    """level 2 written with its ghosts, at its creation and at each of its substeps in one step"""
    import pyphare.pharein as ph
    from pyphare.simulator.simulator import Simulator, startMPI

    startMPI()
    options = {"dir": out, "mode": "overwrite", "fine_dump_lvl_max": 2}
    deck(
        name,
        time_step=coarse_step,
        # 4 ghost nodes: those of order 1 are nodes of level 1 on its border, not refined from
        # level 0
        interp_order=2,
        diag_options={"format": "phareh5", "options": options},
        **kwargs,
    )
    sim = ph.global_vars.sim
    when = {"write_timestamps": [0.0, coarse_step]}
    for quantity in ("B", "E"):
        ph.ElectromagDiagnostics(quantity=quantity, **when)
    for quantity in ("charge_density", "charge_flux"):
        ph.FluidDiagnostics(quantity=quantity, **when)
    simulator = Simulator(sim)
    simulator.initialize()
    if not creation_only:
        simulator.advance()
    simulator.reset()


def run_with_faces(level1_box, level2_box, level3_box=None, body=None, **kwargs):
    """initializes and advances a run with these boxes between open faces"""
    from pyphare.core.box import Box
    from pyphare.simulator.simulator import Simulator
    from tests.simulator import test_coupled_faces as faces

    boxes = {"L0": [Box(*level1_box)], "L1": [Box(*level2_box)]}
    if level3_box is not None:
        boxes["L2"] = [Box(*level3_box)]
    if body is not None:
        kwargs["inner_boundary"] = faces.body_at(body)
    sim = faces.config(
        faces.open_faces,
        ppc=10,
        time_step=0.002,
        refinement_boxes=boxes,
        max_mhd_level=2,
        **kwargs,
    )
    Simulator(sim).run()


def run_tagged_next_to_a_face():
    """tags up to x = 15 on both levels, 3 cells of level 0 between level 1, made of tiles of 8
    cells, and the upper x face"""
    from pyphare.simulator.simulator import Simulator
    from tests.simulator import test_coupled_faces as faces

    def bz(x, y):
        inside = (x > 6) & (x < 15) & (y > 3) & (y < 9)
        return 0.3 + 0.2 * np.where(inside, np.sin(3.0 * x) * np.cos(2.0 * y), 0.0)

    sim = faces.config(
        faces.open_faces,
        ppc=5,
        time_step=0.002,
        time_step_nbr=2,
        bz=bz,
        refinement="tagging",
        regrid="always",
        cells=(35, 24),
        tagging={
            "method": "default",
            "quantities": {"Bz": {"threshold": 0.02, "finest_level": 2}},
        },
        interp_order=2,
        max_nbr_levels=4,
        max_mhd_level=2,
    )
    Simulator(sim).run()


def outcome(call, nbr_ranks=1):
    """return code and output of a call of this module in a process of its own"""
    result = subprocess.run(
        [
            *["mpirun", "--oversubscribe", "-n", str(nbr_ranks)],
            *[sys.executable, "-c", f"import {Path(__file__).stem} as t; t.{call}"],
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).parent,
    )
    return result.returncode, result.stdout + result.stderr


def text_of(name, kwargs):
    return ", ".join([repr(name), *(f"{k}={v!r}" for k, v in kwargs.items())])


def coarsened(cells):
    """the cells of the next coarser level that hold one of these"""
    return cells[::2, ::2] | cells[1::2, ::2] | cells[::2, 1::2] | cells[1::2, 1::2]


def grown(cells, width):
    """in a periodic box"""
    shifts = range(-width, width + 1)
    return np.any(
        [np.roll(cells, (i, j), (0, 1)) for i in shifts for j in shifts], axis=0
    )


class CoupledRecursionTest(unittest.TestCase):
    def steps_of(self, name, nbr_ranks=1, **kwargs):
        """per step, the values of the whole box"""
        with tempfile.TemporaryDirectory() as out:
            code, output = outcome(
                f"advance({out!r}, {text_of(name, kwargs)})", nbr_ranks
            )
            self.assertEqual(code, 0, output[-3000:])
            steps = []
            while files := list(Path(out).glob(f"step{len(steps)}_rank*.npz")):
                self.assertEqual(len(files), nbr_ranks)
                ranks = [dict(np.load(file)) for file in files]
                steps.append(
                    {
                        q: sum(rank[q] for rank in ranks)
                        if q.startswith(("mine", "ions"))
                        # a face may be that of two ranks
                        else np.fmax.reduce([rank[q] for rank in ranks if q in rank])
                        for q in set().union(*ranks)
                    }
                )
            return steps

    def assertFinite(self, steps, nbr_levels):
        for step in steps:
            for level in range(nbr_levels):
                mine = step[f"mine{level}"] == 1
                self.assertTrue(np.any(mine))
                for q in (q for q in step if q.endswith(str(level))):
                    inside = step[q][: mine.shape[0], : mine.shape[1]][mine]
                    self.assertTrue(np.all(np.isfinite(inside)), q)

    def assertSame(self, steps, others):
        self.assertEqual(len(steps), len(others))
        for step, other in zip(steps, others):
            self.assertEqual(set(step), set(other))
            for q in step:
                np.testing.assert_allclose(
                    other[q],
                    step[q],
                    rtol=0,
                    atol=1e-11 * max(1.0, np.nanmax(np.abs(step[q]))),
                    err_msg=q,
                )

    def assertLacksCells(self, coarse, fine):
        """`coarse` does not cover the 3 cells around `fine`, both cells of the coarse level"""
        self.assertTrue(np.any(grown(fine, 3) & ~coarse))

    def test_levels_with_close_borders(self):
        for name, nbr_levels in (("smooth", 3), ("two_hybrid_levels", 4)):
            steps = self.steps_of(name)
            self.assertEqual(len(steps), 3)
            for level in range(2, nbr_levels):
                self.assertLacksCells(
                    steps[0][f"mine{level - 1}"] == 1,
                    coarsened(steps[0][f"mine{level}"] == 1),
                )
            self.assertFinite(steps, nbr_levels)
            for nbr_ranks in (2, 4):
                with self.subTest(name, ranks=nbr_ranks):
                    self.assertSame(steps, self.steps_of(name, nbr_ranks))

    def test_a_level_made_up_to_the_old_border_of_the_coarser_one(self):
        steps = self.steps_of("moving")
        reached = [
            np.any(
                grown(coarsened(after["mine2"] == 1), 1)
                & ~(before["mine1"] == 1)
                & (after["mine1"] == 1)
            )
            for before, after in itertools.pairwise(steps)
        ]
        self.assertTrue(any(reached), "level 2 was never made at the border of level 1")
        self.assertFinite(steps, 3)
        for nbr_ranks in (2, 4):
            with self.subTest(ranks=nbr_ranks):
                self.assertSame(steps, self.steps_of("moving", nbr_ranks))

    def ghosts_of(self, name, **kwargs):
        """per time, per field of level 2: centering, values around the level, NaN elsewhere, and
        which are those of the level's own nodes; the first is that of the AMR index -margin"""
        import h5py

        files = {
            "EM_B": {"x": (1, 0), "y": (0, 1), "z": (0, 0)},
            "EM_E": {"x": (0, 1), "y": (1, 0), "z": (1, 1)},
            "ions_charge_density": {"": (1, 1)},
            "ions_charge_flux": dict.fromkeys("xyz", (1, 1)),
        }
        size = 4 * 32 * kwargs.get("finer", 1) + 1 + 2 * margin
        times = {}
        with tempfile.TemporaryDirectory() as out:
            code, output = outcome(f"dump_level2({out!r}, {text_of(name, kwargs)})")
            self.assertEqual(code, 0, output[-3000:])
            for file, components in files.items():
                with h5py.File(Path(out) / f"{file}.h5", "r") as h5:
                    for time, levels in h5["t"].items():
                        fields = times.setdefault(float(time), {})
                        for c, primal in components.items():
                            whole = np.full((size, size), np.nan)
                            own = np.zeros(whole.shape, bool)
                            for patch in levels["pl2"].values():
                                key = next(
                                    k for k in patch if not c or k.endswith(f"_{c}")
                                )
                                values = np.array(patch[key])
                                lower = np.array(patch.attrs["lower"]) + margin
                                nodes = (
                                    patch.attrs["upper"] + margin - lower + 1 + primal
                                )
                                ghosts = (np.array(values.shape) - nodes) // 2
                                first, last = lower - ghosts, lower + nodes + ghosts
                                inside = tuple(
                                    slice(*b) for b in zip(lower, lower + nodes)
                                )
                                around = tuple(slice(*b) for b in zip(first, last))
                                # the values of a patch on its own nodes prevail
                                kept = np.where(own, whole, np.nan)
                                whole[around] = values
                                whole = np.where(own, kept, whole)
                                own[inside] = True
                                g = tuple(slice(n, -n) for n in ghosts)
                                whole[inside] = values[g]
                            fields[file, c] = (primal, whole, own)
        return times

    def compared(self, name, **kwargs):
        """per time (the creation, or the first substep of level 1), per field: centering, the
        values around level 2 in a run where level 1 is wide, those where it is not, which are
        level ghosts"""
        wide, close = (self.ghosts_of(name, wide=w, **kwargs) for w in (True, False))
        self.assertEqual(set(wide), set(close))
        early = [t for t in sorted(wide) if t < 0.26 * coarse_step]
        self.assertEqual(len(early), 1 if kwargs.get("creation_only") else 5)
        return {
            t: {
                key: (primal, values, close[t][key][1], np.isfinite(values) & ~own)
                for key, (primal, values, own) in wide[t].items()
            }
            for t in early
        }

    def test_the_ghosts_of_a_uniform_state(self):
        velocity, B = np.array([0.4, -0.3, 0.2]), np.array([0.5, 0.4, 0.7])
        expected = {
            "EM_E": -np.cross(velocity, B),
            "ions_charge_density": [1.2],
            "ions_charge_flux": 1.2 * velocity,
            "EM_B": B,
        }
        for time, fields in self.compared("uniform").items():
            for (file, c), (_, wide, close, ghost) in fields.items():
                eps = 1e-12 if close.dtype == np.float64 else 1e-6
                with self.subTest(time=time, field=file + c):
                    np.testing.assert_allclose(close, wide, rtol=0, atol=eps)
                    if file == "EM_B" and time > 0:
                        # in the first cells around the level it depends on the B of its border,
                        # which has the noise of the ions
                        continue
                    value = expected[file]["xyz".index(c) if c else 0]
                    np.testing.assert_allclose(close[ghost], value, rtol=0, atol=eps)

    def test_the_ghosts_of_a_new_level(self):
        largest = {}
        for finer in (1, 2):
            fields = self.compared("smooth", finer=finer, creation_only=True)[0.0]
            for (file, c), (primal, wide, close, ghost) in fields.items():
                # the cells of level 1 on either side of the one that holds or touches the node
                covered = np.ones(wide.shape, bool)
                for d in range(2):
                    index = np.arange(wide.shape[d]) - margin
                    low = (index - primal[d]) // 2 - 1
                    high = index // 2 + 1
                    inside = (low >= 12 * finer) & (high < 52 * finer)
                    covered &= np.expand_dims(inside, 1 - d)
                self.assertTrue(np.any(ghost & covered))
                self.assertTrue(np.any(ghost & ~covered))
                difference = np.abs(close - wide)
                eps = 1e-12 if close.dtype == np.float64 else 1e-6
                with self.subTest(finer=finer, field=file + c):
                    self.assertLess(np.max(difference[ghost & covered]), eps)
                largest.setdefault(file + c, []).append(
                    np.max(difference[ghost & ~covered])
                )
        for field, (coarse, fine) in largest.items():
            print(f"{field}: {coarse:.2e} {fine:.2e}")
            with self.subTest(field=field):
                self.assertLess(fine, max(coarse / 3.5, 1e-6))
        # level 0 was read
        self.assertGreater(largest["EM_Ey"][0], 1e-5)

    def test_the_ghosts_inside_a_step_of_level_0(self):
        for time, fields in self.compared("linear").items():
            for (file, c), (primal, _, close, ghost) in fields.items():
                index = np.arange(close.shape[0]) - margin
                x = (index + 0.5 * (1 - primal[0])) * 0.125
                # away from the middle of the box, where the slope changes
                away = ghost & (np.abs(x - 8.0) > 2.0)[:, None]
                if file == "EM_B":
                    # the faces of level 1: the others depend on the B of the border of level 2,
                    # which has the noise of the ions
                    away &= index % 2 == 0
                density = linear_density(x - linear_speed * time)
                By = linear_by(x - linear_speed * time)
                expected = {
                    "ions_charge_density": density,
                    "ions_charge_fluxx": linear_speed * density,
                    "EM_By": By,
                    "EM_Ez": -linear_speed * By,
                }.get(file + c)
                if expected is None:
                    continue
                error = np.max(np.abs(close - expected[:, None])[away])
                # over a step of level 0
                change = np.max(np.abs(np.gradient(expected, x)[away.any(axis=1)]))
                change *= linear_speed * coarse_step
                print(f"t {time} {file}{c}: error {error:.2e}, change {change:.2e}")
                with self.subTest(time=time, field=file + c):
                    self.assertLess(error, 0.01 * change)

    def assertRuns(self, call):
        code, output = outcome(call)
        self.assertEqual(code, 0, output[-3000:])

    def assertRefused(self, call, message):
        code, output = outcome(call)
        self.assertNotEqual(code, 0, output[-3000:])
        self.assertRegex(output, message)

    def test_cells_of_level_0_beyond_a_face_are_not_read(self):
        # level 1 is cells 6..57 along x: with this order and two hybrid levels, 4 cells are read
        # around level 2, and 2 more of level 0
        boxes = "((3, 3), (28, 20)), (({0}, 9), (50, 36)), (({1}, 20), (90, 60))"
        options = "interp_order=2, nesting_buffer=1"
        self.assertRuns(f"run_with_faces({boxes.format(9, 19)}, {options})")
        self.assertRefused(
            f"run_with_faces({boxes.format(7, 15)}, {options})",
            "too close to the border of level 1 near the xlower face.*cells of level 0",
        )

    def test_cells_of_level_0_in_a_body_are_not_read(self):
        # level 1 ends at x = 8, level 2 at 7.75; its ghosts read level 1 to 8.5, level 0 to 9. The
        # radius of the body is 2
        boxes = "((4, 8), (15, 15)), ((9, 17), (30, 30))"
        self.assertRuns(f"run_with_faces({boxes}, body=11.1)")
        self.assertRefused(
            f"run_with_faces({boxes}, body=10.9)",
            "too close to the border of level 1 near the inner boundary planet.*into the body",
        )

    def test_tags_do_not_make_a_level_that_reads_beyond_a_face(self):
        self.assertRuns("run_tagged_next_to_a_face()")


if __name__ == "__main__":
    unittest.main()

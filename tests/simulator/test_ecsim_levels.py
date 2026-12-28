#!/usr/bin/env python3
"""
FullyKineticModel with ECsim on several levels, advanced together with one time step. Two levels,
with an L shaped region and two boxes touching at a corner in 2D, and three levels.

In vacuum, light waves given by E and B at t = 0. At t = 0 and at the end, read with pharesee:

- the coarse B on refined cells is the mean of the fine one, and div B = 0 on all levels;
- all the copies a sample has on different patches are bitwise equal, all the ghosts have a value;
- a uniform B stays alone, at the corners of the refined region too.

With a plasma, at rest or flowing:

- at t = 0 the particles have the positions, velocities and charges of a run without refinement;
- each is on one level, the finest where it is; their number and their charge do not change;
- total energy is constant to the tolerance of the solve;
- density, flux and momentum tensor have a value on all the nodes, also on the coarse ones where a
  finer level has the particles, and give their density and temperature; inside the finest level the
  density is the sum over the particles;
- next to a plasma 100 times denser, where the shift would move electrons by more than a cell, too.

Any number of ranks for any shape, and the orbits of particles that change level:
tests/amr/fk_composite. Units: c = 1. Command line: dimension (1 if omitted).
"""

import itertools
import json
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

    def energy(self):
        """in cells of level 0. A sample stands for its share of the cells around it that are not
        refined; on the border of a level, E gives its share to the coarse samples it is computed
        from, and the normal B stands for half a coarse cell outside"""
        nbr_levels = 1 + max(ilvl for _, ilvl in self.samples)
        # by level, in half cells
        centers = [set(self.samples["Bz", ilvl]) for ilvl in range(nbr_levels)]
        total = 0.0
        given = {}  # E: [component, level, sample] = volume from the finer level
        for ilvl in reversed(range(nbr_levels)):
            size = 2 * cells * 2**ilvl
            volume = 0.5 ** (ndim * ilvl)
            finer = centers[ilvl + 1] if ilvl + 1 < nbr_levels else ()
            for c in "xyz":
                for sample in self.samples["B" + c, ilvl]:
                    around = self._around(sample, size)
                    if any(self._child(cell) in finer for cell in around):
                        continue
                    shares = [
                        volume / len(around) if cell in centers[ilvl] else volume
                        for cell in around
                    ]
                    value = self.samples["B" + c, ilvl][sample][0]
                    total += 0.5 * sum(shares) * value**2
                for sample, copies in self.samples["E" + c, ilvl].items():
                    around = self._around(sample, size)
                    share = given.pop((c, ilvl, sample), 0.0)
                    for cell in around:
                        if cell in centers[ilvl] and self._child(cell) not in finer:
                            share += volume / len(around)
                    if all(cell in centers[ilvl] for cell in around):
                        total += 0.5 * share * copies[0] ** 2
                        continue
                    for coarse, weight in self._coarse_of(sample, size // 2):
                        key = (c, ilvl - 1, coarse)
                        given[key] = given.get(key, 0.0) + weight * share
        assert not given
        return total

    @staticmethod
    def _around(sample, size):
        """centers of the cells that touch a sample"""
        sides = [[i] if i % 2 else [(i - 1) % size, (i + 1) % size] for i in sample]
        return list(itertools.product(*sides))

    @staticmethod
    def _child(center):
        """center of the first fine cell in a cell"""
        return tuple(2 * i - 1 for i in center)

    @staticmethod
    def _coarse_of(sample, size):
        """coarse samples, and their weights, a sample of E on the border is computed from"""
        choices = []
        for i in sample:
            if i % 2:  # along the component
                choices.append([(2 * (i // 4) + 1, 1.0)])
            elif i % 4 == 0:
                choices.append([(i // 2, 1.0)])
            else:
                choices.append([(i // 2 - 1, 0.5), ((i // 2 + 1) % size, 0.5)])
        for choice in itertools.product(*choices):
            yield tuple(i for i, _ in choice), np.prod([w for _, w in choice])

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


v_te = 0.02
mass = {"protons": 25.0, "electrons": 1.0}
charge = {"protons": 1, "electrons": -1}
ppc = {1: 100, 2: 16}[ndim]


def slab(*xyz):
    """100 times denser on one side of planes that cross the refined region"""
    x = xyz[0] / dl
    return np.where((x > 4) & (x < 18), 1.0, 0.01)


# electrons cross a large part of a cell per step, few of them: a lot of charge noise in the slab
noisy = {"density": slab, "v_te": 0.08, "ppc": {1: 4, 2: 4}[ndim], "steps": 40}


def last_report():
    """printed by ECsim on rank 0, PHARE sends it to a file"""
    with open(".log/0.out") as log:
        lines = [line for line in log if line.startswith("ECSIM ")]
    return json.loads(lines[-1].removeprefix("ECSIM "))


def run_plasma(
    name,
    boxes,
    flow,
    light=2,
    steps=nbr_steps,
    density=uniform(1.0),
    v_te=v_te,
    ppc=ppc,
    filter_bridge=0,
):
    """flow: bulk velocity along B over v_te"""
    ph.global_vars.sim = None
    nbr_levels = len(boxes) + 1
    time_step = light * dl / 2 ** (nbr_levels - 1)
    levels = {"refinement_boxes": boxes, "nesting_buffer": 4} if boxes else {}
    ph.Simulation(
        time_step=time_step,
        time_step_nbr=steps,
        cells=[cells] * ndim,
        dl=[dl] * ndim,
        interp_order=1,
        model_options=["FullyKineticModel"],
        c_over_va=1.0,
        ecsim={
            "tolerance": 1e-12,
            "report_every": steps,
            "filter_bridge": filter_bridge,
        },
        smallest_patch_size=8,
        largest_patch_size=16,
        diag_options={
            "format": "phareh5",
            "options": {"dir": f"{diag_dir}/{name}", "mode": "overwrite"},
        },
        strict=True,
        **levels,
    )
    direction = np.array([0.6, 0.5, 0.3]) / np.sqrt(0.7)
    b = dict(zip(["bx", "by", "bz"], map(uniform, 0.028 * direction)))
    bulk = {f"vbulk{k}": uniform(flow * v_te * d) for k, d in zip("xyz", direction)}

    def species(pop, seed):
        return {
            "charge": charge[pop],
            "mass": mass[pop],
            "density": density,
            "nbr_part_per_cell": ppc,
            "init": {"seed": seed, "position_seed": 1},
            **bulk,
            **{f"vth{k}": uniform(v_te / np.sqrt(mass[pop])) for k in "xyz"},
        }

    ph.MaxwellianFluidModel(
        **b, protons=species("protons", 2), electrons=species("electrons", 3)
    )
    times = [0.0, steps * time_step]
    for quantity in "EB":
        ph.ElectromagDiagnostics(quantity=quantity, write_timestamps=times)
    for pop in mass:
        ph.ParticleDiagnostics(
            quantity="domain", write_timestamps=times, population_name=pop
        )
        for quantity in ("density", "flux", "momentum_tensor"):
            ph.FluidDiagnostics(
                quantity=quantity, write_timestamps=times, population_name=pop
            )
    Simulator(ph.global_vars.sim).run().reset()
    if cpp.mpi_rank() != 0:
        return None
    return [Plasma(name, time, nbr_levels, boxes) for time in times]


class Plasma:
    def __init__(self, name, time, nbr_levels, boxes):
        self.name, self.time, self.nbr_levels, self.boxes = (
            name,
            time,
            nbr_levels,
            boxes,
        )
        self.particles = {pop: self._particles(pop) for pop in mass}

    def _levels(self, file):
        path = f"{diag_dir}/{self.name}/{file}.h5"
        hierarchy = hierarchy_from(h5_filename=path, times=f"{self.time:.10f}")
        return hierarchy.levels(self.time)

    def _particles(self, pop):
        """position in cells of level 0, velocity, charge in these cells, level, in an order that
        does not depend on the patches"""
        rows = []
        for ilvl, level in self._levels(f"ions_pop_{pop}_domain").items():
            for patch in level.patches:
                if f"{pop}_domain" not in patch.patch_datas:
                    continue  # no particle there
                p = patch.patch_datas[f"{pop}_domain"].dataset
                x = (p.iCells.reshape(-1, ndim) + p.deltas.reshape(-1, ndim)) / 2**ilvl
                w = p.weights.reshape(-1, 1) / 2 ** (ndim * ilvl)
                box = patch.box
                assert np.all(
                    (x * 2**ilvl >= box.lower) & (x * 2**ilvl < box.upper + 1)
                )
                rows.append(
                    np.hstack([x, p.v.reshape(-1, 3), w, np.full(w.shape, ilvl)])
                )
        rows = np.vstack(rows)
        return rows[np.lexsort(rows[:, :ndim].T)]

    def finest_level_at(self, x):
        finest = np.zeros(len(x))
        for ilvl, boxes in enumerate(self.boxes.values()):
            for lower, upper in boxes.values():
                cell = x * 2**ilvl
                inside = (cell >= np.array(lower)) & (cell < np.array(upper) + 1)
                finest[np.all(inside, axis=1)] = ilvl + 1
        return finest

    def moments(self, pop):
        """{level: {density, vx, .., Mxx, ..: values on the nodes of the level}}"""
        files = [
            (q, f"ions_pop_{pop}_{q}") for q in ("density", "flux", "momentum_tensor")
        ]
        levels = {}
        for _, file in files:
            for ilvl, level in self._levels(file).items():
                size = cells * 2**ilvl
                for patch in level.patches:
                    for name, pdata in patch.patch_datas.items():
                        data = pdata.dataset[:]
                        assert np.all(np.isfinite(data)), (name, ilvl)
                        nodes = levels.setdefault(ilvl, {}).setdefault(
                            name, np.full([size] * ndim, np.nan)
                        )
                        ghosts = pdata.ghosts_nbr
                        inner = tuple(
                            slice(g, n - g) for g, n in zip(ghosts, data.shape)
                        )
                        index = [
                            np.arange(lower, upper + 2) % size
                            for lower, upper in zip(patch.box.lower, patch.box.upper)
                        ]
                        nodes[np.ix_(*index)] = data[inner]
        return levels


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

    def test_plasma(self):
        alone = {
            flow: run_plasma(f"alone_{flow}", {}, flow, steps=1) for flow in [0, 1]
        }
        for region, flow, bridge in itertools.product(regions, alone, [0, 2]):
            with self.subTest(region=region, flow=flow, filter_bridge=bridge):
                boxes = regions[region]
                name = f"plasma_{region}_{flow}_{bridge}"
                refined = run_plasma(name, boxes, flow, filter_bridge=bridge)
                if refined is None:
                    continue
                self._check_loading(refined[0], alone[flow][0], len(boxes))
                self._check_particles(refined)
                self._check_energy(name, refined)
                for plasma in refined:
                    self._check_moments(plasma)
                    self._check_finest_density(plasma)

    def test_few_electrons_next_to_a_dense_plasma(self):
        for region, boxes in {"alone": {}, **regions}.items():
            with self.subTest(region=region):
                name = f"slab_{region}"
                dumps = run_plasma(name, boxes, 0, **noisy)
                if dumps is None:
                    continue
                self.assertGreater(last_report()["limited_shifts"], 0)
                self._check_energy(name, dumps)
                if boxes:
                    self._check_particles(dumps, noisy["ppc"])

    def _check_loading(self, refined, alone, finer_levels):
        """x is half a step ahead, of steps that differ"""
        step = {True: 2 * dl / 2**finer_levels, False: 2 * dl}
        for pop in mass:
            found = []
            for plasma, is_refined in ((refined, True), (alone, False)):
                p = plasma.particles[pop]
                x = p[:, :ndim] - 0.5 * step[is_refined] * p[:, ndim : 2 * ndim] / dl
                order = np.lexsort(p[:, ndim : ndim + 3].T)
                found.append((x[order] % cells, p[order, ndim:-1]))
            np.testing.assert_array_equal(found[0][1], found[1][1])
            away = np.abs(found[0][0] - found[1][0])
            self.assertLess(np.minimum(away, cells - away).max(), 1e-12)

    def _check_particles(self, dumps, ppc=ppc):
        for pop in mass:
            first, last = [plasma.particles[pop] for plasma in dumps]
            for plasma, p in zip(dumps, (first, last)):
                x, level = p[:, :ndim], p[:, -1]
                np.testing.assert_array_equal(level, plasma.finest_level_at(x))
                self.assertGreater(np.sum(level > 0), 0)
            self.assertEqual(len(first), ppc * cells**ndim)
            np.testing.assert_array_equal(np.sort(first[:, -2]), np.sort(last[:, -2]))

    def _check_energy(self, name, dumps):
        energies = []
        for plasma in dumps:
            kinetic = sum(
                0.5 * m * (p[:, -2] * (p[:, ndim : ndim + 3] ** 2).sum(axis=1)).sum()
                for (pop, m), p in zip(mass.items(), plasma.particles.values())
            )
            fields = Fields(name, plasma.time, plasma.nbr_levels)
            energies.append((fields.energy(), kinetic))
        drift = (sum(energies[1]) - sum(energies[0])) / energies[0][1]
        print(f"{ndim}D {name}: energy drift {drift:.1e}")
        self.assertLess(abs(drift), 1e-11)

    def _check_finest_density(self, plasma):
        """against a sum over the particles, 4 cells inside the finest level: none from the coarser
        one there"""
        finest = plasma.nbr_levels - 1
        size = cells * 2**finest
        time_step = 2 * dl / 2**finest
        boxes = list(plasma.boxes.values())[-1].values()
        for pop in mass:
            p = plasma.particles[pop]
            p = p[p[:, -1] == finest]
            x = p[:, :ndim] * 2**finest
            x -= 0.5 * time_step * p[:, ndim : 2 * ndim] / (dl / 2**finest)
            cell = np.floor(x).astype(int)
            expected = np.zeros([size] * ndim)
            for corner in itertools.product([0, 1], repeat=ndim):
                shape = np.where(np.array(corner) == 1, x - cell, 1 - (x - cell))
                weight = p[:, -2] * 2 ** (ndim * finest) * shape.prod(axis=1)
                np.add.at(expected, tuple(((cell + corner) % size).T), weight)
            moments = plasma.moments(pop)[finest]
            density = next(v for name, v in moments.items() if name.endswith("rho"))
            for lower, upper in boxes:
                inside = tuple(
                    slice(2 * lo + 4, 2 * (up + 1) - 3) for lo, up in zip(lower, upper)
                )
                difference = np.abs(density[inside] - expected[inside])
                self.assertGreater(difference.size, 0)
                self.assertLess(difference.max(), 1e-12)

    def _check_moments(self, plasma):
        for pop, m in mass.items():
            velocity = plasma.particles[pop][:, ndim : ndim + 3]
            expected = m * velocity.var(axis=0).mean()
            for ilvl, moments in plasma.moments(pop).items():
                # on level 0, also where a finer level has the particles
                known = np.isfinite(next(iter(moments.values())))
                values = {
                    name.removeprefix(f"{pop}_").lower(): v[known]
                    for name, v in moments.items()
                }
                n = values["rho"]
                if (
                    ilvl == 0
                ):  # the finest cells have one particle on average: some are empty
                    self.assertGreater(n.min(), 0.1)
                self.assertLess(abs(n.mean() - 1), 0.1)
                temperature = np.mean(
                    [
                        values[f"m{k}{k}"].mean() / n.mean()
                        - m * (values[f"f{k}"].mean() / n.mean()) ** 2
                        for k in "xyz"
                    ]
                )
                self.assertLess(abs(temperature / expected - 1), 0.15, (pop, ilvl))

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

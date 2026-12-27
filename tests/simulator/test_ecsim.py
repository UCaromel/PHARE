#!/usr/bin/env python3
"""
FullyKineticModel with the energy conserving solver (Simulation(ecsim=...)), one level, periodic,
plasma at rest and flowing through the grid, c dt / dx = 0.5, 2 and 4:

- total energy is constant to the tolerance of the solve, and does not depend on the tolerance of
  the first of the two solves;
- with any filter, the run does not change (bitwise on one rank) when the ghosts beyond those the
  scheme claims to read hold NaN;
- one patch and several patches agree to the tolerance of the solve;
- all the copies a node has on different patches are bitwise equal;
- the solve over all levels (composite=True), here with a single one, gives the same as the solve on
  one level.

Units of electrons: c = omega_pe = m_e = 1. Command line: dimension (1 if omitted), then optionally
the name of a filter: the only test is then that the run fails if one more layer of ghosts holds
NaN. It needs its own process, where no simulation can run after an error.
"""

import itertools
import sys
import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.pharesee.hierarchy import hierarchy_from
from pyphare.simulator import simulator as phare_simulator
from pyphare.simulator.simulator import Simulator
from tests.simulator import SimulatorTest, parse_cli_args

ph.NO_GUI()

cli = parse_cli_args()
ndim = int(cli[0]) if cli else 1
failing_filter = cli[1] if len(cli) > 1 else None

cells = 32
tiled = 8  # 4 patches in 1D, 16 in 2D
ppc = {1: 64, 2: 6}[ndim]
dl = 0.25
v_te = 0.02  # dx = 12.5 Debye lengths, the fastest electrons cross half a cell at c dt / dx = 4
mass = {"protons": 25.0, "electrons": 1.0}
charge = {"protons": 1, "electrons": -1}
nbr_steps = 5
diag_dir = f"phare_outputs/ecsim_{ndim}d"


def uniform(value):
    return lambda *xyz: value + 0.0 * xyz[0]


def run(name, light, flow, patch, **ecsim):
    """light = c dt / dx, flow = bulk velocity along B over v_te"""
    ph.global_vars.sim = None
    time_step = light * dl
    ph.Simulation(
        time_step=time_step,
        time_step_nbr=nbr_steps,
        cells=[cells] * ndim,
        dl=[dl] * ndim,
        interp_order=1,
        model_options=["FullyKineticModel"],
        c_over_va=1.0,
        ecsim=ecsim,
        smallest_patch_size=8,
        largest_patch_size=patch,
        diag_options={
            "format": "phareh5",
            "options": {"dir": f"{diag_dir}/{name}", "mode": "overwrite"},
        },
        strict=True,
    )
    # the flow is along B: no motional electric field, zero at t = 0
    direction = np.array([0.6, 0.5, 0.3]) / np.sqrt(0.7)
    b = dict(zip(["bx", "by", "bz"], map(uniform, 0.028 * direction)))
    bulk = {f"vbulk{k}": uniform(flow * v_te * d) for k, d in zip("xyz", direction)}

    def species(pop, seed):
        vth = v_te / np.sqrt(mass[pop])
        return {
            "charge": charge[pop],
            "mass": mass[pop],
            "density": uniform(1.0),
            "nbr_part_per_cell": ppc,
            "init": {"seed": seed, "position_seed": 1},
            **bulk,
            **{f"vth{k}": uniform(vth) for k in "xyz"},
        }

    ph.MaxwellianFluidModel(
        **b, protons=species("protons", 2), electrons=species("electrons", 3)
    )
    times = [0.0, nbr_steps * time_step]
    for quantity in "EB":
        ph.ElectromagDiagnostics(quantity=quantity, write_timestamps=times)
    for pop in mass:
        ph.ParticleDiagnostics(
            quantity="domain", write_timestamps=times, population_name=pop
        )
    Simulator(ph.global_vars.sim).run().reset()
    return Result(name, times)


class Result:
    """read on rank 0 only"""

    def __init__(self, name, times):
        self.name, self.times = name, times
        self.copies, self.energies = {}, []
        if cpp.mpi_rank() == 0:
            self.energies = [self.energy(t) for t in times]

    def read(self, file, time):
        path = f"{diag_dir}/{self.name}/{file}.h5"
        return hierarchy_from(h5_filename=path, times=f"{time:.10f}").level(0, time)

    def nodes(self, name, time):
        """{node in half cells, periodic: values, one per patch holding it}"""
        copies = {}
        for patch in self.read(f"EM_{name[0]}", time).patches:
            pdata = patch.patch_datas[name]
            axes = [getattr(pdata, axis) for axis in "xyz"[:ndim]]
            lower = np.asarray(patch.box.lower) * dl
            upper = (np.asarray(patch.box.upper) + 1) * dl
            data = pdata.dataset[:]
            for index in itertools.product(*[range(len(axis)) for axis in axes]):
                x = np.array([axis[i] for axis, i in zip(axes, index)])
                if np.all(x > lower - 1e-6) and np.all(x < upper + 1e-6):
                    key = tuple(round(2 * p / dl) % (2 * cells) for p in x)
                    copies.setdefault(key, []).append(data[index])
        return copies

    def field(self, name):
        copies = self.nodes(name, self.times[-1])
        return np.array([copies[key][0] for key in sorted(copies)])

    def energy(self, time):
        """electric, magnetic, kinetic, c = 1"""
        fields = [
            0.5
            * sum(v[0] ** 2 for c in "xyz" for v in self.nodes(q + c, time).values())
            for q in "EB"
        ]
        kinetic = 0.0
        for pop, m in mass.items():
            for patch in self.read(f"ions_pop_{pop}_domain", time).patches:
                particles = patch.patch_datas[f"{pop}_domain"].dataset
                v2 = (particles.v.reshape(-1, 3) ** 2).sum(axis=1)
                kinetic += 0.5 * m * (particles.weights.ravel() * v2).sum()
        return np.array([*fields, kinetic])

    def energy_drift(self):
        """over the initial kinetic energy"""
        return (self.energies[-1].sum() - self.energies[0].sum()) / self.energies[0][2]


fields = [q + c for q in "EB" for c in "xyz"]


@unittest.skipIf(failing_filter is not None, "the run that must fail is alone")
class EcsimTest(SimulatorTest):
    def tearDown(self):
        super().tearDown()
        ph.global_vars.sim = None

    def test_energy_and_patches(self):
        for light, flow in itertools.product([0.5, 2, 4], [0, 1]):
            with self.subTest(light=light, flow=flow):
                self._energy_and_patches(light, flow, "two_pass")
        for filter_ in ("binomial", "none"):
            with self.subTest(filter=filter_):
                self._energy_and_patches(2, 1, filter_)

    def _energy_and_patches(self, light, flow, filter_):
        case = f"{light}_{flow}_{filter_}"
        options = {"tolerance": 1e-12, "filter": filter_}
        one = run(f"one_{case}", light, flow, cells, **options)
        many = run(f"many_{case}", light, flow, tiled, **options)
        composite = run(
            f"composite_{case}", light, flow, tiled, composite=True, **options
        )
        if cpp.mpi_rank() != 0:
            return

        for result in one, many, composite:
            drift = result.energy_drift()
            print(f"{ndim}D {case}: energy drift {drift:.1e}")
            self.assertLess(abs(drift), 1e-11)

        for result in many, composite:
            shared = 0
            for name in fields:
                copies = [
                    v
                    for v in result.nodes(name, result.times[-1]).values()
                    if len(v) > 1
                ]
                shared += len(copies)
                for values in copies:
                    self.assertTrue(all(v == values[0] for v in values), name)
            self.assertGreater(shared, 0)

        for other, (q, a) in itertools.product(
            (one, composite),
            [(q, np.array([many.field(q + c) for c in "xyz"])) for q in "EB"],
        ):
            b = np.array([other.field(q + c) for c in "xyz"])
            difference = np.abs(a - b).max() / np.abs(a).max()
            print(f"  {q}: |{other.name} - many| / max = {difference:.1e}")
            self.assertLess(difference, 1e-9)

    def test_only_the_claimed_ghosts_are_read(self):
        for filter_ in ("two_pass", "binomial", "none"):
            with self.subTest(filter=filter_):
                self._only_the_claimed_ghosts_are_read(filter_)

    def _only_the_claimed_ghosts_are_read(self, filter_):
        options = {"tolerance": 1e-11, "shift_passes": 2, "filter": filter_}
        clean = run("clean", 2, 1, tiled, **options)
        poisoned = run("poisoned", 2, 1, tiled, poison_ghosts=0, **options)
        if cpp.mpi_rank() != 0:
            return
        for name in fields:
            a, b = clean.field(name), poisoned.field(name)
            self.assertTrue(np.all(np.isfinite(a)), name)
            if cpp.mpi_size() == 1:
                np.testing.assert_array_equal(a, b, name)
            else:
                # particles come from other ranks in an order that changes from run to run, and
                # so does the round-off of the deposits
                self.assertLess(np.abs(a - b).max() / np.abs(a).max(), 1e-10, name)

    def test_energy_depends_on_the_second_solve_only(self):
        def drift(first, second):
            result = run("loose", 2, 1, tiled, first_tolerance=first, tolerance=second)
            if cpp.mpi_rank() != 0:
                return None
            drift = abs(result.energy_drift())
            print(f"{ndim}D tolerances {first}, {second}: energy drift {drift:.1e}")
            return drift

        loose_first, loose_second = drift(1e-1, 1e-12), drift(1e-12, 1e-1)
        if cpp.mpi_rank() == 0:
            self.assertLess(loose_first, 1e-11)
            self.assertGreater(loose_second, 1e-9)


@unittest.skipIf(failing_filter is None, "needs the name of a filter")
class EcsimGhostClaimTest(SimulatorTest):
    def test_one_layer_less_is_not_enough(self):
        name = f"too_few_ghosts_{failing_filter}"
        phare_simulator.exit_on_exception = False
        with self.assertRaisesRegex(Exception, "not finite"):
            run(name, 2, 1, tiled, filter=failing_filter, poison_ghosts=1)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])

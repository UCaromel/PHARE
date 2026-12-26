import argparse
import os
import sys

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.pharesee.hierarchy import hierarchy_from
from pyphare.simulator.simulator import Simulator, startMPI
from tests.simulator import SimulatorTest

ph.NO_GUI()


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-field", action="store_true")
    parser.add_argument("--levels", type=int, default=1)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--under-resolved", action="store_true")
    parser.add_argument("--wenoz", action="store_true")
    parser.add_argument("--fixed-density", action="store_true")
    parser.add_argument("--field-aligned", action="store_true")
    parser.add_argument("--antisymmetric-e", action="store_true")
    parser.add_argument("--flux-tube", action="store_true")
    parser.add_argument("--zero-normal", action="store_true")
    parser.add_argument("--poison-guard", action="store_true")
    parser.add_argument("--decomposition-largest", type=int, default=None)
    parser.add_argument("--compare-decomposition", action="store_true")
    parser.add_argument(
        "--integrator",
        choices=("Euler", "TVDRK2", "TVDRK3", "SSPRK4_5"),
        default="TVDRK2",
    )
    parser.add_argument("--rotating-field", action="store_true")
    parser.add_argument(
        "--refinement-limiter", choices=("none", "mc_gate"), default="none"
    )
    args, _ = parser.parse_known_args(argv)
    args.external_field = args.external_field or args.levels > 1 or args.field_aligned
    return args


ARGS = parse_args(sys.argv[1:])
if ARGS.poison_guard:
    os.environ["PHARE_IB_POISON_GUARD"] = "1"

cells = (64, 64)
dl = (0.15625, 0.15625)
domain_size = (cells[0] * dl[0], cells[1] * dl[1])
center = (domain_size[0] / 2, domain_size[1] / 2)
radius = 3.0 * dl[0] if ARGS.under_resolved else 1.0

body_density = 1.5
body_pressure = 0.8
safe_density = 2.0
safe_pressure = 0.5

time_step = 1e-3
OMEGA = 10.0
time_step_nbr = 50
final_time = time_step * time_step_nbr
restart_time = time_step * (time_step_nbr // 2)

variant = "_".join(
    name
    for name, on in (
        ("dipole", ARGS.external_field and not ARGS.rotating_field),
        (f"L{ARGS.levels}", ARGS.levels > 1),
        ("restart", ARGS.restart),
        ("under_resolved", ARGS.under_resolved),
        ("wenoz", ARGS.wenoz),
        ("fixed_density", ARGS.fixed_density),
        ("field_aligned", ARGS.field_aligned),
        ("antisymmetric_e", ARGS.antisymmetric_e),
        ("flux_tube", ARGS.flux_tube),
        ("zero_normal", ARGS.zero_normal),
        ("poison_guard", ARGS.poison_guard),
        ("decomposition", ARGS.compare_decomposition),
        ("rotating", ARGS.rotating_field),
        (ARGS.integrator.lower(), ARGS.integrator != "TVDRK2"),
        (ARGS.refinement_limiter, ARGS.refinement_limiter != "none"),
    )
    if on
)
diag_dir = "phare_outputs/mhd_inner_boundary_sphere_periodic" + (
    f"_{variant}" if variant else ""
)
restart_dir = diag_dir + "_checkpoints"
continuous_dir = diag_dir + "_continuous"


def inner_boundary():
    ib = {
        "name": "sphere",
        "shape": "sphere",
        "center": center,
        "radius": radius,
        "condition_type": "fixed-state",
        "density": body_density,
        "pressure": body_pressure,
        "inactive_safe_state": {
            "density": safe_density,
            "pressure": safe_pressure,
        },
    }
    if ARGS.fixed_density:
        ib["condition_type"] = "fixed-density"
        del ib["pressure"]
    if ARGS.field_aligned:
        ib["condition_type"] = "field-aligned"
    if ARGS.antisymmetric_e:
        ib["electric_field"] = "antisymmetric"
    if ARGS.flux_tube:
        ib["parallel_velocity"] = "flux-tube"
    if ARGS.zero_normal:
        ib["parallel_velocity"] = "zero-normal"
    return ib


def config(restart=None, out_dir=None, largest_patch_size=None):
    kwargs = {}
    if largest_patch_size is not None:
        kwargs["largest_patch_size"] = largest_patch_size
    if ARGS.levels > 1:
        # the tag looks at B1, small here: boxes, around the body
        assert ARGS.levels == 2
        kwargs["refinement_boxes"] = {"L0": {"B0": [(20, 20), (43, 43)]}}
    else:
        kwargs["refinement"] = "tagging"
        kwargs["max_nbr_levels"] = 1
    if restart is not None:
        kwargs["restart_options"] = restart
    if ARGS.refinement_limiter != "none":
        kwargs["refinement_limiter"] = ARGS.refinement_limiter

    reconstruction, limiter, hall = (
        ("WENOZ", "None", True)
        if ARGS.under_resolved or ARGS.wenoz
        else ("Linear", "VanLeer", False)
    )

    sim = ph.Simulation(
        smallest_patch_size=8,
        time_step=time_step,
        final_time=final_time,
        cells=cells,
        dl=dl,
        max_mhd_level=ARGS.levels,
        hyper_resistivity=0.0,
        resistivity=0.0,
        diag_options={
            "format": "phareh5",
            "options": {"dir": out_dir or diag_dir, "mode": "overwrite"},
        },
        strict=True,
        eta=0.0,
        nu=0.0,
        gamma=5.0 / 3.0,
        reconstruction=reconstruction,
        limiter=limiter,
        riemann="Rusanov",
        mhd_timestepper=ARGS.integrator,
        hall=hall,
        model_options=["MHDModel"],
        inner_boundary=inner_boundary(),
        **kwargs,
    )

    def density(x, y):
        return 1.0 + 0.0 * x

    def vx(x, y):
        return 0.5 + 0.0 * x

    def zero(x, y):
        return 0.0 * x

    def bz(x, y):
        return 1e-2 + 0.0 * x

    def p(x, y):
        return 1.0 + 0.0 * x

    if ARGS.rotating_field:

        def a0z(x, y, t):
            return y * np.cos(OMEGA * t) - x * np.sin(OMEGA * t)

        def da0z_dt(x, y, t):
            return -OMEGA * (y * np.sin(OMEGA * t) + x * np.cos(OMEGA * t))

        ph.UserDefinedExternalField(a0z=a0z, da0z_dt=da0z_dt)
    elif ARGS.external_field:
        ph.DipoleExternalField(position=center, moment=(0.0, 2.0), radius=0.1 * radius)

    ph.MHDModel(
        density=density, vx=vx, vy=zero, vz=zero, b1x=zero, b1y=zero, b1z=bz, p=p
    )

    timestamps = [0.0, restart_time, final_time]
    for quantity in ["rho", "P", "rhoV"]:
        ph.MHDDiagnostics(quantity=quantity, write_timestamps=timestamps)
    if ARGS.field_aligned:
        ph.ElectromagDiagnostics(quantity="B0", write_timestamps=timestamps)

    return sim


class MHDInnerBoundarySphereTest(SimulatorTest):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.simulator = None

    def tearDown(self):
        super().tearDown()
        if self.simulator is not None:
            self.simulator.reset()
        self.simulator = None
        ph.global_vars.sim = None

    def test_run(self):
        self.register_diag_dir_for_cleanup(diag_dir)
        if ARGS.compare_decomposition:
            return self._compare_decompositions()
        if ARGS.restart:
            self.register_diag_dir_for_cleanup(restart_dir)
            Simulator(
                config(
                    {
                        "dir": restart_dir,
                        "mode": "overwrite",
                        "timestamps": [restart_time],
                    }
                )
            ).run().reset()
            ph.global_vars.sim = None
            Simulator(
                config(
                    {
                        "dir": restart_dir,
                        "mode": "overwrite",
                        "restart_time": restart_time,
                    }
                )
            ).run().reset()
            ph.global_vars.sim = None
            self.register_diag_dir_for_cleanup(continuous_dir)
            Simulator(config(out_dir=continuous_dir)).run().reset()
        else:
            Simulator(config()).run().reset()

        error = None
        if cpp.mpi_rank() == 0:
            try:
                self._check_hierarchy()
                if ARGS.restart:
                    self._assert_same_level0(continuous_dir, diag_dir)
            except (AssertionError, KeyError, OSError, ValueError) as e:
                error = e
        if cpp.mpi_bcast_bool(error is not None):
            raise error if error is not None else RuntimeError("check failed on rank 0")
        return self

    def _compare_decompositions(self):
        runs = {}
        split = ARGS.decomposition_largest or cells[0] // 4
        for largest in (cells[0], split):
            out_dir = f"{diag_dir}_largest{largest}"
            self.register_diag_dir_for_cleanup(out_dir)
            ph.global_vars.sim = None
            Simulator(config(out_dir=out_dir, largest_patch_size=largest)).run().reset()
            runs[largest] = out_dir
        ph.global_vars.sim = None

        one, many = runs.values()
        self._assert_same_level0(one, many)
        return self

    def _assert_same_level0(self, reference_dir, other_dir):
        for h5, keys in (
            ("mhd_rho.h5", ["mhdRho"]),
            ("mhd_P.h5", ["mhdP"]),
            ("mhd_rhoV.h5", ["mhdRhoVx", "mhdRhoVy"]),
        ):
            for key in keys:
                a = self._level0(os.path.join(reference_dir, h5), key)
                b = self._level0(os.path.join(other_dir, h5), key)
                scale = np.abs(a).max()
                np.testing.assert_allclose(
                    b, a, rtol=1e-6, atol=1e-6 * scale, err_msg=key
                )

    def _level0(self, h5, key):
        hier = hierarchy_from(h5_filename=h5, times=final_time)
        out = np.full(cells, np.nan)
        for patch in hier.levels(final_time)[0].patches:
            data, _, _ = self._interior(patch.patch_datas[key])
            lo = patch.box.lower
            out[lo[0] : lo[0] + data.shape[0], lo[1] : lo[1] + data.shape[1]] = data
        self.assertTrue(np.all(np.isfinite(out)), f"{key} not finite or not covered")
        return out

    def _interior(self, pd):
        ghosts = pd.ghosts_nbr
        data = pd.dataset[:][tuple(slice(g, -g) for g in ghosts)]
        x = pd.x[ghosts[0] : -ghosts[0]]
        y = pd.y[ghosts[1] : -ghosts[1]]
        X, Y = np.meshgrid(x, y, indexing="ij")
        return data, np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2), pd.dl

    def _check_hierarchy(self):
        rho_hier = hierarchy_from(
            h5_filename=os.path.join(diag_dir, "mhd_rho.h5"), times=final_time
        )
        p_hier = hierarchy_from(
            h5_filename=os.path.join(diag_dir, "mhd_P.h5"), times=final_time
        )
        rhov_hier = hierarchy_from(
            h5_filename=os.path.join(diag_dir, "mhd_rhoV.h5"), times=final_time
        )

        if ARGS.levels > 1:
            self.assertGreater(len(rho_hier.levels(final_time)), 1, "no refined level")

        checked_body = 0
        for ilvl, level in rho_hier.levels(final_time).items():
            for patch in level.patches:
                data, r, dlv = self._interior(patch.patch_datas["mhdRho"])
                self.assertTrue(np.all(np.isfinite(data)), f"rho not finite on L{ilvl}")
                self.assertTrue(np.all(data > 0.0), f"rho <= 0 on L{ilvl}")
                deep = r < radius - 5 * max(dlv)
                checked_body += deep.sum()
                np.testing.assert_allclose(data[deep], safe_density, rtol=1e-12)

        for ilvl, level in p_hier.levels(final_time).items():
            for patch in level.patches:
                data, r, dlv = self._interior(patch.patch_datas["mhdP"])
                self.assertTrue(np.all(np.isfinite(data)), f"P not finite on L{ilvl}")
                fluid = r > radius + 3 * max(dlv)
                self.assertTrue(np.all(data[fluid] > 0.0), f"P <= 0 on L{ilvl}")

        for ilvl, level in rhov_hier.levels(final_time).items():
            for patch in level.patches:
                for c in "xyz":
                    data, r, dlv = self._interior(patch.patch_datas[f"mhdRhoV{c}"])
                    self.assertTrue(
                        np.all(np.isfinite(data)), f"rhoV not finite on L{ilvl}"
                    )
                    deep = r < radius - 5 * max(dlv)
                    np.testing.assert_allclose(data[deep], 0.0, atol=1e-12)

        if not ARGS.under_resolved:
            self.assertGreater(checked_body, 0, "no in-body cells were checked")

        if ARGS.field_aligned:
            self._check_field_aligned_ghosts()

    def _check_field_aligned_ghosts(self):
        def load(h5):
            return hierarchy_from(
                h5_filename=os.path.join(diag_dir, h5), times=final_time
            ).levels(final_time)[0]

        rho_lvl, rhov_lvl, b_lvl = (
            load("mhd_rho.h5"),
            load("mhd_rhoV.h5"),
            load("EM_B0.h5"),
        )

        def interp(pd, point):
            x, y, data = pd.x, pd.y, pd.dataset[:]
            fx = (point[0] - x[0]) / (x[1] - x[0])
            fy = (point[1] - y[0]) / (y[1] - y[0])
            i, j = int(np.floor(fx)), int(np.floor(fy))
            if i < 0 or j < 0 or i + 1 >= len(x) or j + 1 >= len(y):
                return None
            wx, wy = fx - i, fy - j
            return (
                (1 - wx) * (1 - wy) * data[i, j]
                + wx * (1 - wy) * data[i + 1, j]
                + (1 - wx) * wy * data[i, j + 1]
                + wx * wy * data[i + 1, j + 1]
            )

        def inside(px, py):
            return np.hypot(px - center[0], py - center[1]) < radius

        def cut(xc, yc, h):
            corners = [
                inside(xc + sx * h[0] / 2, yc + sy * h[1] / 2)
                for sx in (-1, 1)
                for sy in (-1, 1)
            ]
            return any(corners) and not all(corners)

        checked = 0
        scale = 0.0
        errors = []
        for ip, patch in enumerate(rho_lvl.patches):
            rho_pd = patch.patch_datas["mhdRho"]
            rv = [rhov_lvl.patches[ip].patch_datas[f"mhdRhoV{c}"] for c in "xyz"]
            bpd = [b_lvl.patches[ip].patch_datas[f"B0{c}"] for c in "xyz"]
            h = rho_pd.dl
            g = rho_pd.ghosts_nbr
            x, y = rho_pd.x, rho_pd.y
            for i in range(g[0] + 3, len(x) - g[0] - 3):
                for j in range(g[1] + 3, len(y) - g[1] - 3):
                    xc, yc = x[i], y[j]
                    r = np.hypot(xc - center[0], yc - center[1])
                    if r >= radius or cut(xc, yc, h):
                        continue
                    neighbours = [(h[0], 0), (-h[0], 0), (0, h[1]), (0, -h[1])]
                    if not any(cut(xc + dx_, yc + dy_, h) for dx_, dy_ in neighbours):
                        continue
                    n = np.array([xc - center[0], yc - center[1]]) / r
                    mirror = np.array(center) + n * (2 * radius - r)
                    surface = np.array(center) + n * radius
                    rho_m = interp(rho_pd, mirror)
                    rhov_m = [interp(pd, mirror) for pd in rv]
                    B = [interp(pd, surface) for pd in bpd]
                    if rho_m is None or None in rhov_m or None in B:
                        continue
                    v = np.array(rhov_m) / rho_m
                    b = np.array(B) / np.linalg.norm(B)
                    gain = 1.0
                    if ARGS.flux_tube:
                        Bg = [interp(pd, (xc, yc)) for pd in bpd]
                        if None in Bg:
                            continue
                        gain = np.linalg.norm(Bg) / np.linalg.norm(
                            [interp(pd, mirror) for pd in bpd]
                        )
                    v_ghost = (1 + gain) * np.dot(v, b) * b - v
                    if ARGS.zero_normal and abs(np.dot(b[:2], n)) > 1e-6:
                        v_ghost = -v
                    expected = rho_pd.dataset[i, j] * v_ghost
                    got = np.array([pd.dataset[i, j] for pd in rv])
                    scale = max(scale, np.abs(got).max(), np.abs(expected).max())
                    errors.append(np.abs(got - expected).max())
                    checked += 1
        self.assertGreater(checked, 0, "no field-aligned ghost cells were checked")
        self.assertLess(
            max(errors),
            1e-4 * scale + 1e-7,
            "ghost momentum does not match the condition",
        )


def main():
    startMPI()
    MHDInnerBoundarySphereTest().test_run().tearDown()


if __name__ == "__main__":
    main()

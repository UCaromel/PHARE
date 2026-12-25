#!/usr/bin/env python3
#
# The outputs of a run with MHD on level 0, hybrid on level 1 and an external field B0: a file
# written by both models means the same on the levels of each.
# - EM_B0 is the curl of the potential on the mesh of each level;
# - EM_B is the total field, EM_B0 + EM_B1;
# - the current pharesee computes is the curl of B1, and asks for EM_B1;
# - a restarted run has the B0 of its own deck, on both levels, not that of the file.

import os
import unittest

import numpy as np

import pyphare.pharein as ph
from pyphare.core.phare_utilities import any_fp_tol
from pyphare.pharein import global_vars
from pyphare.pharesee.run import Run
from pyphare.simulator.simulator import Simulator, startMPI
from tests.simulator import coupled_utils as cu

out_dir = "phare_outputs/coupled_external_field"
timestamps = 0.001 * np.arange(3)  # the time step of coupled_utils.config
quantities = ("B", "B0", "B1")


def curl_on_the_mesh(a0z, name, x, y, dl):
    """the component `name` of curl(a0z z) at a face, from the potential at the ends of the face"""
    if name.endswith("x"):
        return (a0z(x, y + dl[1] / 2) - a0z(x, y - dl[1] / 2)) / dl[1]
    if name.endswith("y"):
        return -(a0z(x + dl[0] / 2, y) - a0z(x - dl[0] / 2, y)) / dl[0]
    return np.zeros_like(x)


def Jz_of(patch, prefix):
    """the z component of the curl of a field on the nodes of the patch, its ghosts left out"""
    x, y = (patch.patch_datas[f"{prefix}{c}"] for c in "xy")
    g = x.ghosts_nbr[0]
    Bx, By = x.dataset[:].astype(float), y.dataset[:].astype(float)
    nx, ny = (int(n) + 1 for n in patch.box.shape)
    dx, dy = x.layout.dl
    in_x = (By[g : g + nx, g : g + ny] - By[g - 1 : g - 1 + nx, g : g + ny]) / dx
    in_y = (Bx[g : g + nx, g : g + ny] - Bx[g : g + nx, g - 1 : g - 1 + ny]) / dy
    return in_x - in_y


def config(path, potential, **kwargs):
    return cu.config(
        ppc=10,
        external_field=potential,
        diag_options={
            "format": "phareh5",
            "options": {"dir": path, "mode": "overwrite"},
        },
        **kwargs,
    )


class CoupledExternalFieldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        startMPI()
        sim = config(out_dir, cu.dipoles, time_step_nbr=len(timestamps) - 1)
        for quantity in quantities:
            ph.ElectromagDiagnostics(
                quantity=quantity, write_timestamps=timestamps, flush_every=1
            )
        ph.MHDDiagnostics(quantity="rho", write_timestamps=timestamps, flush_every=1)
        Simulator(sim).run().reset()
        global_vars.sim = None

    def patches(self, time):
        """level number, and the patches of the three files with the same box"""
        run = Run(out_dir, legacy=True)
        getters = (run.GetB, run.GetB0, run.GetB1)
        levels = [get(time, all_primal=False).levels(time) for get in getters]
        for of_a_file in levels:
            self.assertEqual(sorted(of_a_file), [0, 1])
        for ilvl in (0, 1):
            by_box = [{str(p.box): p for p in lvls[ilvl].patches} for lvls in levels]
            self.assertGreater(len(by_box[0]), 0)
            for box in by_box[0]:
                yield ilvl, [patches[box] for patches in by_box]

    def assertIsTheCurl(self, patch, ilvl, time):
        """EM_B0 on every node of the patch, ghosts included"""
        for c in "xyz":
            pd = patch.patch_datas["B0" + c]
            x, y = pd.meshgrid()
            expected = curl_on_the_mesh(cu.dipoles, c, x, y, pd.layout.dl)
            stored = pd.dataset[:]
            np.testing.assert_allclose(
                stored,
                expected,
                err_msg=f"t={time} level {ilvl} {c}",
                **any_fp_tol(stored, expected, atol=1e-11, atol_fp32=1e-5),
            )

    def test_the_fields_mean_the_same_on_the_levels_of_both_models(self):
        for time in timestamps:
            for ilvl, (B, B0, B1) in self.patches(time):
                self.assertIsTheCurl(B0, ilvl, time)
                for c in "xyz":
                    total = B.patch_datas["B" + c].dataset[:]
                    both = (
                        B0.patch_datas["B0" + c].dataset[:]
                        + B1.patch_datas["B1" + c].dataset[:]
                    )
                    np.testing.assert_allclose(
                        total,
                        both,
                        err_msg=f"t={time} level {ilvl} {c}",
                        **any_fp_tol(total, both, atol=1e-12, atol_fp32=1e-5),
                    )

    def test_the_current_is_the_curl_of_the_evolved_field(self):
        time = timestamps[-1]
        J = Run(out_dir, legacy=True).GetJ(time, all_primal=False).levels(time)
        self.assertEqual(sorted(J), [0, 1])
        for ilvl, (B, _, B1) in self.patches(time):
            (patch,) = [p for p in J[ilvl].patches if str(p.box) == str(B1.box)]
            Jz = patch.patch_datas["Jz"]
            g = Jz.ghosts_nbr[0]
            stored = Jz.dataset[:][g:-g, g:-g]
            expected = Jz_of(B1, "B1")
            np.testing.assert_allclose(
                stored,
                expected,
                **any_fp_tol(stored, expected, atol=1e-10, atol_fp32=1e-3),
            )
            # the discrete curl of B0 is large at the surface of the dipole
            self.assertGreater(np.max(np.abs(stored - Jz_of(B, "B"))), 1.0)

    def test_the_current_asks_for_the_evolved_field(self):
        """the files of both models say that EM_B holds the external field, those of MHD too"""
        import h5py

        for file in ("EM_B", "mhd_rho"):
            with h5py.File(os.path.join(out_dir, file + ".h5"), "r") as h5:
                self.assertIn("external_field_in_B", h5.attrs)
        hidden = os.path.join(out_dir, "EM_B1.hidden")
        os.rename(os.path.join(out_dir, "EM_B1.h5"), hidden)
        try:
            with self.assertRaisesRegex(ValueError, "B1"):
                Run(out_dir).GetJ(timestamps[-1])
        finally:
            os.rename(hidden, os.path.join(out_dir, "EM_B1.h5"))

    def test_a_restarted_run_has_the_external_field_of_its_deck(self):
        path = out_dir + "_restart"
        restart_time = timestamps[1]
        restarts = {"dir": os.path.join(path, "restarts"), "mode": "overwrite"}

        def run(potential, final_time, **options):
            sim = config(
                path,
                potential,
                final_time=final_time,
                restart_options={**restarts, **options},
            )
            ph.ElectromagDiagnostics(
                quantity="B0", write_timestamps=[restart_time], flush_every=1
            )
            Simulator(sim).run().reset()
            global_vars.sim = None

        def weaker(x, y):
            return 0.5 * cu.dipoles(x, y)

        run(weaker, restart_time, timestamps=[restart_time])
        run(cu.dipoles, timestamps[2], restart_time=restart_time)

        B0 = Run(path, legacy=True).GetB0(restart_time, all_primal=False)
        levels = B0.levels(restart_time)
        self.assertEqual(sorted(levels), [0, 1])
        for ilvl, level in levels.items():
            for patch in level.patches:
                self.assertIsTheCurl(patch, ilvl, restart_time)


if __name__ == "__main__":
    unittest.main()

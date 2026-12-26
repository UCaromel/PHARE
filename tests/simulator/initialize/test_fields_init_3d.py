"""
This file exists independently from test_initialization.py to isolate dimension
  test cases and allow each to be overridden in some way if required.
"""

import unittest

import numpy as np
from ddt import data, ddt, unpack

import pyphare.pharein as ph
from pyphare.core import phare_utilities as phut
from pyphare.core.box import nDBox
from tests.simulator.initialize.test_init_hybrid import HybridInitializationTest
from tests.simulator.initialize.test_init_mhd import (
    MHDInitializationTest,
    mhd_split_cases,
)

ph.NO_GUI()

ndim = 3
interp_orders = [1, 2, 3]
cells = 20


def permute_hybrid():
    return [
        dict(super_class=HybridInitializationTest, interp_order=interp_order)
        for interp_order in interp_orders
    ]


def permute_mhd():
    return [
        dict(super_class=MHDInitializationTest, hall=False, interp_order=None),
    ]


def permute(hybrid=True, mhd=False):
    return (permute_hybrid() if hybrid else []) + (permute_mhd() if mhd else [])


def permute_vector_potential():
    # max_mhd_level=2: the test checks div B on a refined level
    mhd = dict(interp_order=None, hall=False, max_mhd_level=2)
    return permute_hybrid() + [dict(super_class=MHDInitializationTest, **mhd)]


@ddt
class Initialization3DTest(MHDInitializationTest, HybridInitializationTest):
    @data(*permute())
    @unpack
    def test_B_is_as_provided_by_user(self, super_class, **kwargs):
        print(f"\n{self._testMethodName}_{ndim}d")
        phut.cast_to(self, super_class)
        self._test_B_is_as_provided_by_user(ndim, cells=cells, **kwargs)

    @data(*permute_vector_potential())
    @unpack
    def test_B_from_vector_potential(self, super_class, **kwargs):
        print(f"\n{self._testMethodName}_{ndim}d")
        phut.cast_to(self, super_class)
        self._test_B_from_vector_potential(
            ndim,
            refinement_boxes={"L0": {"B0": nDBox(ndim, 5, 14)}},
            cells=cells,
            **kwargs,
        )

    def test_vector_potential_rejections(self):
        self._test_vector_potential_rejections(ndim)

    @data(*permute())
    @unpack
    def test_bulkvel_is_as_provided_by_user(self, super_class, **kwargs):
        print(f"\n{self._testMethodName}_{ndim}d")
        phut.cast_to(self, super_class)
        self._test_bulkvel_is_as_provided_by_user(ndim, cells=cells, **kwargs)

    @data(*permute())
    @unpack
    def test_density_is_as_provided_by_user(self, super_class, **kwargs):
        print(f"\n{self._testMethodName}_{ndim}d")
        phut.cast_to(self, super_class)
        self._test_density_is_as_provided_by_user(ndim, cells=cells, **kwargs)

    @data(*permute())
    @unpack
    def test_density_decreases_as_1overSqrtN(self, super_class, **kwargs):
        print(f"\n{self._testMethodName}_{ndim}d")
        phut.cast_to(self, super_class)
        self._test_density_decreases_as_1overSqrtN(
            ndim, nbr_particles=np.asarray([20, 50, 75]), cells=10, **kwargs
        )

    @data(*mhd_split_cases(ndim))
    def test_mhd_B0_B1_split_is_as_provided_by_user(self, case):
        print(f"\n{self._testMethodName}_{ndim}d {case['name']}")
        phut.cast_to(self, MHDInitializationTest)
        self._test_mhd_split_is_as_provided(
            ndim,
            case["name"],
            case["model_kwargs"],
            case["external_field"],
            case["b0"],
            case["b1"],
        )

    def test_mhd_time_dependent_uniform_B0(self):
        print(f"\n{self._testMethodName}_{ndim}d")
        phut.cast_to(self, MHDInitializationTest)
        self._test_mhd_time_dependent_uniform_B0(ndim)

    @data("TVDRK2", "TVDRK3", "SSPRK4_5")
    def test_mhd_B0_follows_the_rk_stages(self, mhd_timestepper):
        print(f"\n{self._testMethodName}_{ndim}d {mhd_timestepper}")
        phut.cast_to(self, MHDInitializationTest)
        self._test_mhd_B0_follows_the_rk_stages(ndim, mhd_timestepper)


if __name__ == "__main__":
    unittest.main()

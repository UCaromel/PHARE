import numbers

import numpy as np

from pyphare import cpp

from ..core import phare_utilities
from . import global_vars
from .boundary import check_inflow_normal_b
from .vector_potential import (
    magnetic_component,
    magnetic_model_dict,
    magnetic_non_periodic,
)


class MHDModel:
    """
    MHDModel sets up the MHD simulation type: the initial density, velocity,
    magnetic field and pressure profiles of the single MHD fluid.

    Used for an MHD simulation, i.e. one declared with
    ``Simulation(model_options=["MHDModel"], ...)``. For a Hybrid simulation
    (the default), use :class:`~pyphare.pharein.MaxwellianFluidModel` instead.
    A run with MHD on the coarse levels and hybrid on the finer ones
    (``model_options=["MHDModel", "HybridModel"]``, in development) also uses
    this model, with its ion populations (see below).

    **Usage example:**

    .. code-block:: python

        ph.MHDModel(
            density=density,
            vx=vx, vy=vy, vz=vz,
            bx=bx, by=by, bz=bz,
            p=pressure,
        )

    **Parameters**:

        * **density** (*function or number*), default=1, mass density profile.
        * **vx**, **vy**, **vz** (*function or number*), default=(1, 0, 0), velocity profile, per direction.
        * **bx**, **by**, **bz** (*function or number*), default=(1, 0, 0), total magnetic field profile, per direction.
        * **b1x**, **b1y**, **b1z** (*function or number*), default=(0, 0, 0), magnetic field profile minus the external field
          (:class:`~pyphare.pharein.DipoleExternalField` or
          :class:`~pyphare.pharein.UserDefinedExternalField`), per direction. Exclusive with **bx**, **by**, **bz**.
        * **p** (*function or number*), default=1, thermal pressure profile.
        * **ax**, **ay**, **az** (*function or number*), default=None, vector potential profile, per direction.

    Each parameter is a function of the spatial coordinates (one argument per
    dimension: `f(x)`, `f(x, y)` or `f(x, y, z)`), or a plain number for a
    spatially uniform value.

    **Ion populations** (run with both models only, at least one required):

    Every other keyword argument names one ion population of the hybrid levels;
    its value is a dict of that population's parameters. Their particles are
    made from the MHD state, so a population has no profile of its own:

        * **charge** (``float``), default=1, electric charge of one particle.
        * **mass** (``float``), default=1, mass of one particle.
        * **nbr_part_per_cell** (``int``), default=100, number of macro-particles per cell.
        * **fraction** (``float``), share of the ion number density this population
          carries, in (0, 1], the fractions summing to 1. Optional with a single
          population (then 1), required for every population otherwise.
        * **init** (``dict``), optional ``{"seed": <int>}``, as in
          :class:`~pyphare.pharein.MaxwellianFluidModel`.

    Giving any of ``ax, ay, az`` sets B to the discrete curl of A on the Yee grid,
    so that the initial div B is at round-off. Missing ``a*`` are 0. In this mode,
    ``bx, by`` (and ``bz`` in 3D) cannot be given; in 2D, ``bz`` may be given
    together with ``az``, not with ``ax`` or ``ay``. A is not supported in 1D. A
    need not be periodic, only its curl does (e.g. a Harris sheet Az).
    """

    def defaulter(self, input, value):
        if input is not None:
            if isinstance(input, numbers.Real):
                value = input
            elif not callable(input):
                raise TypeError(
                    f"model profile must be a number or a function, got {type(input).__name__}"
                )
            else:
                import inspect

                params = list(inspect.signature(input).parameters.values())
                assert len(params)
                param_per_dim = len(params) == self.dim
                has_vargs = params[0].kind == inspect.Parameter.VAR_POSITIONAL
                assert param_per_dim or has_vargs
                return input
        if self.dim == 1:
            return lambda x: value + x * 0
        if self.dim == 2:
            return lambda x, y: value
        if self.dim == 3:
            return lambda x, y, z: value

    def __init__(
        self,
        density=None,
        vx=None,
        vy=None,
        vz=None,
        bx=None,
        by=None,
        bz=None,
        p=None,
        ax=None,
        ay=None,
        az=None,
        b1x=None,
        b1y=None,
        b1z=None,
        **populations,
    ):
        if global_vars.sim is None:
            raise RuntimeError("A simulation must be declared before a model")

        if global_vars.sim.model is not None:
            raise RuntimeError("A model is already created")

        self.dim = global_vars.sim.ndim

        density = self.defaulter(density, 1.0)
        vx = self.defaulter(vx, 1.0)
        vy = self.defaulter(vy, 0.0)
        vz = self.defaulter(vz, 0.0)
        p = self.defaulter(p, 1.0)

        b1_given = any(b is not None for b in (b1x, b1y, b1z))
        if b1_given and any(b is not None for b in (bx, by, bz)):
            raise ValueError(
                "MHDModel: provide either (bx, by, bz) or (b1x, b1y, b1z), not both"
            )

        if b1_given and any(a is not None for a in (ax, ay, az)):
            raise ValueError(
                "MHDModel: (b1x, b1y, b1z) cannot be given with a vector potential "
                "(ax, ay, az), which gives the total magnetic field"
            )

        if b1_given:
            bx = self.defaulter(b1x, 0.0)
            by = self.defaulter(b1y, 0.0)
            bz = self.defaulter(b1z, 0.0)

        self.model_dict = {}

        self.model_dict.update(
            {
                "density": density,
                "vx": vx,
                "vy": vy,
                "vz": vz,
                "p": p,
                "b_is_total": not b1_given,
            }
        )
        self.model_dict.update(
            magnetic_model_dict(self.dim, self.defaulter, bx, by, bz, ax, ay, az)
        )

        should_validate = not any(
            [global_vars.sim.dry_run, global_vars.sim.is_from_restart()]
        )
        self.validated = should_validate and self.validate(global_vars.sim)

        self.populations = list(populations.keys())
        self._add_populations(global_vars.sim, populations)

        self.validate_inflow_normal_b(global_vars.sim)

        global_vars.sim.set_model(self)

    def nbr_populations(self):
        return len(self.populations)

    def _add_populations(self, sim, populations):
        from .simulation import check_coupled_hall, is_coupled, refuse_in_coupled_run

        if not is_coupled(sim.model_options):
            if populations:
                raise ValueError(
                    "Error: MHDModel takes ion populations only in a run with both models, "
                    f"got {list(populations)}"
                )
            return

        if not populations:
            raise ValueError(
                "Error: a run with both models needs at least one ion population in MHDModel"
            )

        declared = [name for name, pop in populations.items() if "fraction" in pop]
        if len(populations) > 1 and len(declared) != len(populations):
            raise ValueError(
                "Error: with several ion populations, each needs a 'fraction', "
                f"missing for {[n for n in populations if n not in declared]}"
            )

        for name, pop in populations.items():
            if "source" in pop:
                refuse_in_coupled_run(sim, f"an ion source (population {name!r})")
            self.model_dict[name] = self._population(name, **pop)

        total = sum(self.model_dict[name]["fraction"] for name in populations)
        if not np.isclose(total, 1.0, rtol=0, atol=1e-12):
            raise ValueError(
                f"Error: the ion population fractions sum to {total}, not 1"
            )

        check_coupled_hall(sim, [self.model_dict[name] for name in populations])

    def _population(
        self, name, charge=1.0, mass=1.0, nbr_part_per_cell=100, fraction=1.0, init=None
    ):
        if name in self.model_dict:
            raise ValueError(
                f"Error: ion population name {name!r} is already a MHDModel parameter"
            )

        init = init if init is not None else {}
        wrong_keys = phare_utilities.not_in_keywords_list(["seed"], **init)
        if len(wrong_keys) > 0:
            raise ValueError(
                "Model Error: invalid init arguments - " + " ".join(wrong_keys)
            )

        if not isinstance(fraction, numbers.Real) or not 0 < fraction <= 1:
            raise ValueError(
                f"Error: ion population {name!r} fraction must be in (0, 1], got {fraction!r}"
            )

        return {
            "charge": charge,
            "mass": mass,
            "nbrParticlesPerCell": nbr_part_per_cell,
            "fraction": float(fraction),
            "init": {"seed": init.get("seed", None)},
        }

    def validate(self, sim, atol=1e-15):
        """A mode only: periodicity of the curl of A and of the B components given
        directly (2D ``bz``)"""
        if "vector_potential" not in self.model_dict:
            return False

        not_periodic = magnetic_non_periodic(sim, self.model_dict, atol)
        if not_periodic:
            cpp.print_rank0(
                "Warning: Simulation is periodic but some functions are not : ",
                not_periodic,
            )
            if sim.strict:
                raise RuntimeError("Simulation is not periodic")
        return True

    def validate_inflow_normal_b(self, sim, rtol=1e-6):
        if not self.model_dict["b_is_total"] and sim.external_field is not None:
            return

        b_functions = [
            magnetic_component(sim.ndim, sim.dl, self.model_dict, axis)
            for axis in range(3)
        ]
        check_inflow_normal_b(sim, b_functions, rtol)

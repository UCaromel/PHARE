from . import global_vars
from .hybrid_time_step import hall_limiter_coefficient


class IsothermalClosure:
    closure_name = "isothermal"

    def __init__(self, **kwargs):
        self.Te = kwargs.get("Te", IsothermalClosure._defaultTe())

    @staticmethod
    def _defaultTe():
        return 0.1

    def dict_path(self):
        return {"name/": IsothermalClosure.closure_name, "Te": self.Te}

    @staticmethod
    def name():
        return IsothermalClosure.closure_name


# also the default of the C++ side (ElectronDensityFloor::defaultValue): keep the two in step
default_density_floor = 0.05


def check_density_floor(density_floor):
    if not 0.0 < density_floor < float("inf"):
        raise ValueError("Error: density_floor should be finite and > 0")
    return density_floor


def check_hall_limiter(hall_limiter):
    if not isinstance(hall_limiter, bool):
        raise ValueError("Error: hall_limiter should be True or False")
    return hall_limiter


def set_coupled_electron_temperature(sim, Te):
    """`Te` of the Simulation of a run with both models: that of the ElectronModel, unless the user
    gave 0. No other value is accepted."""
    from .simulation import check_mhd_electron_temperature, is_coupled

    if not is_coupled(sim.model_options):
        return
    if sim.Te is None:
        sim.Te = check_mhd_electron_temperature(Te)
    elif sim.Te not in (0, Te):
        raise ValueError(
            f"Error: in a run with both models, Te({sim.Te}) of the Simulation must be the Te({Te})"
            " of the ElectronModel, which it is if not given, or 0 (the electrons in the MHD"
            " pressure)"
        )


class ElectronModel:
    """
    ElectronModel sets the closure used to compute the fluid electron
    pressure in a Hybrid simulation (kinetic ions, fluid electrons). This
    pressure enters the generalized Ohm's law used to advance the electric
    field. Required in every Hybrid simulation.

    **Usage example:**

    .. code-block:: python

        import pyphare.pharein as ph

        ph.ElectronModel(closure="isothermal", Te=0.2)

    **Parameters**:

        * **closure** (``str``), currently only "isothermal" is implemented.
        * **Te** (``float``), default=0.1, electron temperature. With the isothermal
          closure, this temperature is constant in both space and time, and the
          electron pressure is simply `Te` times the electron density.
        * **density_floor** (``float``), default=0.05, density (in units of the reference
          density) below which Ohm's law takes this value instead of the local density to
          compute the Hall current velocity J/n and the pressure term grad(Pe)/n. It keeps the
          electric field finite where there are few or no ions, down to a density of 0. A plasma
          that stays above the floor is not changed by it. Must be > 0: lower it if the run has
          a real plasma more tenuous than the floor.
        * **hall_limiter** (``bool``), default=False. The time step a hybrid run can take is
          limited by its fastest whistler waves, of frequency 4B/(n dx^2): the run blows up where
          n is too small. If True, the density that divides J x B in Ohm's law (and there only)
          is at least 4 dt B/dx^2, dx being the smallest cell size and B the local total magnetic
          field: these waves are then slow enough for the time step. Where the limiter acts, the
          force J x B on the ions is reduced by the ratio of the two densities.

    In a run with both models, the Hall term of the MHD levels takes the `density_floor` and the
    `hall_limiter` given here. Their energy carries the electrons in one of two ways:

        * by default, isothermal electrons of the `Te` given here on the MHD levels too. `p` of the
          MHDModel, the pressure of an inflow face, `pressure_floor` and the pressure of an
          `inner_boundary` are then those of the ions alone: the total one less `Te` times the
          density;
        * with `Simulation(Te=0)`, the pressure of the MHD levels is that of the ions and electrons
          together, with one adiabatic index, and so are all the pressures above.
    """

    def __init__(self, **kwargs):
        closure = kwargs["closure"]
        if closure != IsothermalClosure.name():
            raise ValueError(
                f"Error: electron closure '{closure}' is not supported, only"
                f" '{IsothermalClosure.name()}' is"
            )
        self.closure = IsothermalClosure(**kwargs)
        self.density_floor = check_density_floor(
            kwargs.get("density_floor", default_density_floor)
        )
        self.hall_limiter = check_hall_limiter(kwargs.get("hall_limiter", False))
        sim = global_vars.sim
        set_coupled_electron_temperature(sim, self.closure.Te)
        self.hall_limiter_coefficient = (
            hall_limiter_coefficient(sim.time_stepper, sim.dl)
            if self.hall_limiter
            else 0.0
        )

        sim.set_electrons(self)

    def dict_path(self):
        return [
            ("electrons/pressure_closure/" + k, v)
            for k, v in self.closure.dict_path().items()
        ] + [
            ("electrons/density_floor", self.density_floor),
            ("electrons/hall_limiter_coefficient", self.hall_limiter_coefficient),
        ]

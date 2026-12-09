""" Set up the engines of the library. """
# Import all engines modules here.
from pygenalgo.engines._logger import logger
from pygenalgo.engines.run_config import RunConfig
from pygenalgo.engines.generic_ga import GenericGA, Fitness
from pygenalgo.engines.standard_ga import StandardGA
from pygenalgo.engines.steady_state_ga import SteadyStateGA
from pygenalgo.engines.island_model_ga import IslandModelGA
from pygenalgo.engines.multi_objective_ga import MultiObjectiveGA

# Public interface.
__all__ = ["logger",
           "Fitness",
           "RunConfig",
           "GenericGA",
           "StandardGA",
           "SteadyStateGA",
           "IslandModelGA",
           "MultiObjectiveGA"]

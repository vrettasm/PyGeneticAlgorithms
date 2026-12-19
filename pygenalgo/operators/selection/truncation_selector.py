""" Truncation selection module. """
from typing import Callable
from operator import attrgetter

# Custom code imports.
from pygenalgo.genome.chromosome import Chromosome
from pygenalgo.operators.genetic_operator import increase_counter
from pygenalgo.operators.selection.select_operator import SelectionOperator


class TruncationSelector(SelectionOperator):
    """
    Description:

        Truncation Selection is a straightforward method where only a predetermined
        percentage of the best individuals are selected based on fitness, while the
        rest are discarded. This ensures a consistent evolution of stronger solutions,
        accelerating convergence toward optimal fitness levels. While effective in
        honing in on high-quality individuals, truncation selection can create a loss
        of genetic diversity, risking premature convergence if the population becomes
        too homogeneous. The selection proportion can be adjusted to control the pressure,
        making this method adaptable for various scenarios but necessitating monitoring to
        retain essential diversity.

    """
    # Define once at the class level to avoid recreation per call.
    _KEY_SORT: Callable = attrgetter("fitness")

    def __init__(self, select_probability: float = 1.0, p: float = 0.3) -> None:
        """
        Construct a 'TruncationSelector' object with a given probability value.

        :param select_probability: (float) in [0, 1].

        :param p: proportion of the population that will reproduce (float).
        """
        # Call the super constructor with the provided initial value.
        super().__init__(selection_probability=select_probability)

        # Check for the correct type.
        if isinstance(p, bool) or not isinstance(p, (float, int)):
            raise TypeError(f"{self.__class__.__name__}: "
                            f"Truncation proportion 'p' must be a float.")
        # _end_if_

        # Check for the range.
        if not 0.1 <= p <= 0.9:
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Truncation proportion 'p' must be in [0.1, 0.9].")
        # _end_if_

        # Assign the proportion value.
        self._items: float = float(p)
    # _end_def_

    @increase_counter
    def select(self, population: list[Chromosome]) -> list[Chromosome]:
        """
        Select the individuals, from the input population, that will be
        passed on to the next genetic operations of crossover and mutation
        to form the new population of solutions.

        :param population: a list of chromosomes to select the parents from.

        :return: the selected parents population (as list of chromosomes).
        """
        # Sort the population in descending order using
        # their fitness value.
        sorted_population: list[Chromosome] = sorted(
            population, key=self._KEY_SORT, reverse=True
        )

        # Get the population size.
        pop_size: int = len(population)

        # Set the upper value for the sample range.
        upper_value: int = max(1, int(pop_size * self._items))

        # Select the new parents using only the higher
        # percentage '%' of the old population indexes.
        index = self.rng.integers(low=0,
                                  high=upper_value,
                                  size=self._resolve_num_parents(pop_size))

        # Return the new parents (individuals).
        return [sorted_population[i] for i in index]
    # _end_def_

# _end_class_

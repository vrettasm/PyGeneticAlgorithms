""" Tournament selector module. """
from typing import Callable
from operator import attrgetter

# Third party code imports.
from numpy.typing import NDArray
from numpy import array as np_array

# Custom code imports.
from pygenalgo.genome.chromosome import Chromosome
from pygenalgo.operators.genetic_operator import increase_counter
from pygenalgo.operators.selection.select_operator import SelectionOperator


class TournamentSelector(SelectionOperator):
    """
    Description:

        Tournament Selection operates by randomly selecting a subset of individuals
        from the population and competing them against each other based on their fitness.
        The individual with the highest fitness in the mini-group is chosen for reproduction.
        This method provides a balance between selection pressure and diversity, as larger
        tournament sizes increase the likelihood of selecting fitter individuals, while smaller
        sizes maintain population diversity. The size of the tournament can be adjusted depending
        on the desired selection pressure. This technique is computationally efficient and
        effective, especially in dynamic environments or populations with diverse fitness
        landscapes.

    """
    # Define once at the class level to avoid recreation per call.
    _KEY_SORT: Callable = attrgetter("fitness")

    def __init__(self, select_probability: float = 1.0, k: int = 5) -> None:
        """
        Construct a 'TournamentSelector' object with a given probability value.

        :param select_probability: (float) in [0, 1].

        :param k: the number of participants in the tournament (int).
        """
        # Call the super constructor with the provided initial value.
        super().__init__(selection_probability=select_probability)

        # Check for the correct type.
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"{self.__class__.__name__}: "
                            f"Tournament size 'k' must be an integer.")
        # _end_if_

        # Check for the range.
        if k < 2:
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Tournament size 'k' must be >= 2.")
        # _end_if_

        # Number of participants of the tournament.
        self._items: int = k
    # _end_def_

    @increase_counter
    def select(self, population: list[Chromosome]) -> list[Chromosome]:
        """
        Select the individuals, from the input population that will be
        passed on to the next genetic operations of crossover and mutation
        to form the new population of solutions.

        :param population: a list of chromosomes to select the parents from.

        :return: the selected parents population (as list of chromosomes).
        """
        # Get the population size.
        pop_size: int = len(population)

        # Resolve the target number of parents to select.
        num_parents: int = self._resolve_num_parents(pop_size)

        # Local copy of random choice.
        random_choice = self.rng.choice

        # Local number of contestants. Ensure that this
        # number is not higher than the population size.
        n_contestants: int = min(self._items, pop_size)

        # Select the contestants for each tournament.
        contestants: NDArray = np_array([
            random_choice(pop_size, size=n_contestants,
                          replace=False, shuffle=False)
            for _ in range(num_parents)
        ], dtype=int)

        # Extract the new individuals.
        new_parents: list[Chromosome] = [
            max((population[k] for k in row), key=self._KEY_SORT)
            for row in contestants
        ]

        # Return the new parents.
        return new_parents
    # _end_def_

# _end_class_

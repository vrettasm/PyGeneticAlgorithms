""" Selection operator module. """
from functools import wraps
from math import fabs, isclose

# Custom code imports.
from pygenalgo.genome.chromosome import Chromosome
from pygenalgo.operators.genetic_operator import GeneticOperator

# Public interface.
__all__ = ["SelectionOperator", "ensure_positive_fitness"]


def _shift_up_values(population: list[Chromosome]) -> list[float]:
    """
    Ensures that the fitness value of each chromosome is a positive
    number. This is useful because some selection methods require a
    positive fitness to operate.

    :param population: (list) of chromosomes.

    :return: (list) of positive fitness values.
    """
    # Extract all the fitness values.
    all_fitness: list[float] = [
        p.fitness for p in population
    ]

    # Sanity check.
    if not all_fitness:
        return []

    # If there are negative values we perform a shift
    # transformation where all the values are shifted
    # so that the minimum fitness is going to be one.
    if any(fit_value <= 0.0 for fit_value in all_fitness):
        # Compute the shift value.
        shift_value: float = fabs(min(all_fitness)) + 1.0

        # Shift all fitness values so that the minimum is '1'.
        all_fitness = [f + shift_value for f in all_fitness]
    # _end_if_

    return all_fitness
# _end_def_

def _linear_scaled_values(population: list[Chromosome]) -> list[float]:
    """
    Ensures fitness values are positive for maximization selection methods.
    The worst individual is assigned a baseline fitness of 1.0, and others
    are scaled relative to it.

    :param population: (list) of chromosomes.

    :return: (list) of positive fitness values.
    """
    # Extract all the fitness values.
    all_fitness: list[float] = [
        p.fitness for p in population
    ]

    # Sanity check.
    if not all_fitness:
        return []

    # Extract min/max values.
    min_fitness = min(all_fitness)
    max_fitness = max(all_fitness)

    # If all individuals have the exact same
    # fitness, give them equal weight.
    if isclose(min_fitness, max_fitness,
               abs_tol=1e-12):
        return [1.0] * len(population)

    # Shift everything so the worst individual is always 1.0.
    # This works whether values are positive, negative, zero.
    return [
        f - min_fitness + 1.0 for f in all_fitness
    ]
# _end_def_

def ensure_positive_fitness(population: list[Chromosome],
                            mode: str = "shift_up") -> list[float]:
    """
    Ensures fitness values are positive, using a predefined
    selected method.

    :param population: (list) of chromosomes.

    :param mode: (str) strategy for making fitness values positive.

    :return: (list) of fitness values.
    """

    if mode == "shift_up":
        return _shift_up_values(population)

    if mode == "linear_scaled":
        return _linear_scaled_values(population)

    raise ValueError(f"{mode} is not implemented.")
# _end_def_


class SelectionOperator(GeneticOperator):
    """
    Description:

        Provides the base class (interface) for a Selection Operator.
        Note that even though the operator accepts a probability value,
        for the moment this operator is applied with 100% 'probability'.
    """

    def __init__(self, selection_probability: float) -> None:
        """
        Construct a 'SelectionOperator' object with a
        given probability value.

        :param selection_probability: (float).
        """
        # Call the super constructor with the provided initial value.
        super().__init__(probability=selection_probability)

        # Define a local protected variable.
        self._pop_size: int | None = None
    # _end_def_

    @property
    def pop_size(self) -> int | None:
        """
        Accessor for the population size.

        :return: (int) or None.
        """
        return self._pop_size
    # _end_def_

    @pop_size.setter
    def pop_size(self, n_size: int | None) -> None:
        """
        Set the target population size. If it is set
        to None, it means we want to return the same
        number of chromosomes as the input population.

        :param n_size: (int) the target population size.
        """
        # Check if the value is passed correctly.
        if n_size is not None:
            # Check for the correct type.
            if isinstance(n_size, bool) or not isinstance(n_size, int):
                raise TypeError(f"{self.__class__.__name__}: "
                                f"Parameter pop_size must be an integer.")

            # Check for the correct range.
            if n_size <= 0:
                raise ValueError(f"{self.__class__.__name__}: "
                                 f"Parameter pop_size must be positive.")
        # _end_if_

        # Assign the new value.
        self._pop_size = n_size
    # _end_def_

    def _resolve_pop_size(self, n_size: int) -> int:
        """
        Resolves the population size to an integer value.

        :param n_size: (int) the population size that safeguards
                       when the pop_size is set to default None.

        :return: the resolved population size.
        """
        return n_size if self._pop_size is None else self._pop_size
    # _end_def_

    def __init_subclass__(cls, *args, **kwargs) -> None:
        """
        This is used when a new subclass of SelectionOperator is implemented.
        It wraps the selection implementation method and validates its input
        so that if the population is empty, raises an error.

        :param args: (tuple) of positional arguments.
        :param kwargs: (dict) of keyword arguments.
        """
        # Call the subclass initialization.
        super().__init_subclass__(*args, **kwargs)

        # Make sure the select method is part of the subclass.
        if "select" in cls.__dict__:
            # Get a reference of the original method.
            original_select = cls.__dict__["select"]

            @wraps(original_select)
            def validated_select(self, population: list[Chromosome]) -> list[Chromosome]:
                # Check the population.
                if not population:
                    raise ValueError(f"{self.__class__.__name__}: "
                                     f"Input population cannot be empty.")

                # Call the original select method.
                return original_select(self, population)
            # _end_def_

            # Set the validated method in the class.
            setattr(cls, "select", validated_select)
    # _end_def_

    def select(self, population: list[Chromosome]) -> list[Chromosome]:
        """
        Abstract method that "reminds" the user that if they want to
        create a Selection Class that inherits from here they should
        implement a select method.

        :param population: is a list, with the chromosomes, to select
                           the parents for the next generation

        :return: Nothing but raising an error.
        """
        raise NotImplementedError(f"{self.__class__.__name__}: "
                                  f"You should implement this method!")
    # _end_def_

    def __call__(self, population: list[Chromosome]) -> list[Chromosome]:
        """
        This is only a wrapper of the "select" method.
        """
        return self.select(population)
    # _end_def_

    def _safety_option(self, population: list[Chromosome],
                       pop_size: int | None = None) -> list[Chromosome]:
        """
        Select randomly the individuals, from the input population,
        that will be passed on to the variation step (crossover and
        mutation).

        It provides the main operation of the RandomSelector and the
        "safety option" for other Selection operators, such as:
        i) RouletteWheel, ii) Boltzmann, and iii) Stochastic Universal
        Sampling. It will always return a list of chromosomes since there
        is no usage of the fitness values.

        :param population: a list of chromosomes to select the parents.
        :param pop_size: (int) the population size to select. Defaults
                         is set to None. This means the whole population
                         size is returned.

        :return: the selected list of chromosomes.
        """
        # Check the default.
        if pop_size is None:
            pop_size = len(population)
        # _end_if_

        # Forbit noninteger pop_size parameter.
        if isinstance(pop_size, bool) or not isinstance(pop_size, int):
            raise TypeError("Parameter pop_size must be an integer.")
        # _end_if_

        # Ensure pop_size is positive.
        if pop_size <= 0:
            raise ValueError("Parameter pop_size must be positive.")
        # _end_if_

        # Select all individual indices with equal probability.
        random_index = self.rng.choice(len(population), size=pop_size,
                                       replace=True, shuffle=False)
        # Return the new parents.
        return [population[i] for i in random_index]
    # _end_def_

# _end_class_

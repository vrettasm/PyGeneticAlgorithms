""" Migration operator module. """
from operator import attrgetter

# Custom code imports.
from pygenalgo.genome.chromosome import Chromosome
from pygenalgo.utils.auxiliary import SubPopulation
from pygenalgo.operators.genetic_operator import GeneticOperator

# Module-level C-speed fitness accessor.
_FITNESS_KEY = attrgetter("fitness")


class MigrationOperator(GeneticOperator):
    """
    Description:

        Provides the base class (interface) for a Migration Operator.
    """

    def __init__(self, migration_probability: float) -> None:
        """
        Construct a 'MigrationOperator' object with a given
        probability value.

        :param migration_probability: (float).
        """
        # Call the super constructor with the provided initial value.
        super().__init__(probability=migration_probability)
    # _end_def_

    def migrate(self, islands: list[SubPopulation]) -> None:
        """
        Abstract method that "reminds" the user that if they want to
        create a Migration Class that inherits from here they should
        implement a migrate method.

        :param islands: list[SubPopulation].

        :return: Nothing but raising an error.
        """
        raise NotImplementedError(f"{self.__class__.__name__}: "
                                  f"You should implement this method!")
    # _end_def_

    @staticmethod
    def _find_best_index(population: list[Chromosome])-> int:
        """
        Finds the index of the chromosome with the highest
        fitness value within the given population.

        :param population: A list of Chromosome objects to
                           evaluate.
        :return: The index (int) of the chromosome with the
                 maximum fitness.
        """
        return max(range(len(population)),
                   key=lambda i: population[i].fitness)
    # _end_def_

    @staticmethod
    def _find_worst_index(population: list[Chromosome]) -> int:
        """
        Finds the index of the chromosome with the lowest
        fitness value within the given population.

        :param population: A list of Chromosome objects to
                           evaluate.
        :return: The index (int) of the chromosome with the
                 lowest fitness.
        """
        return min(range(len(population)),
                   key=lambda i: population[i].fitness)
    # _end_def_

    @staticmethod
    def _get_best_chromosomes(islands: list[SubPopulation]) -> list[Chromosome]:
        """
        Returns a list containing the best chromosome reference
        from each island. Callers should '.clone()' each chromosome
        upon insertion into a target island.

        :param islands: list[SubPopulation].
        :return: list[Chromosome] aligned by index with 'islands'.
        """
        return [
            max(island.population, key=_FITNESS_KEY)
            for island in islands
        ]
    # _end_def_

    def __call__(self, islands: list[SubPopulation]) -> None:
        """
        This is only a wrapper of the "migrate" method.
        """
        return self.migrate(islands)
    # _end_def_

# _end_class_

""" Random migration module. """
# Custom code imports.
from pygenalgo.utils.auxiliary import SubPopulation
from pygenalgo.operators.migration.migration_operator import MigrationOperator


class RandomMigration(MigrationOperator):
    """
    Description:

        Random Migration implements a "very basic" migration policy in which
        each island migrates its best chromosome to a randomly selected population.
    """

    def __init__(self, migration_probability: float = 0.95) -> None:
        """
        Construct a 'RandomMigration' object with a given probability value.

        :param migration_probability: (float) in [0, 1].
        """
        # Call the super constructor with the provided initial value.
        super().__init__(migration_probability=migration_probability)
    # _end_def_

    def migrate(self, islands: list[SubPopulation]) -> None:
        """
        Perform the migration operation on the list of SubPopulations.

        :param islands: list[SubPopulation].

        :return: None.
        """
        # Get the size of active islands.
        n_active: int = len(islands)

        # Perform the migration with a specified probability
        # and only if we have more than 1 active populations.
        if n_active > 1 and self.is_operator_applicable():

            # First find the best individual chromosomes.
            best_chromosomes = self._get_best_chromosomes(islands)

            # Go through all the best chromosomes.
            for source_idx, best_c in enumerate(best_chromosomes):
                # Select a random integer.
                r_id: int = self.rng.integers(n_active - 1)

                # Omit the current index (i.e. source_idx).
                dest_idx: int = r_id if r_id < source_idx else r_id + 1

                # Get the island it points to.
                dest_island = islands[dest_idx]

                # Select the individual with the lowest fitness.
                idx: int = self._find_worst_index(dest_island.population)

                # Overwrite the worst target chromosome with the best.
                dest_island.population[idx] = best_c.clone()
            # _end_for_

            # Increase the migration counter.
            self.inc_counter()
    # _end_def_

# _end_class_

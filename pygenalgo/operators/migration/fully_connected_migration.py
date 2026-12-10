""" Fully connected migration module. """
# Custom code imports.
from pygenalgo.utils.auxiliary import SubPopulation
from pygenalgo.operators.migration.migration_operator import MigrationOperator


class FullyConnectedMigration(MigrationOperator):
    """
    Description:

        Fully connected migration implements a migration policy in which
        every island has a direct migration link to every other island.

        The main advantage is rapid sharing of good genetic material, while
        the disadvantage is that it can cause all islands to become similar
        quickly, reducing diversity.
    """

    def __init__(self, migration_probability: float = 0.95) -> None:
        """
        Construct a 'FullyConnectedMigration' object with a given
        probability value.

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
            for src_idx, best_c in enumerate(best_chromosomes):

                # Check all destination islands.
                for dest_idx, island in enumerate(islands):

                    # Prevents self migration.
                    if src_idx == dest_idx:
                        continue

                    # Select the individual with the lowest fitness.
                    idx: int = self._find_worst_index(island.population)

                    # Replace the chromosome with the lowest fitness.
                    island.population[idx] = best_c.clone()
            # _end_for_

            # Increase the migration counter.
            self.inc_counter()
    # _end_def_

# _end_class_

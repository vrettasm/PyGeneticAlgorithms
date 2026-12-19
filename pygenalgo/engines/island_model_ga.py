""" Island model GA module. """
import time
from math import isclose
from operator import attrgetter
from collections import defaultdict
from typing import Optional, Callable

# Third party code.
from numpy import nanmean
from numpy.random import (SeedSequence, default_rng, Generator)
from joblib import (Parallel, delayed)

# Custom PyGenaAlgo code.
from pygenalgo.engines._logger import logger
from pygenalgo.genome.chromosome import Chromosome
from pygenalgo.utils.auxiliary import (SubPopulation,
                                       average_hamming_distance)
# Custom PyGenaAlgo code.
from pygenalgo.engines.run_config import RunConfig
from pygenalgo.engines.generic_ga import GenericGA
from pygenalgo.utils.island_manager import IslandManager
from pygenalgo.operators.migration.meta_migration import MetaMigration
from pygenalgo.operators.migration.migration_operator import MigrationOperator

# Public interface.
__all__ = ["IslandModelGA"]

def make_islands(population: list[Chromosome], n_islands: int) -> list[SubPopulation]:
    """
    Auxiliary function that splits a large population
    into a list of island subpopulations.

    :param population: the population we want to split.
    :param n_islands: the number of islands.

    :return: a list of subpopulations.
    """
    return [
        SubPopulation(pop_id=i, population=population[i::n_islands])
        for i in range(n_islands)
    ]
# _end_def_

def split_epochs_evenly(total: int, n_parts: int) -> list[int]:
    """
    Split 'total' into 'n_parts', distributing remainder evenly.

    :param total: the total number to split.
    :param n_parts: the number of parts to split.

    :return: a list of evenly split numbers.
    """
    # Get the quotient and remainder of the integer division.
    quotient, remainder = divmod(total, n_parts)

    # Split the total number as evenly as possible in n_parts.
    return [
        quotient + (1 if i < remainder else 0)
        for i in range(n_parts)
    ]
# _end_def_


class IslandModelGA(GenericGA):
    """
    Description:

        In Island Model GA we run in parallel a number of "islands",
        each one evolving its own (sub)-population. Optionally we can
        allow "migration", among the best individuals from each island.
    """
    # Define once at the class level to avoid recreation per call.
    _KEY_SORT: Callable = attrgetter("fitness")

    # Object variables (specific for the IslandModel).
    __slots__ = ("_migrate_op", "_num_islands", "_termination_order",
                 "_operators_with_island_manager")

    def __init__(self, num_islands: int,
                 migrate_op: MigrationOperator, **kwargs) -> None:
        """
        Default constructor of IslandModelGA object.

        :param num_islands: (int) number of parallel evolving islands.

        :param migrate_op: migration operator (must inherit from class
                           MigrationOperator).

        :return: a new GA object.
        """
        # Call the super constructor with all the input parameters.
        super().__init__(**kwargs)

        # Ensure the number of islands is integer.
        if not isinstance(num_islands, int):
            raise TypeError(f"{self.__class__.__name__}: "
                            f"Number of requested islands must be an integer.")
        # _end_if_

        # Sanity check: low-end edge case.
        if num_islands < 1:
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Number of requested islands ({num_islands}) "
                             f"should be a positive integer.")
        # _end_if_

        # Sanity check: high-end edge case.
        if num_islands > len(self.population):
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Number of requested islands ({num_islands}) "
                             f"exceeds the size of the population.")
        # _end_if_

        # Assign the number of islands to the object.
        self._num_islands: int = num_islands

        # Get Migration Operator.
        self._migrate_op: MigrationOperator = migrate_op

        # It is used to keep the final order of termination.
        self._termination_order: Optional[list[int]] = None

        # Cache the genetic operators with an IslandManager.
        self._operators_with_island_manager = [
            gen_op for gen_op in (self.select_op,
                                  self.mutate_op,
                                  self.crossx_op)
            if isinstance(getattr(gen_op, "items", None), IslandManager)
        ]
    # _end_def_

    @property
    def num_islands(self) -> int:
        """
        Accessor method that returns the
        number of islands in the model.

        :return: the number of islands.
        """
        return self._num_islands
    # _end_def_

    @property
    def migrate_op(self) -> MigrationOperator:
        """
        Accessor method that returns the migration operator reference.

        :return: the MigrationOperator.
        """
        return self._migrate_op
    # _end_def_

    def _update_island_manager_index(self, idx: int) -> None:
        """
        This is an auxiliary internal method that plays a very critical role.
        It updates the island manager indices for all the genetic operators.
        This is VERY important because if the indices are not updated to the
        current subpopulation the operations will not be applied correctly.

        :param idx: the new index of the island manager.
        :return: None.
        """
        # Update all the genetic operators in the list.
        for gen_op in self._operators_with_island_manager:
            gen_op.items.idx = idx
    # _end_def_

    def _evolve_population(self, island: SubPopulation, epochs: int, shuffle: bool,
                           correction: bool, elitism: bool, f_tol: float,
                           adapt_probs: bool, rng: Generator,
                           prob_crossx: Optional[float] = None,
                           prob_mutate: Optional[float] = None) -> tuple:
        """
        This is a helper method to be used inside the Parallel delayed method.
        It is responsible for running the evolution of a single population (island).

        :return: a tuple (island, has_converged, local_stats, elapsed_time)
        """
        # Use the state from a fresh bit generator to update rng_GA.
        self.rng_GA.bit_generator.state = rng.bit_generator.state

        # Reset the worker-local evaluation count
        # so the main process can sum accurately.
        self._f_evals = 0

        # Keeps track of the convergence/termination of the
        # population along with the iteration that happened.
        has_converged: tuple[bool, int] = (False, epochs)

        # Define local dictionary to hold the statistics.
        local_stats: dict = {
            "avg": [], "std": [], "prob_crossx": [], "prob_mutate": []
        }

        # Initialize this auxiliary parameter to a very large number.
        avg_fitness_0: float = 1.0e+300

        # WARNING: -- This step is SUPER CRITICAL for
        # the correct execution of the remaining code.
        self._update_island_manager_index(island.id)

        # Safely update crossover probability.
        if prob_crossx is not None:
            self.crossx_op.probability = prob_crossx
        # _end_if_

        # Safely update mutation probability.
        if prob_mutate is not None:
            self.mutate_op.probability = prob_mutate
        # _end_if_

        # Start timing the loop.
        time_t0: float = time.perf_counter()

        # Repeat 'epoch' times.
        for i in range(epochs):

            # Update current iteration.
            self.iteration = i

            # SELECT the parents.
            population_i = self.select_op(island.population)

            # Shuffle the selected parents.
            if shuffle:
                self.rng_GA.shuffle(population_i)
            # _end_if_

            # CROSSOVER/MUTATE to produce offsprings.
            self.crossover_mutate(population_i)

            # EVALUATE the i-th population.
            fit_list_i, found_solution = self.evaluate_fitness(population_i)

            # Check for termination.
            if found_solution:
                # Switch the convergence flag and track the current iteration.
                has_converged = (True, i + 1)

                # Update the old population with the current.
                island.population = population_i

                # Update the average statistics in the local_stats.
                self.update_stats(fit_list_i, local_stats)

                # Exit from the loop.
                break
            # _end_if_

            # Check if 'corrections' are enabled.
            if correction and self.correct_genome(population_i):
                # Update the fitness list to ensure consistency.
                fit_list_i = [p.fitness for p in population_i]
            # _end_if_

            # Check if 'elitism' is enabled.
            if elitism:
                # Find the individual chromosome with the highest fitness
                # value from the old subpopulation of the current island.
                previous_best: Chromosome | None = max(
                    (p for p in island.population if p.fitness is not None),
                    key=self._KEY_SORT, default=None
                )

                # Apply elitism (only for one chromosome).
                self.apply_elitism(population_i, fit_list_i, previous_best)
            # _end_if_

            # Update the i-th population mean / std.
            avg_fitness_i, _ = self.update_stats(fit_list_i,
                                                 local_stats)
            # Update the old population with the current.
            island.population = population_i

            # Check for convergence.
            if f_tol and isclose(avg_fitness_i, avg_fitness_0, abs_tol=f_tol):
                # Switch the convergence flag and track the current iteration.
                has_converged = (True, i + 1)

                # Exit from the loop.
                break
            # _end_if_

            # Check the adaptive flag.
            if adapt_probs:
                # Compute the current average Hamming distance.
                avg_distance = average_hamming_distance(population_i)

                # Update the genetic probabilities.
                if self.adapt_probabilities(threshold=avg_distance):
                    # Store the updated crossover and mutation probabilities.
                    local_stats["prob_crossx"].append(self.crossx_op.probability)
                    local_stats["prob_mutate"].append(self.mutate_op.probability)
            # _end_if_

            # Update the average value for the next iteration.
            avg_fitness_0 = avg_fitness_i
        # _end_for_

        # Compute the elapsed time (in seconds).
        elapsed_time: float = time.perf_counter() - time_t0

        return island, has_converged, local_stats, elapsed_time, self._f_evals
    # _end_def_

    def run(self, config: Optional[RunConfig] = None) -> None:
        """
        Main method of the IslandModelGA class that implements
        the evolutionary routine.

        :param config: (RunConfig) the configuration params.

        :return: None.
        """
        # Initialize the configuration parameters.
        config = config or RunConfig()

        # Reset stats dictionary.
        self.clear_all()

        # Initial random split of the total population in active
        # subpopulations. In this context 'active' means that is
        # still evolving.
        active_population: list[SubPopulation] = make_islands(self.population,
                                                              self.num_islands)
        # Set a unique SeedSequence.
        seed_seq = SeedSequence(int(self.rng_GA.integers(0, 2 ** 63)))

        # Initial evaluation of the subpopulations.
        for pop_n in active_population:
            # Extract the population id.
            p_id: int = pop_n.id

            # Initialize the statistics dictionary.
            self.stats[p_id]: dict = {
                "avg": [], "std": [], "prob_crossx": [], "prob_mutate": []
            }

            # WARNING: This step is SUPER CRITICAL.
            self._update_island_manager_index(p_id)

            # Initial evaluation of the population.
            fit_list_0, _ = self.evaluate_fitness(pop_n.population)

            # Compute the initial mean/std values and update the stats[pop_n.id].
            self.update_stats(fit_list_0, self.stats[p_id])

            # Store the initial crossover and mutation probabilities.
            self.stats[p_id]["prob_crossx"].append(self.crossx_op.probability)
            self.stats[p_id]["prob_mutate"].append(self.mutate_op.probability)
        # _end_for_

        # Set the predefined value.
        new_epochs: int = config.epochs

        # Check if we have set a maximum number on function
        # evaluations and re-adjust the number of epochs.
        if config.f_max_eval is not None:

            # First remove the counts from the initial evaluation
            # of the population.
            total_f_counts = int(config.f_max_eval) - self.f_evals

            # Assuming each epoch performs N function evaluations.
            new_epochs = int(total_f_counts / len(self.population))

            # Display a warning message.
            logger.warning("The 'f_max_eval' parameter has been set to: %s. "
                           "The 'epochs' value has been re-adjusted to: %s\n",
                           config.f_max_eval, new_epochs)
        # _end_if_

        # Display an information message.
        logger.info("Parallel evolution in progress with %s islands ...",
                    self._num_islands)

        # Final population.
        final_population = []

        # Termination order list.
        self._termination_order = []

        # Local copy of all the common parameters.
        # NOTE: 'epochs' value might have changed!
        common_parameters: dict = {
            "f_tol": config.f_tol,
            "epochs": new_epochs,
            "shuffle": config.shuffle,
            "elitism": config.elitism,
            "correction": config.correction,
            "adapt_probs": config.adapt_probs
        }

        # Initial time instant.
        time_t0: float = time.perf_counter()

        # Check if we allow migration among the populations.
        if config.allow_migration:

            # Initial values for the crossover and mutation operators will be
            # used to ensure continuity in the case of adaptable probabilities.
            genetic_probs = defaultdict(dict)

            # Initial assignment of the genetic probabilities.
            for pop_n in active_population:
                # Extract the population (island) id.
                p_id: int = pop_n.id

                # Ensure consistency.
                self._update_island_manager_index(p_id)

                # Use the values of the object operators itself.
                genetic_probs[p_id]["crossx"] = self.crossx_op.probability
                genetic_probs[p_id]["mutate"] = self.mutate_op.probability
            # _end_for_

            # Make sure 'n_periods' is integer.
            n_periods = int(config.n_periods)

            # Compute the in-between evolving epochs along with the remainder.
            n_epochs = split_epochs_evenly(new_epochs, n_periods)

            # Type hint the work_parallel to avoid warnings.
            work_parallel: Parallel

            # Reuse the pool of workers.
            with Parallel(n_jobs=self.n_cpus, backend="loky", batch_size="auto") as work_parallel:

                # Break the total 'epochs' in n_periods.
                for i, epochs in enumerate(n_epochs):

                    # Check if we want information on to be logged.
                    if config.verbose:
                        logger.info("Current period %s / %s:", i + 1, n_periods)
                    # _end_if_

                    # Update the common parameters with epochs.
                    common_parameters["epochs"] = epochs

                    # Create statistically independent RNGs (one for each island).
                    period_rng: dict[int, Generator] = {
                        pop_n.id: default_rng(seed)
                        for pop_n, seed in zip(active_population,
                                               seed_seq.spawn(len(active_population)),
                                               strict=True)
                    }

                    # Evolve the subpopulations in parallel.
                    results_i = work_parallel(delayed(GenericGA._dispatch_worker)(
                        self._evolve_population, pop_i, rng=period_rng[pop_i.id],
                        prob_crossx=genetic_probs[pop_i.id]["crossx"],
                        prob_mutate=genetic_probs[pop_i.id]["mutate"],
                        **common_parameters) for pop_i in active_population
                    )

                    # Empty the list of active populations.
                    active_population.clear()

                    # Process the results if the i-th period.
                    for res in results_i:

                        # Extract the results.
                        island, has_converged, local_stats, elapsed_time, worker_evals = res

                        # Update total function evaluations.
                        self._f_evals += worker_evals

                        # Extract the island id locally.
                        island_id: int = island.id

                        # Check if we want information on the screen.
                        if config.verbose:

                            # Find the current highest fitness.
                            best_fitness = max(
                                (p.fitness for p in island.population
                                 if p.fitness is not None)
                            )

                            # Log an update of the progress.
                            logger.info("Best Fitness in island %s is:= %.5f",
                                        island_id, best_fitness)
                        # _end_if_

                        # First check if the island has converged.
                        if has_converged[0]:
                            # Copy the population in the final list.
                            final_population.extend(island.population)

                            # Update the termination list with the id.
                            self._termination_order.append(island_id)

                            # Check for verbosity.
                            if config.verbose:
                                # Compute the total number of iterations.
                                itr = int(i*epochs + has_converged[1])

                                # Log a warning message to the screen.
                                logger.warning("Island population %s finished "
                                               "in %s iterations in %.3f seconds.",
                                               island_id, itr, elapsed_time)
                        else:
                            # Add the island population to the new active list.
                            active_population.append(island)
                        # _end_if_

                        # Update statistics.
                        self.stats[island_id]["avg"].extend(local_stats["avg"])
                        self.stats[island_id]["std"].extend(local_stats["std"])

                        # Check if we were adapting the probabilities.
                        if config.adapt_probs:

                            # Make sure there is at least one entry
                            # to avoid "index out of bound" errors.
                            if len(local_stats["prob_crossx"]) > 0:

                                # Update the values for the next interval.
                                genetic_probs[island_id]["crossx"] = local_stats["prob_crossx"][-1]
                                genetic_probs[island_id]["mutate"] = local_stats["prob_mutate"][-1]
                            # _end_if_

                            # Store the updated crossover and mutation values.
                            self.stats[island_id]["prob_crossx"].extend(local_stats["prob_crossx"])
                            self.stats[island_id]["prob_mutate"].extend(local_stats["prob_mutate"])
                    # _end_for_

                    # Check for early termination.
                    if len(active_population) == 0:
                        logger.warning("No active islands found.")
                        break
                    # _end_if_

                    # Here we call the migration policy.
                    self._migrate_op(active_population)

                    # Stop early if the maximum function evaluation budget is exhausted.
                    if config.f_max_eval is not None and self.f_evals >= config.f_max_eval:
                        logger.warning("%s reached the maximum number of function evaluations: %d",
                                       self.__class__.__name__, config.f_max_eval)
                        break
                    # _end_if_
                # _end_for_
            # _end_with_

            # Get the rest of the populations that have not yet converged.
            for pop_n in active_population:
                final_population.extend(pop_n.population)
                self._termination_order.append(pop_n.id)
            # _end_for_

        else:
            # Create statistically independent RNGs (one for each island).
            island_rng: dict[int, Generator] = {
                pop_n.id: default_rng(seed)
                for pop_n, seed in zip(active_population,
                                       seed_seq.spawn(self.num_islands),
                                       strict=True)
            }

            # Evolve the subpopulations in parallel for 'epoch' iterations.
            results = Parallel(n_jobs=self.n_cpus, backend="loky", batch_size="auto")(
                delayed(GenericGA._dispatch_worker)(self._evolve_population,
                                                    pop_n, rng=island_rng[pop_n.id],
                                                    **common_parameters)
                for pop_n in active_population
            )

            # Process the final results.
            for res_n in results:

                # Extract the results.
                island, has_converged, local_stats, elapsed_time, worker_evals = res_n

                # Update total evaluations.
                self._f_evals += worker_evals

                # Extract the island id locally.
                island_id: int = island.id

                # Check if we want to log output.
                if has_converged[0]:
                    logger.info("Island population %s, finished "
                                "in %s iterations in %.3f seconds.",
                                island_id, has_converged[1], elapsed_time)
                # _end_if_

                # Copy the island population.
                final_population.extend(island.population)

                # Update the termination list with the id.
                self._termination_order.append(island_id)

                # Update the statistics.
                self.stats[island_id]["avg"].extend(local_stats["avg"])
                self.stats[island_id]["std"].extend(local_stats["std"])

                # Check if we were adapting the probabilities.
                if config.adapt_probs:
                    # Store the updated crossover and mutation values.
                    self.stats[island_id]["prob_crossx"].extend(local_stats["prob_crossx"])
                    self.stats[island_id]["prob_mutate"].extend(local_stats["prob_mutate"])
        # _end_if_else_

        # Update the population in the class.
        self.population = final_population

        # List with final fitness values.
        fit_list_final: list[float] = self.population_fitness()

        # Compute the mean value.
        avg_fitness_final: float = nanmean(fit_list_final, dtype=float)

        # Final time instant.
        time_tf: float = time.perf_counter()

        # Print message.
        logger.info("Final: Avg. Fitness = %.4f.", avg_fitness_final)

        # Print final duration in seconds.
        print(f"Elapsed time: {(time_tf - time_t0):.3f} seconds.")
    # _end_def_

    @property
    def termination_order(self) -> list[int] | None:
        """
        Provides access to the final termination order.

        :return: the termination order (or None).
        """
        return self._termination_order
    # _end_def_

    def print_migration_stats(self) -> None:
        """
        Print the migration operators stats.

        :return: None.
        """
        # First print the migration operator.
        print(self._migrate_op)

        # Check if we used the MetaMigration.
        if isinstance(self._migrate_op, MetaMigration):
            # Call internally all operators.
            for op in self._migrate_op.items:
                print(op)
    # _end_def_

# _end_class_

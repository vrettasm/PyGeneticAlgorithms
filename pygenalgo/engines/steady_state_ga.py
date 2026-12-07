""" Steady State GA model module. """
import time
from math import isclose
from heapq import nsmallest
from typing import Optional, Callable

# Custom PyGenaAlgo code.
from pygenalgo.engines import logger
from pygenalgo.engines.generic_ga import GenericGA, RunConfig
from pygenalgo.utils.auxiliary import average_hamming_distance

# Public interface.
__all__ = ["SteadyStateGA", "RunConfig"]


class SteadyStateGA(GenericGA):
    """
    Description:

        SteadyStateGA model provides a basic implementation of the steady state GA (SSGA)
        which at each iteration (epoch) only two (or possible more) parents are selected
        for reproduction (crossover and mutation).
    """

    def __init__(self, **kwargs) -> None:
        """
        Default constructor of SteadyStateGA object.
        """
        # Call the super constructor with all the input parameters.
        super().__init__(**kwargs)

        # Dictionary with replacement policies.
        self.policies: dict[str, Callable[[list], None]] = {
            "random": self._replace_at_random,
            "worst": self._replace_the_worst,
            "mixed": self._replace_mixed,
        }
    # _end_def_

    def _replace_at_random(self, new_parents: list)-> None:
        """
        In this policy the new parents will replace parents
        selected at random with equal probability.

        :param new_parents: the list of new parents.

        :return: None.
        """
        # Local reference of the population.
        _population: list = self.population

        # Get the current population size.
        pop_size: int = len(_population)

        # Get the replacement population size.
        replacement_size: int = len(new_parents)

        # Select randomly with equal probability.
        replace_idx = self.rng_GA.choice(pop_size,
                                         size=replacement_size,
                                         replace=False)

        # Make the replacement directly in-place.
        for i, p in zip(replace_idx, new_parents, strict=True):
            _population[i] = p
    # _end_def_

    def _replace_the_worst(self, new_parents: list):
        """
        In this policy the new parents will replace the
        parents with the "worst" (lowest) fitness in the
        population.

        :param new_parents: the list of new parents.

        :return: None.
        """
        # Local reference of the population.
        _population: list = self.population

        # Get the size of the population.
        pop_size: int = len(_population)

        # Get the replacement size.
        replacement_size: int = len(new_parents)

        # Get the indexes of the chromosomes with the lower fitness value.
        lower_indices = nsmallest(replacement_size,range(pop_size),
                                  key=lambda k: _population[k].fitness)

        # Make the replacement directly in the population.
        for i, p in zip(lower_indices, new_parents, strict=True):
            _population[i] = p
    # _end_def_

    def _replace_mixed(self, new_parents: list):
        """
        This policy calls randomly one of the other
        implemented versions with equal probability.

        :param new_parents: the list of new parents.

        :return: None.
        """
        if self.rng_GA.random() < 0.5:
            self._replace_the_worst(new_parents)
        else:
            self._replace_at_random(new_parents)
    # _end_def_

    def apply_replacement(self, new_parents: list, mode: str = "mixed") -> None:
        """
        Applies the replacement policy of the new parents directly in the population.

        :param new_parents: list of chromosome.

        :param mode: (str) the mode of the replacement policy.

        :return: None.
        """
        try:
            self.policies[mode](new_parents)
        except KeyError as unknown_key:
            raise ValueError(f"Unknown replacement policy: {mode}") from unknown_key
    # _end_def_

    def run(self, config: Optional[RunConfig] = None) -> None:
        """
        Main method of the SteadyStateGA class that implements
        the evolutionary routine.

        :param config: (RunConfig) the configuration params.

        :return: None.
        """
        # Initialize the configuration parameters.
        config = config or RunConfig()

        # Make sure everything is cleared.
        self.clear_all()

        # Get the size of the population.
        pop_size: int = len(self.population)

        # Target number of parents.
        num_parents: int | None = config.num_parents

        # Sanity check.
        if num_parents is None:
            # Warning should inform the user.
            print("Warning: setting the num_parents to "
                  "None enables the generational mode. ",
                  flush=True)

        elif num_parents > pop_size:
            raise ValueError(f"{self.__class__.__name__}: "
                             "num_parents must be <= pop_size, or None.")
        # _end_if_

        # Update the selector operator with the
        # (target) number of parents.
        self.select_op.num_parents = num_parents

        # Get the fitness values before optimization.
        fit_list_0, found_solution = self.evaluate_fitness(self.population,
                                                           config.parallel)
        # Initial termination check.
        if found_solution:
            # Display the message for the user.
            logger.info("Optimization Finished!")
            return

        # Update the average statistics in the dictionary.
        avg_fitness_0, _ = self.update_stats(fit_list_0)

        # Store the initial crossover and mutation probabilities.
        self.stats["prob_crossx"].append(self.crossx_op.probability)
        self.stats["prob_mutate"].append(self.mutate_op.probability)

        # Local variable to display information on the screen.
        # To avoid cluttering the screen we print info only 10
        # times regardless of the total number of epochs.
        print_interval: int = config.epochs // 10 if config.epochs > 10 else 2

        # Display an information message.
        logger.info("Initial Avg. Fitness = %.4f", avg_fitness_0)

        # Initial time instant.
        time_t0: float = time.perf_counter()

        # Repeat 'epoch' times.
        for i in range(config.epochs):

            # Update current iteration.
            self.iteration = i

            # SELECT the new parents.
            new_parents = self.select_op(self.population)

            # Shuffle the selected parents.
            if config.shuffle:
                self.rng_GA.shuffle(new_parents)
            # _end_def_

            # CROSSOVER/MUTATE to produce the new offsprings.
            self.crossover_mutate(new_parents)

            # Evaluate the fitness value of the new chromosomes.
            _, found_solution = self.evaluate_fitness(new_parents,
                                                      config.parallel)
            # Check for termination.
            if found_solution:
                # Log a warning message.
                logger.warning("%s finished in %d iterations.",
                               self.__class__.__name__, i + 1)

                # Update the current population with the new parents.
                self.apply_replacement(new_parents,
                                       mode=config.replacement_policy)

                # Final update the mean and std in the dictionary.
                avg_fitness_0, _ = self.update_stats(self.population_fitness())

                # Exit.
                break
            # _end_if_

            # Check if 'corrections' are enabled.
            if config.correction:
                self.correct_genome(new_parents)
            # _end_if_

            # Update the current population with the new parents.
            self.apply_replacement(new_parents,
                                   mode=config.replacement_policy)

            # Update the fitness list to ensure consistency.
            fit_list_i = self.population_fitness()

            # Update the mean and std in the dictionary.
            avg_fitness_i, std_fitness_i = self.update_stats(fit_list_i)

            # Log the information message.
            if config.verbose and (i % print_interval) == 0:
                logger.info("Epoch: %5d -> Avg. Fitness = %.4f, Spread = %.4f",
                            i + 1, avg_fitness_i, std_fitness_i)
            # _end_if_

            # Check for the maximum function evaluations.
            if config.f_max_eval is not None and\
                    self.f_evals >= config.f_max_eval:
                # Log a warning message.
                logger.warning("%s reached the maximum number of function evaluations: %d",
                               self.__class__.__name__, config.f_max_eval)

                # Final update the mean value.
                avg_fitness_0 = avg_fitness_i

                # Exit.
                break
            # _end_if_

            # Check for convergence.
            if config.f_tol is not None and isclose(avg_fitness_i,
                                                    avg_fitness_0,
                                                    abs_tol=config.f_tol):
                # Display a warning message.
                logger.warning("%s converged in %d iterations.",
                               self.__class__.__name__, i + 1)

                # Final update the mean value.
                avg_fitness_0 = avg_fitness_i

                # Exit.
                break
            # _end_if_

            # Check the adaptive flag.
            if config.adapt_probs:
                # Compute the current average Hamming distance.
                avg_distance = average_hamming_distance(self.population)

                # Update the genetic probabilities.
                if self.adapt_probabilities(threshold=avg_distance):
                    # Store the updated crossover and mutation probabilities.
                    self.stats["prob_crossx"].append(self.crossx_op.probability)
                    self.stats["prob_mutate"].append(self.mutate_op.probability)
            # _end_if_

            # Update the average value for the next iteration.
            avg_fitness_0 = avg_fitness_i
        # _end_for_

        # Final time instant.
        time_tf: float = time.perf_counter()

        # Display the final average fitness value.
        logger.info("Final: Avg. Fitness = %.4f", avg_fitness_0)

        # Print final duration in seconds.
        print(f"Elapsed time: {(time_tf - time_t0):.3f} seconds.")
    # _end_def_

# _end_class_

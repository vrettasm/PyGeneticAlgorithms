"""
Description:

    Includes auxiliary functions and dataclasses used throughout pygenalgo.

Author:
    Michail D. Vrettas, PhD

Email:
    michail.vrettas@gmail.com

Metadata:
    License: GPL-3
"""
from math import isfinite
from typing import Callable
from functools import lru_cache
from itertools import zip_longest
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pygenalgo.genome.chromosome import Chromosome

# Public interface.
__all__ = ["average_hamming_distance", "correct_chromosomes",
           "unique_pairs", "SubPopulation", "Probability"]

@lru_cache(maxsize=64)
def unique_pairs(n_size: int) -> int:
    """
    Computes the number of unique pairs among 'n_size'
    distinct numbers by using the combination formula
    for choosing 2 items from a set.

    :param n_size: the number of 'distinct' numbers.

    :return: the 'n choose 2', or C(n, 2).
    """
    # Sanity check #1.
    if isinstance(n_size, bool) or not isinstance(n_size, int):
        raise TypeError("'n_size' must be an integer.")
    # _end_if_

    # Sanity check #2.
    if n_size <= 1:
        raise ValueError("'n_size' must be more than one.")
    # _end_if_

    return n_size * (n_size - 1) // 2
# _end_def_

def _average_hamming_distance_vcl(population: list[Chromosome],
                                  normal: bool = True) -> float:
    """
    Computes the average Hamming distance of a population with
    variable chromosome lengths (VCL). This is used internally
    by the average_hamming_distance function, when the genomes
    have variable lengths.

    Even though this implementation covers also the case with
    equal chromosome lengths, it should be avoided because it
    is O(N^2 * L) where:
    - N: number of chromosomes
    - L: length of chromosomes.

    :param population: List(Chromosome) the population we want
                       to compute the average Hamming distance.

    :param normal: (bool) if True the average distance will be
                    normalized.

    :return: (float) the total number of differences, in the genes,
             divided by the total number of genes compared.
    """
    # Get the number of the chromosomes.
    n_chromosomes: int = len(population)

    # Initialize the counters.
    total_diffs: int = 0
    total_genes_compared: int = 0

    # Here we sum the Hamming distances for all unique
    # pairs of chromosomes (to avoid double counting).
    for i in range(n_chromosomes):
        # Local copy of i-th genome.
        genome_i = population[i].genome

        # Get its length.
        len_i = len(genome_i)

        for j in range(i + 1, n_chromosomes):
            # Local copy of j-th genome.
            genome_j = population[j].genome

            # Get its length.
            len_j = len(genome_j)

            # Add the length of the longer chromosome.
            total_genes_compared += max(len_i, len_j)

            # Count the differences.
            total_diffs += sum(
                k != l for k, l in zip_longest(genome_i, genome_j,
                                               fillvalue=None)
            )
    # _end_for_

    # Sanity check 3: Ensure we actually compared genes.
    if total_genes_compared == 0:
        raise RuntimeError("All chromosomes in the population are empty!")
    # _end_if_

    # Calculate final distance based on normal flag.
    if normal:
        # Normalized: Total differences divided
        # by the total gene positions counted.
        return total_diffs / total_genes_compared

    # Absolute: Average number of differences
    # per unique pair.
    return total_diffs / unique_pairs(n_chromosomes)
# _end_def_

def average_hamming_distance(population: list[Chromosome],
                             normal: bool = True) -> float:
    """
    Computes the average Hamming distance of the input population.
    This is used to measure the similarity in the whole population
    of chromosomes. The complexity is O(N * L), but works only when
    all the chromosomes have the same length. If they are not, then
    the slower version is called _average_hamming_distance_vcl().

    - N: number of chromosomes
    - L: length of chromosomes.

    :param population: List(Chromosome) the population we want to compute
                       the average Hamming distance.

    :param normal: (bool) flag that requires the return of the normalized
                   average distance.

    :return: (float) the total number of differences in the genes, divided
             by the total number of genes compared.
    """

    # Sanity check 1: This should never happen!
    if not population:
        raise RuntimeError("Population list is empty!")
    # _end_if_

    # Get the number of the chromosomes.
    n_chromosomes: int = len(population)

    # Sanity check 2: This should be rare!
    if n_chromosomes < 2:
        return 0.0
    # _end_if_

    # Extract all genomes.
    genomes: list = [c.genome for c in population]

    # Extract all lengths.
    all_lengths: list[int] = [len(g) for g in genomes]

    # Fast path: all lengths are equal
    # (this is the most common case).
    if all(l == all_lengths[0] for l in all_lengths):
        # Get the size of the genome.
        n_genes = all_lengths[0]

        # Sanity check.
        if n_genes == 0:
            raise RuntimeError("All chromosomes in the population are empty!")

        # Initialize counter.
        total_diffs: int = 0

        # This is true because all chromosomes
        # have the same length.
        total_pairs: int = unique_pairs(n_chromosomes)

        for i in range(n_genes):
            # Initialize inner counter.
            counts = defaultdict(int)

            # Count how many times the same gene
            # appears in the i-th position.
            for g in genomes:
                counts[g[i]] += 1

            # Reset the counter.
            equal_pairs: int = 0

            # For each entry in the counts
            # update the equal pairs counter.
            for cnt in counts.values():
                equal_pairs += cnt * (cnt - 1) // 2

            # Update the total differences.
            total_diffs += (total_pairs - equal_pairs)
        # _end_for_

        # Compute the total genes compared.
        total_genes_compared = n_genes * total_pairs

        # Return according to the normal flag.
        if normal:
            return total_diffs / total_genes_compared

        # Absolute return statement.
        return total_diffs / total_pairs
    # _end_if_

    # Fallback: variable chromosome length (rare case).
    return _average_hamming_distance_vcl(population, normal)
# _end_def_

def correct_chromosomes(input_population: list[Chromosome],
                        fit_func: Callable) -> tuple[int, int]:
    """
    Check the population  for invalid genes and correct them by applying directly
    the random method. It is assumed that the random method of the Gene is always
    returning a 'valid' value for the Gene. After that we need to re-evaluate the
    chromosome to update its fitness.

    :param input_population: List(Chromosome) the population we want to apply
                             corrections (if applicable).

    :param fit_func: callable fitness function.

    :return: the number of corrected genes and the additional function evaluations.
    """
    # Holds the number of the corrected chromosomes.
    corrections_counter: int = 0

    # Counts the additional function evaluations.
    f_eval_counter: int = 0

    # Go through all the chromosomes of the input population.
    for chromosome in input_population:

        # Holds the corrected genes.
        corrected_genes: int = 0

        # Go through every Gene in the chromosome.
        for gene in chromosome:

            # Check for validity.
            if not gene.is_valid or gene.value is None:

                # Call the gene's random function.
                gene.random()

                # Update the status of the gene.
                gene.is_valid = True

                # Update the counter.
                corrected_genes += 1
        # _end_for_

        # Check if there were any gene corrections.
        if corrected_genes > 0:

            # Update the total corrections counter.
            corrections_counter += corrected_genes

            # Re-evaluate the fitness of the chromosome.
            results = fit_func(chromosome)

            # Assign the new fitness value.
            chromosome.fitness = results["f_value"]

            # Increase counter by one.
            f_eval_counter += 1
    # _end_for_

    # Return the total number of corrected genes along
    # with the count of additional function evaluations.
    return corrections_counter, f_eval_counter
# _end_def_

@dataclass(init=True, slots=True)
class SubPopulation:
    """
    Auxiliary class container used in the IslandModelGA
    to hold all the subpopulations (one on each island).
    """

    # SubPopulation ID.
    pop_id: int

    # List of chromosomes.
    population: list = field(default_factory=list[Chromosome])

    @property
    def id(self) -> int:
        """
        Accessor (getter) of the id parameter.

        :return: the id value.
        """
        return self.pop_id
    # _end_def_

    def __len__(self) -> int:
        """
        Accessor of the total length of the population.

        :return: the length (int) of the population.
        """
        return len(self.population)
    # _end_def_

    def __iter__(self) -> Iterator[Chromosome]:
        """
        Returns an iterator over the population.

        :return: an iterator of Chromosome.
        """
        return iter(self.population)
    # _end_def_

    def __getitem__(self, index: int) -> Chromosome:
        """
        Returns the reference of the Chromosome at position index.

        :param index: (int) position of chromosome to return.
        """
        return self.population[index]
    # _end_def_

    def __setitem__(self, index: int, item: Chromosome) -> None:
        """
        Sets the input Chromosome in the index position
        inside the (sub) population.

        :param index: (int) position in the population.

        :param item: Chromosome to attach to the new position.
        """
        self.population[index] = item
    # _end_def_

    def __contains__(self, item: Chromosome) -> bool:
        """
        Check for membership.

        :param item: an input Chromosome that we want to check
        if it exists in general population.

        :return: true if the 'item' belongs in the population.
        """
        return item in self.population
    # _end_def_
# _end_class_

@dataclass(frozen=True, slots=True)
class Probability:
    """
    Auxiliary class that models a probability value.
    """

    # The probability value.
    value: float

    def __post_init__(self) -> None:
        """
        Make sure the probability value has the correct
        type (float) and its value is between 0 and 1.

        :return: None.
        """
        # Sanity check (correct type).
        if not isinstance(self.value, (float, int)) or \
                isinstance(self.value, bool):
            raise TypeError(f"Probability must be a float, not {self.value}.")

        # Convert the value to float.
        tmp_value: float = float(self.value)

        # Sanity check (finite value).
        if not isfinite(tmp_value):
            raise ValueError(f"Probability must be finite, not {tmp_value}.")

        # Sanity check (correct range).
        if not 0.0 <= tmp_value <= 1.0:
            raise ValueError(f"The probability value {tmp_value} "
                             f"is not within valid range [0, 1]. ")

        # Ensure that the object's value is float.
        object.__setattr__(self, "value", tmp_value)
    # _end_def_

    def __str__(self) -> str:
        """
        The value of probability as string.

        :return: a string with the probability value.
        """
        return str(self.value)
    # _end_def_

    def __repr__(self) -> str:
        """
        A string representation of the probability.

        :return: a string Probability(value).
        """
        return f"Probability({self.value})"
    # _end_def_

# _end_class_

""" Polynomial mutator (PM-eta) module. """
import warnings

# Third party imports.
from numpy.typing import NDArray, ArrayLike

# Custom code imports.
from pygenalgo.utils.utilities import clamp
from pygenalgo.genome.chromosome import Chromosome
from pygenalgo.operators.mutation.mutate_operator import MutationOperator


class PolynomialMutator(MutationOperator):
    """
    Description:

        Polynomial mutator (PM-eta), mutates the chromosome by adjusting the
        values of genes according to a polynomial distribution. This results
        in a more controlled and smoother alteration of values.
    """

    def __init__(self, mutate_probability: float = 0.1,
                 eta_pm: float = 20.0,
                 lower_lim: ArrayLike = None,
                 upper_lim: ArrayLike = None) -> None:
        """
        Construct a 'PolynomialMutator' object with a given probability value.

        :param mutate_probability: (float).

        :param eta_pm: (float) the distribution index for polynomial mutation.
                        Higher values mean smaller perturbations (more local
                        search).

        :param lower_lim: (ArrayLike) lower limit values for the genes.

        :param upper_lim: (ArrayLike) upper limit values for the genes.
        """
        # Call the super constructor with the provided initial value.
        super().__init__(mutation_probability=mutate_probability)

        # Validate the bounds.
        lower_lim, upper_lim = self.validate_bounds(lower_lim,
                                                    upper_lim)
        # Ensure eta_pm parameter is float.
        eta_pm = float(eta_pm)

        # Hard constraint.
        if eta_pm <= 0.0:
            raise ValueError(f"{self.__class__.__name__}: eta_pm must be > 0")
        # _end_if_

        # Soft warning for impractical ranges.
        if eta_pm > 150.0:
            warnings.warn(f"{self.__class__.__name__}: eta_pm ({eta_pm}) "
                          f"is exceptionally high.",UserWarning)
        # _end_if_

        # Assign variables to the _items placeholder.
        self._items: tuple[float, NDArray, NDArray] = (
            eta_pm, lower_lim, upper_lim
        )
    # _end_def_

    def _calculate_mutation_delta(self, old_value: float,
                                  xl: float, xu: float) -> float:
        """
        Helper method to calculate the polynomial mutation
        perturbation factor (delta_q).

        :param old_value: (float).
        :param xl: (float).
        :param xu: (float).
        :return: (float).
        """
        # Compute the span.
        bound_span: float = xu - xl

        # Quick exit:
        # Prevent division by zero if bounds match.
        if bound_span == 0:
            return 0.0
        # _end_if_

        # Extract the model parameter.
        eta_pm = self._items[0]

        # Generate a random number in [0, 1).
        rand_u = self.rng.random()

        # Mutation power value.
        m_power = 1.0 / (eta_pm + 1.0)

        if rand_u <= 0.5:
            # Normalize variable to [0, 1] distance to bounds.
            delta1 = (old_value - xl) / bound_span
            base_ratio = 1.0 - delta1
            val = 2.0 * rand_u + (1.0 - 2.0 * rand_u) * (base_ratio ** (eta_pm + 1.0))

            # Return delta (the perturbation factor).
            return (val ** m_power) - 1.0
        # _end_if_

        # Normalize variable to [0, 1] distance to bounds.
        delta2 = (xu - old_value) / bound_span
        base_ratio = 1.0 - delta2
        val = 2.0 * (1.0 - rand_u) + 2.0 * (rand_u - 0.5) * (base_ratio ** (eta_pm + 1.0))

        # Return delta (the perturbation factor).
        return 1.0 - (val ** m_power)
    # _end_def_

    def mutate(self, individual: Chromosome) -> None:
        """
        Perform the mutation operation by adjusting the values
        of genes according to a polynomial distribution.

        :param individual: (Chromosome).

        :return: None.
        """
        # If the mutation probability is higher than
        # a uniformly random value, make the changes.
        if self.is_operator_applicable():
            # Select a random position in the chromosome.
            idx: int = self.rng.integers(len(individual), dtype=int)

            # Extract the bounds from the placeholder.
            _, x_lower, x_upper = self._items

            # Local bounds lookups.
            xl, xu = x_lower[idx], x_upper[idx]

            # Copy the old value of the Gene.
            old_value: float = individual[idx].value

            # Calculate new value using the helper.
            delta_q: float = self._calculate_mutation_delta(old_value, xl, xu)

            # Update old gene value.
            new_value = old_value + delta_q * (xu - xl)

            # Update and finalize
            individual[idx].value = clamp(new_value, xl, xu)

            # Finalize the mutation.
            self._finalize_mutation(individual)
    # _end_def_

# _end_class_

""" Run Config module. """
from dataclasses import dataclass
from typing import Optional, Literal
from collections.abc import Collection

# Public interface.
__all__ = ["RunConfig"]

# Define allowed replacement policies.
ReplacementMode = Literal["random", "worst", "mixed"]
VALID_REPLACEMENT_POLICIES: frozenset[str] = frozenset({"random", "mixed", "worst"})


@dataclass(frozen=True, slots=True)
class RunConfig:
    """
    Auxiliary dataclass to set the configuration parameters
    for all the GA engines.
    """

    # Number of iterations.
    epochs: int = 100
    '''
    Maximum number of iterations in the evolution process.
    '''

    # Algorithmic settings.
    elitism: bool = True
    '''
    If enabled then the chromosome with the highest fitness
    will always be copied unaltered to the next generation.
    '''

    shuffle: bool = True
    '''
    If enabled it will shuffle the population after
    the selection process. Default is set to True.
    '''

    correction: bool = False
    '''
    If enabled it will check the validity of the population
    at the gene level and attempt to correct the genome by
    calling the random() method of the flawed gene.
    '''

    adapt_probs: bool = False
    '''
    If enabled it will allow the crossover and mutation probabilities
    to adapt according to the convergence of the population to a single
    solution. Default is set to False.
    '''

    only_the_best: bool = False
    '''
    If enabled it will construct the new generation (i.e. the new population)
    using only the best chromosomes between the offsprings and their parents.
    '''

    # SSGA settings.
    num_parents: Optional[int] = 2
    '''
    Set the number of parents to two (steady state GA version only).
    '''

    replacement_policy: ReplacementMode = "mixed"
    '''
    Set the replacement policy for the new parents (steady state GA version only).
    '''

    # Runtime settings.
    parallel: bool = False
    '''
    Enables parallel computation of the fitness function.
    '''

    verbose: bool = False
    '''
    If 'True' it will display periodically information about
    the current average fitness and spread of the population.
    '''

    # Stop criteria.
    f_tol: Optional[float] = None
    '''
    Tolerance in the difference between the average values of two
    consecutive populations. It is used to determine the convergence
    of the population. If this value is None (default) the algorithm
    will terminate using the epochs value.
    '''

    f_max_eval: Optional[int] = None
    '''
    Sets an upper limit of function evaluations. If this number is
    exceeded the genetic algorithm will terminate.
    '''

    # Migration ONLY parameters.
    allow_migration: bool = False
    '''
    If enabled it will allow the migration of the best individuals
    among the different co-evolving island populations.
    '''

    n_periods: int = 10
    '''
    The number of times that we will break the main evolution to allow
    for chromosomes to migrate. This setting is used only when the option
    allow_migration == True. Otherwise, is ignored.
    '''

    @staticmethod
    def _check_bool(name: str, var: bool) -> None:
        """
        Helper method to check if a value is True or False.

        :param name: variable name.
        :param var: variable value.
        :return: None.
        """
        if not isinstance(var, bool):
            raise TypeError(f"{name} must be bool, "
                            f"got {type(var).__name__}.")
    # _end_def_

    @staticmethod
    def _check_int_positive(name: str, var: Optional[int]) -> None:
        """
        Helper method to check if a value is a positive integer.

        :param name: variable name.
        :param var: variable value.
        :return: None.
        """
        # Sanity check 1.
        if var is None:
            return

        # Sanity check 2.
        # NOTE: In Python bool is a subclass of int!
        if not isinstance(var, int) or isinstance(var, bool):
            raise TypeError(f"{name} must be int, "
                            f"got {type(var).__name__}.")
        # Sanity check 3.
        if var <= 0:
            raise ValueError(f"{name} must be positive, "
                             f"got {var}.")
    # _end_def_

    @staticmethod
    def _check_float_non_negative(name: str, var: Optional[float | int]) -> None:
        """
        Helper method to check if a value is a non-negative float.

        :param name: variable name.
        :param var: variable value.
        :return: None.
        """
        # Sanity check 1.
        if var is None:
            return

        # Sanity check 2.
        # NOTE: In Python bool is a subclass of int!
        if not isinstance(var, (float, int)) or isinstance(var, bool):
            raise TypeError(f"{name} must be float or int, "
                            f"got {type(var).__name__}.")
        # Sanity check 3.
        if var < 0.0:
            raise ValueError(f"{name} must be non-negative, "
                             f"got {var}.")
    # _end_def_

    @staticmethod
    def _check_str_in_set(name: str, var: str, valid_values: Collection[str]) -> None:
        """
        Helper method to check if a string value belongs to a set of valid options.

        :param name: variable name.
        :param var: variable value.
        :param valid_values: allowed string values.
        :return: None.
        """
        # Sanity check 1: Type validation.
        if not isinstance(var, str):
            raise TypeError(f"{name} must be str, "
                            f"got {type(var).__name__}.")

        # Sanity check 2: Value validation.
        if var not in valid_values:
            raise ValueError(f"{name} must be in {list(valid_values)}, got '{var}'.")
    # _end_def_

    def __post_init__(self) -> None:
        """
        Post initialization checks.

        :return: None.
        """

        # Check bool parameters.
        self._check_bool("elitism", self.elitism)
        self._check_bool("shuffle", self.shuffle)
        self._check_bool("verbose", self.verbose)
        self._check_bool("parallel", self.parallel)
        self._check_bool("correction", self.correction)
        self._check_bool("adapt_probs", self.adapt_probs)
        self._check_bool("only_the_best", self.only_the_best)
        self._check_bool("allow_migration", self.allow_migration)

        # Check integer parameters.
        self._check_int_positive("epochs", self.epochs)
        self._check_int_positive("n_periods", self.n_periods)
        self._check_int_positive("f_max_eval", self.f_max_eval)
        self._check_int_positive("num_parents", self.num_parents)

        # Check float parameters.
        self._check_float_non_negative("f_tol", self.f_tol)

        # Check string parameters.
        self._check_str_in_set("replacement_policy",
                               self.replacement_policy,
                               VALID_REPLACEMENT_POLICIES)

        # Check for incompatible options.
        if self.shuffle and self.only_the_best:
            raise ValueError(f"{self.__class__.__name__}: You can't have both "
                             f"'shuffle' and 'only_the_best' options enabled.")
    # _end_def_
# _end_class_

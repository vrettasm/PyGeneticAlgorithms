""" Island manager module. """
from pygenalgo.operators.genetic_operator import GeneticOperator


class IslandManager:
    """
    Island manager class is used to manage the operators in the IslandModelGA.
    It helps by keeping all the relevant operators in one list and then using
    an index (idx), that is assigned uniquely to each island, to perform  the
    correct operation.

    The supported operators are: IslandMutator, IslandSelector, IslandCrossover.
    """

    # Object variables (specific for the IslandManager).
    __slots__ = ("_operators", "_idx", "_max_len")

    def __init__(self, operators: list[GeneticOperator]) -> None:
        """
        Construct a 'IslandManager' object.

        :param operators: a list of genetic operators.

        :return: None.
        """
        # Sanity check.
        if not operators:
            raise ValueError(f"{self.__class__.__name__}: "
                             f"operators list is missing or empty.")
        # _end_if_

        # Shallow copy the operators list.
        self._operators: list[GeneticOperator] = list(operators)

        # Cache the length of the list.
        self._max_len: int = len(operators)

        # Initialize the index to an invalid value
        # that will case an error if it is called.
        self._idx: int = self._max_len + 1
    # _end_def_

    @property
    def operators_list(self) -> list[GeneticOperator]:
        """
        Accessor (getter) of the genetic operator list.

        :return: the operators list.
        """
        return self._operators
    # _end_def_

    @property
    def idx(self) -> int:
        """
        Accessor (getter) of the genetic operator index.

        :return: the index of the genetic operator.
        """
        return self._idx
    # _end_def_

    @property
    def operator(self) -> GeneticOperator:
        """
        Shortcut for the return of the genetic
        operator at position idx.

        :return: the GeneticOperator at idx.
        """
        return self._operators[self._idx]
    # _end_def_

    @idx.setter
    def idx(self, new_idx: int) -> None:
        """
        Set the pointer to the genetic operator that
        we want to execute.

        :param new_idx: the index of the genetic operator.

        :return: None.
        """
        # Ensure correct type.
        if isinstance(new_idx, bool) or not isinstance(new_idx, int):
            raise TypeError(f"{self.__class__.__name__}: "
                            f"new index must be an integer.")
        # _end_if_

        # Sanity check.
        if new_idx < 0 or new_idx >= self._max_len:
            raise IndexError(f"{self.__class__.__name__}: "
                             f"new index is out of range. ")
        # _end_if_

        # Update the index.
        self._idx = new_idx
    # _end_def_

    def get_all_counters(self) -> dict:
        """
        Accessor (getter) of the application counter from all
        the internal mutators. This is mostly to verify that
        everything is working as expected.

        :return: a dictionary with the counter calls for all
                 genetic operator methods.
        """
        return {
            f"{n}-{gen_op.__class__.__name__}": gen_op.counter
            for n, gen_op in enumerate(self._operators)
        }
    # _end_def_

    def reset_island_counters(self) -> None:
        """
        Resets the internal genetic operators counters.

        :return: None.
        """
        # Clear all the counters.
        for op in self._operators:
            op.reset_counter()
    # _end_def_

# _end_class_

""" Gene module. """
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

# Third party imports.
from numpy import (ndarray,
                   array_equal,
                   ascontiguousarray)

from numpy.typing import NDArray

# Public interface.
__all__ = ["Gene"]


class Gene:
    """
    Description:

        This is the main class that encodes the data of a single Gene in the chromosome.
        The class encapsulates not only the data, but also the way that this gene can be
        mutated using a random function. This Gene can be from a single 'bit' to a whole
        image. This way provides us with flexibility to parameterize the chromosome with
        different "kinds of genes" each one responsible for a specific function.
    """

    # Auxiliary tuple.
    _IMMUTABLE_TYPES: tuple[Any, ...] = (
        int, float, complex, str, bytes, bool, type(None)
    )

    # Auxiliary tuple.
    _ARRAY_LIKE_TYPES: tuple[Any, ...] = (
        ndarray, list, tuple
    )

    # Object variables.
    __slots__ = ("_datum", "_func", "_valid")

    def __init__(self, datum: Any, func: Callable, valid: bool = True) -> None:
        """
        Initialize a Gene object.
        
        :param datum: Datum holds a reference of the gene-data structure.
        
        :param func: This 'private' function is used in the 'random()' method
                     to be used by the mutation operators.
        
        :param valid: This flag is used to set the Gene as valid or invalid.
        """
        # Copy the data reference.
        self._datum: Any = datum

        # Sanity check.
        if not callable(func):
            raise TypeError(f"{self.__class__.__name__}: Random function is not callable.")
        # _end_if_

        # Get the random function.
        self._func: Callable = func

        # Sanity check.
        if not isinstance(valid, bool):
            raise TypeError(f"{self.__class__.__name__}: valid must be bool.")
        # _end_if_

        # Copy the valid flag. Note that if the _datum field
        # is set to None, the Gene is automatically invalid.
        self._valid: bool = False if self._datum is None else valid
    # _end_def_

    @property
    def value(self) -> Any:
        """
        Accessor (getter) of the data reference.

        :return: the datum value.
        """
        return self._datum
    # _end_def_

    @value.setter
    def value(self, new_value: Any) -> None:
        """
        Accessor (setter) of the data.

        :return: None.
        """
        # Assign the new value.
        self._datum = new_value

        # Enforce Gene validity.
        if new_value is None:
            self._valid = False
    # _end_def_

    @property
    def func(self) -> Callable:
        """
        Accessor (getter) of the gene function reference.

        :return: the _func reference.
        """
        return self._func
    # _end_def_

    @property
    def is_valid(self) -> bool:
        """
        Accessor (getter) of the validity parameter.

        :return: the valid value.
        """
        return self._valid
    # _end_def_

    @is_valid.setter
    def is_valid(self, new_value: bool) -> None:
        """
        Accessor (setter) of the validity flag.

        :param new_value: (bool).
        """
        # Check for the correct type.
        if not isinstance(new_value, bool):
            raise TypeError(f"{self.__class__.__name__}: Validity flag "
                            f"should be bool: {new_value.__class__.__name__}.")
        # _end_if_

        if self._datum is None and new_value:
            raise ValueError(f"{self.__class__.__name__}:"
                             f"A Gene with value None cannot be valid.")
        # _end_if_

        # Update the flag value.
        self._valid = new_value
    # _end_def_

    def random(self) -> None:
        """
        This method should be different for each type of Gene. It describes
        how a specific type of Gene creates a random version of itself. The
        main  idea is that inside the Chromosome, each Gene can represent a
        very different concept of the  problem solution, so its Gene should
        have its own way to perform random mutation.

        This way by calling on the random() method, each Gene will know how
        to mutate itself without breaking any rules/constraints.

        :return: None.
        """
        # Use the random function to set a new value at the data.
        self._datum = self._func()

        # Ensure the valid flag is set accurately.
        self._valid = self._datum is not None
    # _end_def_

    def flip(self) -> None:
        """
        This method flips the value of the gene data. It is used only by the
        FlipMutator operator for problems where the chromosome is represented
        by a list of bits.

        1)  1 -> 0
        2)  0 -> 1

        :return: None.
        """
        # Sanity check.
        if self._datum not in (0, 1):
            raise ValueError("Gene value must be 0 or 1.")
        # _end_if_

        # Flip the current gene value.
        self._datum = 1 - self._datum
    # _end_def_

    def clone(self) -> Gene:
        """
        Makes a duplicate (clone) of the self
        object.

        :return: a (deep) clone of the object.
        """
        # Avoid costly deepcopy if datum is immutable.
        if isinstance(self._datum, Gene._IMMUTABLE_TYPES):
            return Gene(self._datum, self._func, self._valid)

        # Default (safe but slow) deepcopy.
        return Gene(deepcopy(self._datum), self._func, self._valid)
    # _end_def_

    def __eq__(self, other: object) -> bool:
        """
        When we compare two Genes we care only about
        the data they hold.

        :param other: the second object we want to compare.

        :return: true or false.
        """
        # Make sure both items are Gene.
        if not isinstance(other, Gene):
            return NotImplemented
        # _end_if_

        # Check if they are the same instance.
        if self is other:
            return True
        # _end_if_

        # Local copy of _datum fields.
        a = self._datum
        b = other._datum

        # In case of NumPy arrays / lists or tuples.
        if (isinstance(a, Gene._ARRAY_LIKE_TYPES) or
                isinstance(b, Gene._ARRAY_LIKE_TYPES)):
            return bool(array_equal(a, b))
        # _end_if_

        # Make the comparison.
        return bool(a == b)
    # _end_def_

    def __hash__(self) -> int:
        """
        Auxiliary method to hash the Gene object.

        :return: the hash value of the datum.
        """
        # Local copy of _datum field.
        data = self._datum

        # Extra care for array like objects.
        if isinstance(data, Gene._ARRAY_LIKE_TYPES):
            # Ensure the data are continuous.
            array: NDArray = ascontiguousarray(data)

            # Convert everything to python scalars.
            values: list = array.ravel(order="C").tolist()

            return hash(
                ("array_like", array.shape, tuple(values))
            )
        # _end_if_

        # Raises TypeError if data is not hashable.
        return hash(data)
    # _end_def_

    def __str__(self) -> str:
        """
        Override to print a readable string presentation of the object.

        :return: a string representation of a Gene object.
        """
        return f"{self.__class__.__name__}: datum={self._datum}"
    # _end_def_

    def __repr__(self) -> str:
        """
        Repr operator is called when a string representation
        is needed that can be evaluated.

        :return: Gene().
        """
        return (f"{self.__class__.__name__}(datum={self._datum},"
                f" func={self._func}, valid={self._valid})")
    # _end_def_

    def __copy__(self):
        """
        This custom method overrides the default copy method
        and is used when we call the copy() method on a class
        object.

        :return: a (shallow) copy of the self object.
        """
        # Return the new copy.
        return Gene(self._datum, self._func, self._valid)
    # _end_def_

    def __deepcopy__(self, memo: dict[int, Any]) -> Gene:
        """
        This custom method overrides the default deepcopy method
        and is used when we call the "clone" method of the class.

        :param memo: dictionary of objects already copied during
                     the current copying pass.

        :return: a new identical "clone" of the self object.
        """
        # Create a new instance.
        new_object = Gene.__new__(Gene)

        # Don't copy self reference.
        memo[id(self)] = new_object

        # Avoid deepcopy if it is not necessary.
        if isinstance(self._datum, Gene._IMMUTABLE_TYPES):
            # Simple copy of the datum.
            new_object._datum = self._datum
        else:
            # Deepcopy ONLY the datum because it
            # might be a complex mutable object.
            new_object._datum = deepcopy(self._datum, memo)
        # _end_if_

        # Simply copy the function handle.
        new_object._func = self._func

        # Simply copy the boolean flag.
        new_object._valid = self._valid

        # Return identical instance.
        return new_object
    # _end_def_

# _end_class_

""" Genetic Operator module. """
from threading import Lock
from functools import wraps
from operator import attrgetter
from typing import (Any, Callable, Optional)

# Third party imports.
from numpy import asarray, isinf, isnan
from numpy.typing import ArrayLike, NDArray
from numpy.random import default_rng, Generator

# Custom code imports.
from pygenalgo.utils.auxiliary import Probability

# Public interface.
__all__ = ["GeneticOperator", "increase_counter"]


def increase_counter(method: Callable[..., Any]) -> Callable[..., Any]:
    """
    Decorator function that is used in the derived
    classes main operation to increase the counter
    by one.

    :param method: that we wrap its functionality.

    :return: the wrapper function.
    """

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        """
        NOTE: We do not do any kind of error handling in here
        because if the method fails (exit with an error) then
        the counter value will be useless.
        """
        # Run the wrapped method.
        result = method(self, *args, **kwargs)

        # Increase the counter.
        self.inc_counter()

        # Return the output.
        return result
    # _end_def_
    return wrapper
# _end_def_


class GeneticOperator:
    """
    Description:

        Provides the parent class (interface) for a Genetic Operator.
        This class includes the common variables, such as the probability
        and the application counter, along with access to them.

        All genetic operators (Selection, Crossover, Mutation, Migration)
        should inherit this class.
    """

    _rng: Generator = default_rng()
    """
    Random Number Generator for the whole class.
    """

    _iteration: int = 0
    """
    Provides access of the iteration value  to every genetic operator.
    We want all the genetic operators to be able to use the same exact
    value for this parameter.
    """

    # Define once at the class level to avoid recreation per call.
    _KEY_SORT: Callable = attrgetter("fitness")

    # Object variables.
    __slots__ = ("_probability", "_counter", "_lock", "_items")

    def __init__(self, probability: float) -> None:
        """
        Construct a 'GeneticOperator' object with a given
        probability value.

        :param probability: (float) in [0, 1].
        """
        # Assign the value.
        self._probability: Probability = Probability(probability)

        # Initialize the application counter to zero.
        self._counter: int = 0

        # Initialize a thread lock.
        self._lock: Lock = Lock()

        # Place holder.
        self._items: Optional[Any] = None
    # _end_def_

    @classmethod
    def set_seed(cls, new_seed=None) -> None:
        """
        Sets a new seed for the random number generator.

        :param new_seed: New seed value (default=None).

        :return: None.
        """
        # Re-initialize the class variable.
        cls._rng = default_rng(seed=new_seed)
    # _end_def_

    @property
    def iteration(self) -> int:
        """
        Accessor (getter) of the iteration parameter.

        :return: the iteration value.
        """
        return GeneticOperator._iteration
    # _end_def_

    @classmethod
    def set_iteration(cls, value: int) -> None:
        """
        Accessor (setter) of the iteration value.

        :param value: (int).
        """
        # Check for the correct type.
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{cls.__name__}: iteration must be an int; "
                            f"got {type(value).__name__}.")
        # _end_if_

        # Check for value.
        if value < 0:
            raise ValueError(f"{cls.__name__}: iteration must "
                             f"be non-negative; got {value}.")
        # _end_if_

        # Update the iteration value.
        GeneticOperator._iteration = value
    # _end_def_

    @property
    def items(self) -> Optional[Any]:
        """
        Accessor (getter) of the _items container.

        :return: _items (if any).
        """
        return self._items
    # _end_def_

    @property
    def counter(self) -> int:
        """
        Accessor (getter) of the application counter.

        :return: the int value of the counter variable.
        """
        return self._counter
    # _end_def_

    def reset_counter(self) -> None:
        """
        Sets the counter value to zero.

        :return: None.
        """
        # Protect operator counter.
        with self._lock:
            self._counter = 0
    # _end_def_

    def inc_counter(self) -> None:
        """
        Increase the counter value by one. This is applied
        after each application of the genetic operator.

        :return: None.
        """
        # Protect operator counter.
        with self._lock:
            self._counter += 1
    # _end_def_

    @property
    def probability(self) -> float:
        """
        Accessor (getter) of the probability.

        :return: the float value of the probability.
        """
        return self._probability.value
    # _end_def_

    @probability.setter
    def probability(self, new_value: float) -> None:
        """
        Accessor (setter) of the probability.

        :param new_value: (float) in [0, 1].
        """
        # Create a new Probability(value) object.
        self._probability = Probability(new_value)
    # _end_def_

    @property
    def rng(self) -> Generator:
        """
        Get access of the Class variable (_rng).

        :return: the random number generator.
        """
        return self._rng
    # _end_def_

    def is_operator_applicable(self) -> bool:
        """
        Since to apply a genetic operator we have to check
        it probabilistically, we set the condition in here
        so that the objects inheriting from this class can
        call only this function.

        If the genetic probability is higher than a uniformly
        random value, apply the operator's changes.

        :return: (bool) the output of the: probability > U(0,1).
        """
        # Extract the probability value.
        prob: float = self._probability.value

        # Edge case: 0.0.
        if prob == 0.0:
            return False

        # Edge case: 1.0.
        if prob == 1.0:
            return True

        # Only draw RNG value here.
        return prob > self._rng.random()
    # _end_def_

    def validate_bounds(self,
                        lower_lim: ArrayLike,
                        upper_lim: ArrayLike) -> tuple[NDArray, NDArray]:
        """
        Validate and normalize array-like upper and lower boundaries.

        :param lower_lim: ArrayLike object that contains the lower boundaries.
        :param upper_lim: ArrayLike object that contains the upper boundaries.
        :return: The validated lower and upper boundaries.
        """
        # Make sure the limits are numpy arrays.
        lower_lim = asarray(lower_lim, dtype=float)
        upper_lim = asarray(upper_lim, dtype=float)

        # Check if either array contains zero elements.
        if lower_lim.size == 0 or upper_lim.size == 0:
            raise ValueError(
                f"{self.__class__.__name__}: Boundaries cannot be empty. "
                f"Received lower size {lower_lim.size}, upper size {upper_lim.size}."
            )

        # Match exact structural shape.
        if lower_lim.shape != upper_lim.shape:
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Lower and Upper limits shapes do not match.")

        # Fail fast on NaN values to protect boundary logic.
        if isnan(lower_lim).any() or isnan(upper_lim).any():
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Limits cannot contain NaN values.")

        # Fail fast on Inf values to protect boundary logic.
        if isinf(lower_lim).any() or isinf(upper_lim).any():
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Limits cannot contain Inf values.")

        # Check if the boundaries are set correctly.
        if (upper_lim <= lower_lim).any():
            raise ValueError(f"{self.__class__.__name__}: "
                             f"Lower and Upper limits are set incorrectly.")

        # Prevent accidental writing.
        lower_lim.flags.writeable = False
        upper_lim.flags.writeable = False

        # Return the validated arrays.
        return lower_lim, upper_lim
    # _end_def_

    def __str__(self) -> str:
        """
        Description:
            Override to print a readable string presentation of the
            genetic operator object, using the selected parameters.
        """
        # Initialize the string with the class name and its ID.
        str_self = f" {self.__class__.__name__}: ({id(self)})\n"

        # Add all the fields with their values.
        for s in self.__slots__:
            # Skip the _lock representation
            # (not useful and can be noisy)
            if s == "_lock":
                continue
            str_self += (" " + s + ": " +
                         str(getattr(self, s)) + "\n")
        # _end_for_

        # Return the string.
        return str_self
    # _end_def_

    def __repr__(self) -> str:
        """
        Description:
            Override to provide a simple string that’s a valid Python expression
            which could be used to recreate the object: ClassName(_probability).
        """
        return f"{self.__class__.__name__}({self._probability.value})"
    # _end_def_

    def __getstate__(self) -> dict:
        """
        This method is used when "pickling" the object during the parallel execution.
        For multiprocessing backends like 'loky' or 'multiprocessing', the Lock() in
        this object causes problems, since it's not 'pickleable'. Therefore, we have
        to implement our own  getstate method to  exclude the '_lock' feature, while
        preserving all subclass slots and __dict__ attributes.
        """
        # Initialize the state dictionary.
        state: dict[str, Any] = {
            "_probability": self._probability,
            "_counter": self._counter,
            "_items": self._items
        }

        # Include attributes from subclasses that
        # use __dict__ (excluding possible _lock).
        state.update(
            (name, value)
            for name, value in getattr(self, "__dict__", {}).items()
            if name != "_lock"
        )

        # Include slots declared by subclasses.
        for cls in type(self).__mro__:
            # Skip GeneticOperator and Python's built-in
            # base class.
            if cls is GeneticOperator or cls is object:
                continue

            slots = getattr(cls, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)

            for name in slots:
                if name in {"__dict__", "__weakref__", "_lock"}:
                    continue
                try:
                    state[name] = getattr(self, name)
                except AttributeError:
                    # slot was declared but never assigned.
                    pass
        # _end_for_

        return state
    # _end_def_

    def __setstate__(self, state: dict) -> None:
        """
        This method works in tandem with the __getstate__() and used to unpickle the
        object. Since the threading.Lock() is not stored in the 'pickle', we need to
        add a new one upon creation of the new object.
        """
        for attr, value in state.items():
            setattr(self, attr, value)
        # _end_for_

        # Add a NEW lock.
        self._lock: Lock = Lock()
    # _end_def_

# _end_class_

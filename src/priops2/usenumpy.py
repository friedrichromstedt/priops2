# Developed since: August 2026

import threading

""" This module provides ways for ``with:`` contexts wherein the numpy
bindings of ``priops2`` are *disabled* or *enabled*.  Disabling the
``numpy``-related functionality can be useful in cases where the
:class:`Operators` of :mod:`priops2` need to return ``NotImplemented`` in
case that no responsible callable within ``priops2`` was found the
responsible amongst them could implement the operation.  Disabling the
recursion into ``numpy`` comes with the expense of being limited to the
algorithms registered within ``priops2``.

Use like this::

    with priops2.usenumpy.enabled:
        (...)

or::

    with priops2.usenumpy.disabled:
        (...)

The ``with:`` block states are stored in a stack, so the mode of the
previous context is restored when returning from a nested one.

To define the default state outside of any related ``with:`` blocks, two
functions :func:`priops2.usenumpy.default_enable` and
:func:`priops2.usenumpy.default_disable` are provided. """


class Activation:
    """ The class for the activation state stack. """

    def __init__(self):
        self.activations: dict[int, list[bool]] = {}
        self.default_activation: bool = True

    def is_set(self) -> bool:
        ident = threading.current_thread().ident
        assert ident is not None

        if ident in self.activations:
            stack = self.activations[ident]
            return stack[-1]
        else:
            return self.default_activation

    def default_state(self, state: bool) -> None:
        self.default_activation = state

    def enterstate(self, state: bool) -> None:
        ident = threading.current_thread().ident
        assert ident is not None

        self.activations.setdefault(ident, [])
        self.activations[ident].append(state)

    def leavestate(self) -> None:
        ident = threading.current_thread().ident
        assert ident is not None

        self.activations[ident].pop()
        if len(self.activations[ident]) == 0:
            del self.activations[ident]

activation = Activation()

def default_enable() -> None:
    activation.default_state(True)
def default_disable() -> None:
    activation.default_state(False)


class State:
    """ Instances of this class can be used as ``with:`` context
    managers, entering the *state* given at initialisation time, and
    removing it from the stack on exit. """

    def __init__(self, activation: Activation, state: bool):
        self.activation = activation
        self.state = state

    def __enter__(self):
        self.activation.enterstate(self.state)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.activation.leavestate()

enabled = State(activation=activation, state=True)
disabled = State(activation=activation, state=False)

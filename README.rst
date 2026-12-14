A Mechanism for Python to Choose Implementations for Operators
##############################################################

Python provides means to implement operators for operand classes by
using methods specially named, such as ``__add__``.  ``numpy`` on
the other hand permits to replace the default behaviour of its
``ufuncs`` by using one special method ``__array_ufunc__`` of
operand classes.  ``priops2`` provides instances of a class
``Priop``, one for each type of operation, where implementations are
registered.  These implementations are provided by instances of a
class ``Operator``.  The precedence of such ``Operators`` is decided
based on the time of their registration.

When implementing an operation, like e.g. the addition of two
objects *a* and *b*:

.. code:: python

    sum = a + b
    sum = priops2.add(a, b)

the operators registered at the respective ``Priop``, here
``priops2.add``, are requested to provide information about whether
they are *responsible* for the set of operands.  When a
*responsible* operator is found, the implementation provided by the
operator is invoked.

``priops2`` can be integrated with standard Python operators, like
the abovementioned ``__add__`` method, and can also be used together
with the numpy ``__array_ufunc__`` approach.

To use a Python operator overload ``__add__``, the existing code can
be modified, resulting in code similar to the following example:

.. code:: python

    @priops2.operandclass
    class Operand:

        @priops2.Binary(priops2.add)
        def __add__(self, other):
            # No change to implementing code is required.
            ...

The respective decorator for the method involved (here
``priops2.Binary``) accepts further arguments to tailor its scope.

Recursing from a ``numpy`` ``__array_ufunc__`` method to ``priops2``
is possible as well, e.g.:

.. code:: python

    class Operand:
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            if ufunc is numpy.add and len(kargs) == 0:
                return priops2.fornumpy.add.implement(*inputs)

            return NotImplemented

The use of ``numpy`` subordinate operations like e.g.
``numpy.add.reduce`` is fully supported:

.. code:: python

    reduced = priops2.add.reduce([1, 2, 3, 4])

The respective subordinate operations (here, ``add.reduce``), can be
overloaded by custom operators as well.  Keyword arguments like e.g.
``out`` can be given:

.. code:: python

    target = numpy.empty(2)
    priops2.add([1, 2], [3, 4], out=target)

It is completely up to the ``Operators``, which kinds of positional
and keyword arguments they accept.

With this design, ``priops2`` is targeting the following topics:

1.  It provides a solution to the priorisation problem of operator
    implementations by utilising the temporal order of their
    definition.

2.  The locations of the codes providing the implementations are
    decentralised.  These implementations use their ``Priop`` as a
    joint registry.  Implementations are no longer bound by
    necessity to the operand definition place.

In this way, ``priops2`` provides a highly flexible approach to
defining operator implementations, while being compatible both with
Python operator overloads (e.g. ``__add__``) as well as with the
``numpy`` ``__array_ufunc__`` approach.

For further information about using ``priops2`` and its principles,
its web site can be consulted:
http://www.friedrichromstedt.org/en/priops2.  The code is hosted on
GitHub: https://github.com/friedrichromstedt/priops2.  The
documentation is licensed by CC-BY 4.0, the code is provided under
the MIT license.  The author is Friedrich Romstedt
<friedrichromstedt@gmail.com>.

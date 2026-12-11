A Mechanism for Python to Choose Implementations for Operators
##############################################################

Python provides means to implement operators for operand classes by
using methods specially named, such as ``__add__``.  ``numpy`` on
the other hand permits to replace the default behaviour of its
``ufuncs`` by using one special method ``__array_ufunc__`` of
operand classes.  ``priops`` addresses the priority question by
providing objects, one for each type of operation, where
implementations are registered.  These objects are instances of a
class ``Priop``, and the implementations are provided by instances
of a class ``Operator``.

When implementing an operation, like e.g. the addition of two
objects *a* and *b*:

.. code:: python

    sum = a + b
    sum = priops2.add(a, b)

the operators registered at a ``Priop``, here ``priops2.add``, are
requested to provide information about whether they are
*responsible* for a set of operands.  Operands can be positional
arguments as well as arbitrary keyword arguments.  Here, operators
registered *lately* take precendence over operators registered
*early*.  When a *responsible* operator is found, the implementation
provided by the operator is invoked.

``priops2`` can be integrated both with standard Python operators,
like the abovementioned ``__add__`` method, and can also be used
together with the numpy ``__array_ufunc__`` approach.  To use a
Python operator overload ``__add__``, a modification of the existing
code is sufficient, which results, for addition, in code similar to
the following example:

.. code:: python

    @priops2.operandclass
    class Operand:

        @priops2.Binary(priops2.add)
        def __add__(self, other):
            # No change to implementing code is required.
            ...

The decorator for the method involved here (``priops2.Binary``)
accepts further arguments to tailor its scope.

Recursing from a ``numpy`` ``__array_ufunc__`` method to ``priops2``
is possible as well:

.. code:: python

    class Operand:
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            if ufunc is numpy.add and len(kargs) == 0:
                return priops2.fornumpy.add.implement(*inputs)

            return NotImplemented

The use of ``numpy`` subordinate operations like e.g.
``numpy.add.reduce`` is possible as well:

.. code:: python

    reduced = priops2.add.reduce([1, 2, 3, 4])

where these subordinate operations (here, ``add.reduce``), can be
overloaded by custom operators as well.

With respect to ``numpy`` ``ufuncs``, keyword arguments like e.g.
``out`` are fully supported:

.. code:: python

    target = numpy.empty(2)
    priops2.add([1, 2], [3, 4], out=target)

It is completely up to the ``Operators`` which kinds of positional
and keyword arguments they accept.

For further information about using ``priops2`` and its principles,
its web site can be consulted:
http://www.friedrichromstedt.org/en/priops2.  The code is hosted on
GitHub: https://github.com/friedrichromstedt/priops2.  The
documentation is licensed by CC-BY 4.0, the code is provided under
the MIT license.  The author is Friedrich Romstedt
<friedrichromstedt@gmail.com>.

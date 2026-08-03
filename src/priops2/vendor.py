from .core import Priop


class RichPriop(Priop):
    def __init__(self, name: str):
        Priop.__init__(self, name=name)
        self.accumulate = Priop(name='accumulate',
                                superordinate=self)


add = RichPriop('add')
    # The user can register his own Operators here.

ufunc_add = RichPriop('add ufunc')
    # :mod:`priops2.fornumpy` will install an Operator for the
    # 'add' ufunc here.
add.register(ufunc_add)

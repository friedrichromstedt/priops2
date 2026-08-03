from .core import Priop


class RichPriop(Priop):
    def __init__(self, name: str):
        Priop.__init__(self, name=name)
        self.accumulate = Priop(name='accumulate',
                                superordinate=self)


class VendorPriop(RichPriop):
    def __init__(self, name: str):
        RichPriop.__init__(self, name)

        self.numpypriop = RichPriop(name=f"numpy-{name}")
        self.register(self.numpypriop)


add = VendorPriop('add')
    # The user can register his own Operators here.

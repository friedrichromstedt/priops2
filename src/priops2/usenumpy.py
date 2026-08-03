# Developed since: August 2026

import threading


class Activation:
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

    def default_state(self, state: bool):
        self.default_activation = state

    def enterstate(self, state: bool):
        ident = threading.current_thread().ident
        assert ident is not None

        self.activations.setdefault(ident, [])
        self.activations[ident].append(state)

    def leavestate(self):
        ident = threading.current_thread().ident
        assert ident is not None

        self.activations[ident].pop()
        if len(self.activations[ident]) == 0:
            del self.activations[ident]

activation = Activation()

def default_enable():
    activation.default_state(True)
def default_disable():
    activation.default_state(False)

class State:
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

# Use like this::
#
#   with priops2.usenumpy.enabled:
#       (...)

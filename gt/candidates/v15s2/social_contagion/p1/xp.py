"""Tiny array-namespace shim so a model's step function runs on numpy (submission) or torch (fitting)."""
import numpy as np


class NP:
    exp = staticmethod(np.exp); log = staticmethod(np.log); tanh = staticmethod(np.tanh)
    minimum = staticmethod(np.minimum); maximum = staticmethod(np.maximum)
    sqrt = staticmethod(np.sqrt); abs = staticmethod(np.abs); sin = staticmethod(np.sin); cos = staticmethod(np.cos)

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def softplus(x):
        return np.logaddexp(0.0, x)

    @staticmethod
    def relu(x):
        return np.maximum(x, 0.0)

    @staticmethod
    def smin(a, b, k=20.0):
        """Smooth minimum (differentiable cap)."""
        return -np.logaddexp(-k * a, -k * b) / k

    @staticmethod
    def stack(xs):
        return np.stack(xs)

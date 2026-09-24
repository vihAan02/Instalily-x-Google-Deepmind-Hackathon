"""Torch namespace for grey-box fitting (dev only)."""


def torch_ns():
    import torch

    class TH:
        exp = staticmethod(torch.exp); log = staticmethod(torch.log); tanh = staticmethod(torch.tanh)
        sigmoid = staticmethod(torch.sigmoid); sqrt = staticmethod(torch.sqrt); abs = staticmethod(torch.abs)
        sin = staticmethod(torch.sin); cos = staticmethod(torch.cos)
        softplus = staticmethod(torch.nn.functional.softplus); relu = staticmethod(torch.relu)

        @staticmethod
        def minimum(a, b):
            return torch.minimum(torch.as_tensor(a), torch.as_tensor(b))

        @staticmethod
        def maximum(a, b):
            return torch.maximum(torch.as_tensor(a), torch.as_tensor(b))

        @staticmethod
        def smin(a, b, k=20.0):
            return -torch.logaddexp(-k * torch.as_tensor(a), -k * torch.as_tensor(b)) / k

        @staticmethod
        def stack(xs):
            return torch.stack(xs)
    return TH

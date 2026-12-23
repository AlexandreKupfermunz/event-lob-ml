"""The Apple GPU (MPS) or the CPU, and the precision of the computations."""

import torch

MPS = "mps"
CPU = "cpu"
PRECISIONS = {"float32": None, "bfloat16": torch.bfloat16}


def choose_device():
    """The Apple GPU when it exists."""
    if torch.backends.mps.is_available():
        return MPS
    return CPU


def wait_for_device(device):
    """Waits until the GPU has finished."""
    if device == MPS:
        torch.mps.synchronize()


def use_precision(device, precision):
    """bfloat16 = shorter numbers for the products, faster. The weights stay in float32."""
    dtype = PRECISIONS[precision]
    return torch.autocast(device, dtype=dtype, enabled=dtype is not None)

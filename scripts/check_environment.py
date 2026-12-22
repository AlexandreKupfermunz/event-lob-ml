"""Checks that the phase 0 environment works on the Mac.

Usage:
    uv run python scripts/check_environment.py
"""

import sys


def check_python_version():
    """Prints the Python version and checks that it is 3.12."""
    version = sys.version_info
    print("Python:", sys.version.split()[0])
    if version.major == 3 and version.minor == 12:
        return True
    else:
        print("  -> expected: Python 3.12")
        return False


def check_libraries():
    """Imports each project library and prints its version."""
    names = ["numpy", "pandas", "pyarrow", "polars", "duckdb",
             "sklearn", "lightgbm", "matplotlib", "yaml", "torch"]
    all_ok = True
    for name in names:
        try:
            module = __import__(name)
            version = getattr(module, "__version__", "?")
            print("  OK  ", name, version)
        except Exception as error:
            print("  FAIL", name, error)
            all_ok = False
    return all_ok


def check_mps():
    """Runs a small PyTorch computation on the Apple GPU (MPS backend)."""
    import torch

    if not torch.backends.mps.is_available():
        print("MPS: NOT available")
        return False

    device = torch.device("mps")
    matrix_a = torch.randn(512, 512, device=device)
    matrix_b = torch.randn(512, 512, device=device)
    product = matrix_a @ matrix_b
    print("MPS: OK, result on", product.device, "shape", tuple(product.shape))
    return True


def main():
    """Runs the three checks and gives a global verdict."""
    python_ok = check_python_version()
    print("Libraries:")
    libraries_ok = check_libraries()
    mps_ok = check_mps()

    if python_ok and libraries_ok and mps_ok:
        print("\nPhase 0: environment OK")
    else:
        print("\nPhase 0: there are still problems (see above)")


if __name__ == "__main__":
    main()

# Licensed under the Apache License, Version 2.0.
"""Optional legacy imports. Never load the native controller a second time."""

from importlib import import_module, metadata
import pkgutil
import sys


def _alias_runtime():
    owners = metadata.packages_distributions().get(__name__, ())
    if [name.lower().replace("_", "-") for name in owners] != ["qiskit-aer-york-compat"]:
        raise ImportError(f"Conflicting qiskit_aer owners: {owners}. Use a fresh environment.")
    runtime = import_module("qiskit_aer_york_runtime")
    # An alias for the root alone would load submodules under two names, creating
    # different AerError/NoiseModel classes and duplicate pybind11 registrations.
    prefix = runtime.__name__ + "."
    for info in pkgutil.walk_packages(runtime.__path__, prefix):
        module = import_module(info.name)
        sys.modules[f"{__name__}.{info.name[len(prefix):]}"] = module
    sys.modules[__name__] = runtime


_alias_runtime()

# Licensed under the Apache License, Version 2.0.
"""Select an installed York CPU implementation, never an upstream Aer fallback."""

from importlib import import_module, metadata, util
from pathlib import Path

from qiskit_aer_york import PluginError


class NativeAerEngine:
    api_version = 1

    def create_backend(self, **options):
        owners = metadata.packages_distributions()
        native = [n.lower().replace("_", "-") for n in owners.get("qiskit_aer_york_runtime", ())]
        legacy = [n.lower().replace("_", "-") for n in owners.get("qiskit_aer", ())]
        if native == ["qiskit-aer-york-runtime"] and legacy in ([], ["qiskit-aer-york-compat"]):
            namespace, owner = "qiskit_aer_york_runtime", native[0]
        elif not native and legacy == ["qiskit-aer-york-rev"]:
            # Explicit support for earlier standalone York CPU wheels, never upstream.
            namespace, owner = "qiskit_aer", legacy[0]
        else:
            raise PluginError(
                f"Expected one York native runtime, found {native} and {legacy}. "
                "Install the matching York CPU wheel in a fresh environment."
            )

        spec = util.find_spec(namespace)
        expected = metadata.distribution(owner).locate_file(f"{namespace}/__init__.py")
        if not spec or not spec.origin or Path(spec.origin).resolve() != Path(expected).resolve():
            raise PluginError(f"Another package shadows {namespace}; run outside the checkout")
        return import_module(namespace).AerSimulator(**options)

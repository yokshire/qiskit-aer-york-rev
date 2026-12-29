# Licensed under the Apache License, Version 2.0.
"""The full native bundle is installed only when this plugin is selected."""

from importlib import metadata

from qiskit_aer_york import PluginError


class NativeAerEngine:
    api_version = 1

    def create_backend(self, **options):
        owners = metadata.packages_distributions()
        native = [n.lower().replace("_", "-") for n in owners.get("qiskit_aer_york_runtime", ())]
        legacy = [n.lower().replace("_", "-") for n in owners.get("qiskit_aer", ())]
        if native == ["qiskit-aer-york-runtime"] and legacy in ([], ["qiskit-aer-york-compat"]):
            from qiskit_aer_york_runtime import AerSimulator
        elif not native and legacy == ["qiskit-aer-york-rev"]:
            # Explicit support for earlier standalone York CPU wheels, never upstream.
            from qiskit_aer import AerSimulator
        else:
            raise PluginError(
                f"Expected one York native runtime, found {native} and {legacy}. "
                "Install the matching York CPU wheel in a fresh environment."
            )

        return AerSimulator(**options)

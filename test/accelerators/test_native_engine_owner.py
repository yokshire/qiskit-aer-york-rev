# Licensed under the Apache License, Version 2.0.
"""Native selection is explicit even if another Aer provider is installed."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from qiskit_aer_york import PluginError, Simulator


class NativeEngineOwnerTests(unittest.TestCase):
    def test_no_official_fallback_or_mixed_owners(self):
        for owners in (
            {},
            {"qiskit_aer": ["qiskit-aer"]},
            {"qiskit_aer": ["qiskit-aer-york-rev", "qiskit-aer"]},
            {
                "qiskit_aer": ["qiskit-aer"],
                "qiskit_aer_york_runtime": ["qiskit-aer-york-runtime"],
            },
        ):
            with (
                self.subTest(owners=owners),
                patch(
                    "qiskit_aer_york_native.metadata.packages_distributions", return_value=owners
                ),
                patch("qiskit_aer_york_native.import_module") as load,
            ):
                with self.assertRaisesRegex(PluginError, "Expected one York native"):
                    _ = Simulator("native-aer").backend
                load.assert_not_called()

    def test_source_shadow_blocked_before_import(self):
        with (
            patch(
                "qiskit_aer_york_native.util.find_spec",
                return_value=SimpleNamespace(origin="unrelated/__init__.py"),
            ),
            patch("qiskit_aer_york_native.import_module") as load,
        ):
            with self.assertRaisesRegex(PluginError, "shadows"):
                _ = Simulator("native-aer").backend
            load.assert_not_called()

# Licensed under the Apache License, Version 2.0.
"""The legacy spelling must use the very same Python classes and native types."""

from importlib import import_module, metadata
import pickle
import unittest


class CompatibilityTests(unittest.TestCase):
    def test_single_implementation(self):
        import qiskit_aer
        import qiskit_aer_york_runtime as runtime

        owners = metadata.packages_distributions()
        self.assertEqual(owners["qiskit_aer"], ["qiskit-aer-york-compat"])
        self.assertEqual(owners["qiskit_aer_york_runtime"], ["qiskit-aer-york-runtime"])
        self.assertIs(qiskit_aer.AerSimulator, runtime.AerSimulator)
        self.assertIs(qiskit_aer.Aer, runtime.Aer)
        self.assertEqual(qiskit_aer.__version__, runtime.__version__)
        for suffix in (
            "backends.controller_wrappers",
            "backends.aer_simulator",
            "noise.noise_model",
            "quantum_info.states.aer_statevector",
            "library",
            "jobs",
            "primitives.sampler_v2",
            "accelerators.statevector",
        ):
            with self.subTest(suffix=suffix):
                self.assertIs(
                    import_module("qiskit_aer." + suffix),
                    import_module("qiskit_aer_york_runtime." + suffix),
                )
        from qiskit_aer.noise import NoiseModel

        self.assertIs(type(pickle.loads(pickle.dumps(NoiseModel()))), runtime.noise.NoiseModel)

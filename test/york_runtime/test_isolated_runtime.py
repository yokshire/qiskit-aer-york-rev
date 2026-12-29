# Licensed under the Apache License, Version 2.0.
"""Run against the Windows native wheel BEFORE installing the legacy facade."""

import importlib.metadata as md
import importlib.util
from pathlib import Path
import sys
import unittest


class RuntimeTests(unittest.TestCase):
    def test_typed_condition_without_legacy_import(self):
        self.assertIsNone(importlib.util.find_spec("qiskit_aer"))
        from qiskit_aer_york_runtime.backends.controller_wrappers import (
            AerBool,
            AerCast,
            AerUint,
            AerVar,
        )

        variable = AerVar(AerUint(33), list(range(33)))
        high = "1" + "0" * 32
        self.assertEqual(variable.eval_uint(high), 1 << 32)
        self.assertTrue(AerCast(AerBool(), variable).eval_bool(high))
        self.assertFalse(AerCast(AerBool(), variable).eval_bool("0" * 33))
        self.assertNotIn("qiskit_aer", sys.modules)

    def test_native_noise_and_headers_without_aer(self):
        self.assertIsNone(importlib.util.find_spec("qiskit_aer"))
        from qiskit import QuantumCircuit
        from qiskit_aer_york_runtime import AerSimulator, __version__
        from qiskit_aer_york_runtime.backends import controller_wrappers
        from qiskit_aer_york_runtime.noise import NoiseModel, pauli_error

        self.assertEqual(__version__, md.version("qiskit-aer-york-runtime"))
        binary = Path(controller_wrappers.__file__).resolve()
        self.assertTrue(binary.is_relative_to(Path(sys.prefix).resolve()))
        self.assertEqual(binary.suffix, ".pyd")
        circuit = QuantumCircuit(1, 1, metadata={"york": [1, 2]})
        circuit.x(0)
        circuit.measure(0, 0)
        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(pauli_error([("X", 1.0)]), ["x"])
        backend = AerSimulator(method="density_matrix", device="CPU")
        self.assertEqual(backend.run(circuit, shots=16).result().get_counts(), {"1": 16})
        result = backend.run(circuit, noise_model=noise, shots=16).result()
        self.assertEqual(result.get_counts(), {"0": 16})
        self.assertEqual(result.results[0].metadata["device"], "CPU")
        self.assertEqual(result.results[0].header["metadata"], circuit.metadata)
        self.assertNotIn("qiskit_aer", sys.modules)

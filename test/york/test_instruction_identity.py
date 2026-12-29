# Licensed under the Apache License, Version 2.0; see LICENSE.txt.
"""Protect native Windows execution from instruction and result-key collisions."""

import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.quantum_info import DensityMatrix, Statevector

from qiskit_aer import AerError, AerSimulator
from qiskit_aer.quantum_info import AerDensityMatrix, AerStatevector


class TestInstructionIdentity(unittest.TestCase):
    def test_custom_gate_subclass_is_not_a_standard_gate(self):
        class CustomX(Gate):
            def __init__(self, name):
                super().__init__(name, 1, [])
                definition = QuantumCircuit(1)
                definition.x(0)
                self.definition = definition

        for name in ("barrier", "reset", "z", "h", "p"):
            with self.subTest(name=name):
                circuit = QuantumCircuit(1)
                circuit.append(CustomX(name), [0])
                np.testing.assert_allclose(AerStatevector(circuit).data, [0, 1])
                np.testing.assert_allclose(AerDensityMatrix(circuit).data, np.diag([0, 1]))
                circuit.measure_all()
                with self.assertRaisesRegex(AerError, "decompose"):
                    AerSimulator().run(circuit, shots=8).result()

    def test_composite_is_not_a_builtin_operation(self):
        simulator = AerSimulator(method="statevector")
        for name in ("barrier", "measure", "reset", "z", "save_statevector", "save_expval"):
            sub = QuantumCircuit(1, name=name)
            sub.x(0)
            for operation in (sub.to_gate(), sub.to_instruction()):
                with self.subTest(name=name, kind=type(operation)):
                    circuit = QuantumCircuit(1, 1)
                    circuit.append(operation, [0])
                    circuit.measure(0, 0)
                    # The native engine expects decomposed input, not arbitrary gates.
                    with self.assertRaisesRegex(AerError, "decompose"):
                        simulator.run(circuit, shots=8).result()
        self.assertEqual(
            simulator.run(circuit.decompose(), shots=8).result().get_counts(), {"1": 8}
        )

    def test_state_construction_keeps_nested_definitions_and_phases(self):
        # Use the equivalent flat circuit: name-based reference paths can
        # themselves interpret a composite named "reset" as a real reset.
        expected = QuantumCircuit(2, global_phase=0.23 + 0.37)
        expected.x(1)
        for name in ("barrier", "measure", "reset", "z", "custom"):
            sub = QuantumCircuit(1, name=name, global_phase=0.37)
            sub.x(0)
            for operation in (sub.to_gate(), sub.to_instruction()):
                with self.subTest(name=name, kind=type(operation)):
                    circuit = QuantumCircuit(2, global_phase=0.23)
                    circuit.append(operation, [1])
                    circuit.barrier()
                    np.testing.assert_allclose(
                        AerStatevector(circuit).data, Statevector(expected).data, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        AerDensityMatrix(circuit).data, DensityMatrix(expected).data, atol=1e-12
                    )

    def test_memory_option_is_not_the_backend_capability(self):
        circuit = QuantumCircuit(1, 1)
        circuit.x(0)
        circuit.measure(0, 0)
        simulator = AerSimulator(memory=True)
        self.assertEqual(simulator.run(circuit, shots=4).result().get_memory(), ["1"] * 4)
        self.assertNotIn("memory", simulator.run(circuit, shots=4, memory=False).result().data())
        simulator.set_options(memory=False)
        self.assertTrue(simulator.configuration().memory)
        self.assertNotIn("memory", simulator.run(circuit, shots=4).result().data())
        self.assertEqual(
            simulator.run(circuit, shots=4, memory=True).result().get_memory(), ["1"] * 4
        )

    def test_native_result_keys_respect_memory_override(self):
        simulator = AerSimulator(method="statevector", memory=True)
        for label in ("counts", "memory"):
            with self.subTest(label=label):
                circuit = QuantumCircuit(1, 1)
                circuit.x(0)
                circuit.save_statevector(label=label)
                circuit.measure(0, 0)
                with self.assertRaisesRegex(AerError, f"Save label.*{label}"):
                    simulator.run(circuit, shots=8).result()
        result = simulator.run(circuit, shots=8, memory=False).result()
        np.testing.assert_allclose(result.data()["memory"].data, [0, 1])
        self.assertEqual(result.get_counts(), {"1": 8})
        # The native backend emits counts for allocated bits even without a measure.
        unmeasured = QuantumCircuit(1, 1)
        unmeasured.save_probabilities(label="counts")
        with self.assertRaisesRegex(AerError, "Save label.*counts"):
            simulator.run(unmeasured, shots=8).result()

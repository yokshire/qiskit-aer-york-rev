# Licensed under the Apache License, Version 2.0.
"""Integration tests compare real CPU engines; these do not claim GPU execution."""

import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, amplitude_damping_error, depolarizing_error
from qiskit_aer_york import Simulator


class NoiseBridgeTests(unittest.TestCase):
    def test_existing_aer_noise_and_save_instructions(self):
        model = NoiseModel()
        model.add_all_qubit_quantum_error(depolarizing_error(0.12, 2), ["cx"])
        model.add_quantum_error(amplitude_damping_error(0.3), ["x"], [1])
        q = QuantumCircuit(2)
        q.h(0)
        q.cx(0, 1)
        q.x(1)
        q.save_density_matrix()
        q.save_expectation_value(Pauli("ZZ"), [0, 1])
        result = Simulator(noise_model=model).run(q).result()
        ref = AerSimulator(method="density_matrix", noise_model=model).run(q).result()
        np.testing.assert_allclose(
            result.data()["density_matrix"].data, ref.data()["density_matrix"].data, atol=1e-12
        )
        self.assertAlmostEqual(result.data()["expectation_value"], ref.data()["expectation_value"])

    def test_native_local_readout_error(self):
        model = NoiseModel()
        model.add_readout_error(ReadoutError([[0, 1], [1, 0]]), [0])
        circuit = QuantumCircuit(2)
        circuit.measure_all()
        result = Simulator().run(circuit, noise_model=model, shots=16).result()
        self.assertEqual(result.get_counts(), {"01": 16})

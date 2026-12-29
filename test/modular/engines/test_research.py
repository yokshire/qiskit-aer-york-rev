# Licensed under the Apache License, Version 2.0.
"""Installed independent York engines. These tests must not need native Aer."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import unittest

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Parameter, Instruction
from qiskit.circuit.classical import expr, types
from qiskit.quantum_info import DensityMatrix, Kraus, SparsePauliOp, random_unitary
from qiskit_aer_york import Simulator, SimulationError, Toolkit
from qiskit_aer_york_qiskit import (
    save_density_matrix,
    save_expectation_value,
    save_statevector,
)
from qiskit_aer_york_qiskit.noise import (
    NoiseModel,
    amplitude_damping_error,
    depolarizing_error,
    pauli_error,
    phase_damping_error,
)


class MixedStateTests(unittest.TestCase):
    def test_transpilation_preserves_channel_and_save_directives(self):
        for engine in ("statevector", "density_matrix"):
            backend = Simulator(engine).backend
            q = QuantumCircuit(2)
            q.h(0)
            q.cx(0, 1)
            if engine == "statevector":
                save_statevector(q)
            else:
                q.append(amplitude_damping_error(0.25).to_instruction(), [1])
            save_density_matrix(q)
            save_expectation_value(q, "ZZ")
            q.measure_all()
            raw = backend.run(q, shots=128, seed_simulator=14).result()
            compiled = transpile(q, backend, optimization_level=1, seed_transpiler=3)
            evaluated = backend.run(compiled, shots=128, seed_simulator=14).result()
            self.assertEqual(evaluated.get_counts(), raw.get_counts())
            for label in ("statevector", "density_matrix", "expectation_value"):
                if label in raw.data():
                    np.testing.assert_allclose(
                        evaluated.data()[label], raw.data()[label], atol=1e-12
                    )
            self.assertAlmostEqual(
                evaluated.data()["expectation_value"], 1 if engine == "statevector" else 0.75
            )

    def test_density_engine_requires_no_aer(self):
        for module in ("qiskit_aer", "qiskit_aer_york_runtime"):
            self.assertIsNone(importlib.util.find_spec(module))
        self.assertIn("density-matrix", Toolkit().describe("density_matrix").capabilities)
        sim = Simulator("density_matrix")
        q = QuantumCircuit(3, global_phase=0.475)
        q.ry(0.8, 2)
        q.cx(2, 1)
        q.unitary(random_unitary(4, seed=42), [2, 0])
        expected = DensityMatrix.from_instruction(q)
        op = SparsePauliOp.from_list([("ZY", 0.7), ("YX", -0.1), ("II", 0.6)])
        save_expectation_value(q, op, [2, 0])
        save_density_matrix(q)
        result = sim.run(q).result()
        self.assertEqual(result.results[0].metadata["method"], "density_matrix")
        np.testing.assert_allclose(result.data()["density_matrix"].data, expected.data, atol=1e-12)
        self.assertAlmostEqual(
            result.data()["expectation_value"], expected.expectation_value(op, [2, 0]).real
        )
        with self.assertRaises(SimulationError):
            sim.run(q, method="statevector")

    def test_kraus_and_depolarizing_against_qiskit(self):
        for channel, targets in (
            (amplitude_damping_error(0.31), [1]),
            (phase_damping_error(0.45), [0]),
            (depolarizing_error(0.25, 2), [2, 0]),
            (pauli_error([("XY", 0.4), ("II", 0.6)]), [0, 2]),
        ):
            with self.subTest(targets=targets):
                q = QuantumCircuit(3)
                q.h(0)
                q.cx(0, 1)
                q.ry(0.25, 2)
                expected = DensityMatrix.from_instruction(q).evolve(channel, qargs=targets)
                q.append(channel.to_instruction(), targets)
                save_density_matrix(q)
                actual = Simulator().run(q).result().data()["density_matrix"]
                np.testing.assert_allclose(actual.data, expected.data, atol=1e-12)

    def test_local_override_and_composed_errors(self):
        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(amplitude_damping_error(1), "x")
        noise.add_quantum_error(amplitude_damping_error(0.2), "x", [1])
        noise.add_quantum_error(amplitude_damping_error(0.5), ["x"], [1])
        q = QuantumCircuit(2)
        q.x([0, 1])
        save_density_matrix(q)
        save_expectation_value(q, "Z", [1])
        q.measure_all()
        result = Simulator(noise_model=noise).run(q, shots=8192, seed_simulator=57).result()
        np.testing.assert_allclose(
            result.data()["density_matrix"].data, np.diag([0.6, 0, 0.4, 0]), atol=1e-12
        )
        self.assertAlmostEqual(result.data()["expectation_value"], 0.2)
        self.assertEqual(set(result.get_counts()), {"00", "10"})
        self.assertAlmostEqual(result.get_counts()["10"] / 8192, 0.4, delta=0.03)

    def test_reset_of_entangled_state(self):
        q = QuantumCircuit(2)
        q.h(0)
        q.cx(0, 1)
        q.reset(0)
        save_density_matrix(q)
        q.measure_all()
        result = Simulator("density_matrix").run(q, shots=100, seed_simulator=5).result()
        np.testing.assert_allclose(result.data()["density_matrix"].data, np.diag([0.5, 0, 0.5, 0]))
        self.assertEqual(set(result.get_counts()), {"00", "10"})
        self.assertEqual(result.results[0].metadata["branch_groups"], 1)


class ControlFlowTests(unittest.TestCase):
    def test_external_parameter_inside_nested_loop(self):
        theta = Parameter("theta")
        q = QuantumCircuit(1, 1)
        with q.if_test((q.clbits[0], False)):
            with q.for_loop([0, 1]) as index:
                q.rx(index * theta, 0)
        q.measure(0, 0)
        sim = Simulator()
        for circuit in (q, transpile(q, sim.backend, optimization_level=1, seed_transpiler=2)):
            with self.assertRaisesRegex(SimulationError, "unbound"):
                sim.run(circuit).result()
            actual = sim.run(circuit, shots=8, parameter_binds=[{theta: [0, np.pi]}]).result()
            self.assertEqual(actual.get_counts(), [{"0": 8}, {"1": 8}])

    def test_imaginary_amplitude_sampling_and_reset(self):
        for precision in ("single", "double"):
            q = QuantumCircuit(2, 2)
            q.x(0)
            q.s(0)
            q.measure(0, 0)
            sim = Simulator(precision=precision)
            self.assertEqual(sim.run(q, shots=12).result().get_counts(), {"01": 12})
            with q.if_test((q.clbits[0], True)):
                q.x(1)
            q.reset(0)
            q.measure(0, 0)
            q.measure(1, 1)
            self.assertEqual(sim.run(q, shots=12).result().get_counts(), {"10": 12})

    def test_measured_feedback_preserves_shot_order_and_reset(self):
        q = QuantumCircuit(3, 3)
        q.h(0)
        q.cx(0, 1)
        q.measure(0, 0)
        with q.if_test((q.clbits[0], True)) as else_:
            q.x(2)
            q.reset(1)
        with else_:
            q.x(1)
        q.measure([1, 2], [1, 2])
        for engine in ("statevector", "density_matrix"):
            sim = Simulator(engine)
            expected = ["101" if x >= 0.5 else "010" for x in np.random.default_rng(32).random(257)]
            for circuit in (q, transpile(q, sim.backend, optimization_level=0)):
                result = sim.run(circuit, shots=257, memory=True, seed_simulator=32).result()
                self.assertEqual(result.get_memory(), expected)
                self.assertEqual(sum(result.get_counts().values()), 257)
                self.assertEqual(result.results[0].metadata["branch_groups"], 2)

    def test_measured_mixture_and_expectation(self):
        q = QuantumCircuit(2, 1)
        q.h(0)
        q.measure(0, 0)
        with q.if_test((q.clbits[0], True)):
            q.x(1)
        save_density_matrix(q)
        save_expectation_value(q, "ZZ")
        for engine in ("statevector", "density_matrix"):
            result = Simulator(engine).run(q, shots=5000, seed_simulator=2).result()
            p = result.get_counts()["1"] / 5000
            np.testing.assert_allclose(
                result.data()["density_matrix"].data, np.diag([1 - p, 0, 0, p]), atol=1e-12
            )
            self.assertAlmostEqual(result.data()["expectation_value"], 1)

    def test_readout_error_changes_feedback_not_quantum_state(self):
        q = QuantumCircuit(2, 3)
        q.measure(0, 0)
        with q.if_test((q.clbits[0], True)):
            q.x(1)
        q.measure(0, 1)
        q.measure(1, 2)
        noise = NoiseModel()
        noise.add_all_qubit_readout_error([[0, 1], [1, 0]])
        noise.add_readout_error([[1, 0], [0, 1]], [1])
        result = Simulator(noise_model=noise).run(q, shots=23).result()
        self.assertEqual(result.get_counts(), {"111": 23})

    def test_typed_predicates_and_nested_block_mapping(self):
        for n in (1, 33, 64, 132):
            reg = ClassicalRegister(n, "flag")
            output = ClassicalRegister(2, "read")
            q = QuantumCircuit(QuantumRegister(3), reg, output)
            q.x(0)
            q.measure(0, reg[-1])
            with q.if_test(expr.equal(reg, 1 << (n - 1))):
                with q.if_test(expr.cast(reg, types.Bool())):
                    q.x(2)
            with q.if_test(expr.logic_not(reg[-1])):
                q.x(1)
            q.measure([1, 2], output)
            self.assertEqual(
                Simulator().run(q, shots=3).result().get_counts(), {"10 1" + "0" * (n - 1): 3}
            )

    def test_for_while_switch_and_break_continue(self):
        q = QuantumCircuit(2, 2)
        q.x(0)
        q.measure(0, 0)
        with q.while_loop((q.clbits[0], True)):
            q.x(0)
            q.measure(0, 0)
            q.x(1)
        q.measure(1, 1)
        with q.switch(q.cregs[0]) as case:
            with case(0, 1):
                q.x(1)
            with case(2):
                q.x(0)
            with case(case.DEFAULT):
                q.z(1)
        with q.for_loop(range(2)) as index:
            q.rx(index * np.pi, 1)
        with q.for_loop(range(5)):
            with q.if_test((q.clbits[1], True)):
                q.continue_loop()
            q.x(0)
        with q.for_loop(range(6)):
            q.x(1)
            q.break_loop()
        q.measure([0, 1], [0, 1])
        for engine in ("statevector", "density_matrix"):
            sim = Simulator(engine)
            with self.subTest(engine=engine):
                self.assertEqual(sim.run(q, shots=4).result().get_counts(), {"11": 4})
                compiled = transpile(q, sim.backend, optimization_level=1, seed_transpiler=5)
                self.assertEqual(sim.run(compiled, shots=4).result().get_counts(), {"11": 4})
                self.assertTrue({"break_loop", "continue_loop"} <= set(sim.backend.operation_names))

    def test_infinite_loop_guard(self):
        q = QuantumCircuit(1, 1)
        with q.while_loop((q.clbits[0], False)):
            q.x(0)
        with self.assertRaisesRegex(SimulationError, "max_control_flow_steps"):
            Simulator().run(q, max_control_flow_steps=8).result(timeout=5)


class GuardTests(unittest.TestCase):
    def test_memory_budget_applies_before_any_state_allocation(self):
        from unittest.mock import patch

        backend = Simulator("density_matrix", max_memory_mb=1).backend
        with patch.object(backend.state_provider, "create_state") as allocate:
            with self.assertRaisesRegex(SimulationError, "max_memory_mb"):
                backend.run([QuantumCircuit(1), QuantumCircuit(16)]).result()
            allocate.assert_not_called()
        q = QuantumCircuit(10)
        save_density_matrix(q)
        with self.assertRaisesRegex(SimulationError, "max_memory_mb"):
            Simulator(max_memory_mb=1).run(q).result()

    def test_invalid_noise_never_silently_becomes_ideal(self):
        noise = NoiseModel()
        with self.assertRaises(ValueError):
            noise.add_all_qubit_quantum_error(Kraus([2 * np.eye(2)]), "x")
        with self.assertRaises(ValueError):
            noise.add_all_qubit_readout_error([[0, 1], [0.25, 1]])
        with self.assertRaises(ValueError):
            pauli_error([("X", 0.45), ("Z", 0.25)])
        noise.add_quantum_error(amplitude_damping_error(1), "x", [0])
        with self.assertRaisesRegex(SimulationError, "density_matrix"):
            Simulator(method="statevector").run(QuantumCircuit(1), noise_model=noise)
        with self.assertRaisesRegex(SimulationError, "Unsupported noise"):
            Simulator().run(QuantumCircuit(1), noise_model=object())

    def test_ambiguous_saves_and_nonhermitian_observables(self):
        q = QuantumCircuit(1, 1)
        q.measure(0, 0)
        save_statevector(q)
        with self.assertRaisesRegex(SimulationError, "save_density_matrix"):
            Simulator().run(q).result()
        with self.assertRaisesRegex(ValueError, "Hermitian"):
            save_expectation_value(QuantumCircuit(1), SparsePauliOp("Y", coeffs=[1j]))
        q = QuantumCircuit(1)
        q.append(Instruction("unsupported", 1, 0, []), [0])
        with self.assertRaisesRegex(SimulationError, "Unsupported instruction"):
            Simulator().run(q).result()

    def test_executor_and_bound_density_matrices_are_independent(self):
        t = Parameter("theta")
        q = QuantumCircuit(1)
        q.rx(t, 0)
        save_density_matrix(q)
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = (
                Simulator("density_matrix", executor=pool)
                .run(q, parameter_binds=[{t: [0, np.pi]}])
                .result()
            )
        for k, expected in enumerate((np.diag([1, 0]), np.diag([0, 1]))):
            np.testing.assert_allclose(result.data(k)["density_matrix"].data, expected, atol=1e-12)

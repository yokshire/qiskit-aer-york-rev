# Licensed under the Apache License, Version 2.0.
"""Typed Qiskit expressions use the C++ expression evaluator, not tuple bfunc."""

import unittest

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.classical import expr, types
from qiskit_aer import AerSimulator
from qiskit_aer.backends.controller_wrappers import AerBool, AerCast, AerUint, AerUintValue, AerVar


class TestClassicalConditions(unittest.TestCase):
    def test_high_bits_and_reordered_memory(self):
        for width in (1, 31, 32, 33, 40, 63, 64):
            with self.subTest(width=width):
                memory = "1" + "0" * (width - 1)
                variable = AerVar(AerUint(width), list(range(width)))
                self.assertEqual(variable.eval_uint(memory), 1 << (width - 1))
                self.assertEqual(variable.eval_uint("1" * width), (1 << width) - 1)
                reversed_bits = AerVar(AerUint(width), list(reversed(range(width))))
                self.assertEqual(reversed_bits.eval_uint(memory), 1)
        # Bits outside the declared type must not wrap into the low bits.
        self.assertEqual(AerVar(AerUint(2), list(range(65))).eval_uint("1" + "0" * 64), 0)

    def test_cast_to_bool(self):
        for value in (0, 1, 2, 1 << 32, 1 << 63):
            with self.subTest(value=value):
                node = AerCast(AerBool(), AerUintValue(64, value))
                self.assertIs(node.eval_bool(""), bool(value))

    def test_unsupported_expression_width(self):
        for width in (0, 65, 132):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "width"):
                AerUint(width)

    def test_expression_if_test(self):
        for method in ("statevector", "density_matrix"):
            backend = AerSimulator(method=method, max_parallel_threads=2)
            for width in (2, 32, 33, 40, 64):
                for flag in (0, 1):
                    bits = ClassicalRegister(width, "flag")
                    out = ClassicalRegister(3, "out")
                    circuit = QuantumCircuit(QuantumRegister(4), bits, out)
                    if flag:
                        circuit.x(0)
                    circuit.measure(0, bits[-1])
                    with circuit.if_test(expr.equal(bits, 1 << (width - 1))):
                        circuit.x(1)
                    with circuit.if_test(expr.equal(bits, 1)):
                        circuit.x(2)
                    with circuit.if_test(expr.cast(bits, types.Bool())):
                        circuit.x(3)
                    circuit.measure([1, 2, 3], out)
                    expected = f"{flag}0{flag} {flag}" + "0" * (width - 1)
                    for branching in (False, True):
                        with self.subTest(
                            method=method, width=width, flag=flag, branching=branching
                        ):
                            result = backend.run(
                                circuit, shots=16, shot_branching_enable=branching
                            ).result(timeout=20)
                            self.assertTrue(result.success, result.status)
                            self.assertEqual(result.get_counts(), {expected: 16})

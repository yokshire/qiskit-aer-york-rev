# Licensed under the Apache License, Version 2.0.
"""Repeatable mixed-state and feedback probe for installed York Windows wheels."""

import argparse
from collections import Counter
from importlib import metadata, util
import json
from pathlib import Path
import platform
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import (
    DensityMatrix,
    SparsePauliOp,
    Statevector,
    pauli_basis,
    random_unitary,
)

from qiskit_aer_york import Simulator
from qiskit_aer_york_qiskit import save_density_matrix, save_expectation_value
from qiskit_aer_york_qiskit.noise import NoiseModel, depolarizing_error


def check(args):
    selectors = {}
    if args.vendor and args.engine == "opencl":
        selectors["vendor"] = args.vendor
    if args.device_id is not None:
        selectors["device_id"] = args.device_id
    if args.legacy:
        if metadata.packages_distributions().get("qiskit_aer") != ["qiskit-aer-york-compat"]:
            raise RuntimeError("The legacy probe requires the optional York facade")
        from qiskit_aer import AerSimulator

        backend = AerSimulator(
            accelerator=args.engine, accelerator_options=selectors, precision=args.precision
        )
    else:
        if any(util.find_spec(name) for name in ("qiskit_aer", "qiskit_aer_york_runtime")):
            raise RuntimeError("Use an environment without either native package")
        backend = Simulator(args.engine, engine_options=selectors, precision=args.precision).backend
    device = "CPU" if args.engine == "statevector" else "GPU"
    tolerance = 2e-5 if args.precision == "single" else 1e-10
    checks = {}

    def verify(result, method, name):
        details = result.results[0].metadata
        if (
            not result.success
            or details.get("method") != method
            or details.get("engine") != args.engine
            or details.get("precision") != args.precision
            or any(
                details.get(k) != device for k in ("device", "sampling_device", "observable_device")
            )
            or (device == "GPU" and details.get("host_state_transfers") != 0)
            or (args.vendor and details.get("vendor") != args.vendor)
        ):
            raise AssertionError(f"Unexpected execution path: {details}")
        checks[name] = details

    # Complex entangling gates, nonconsecutive targets and odd/even Pauli Y phases.
    channel = depolarizing_error(0.125, 2)
    noise = NoiseModel()
    noise.add_quantum_error(channel, "cx", [4, 0])
    observable = SparsePauliOp.from_list([("YYX", 0.6), ("YZI", -0.3), ("XYZ", 0.8), ("III", 0.1)])
    error = 0.0
    for seed in range(6):
        q = QuantumCircuit(5, global_phase=0.123)
        for offset, targets in enumerate(([4, 0, 2], [2, 1, 3], [0, 4])):
            q.unitary(random_unitary(1 << len(targets), seed=51 * seed + offset), targets)
        q.cx(4, 0)
        reference = DensityMatrix.from_instruction(q).evolve(channel, qargs=[4, 0])
        expected = reference.expectation_value(observable, qargs=[3, 1, 4]).real
        save_expectation_value(q, observable, [3, 1, 4])
        state = q.copy()
        save_density_matrix(state)
        q.measure_all()
        sampled = backend.run(q, shots=8192, seed_simulator=seed, noise_model=noise).result()
        verify(sampled, "density_matrix", f"mixed_{seed}")
        saved = backend.run(state, shots=1, noise_model=noise).result()
        rho = saved.data()["density_matrix"].data
        np.testing.assert_allclose(rho, reference.data, atol=tolerance, rtol=0)
        np.testing.assert_allclose(
            sampled.data()["expectation_value"], expected, atol=tolerance, rtol=0
        )
        error = max(
            error,
            float(np.max(np.abs(rho - reference.data))),
            float(abs(sampled.data()["expectation_value"] - expected)),
        )
        counts = sampled.get_counts()
        observed = np.array([counts.get(format(k, "05b"), 0) for k in range(32)]) / 8192
        if sum(counts.values()) != 8192 or np.sum(abs(observed - reference.probabilities())) > 0.15:
            raise AssertionError(f"Incorrect mixed-state sampling: {counts}")

    # Three term tiles, including the one-element tail, must produce just
    # one scalar reduction. Test Y phases on a complex reference state.
    q = QuantumCircuit(4)
    q.unitary(random_unitary(16, seed=23), [0, 2, 3, 1])
    op = SparsePauliOp(pauli_basis(4)[:129], np.random.default_rng(34).uniform(-0.1, 0.1, 129))
    reference = Statevector.from_instruction(q).expectation_value(op)
    save_expectation_value(q, op)
    q.measure_all()
    result = backend.run(q, shots=32, seed_simulator=34).result()
    verify(result, "statevector", "pauli_sum")
    np.testing.assert_allclose(
        result.data()["expectation_value"], reference, atol=tolerance, rtol=0
    )
    if device == "GPU" and (
        checks["pauli_sum"].get("observable_reductions") != 1
        or checks["pauli_sum"].get("pauli_terms") != 129
    ):
        raise AssertionError("Expected a single device reduction across 129 Pauli terms")

    # Feed-forward is checked without a full-state save.
    for method in ("statevector", "density_matrix"):
        q = QuantumCircuit(3, 3)
        q.h(0)
        q.cx(0, 1)
        q.measure(0, 0)
        with q.if_test((q.clbits[0], True)):
            q.x(2)
        q.reset(1)
        save_expectation_value(q, "ZZ", [2, 0])
        q.measure([1, 2], [1, 2])
        result = backend.run(q, method=method, shots=1024, seed_simulator=92, memory=True).result()
        verify(result, method, "feedback_" + method)
        if set(result.get_counts()) != {"000", "101"} or len(result.get_memory()) != 1024:
            raise AssertionError("Incorrect conditional branch or reset")
        np.testing.assert_allclose(result.data()["expectation_value"], 1, atol=tolerance, rtol=0)

    # Cross the 65,536-shot chunk boundary. Do not transfer the 18-qubit state.
    q = QuantumCircuit(18, 2)
    q.h(0)
    q.cx(0, 17)
    save_expectation_value(q, "YY", [17, 0])
    q.measure([0, 17], [0, 1])
    options = dict(shots=70003, seed_simulator=113)
    result = backend.run(q, **options).result()
    verify(result, "statevector", "large")
    np.testing.assert_allclose(result.data()["expectation_value"], -1, atol=tolerance, rtol=0)
    samples = backend.run(q, memory=True, **options).result().get_memory()

    if set(samples) != {"00", "11"} or Counter(samples) != result.get_counts():
        raise AssertionError("Counts disagree with per-shot memory")
    return {
        "passed": True,
        "system": platform.system(),
        "engine": args.engine,
        "legacy": args.legacy,
        "qiskit": metadata.version("qiskit"),
        "york": metadata.version("qiskit-aer-york-core"),
        "max_mixed_error": error,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine", choices=("statevector", "cuda", "opencl"), default="statevector"
    )
    parser.add_argument("--vendor", choices=("nvidia", "intel", "amd"))
    parser.add_argument("--device-id")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--precision", choices=("double", "single"), default="double")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "win32" or not sys.flags.isolated:
        parser.error("Use Windows python -I")
    if args.engine == "statevector" and (args.legacy or args.device_id or args.vendor):
        parser.error("Legacy/selector options require a GPU engine")
    evidence = check(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(
        f"{args.engine}: {len(evidence['checks'])} checks passed; max error {evidence['max_mixed_error']}"
    )


if __name__ == "__main__":
    main()

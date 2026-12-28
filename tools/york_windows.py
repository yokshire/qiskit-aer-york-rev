# Licensed under the Apache License, Version 2.0.
"""Create a private Windows x64 environment or verify its installed backends."""

import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
FEATURES = {
    "algorithms": ["qiskit-algorithms==0.4.0"],
    "ml": ["qiskit-machine-learning==0.9.1"],
    "chemistry": [
        "./data",
        "./integrations/nature",
        "./drivers/pyscf[native]",
        "qiskit-nature==0.8.0",
        "pyscf==2.15.1",
    ],
    "sqd": ["qiskit-sqd==1.0.0", "pyscf==2.15.1"],
    "optimization": ["qiskit-optimization==0.7.0"],
    "finance": ["qiskit-finance==0.4.1", "qiskit-optimization==0.7.0"],
    "runtime": ["qiskit-ibm-runtime==0.53.0"],
}
DEFAULT = ["algorithms"]
AER_PACKAGES = {"qiskit-aer", "qiskit-aer-york-rev", "qiskit-aer-gpu", "qiskit-aer-york-rev-gpu"}


def install(args):
    destination = args.venv.resolve()
    if destination.exists():
        raise SystemExit(f"Choose a new --venv path, already exists: {destination}")
    if args.york_wheel and (
        not args.york_wheel.is_file()
        or not args.york_wheel.name.startswith("qiskit_aer_york_rev-")
        or not args.york_wheel.name.endswith("-win_amd64.whl")
    ):
        raise SystemExit("Expected a local Windows x64 York CPU wheel")
    packages = ["./core", "./integrations/qiskit", "./engines/statevector", "qiskit==2.6.3"]
    if args.york_wheel:
        packages += [str(args.york_wheel.resolve()), "./engines/native"]
    elif not args.light:
        packages.append("qiskit-aer==0.18.4")
    for feature in args.features:
        packages.extend(FEATURES[feature])
    flags = ["--only-binary=:all:"]
    if {"optimization", "finance"}.intersection(args.features):
        # These pure-Python dependencies have source distributions on PyPI.
        flags += ["--no-binary=docplex,fastdtw"]
    venv.EnvBuilder(with_pip=True).create(destination)
    python = destination / "Scripts/python.exe"
    subprocess.run(
        [python, "-I", "-m", "pip", "install", "--no-compile", *flags, *dict.fromkeys(packages)],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([python, "-I", "-m", "pip", "check"], cwd=ROOT, check=True)
    backend = "york" if args.york_wheel else ("light" if args.light else "upstream")
    subprocess.run(
        [
            python,
            "-I",
            Path(__file__).resolve(),
            "check",
            "--aer",
            backend,
            "--features",
            *args.features,
            "--output",
            args.output.resolve(),
        ],
        check=True,
    )
    print(f"Run scripts with {python}")


def check_backend(backend, features, *, aer=False):
    import numpy as np
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit import Parameter
    from qiskit.primitives import BackendEstimatorV2, BackendSamplerV2
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.transpiler import generate_preset_pass_manager

    checks = {}
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure_all()
    counts = (
        backend.run(transpile(circuit, backend), shots=128, seed_simulator=91).result().get_counts()
    )
    if set(counts) != {"00", "11"} or sum(counts.values()) != 128:
        raise AssertionError(counts)
    checks["bell"] = counts
    sampler = BackendSamplerV2(
        backend=backend, options={"seed_simulator": 19, "default_shots": 512}
    )
    estimator = BackendEstimatorV2(
        backend=backend, options={"seed_simulator": 19, "default_precision": 0.05}
    )
    pm = generate_preset_pass_manager(optimization_level=0, backend=backend, seed_transpiler=19)
    theta = Parameter("theta")
    ansatz = QuantumCircuit(1)
    ansatz.ry(theta, 0)
    if "algorithms" in features:
        from qiskit_algorithms import AmplificationProblem, Grover, VQE, QAOA
        from qiskit_algorithms.optimizers import COBYLA

        oracle = QuantumCircuit(2)
        oracle.cz(0, 1)
        grover = Grover(iterations=1, sampler=sampler, transpiler=pm)
        answer = grover.amplify(AmplificationProblem(oracle, is_good_state=["11"]))
        if answer.top_measurement != "11":
            raise AssertionError(answer.top_measurement)
        checks["grover"] = answer.top_measurement
        vqe = VQE(estimator, ansatz, COBYLA(maxiter=8), initial_point=np.array([np.pi]))
        energy = float(vqe.compute_minimum_eigenvalue(SparsePauliOp("Z")).eigenvalue.real)
        np.testing.assert_allclose(energy, -1, atol=1e-6)
        checks["vqe"] = energy
        qaoa = QAOA(
            sampler,
            COBYLA(maxiter=10),
            initial_point=np.array([np.pi / 8, -np.pi / 4]),
            transpiler=pm,
        )
        best = qaoa.compute_minimum_eigenvalue(SparsePauliOp("ZZ")).best_measurement
        if best["bitstring"] not in ("01", "10"):
            raise AssertionError(best)
        checks["qaoa"] = best["bitstring"]
    if "ml" in features:
        from qiskit_machine_learning.neural_networks import SamplerQNN

        qnn = SamplerQNN(
            circuit=ansatz, sampler=sampler, input_params=[theta], weight_params=[], pass_manager=pm
        )
        values = qnn.forward([[0.0], [np.pi]], [])
        np.testing.assert_allclose(values, np.eye(2), atol=1e-6)
        checks["sampler_qnn"] = values.tolist()
    if "sqd" in features:
        from qiskit_sqd.fermion import solve_fermion

        # Two orbitals, one electron of each spin. Sample both determinants.
        sample = QuantumCircuit(4)
        sample.h(0)
        sample.cx(0, 1)
        sample.x(1)
        sample.cx(0, 2)
        sample.cx(1, 3)
        sample.measure_all()
        bits = sampler.run([pm.run(sample)]).result()[0].data.meas.to_bool_array()
        energy, *_ = solve_fermion(bits, np.diag([-1.0, 0.5]), np.zeros((2, 2, 2, 2)))
        np.testing.assert_allclose(energy, -2.0, atol=1e-8)
        checks["sqd"] = float(energy)
    if "runtime" in features and aer:
        from qiskit_ibm_runtime import SamplerV2

        result = SamplerV2(mode=backend).run([pm.run(circuit)], shots=128).result()
        runtime_counts = result[0].data.meas.get_counts()
        if set(runtime_counts) != {"00", "11"} or sum(runtime_counts.values()) != 128:
            raise AssertionError(runtime_counts)
        checks["runtime_local"] = runtime_counts
    return checks


def check(args):
    import numpy as np
    from qiskit_aer_york import Simulator, Toolkit

    versions = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in md.distributions()}
    expected = {"light": set(), "upstream": {"qiskit-aer"}, "york": {"qiskit-aer-york-rev"}}[
        args.aer
    ]
    if AER_PACKAGES.intersection(versions) != expected:
        raise RuntimeError(f"Unexpected Aer packages: {AER_PACKAGES.intersection(versions)}")
    report = {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "features": args.features,
        "versions": {
            k: v
            for k, v in versions.items()
            if k.startswith("qiskit") or k in ("numpy", "scipy", "jax", "pyscf")
        },
        "source_commit": os.getenv("GITHUB_SHA"),
        "checks": {},
    }
    checks = report["checks"]
    checks["york_statevector"] = check_backend(Simulator().backend, args.features)
    if args.aer != "light":
        from qiskit_aer import AerSimulator

        checks[args.aer + "_aer"] = check_backend(AerSimulator(), args.features, aer=True)
    if "chemistry" in args.features:
        from qiskit_nature.second_q.drivers import PySCFDriver

        options = {"atom": "H 0 0 0; H 0 0 0.735", "basis": "sto3g"}
        native = PySCFDriver(**options).run()
        toolkit = Toolkit()
        york = toolkit.molecule("pyscf", **options)
        mapper = toolkit.integration("nature")
        if not mapper.qubit_operator(native).equiv(mapper.qubit_operator(york)):
            raise AssertionError("H2 Hamiltonians differ")
        np.testing.assert_allclose(
            [native.reference_energy, york.reference_energy],
            [-1.116998996754004] * 2,
            atol=1e-8,
            rtol=0,
        )
        checks["native_pyscf"] = float(native.reference_energy)
    if {"optimization", "finance"}.intersection(args.features):
        from qiskit_optimization.algorithms import MinimumEigenOptimizer
        from qiskit_optimization.minimum_eigensolvers import NumPyMinimumEigensolver
        from qiskit_optimization import QuadraticProgram

        optimizer = MinimumEigenOptimizer(NumPyMinimumEigensolver())
        problem = QuadraticProgram()
        problem.binary_var("x")
        problem.minimize(linear={"x": -1})
        np.testing.assert_array_equal(optimizer.solve(problem).x, [1])
        checks["optimization"] = True
        if "finance" in args.features:
            from qiskit_finance.applications.optimization import PortfolioOptimization

            portfolio = PortfolioOptimization(np.array([1.0, 2.0]), np.eye(2), 0.1, 1)
            np.testing.assert_array_equal(
                optimizer.solve(portfolio.to_quadratic_program()).x, [0, 1]
            )
            checks["finance"] = True
    report["passed"] = True
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("install")
    setup.add_argument("--venv", type=Path, default=ROOT / ".venv-windows")
    mode = setup.add_mutually_exclusive_group()
    mode.add_argument("--light", action="store_true")
    mode.add_argument("--york-wheel", type=Path)
    verify = commands.add_parser("check")
    verify.add_argument("--aer", choices=("upstream", "york", "light"), required=True)
    for command in (setup, verify):
        command.add_argument("--features", nargs="+", choices=tuple(FEATURES), default=DEFAULT)
        command.add_argument("--output", type=Path, default=ROOT / "artifacts/windows-native.json")
    args = parser.parse_args()
    if "runtime" in args.features and (
        getattr(args, "light", False) or getattr(args, "aer", None) == "light"
    ):
        parser.error("IBM Runtime local simulation requires Aer. Omit --light or remove runtime.")
    if (
        sys.platform != "win32"
        or platform.machine().lower() not in ("amd64", "x86_64")
        or sys.maxsize <= 2**32
        or sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 12)
    ):
        parser.error("This verified preset requires Windows x64 CPython 3.12")
    if args.command == "install":
        install(args)
    else:
        check(args)


if __name__ == "__main__":
    main()

# Licensed under the Apache License, Version 2.0.
"""Create a private Windows x64 environment or verify its installed backends."""

import argparse
from email.parser import BytesParser
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[1]
YORK_VERSION = "0.4.0"
NATIVE_VERSION = "0.17.2.post2.dev3"
PREFIX = "qiskit-aer-york-"
PROJECTS = {
    "core": "core",
    "qiskit": "integrations/qiskit",
    "statevector": "engines/statevector",
    "native": "engines/native",
    "data": "data",
    "nature": "integrations/nature",
    "pyscf": "drivers/pyscf",
    "cupy": "accelerators/cupy",
    "opencl": "accelerators/opencl",
    "compat": "compat",
}
FEATURES = {
    "algorithms": ["qiskit-algorithms==0.4.0"],
    "ml": ["qiskit-machine-learning==0.9.1"],
    "chemistry": ["qiskit-nature==0.8.0", "pyscf==2.15.1"],
    "sqd": ["qiskit-sqd==1.0.0", "pyscf==2.15.1"],
    "optimization": ["qiskit-optimization==0.7.0"],
    "finance": ["qiskit-finance==0.4.1", "qiskit-optimization==0.7.0"],
    "runtime": ["qiskit-ibm-runtime==0.53.0"],
    "cuda12": ["cupy-cuda12x[ctk]==14.3.0"],
    "opencl": ["pyopencl==2026.1.5"],
}
OPTIONAL = {"chemistry": ("data", "nature", "pyscf"), "cuda12": ("cupy",), "opencl": ("opencl",)}
DEFAULT = ["algorithms"]
LEGACY = PREFIX + "rev"
RUNTIME = PREFIX + "runtime"
COMPAT = PREFIX + "compat"
AER_PACKAGES = {
    "qiskit-aer",
    "qiskit-aer-gpu",
    "qiskit-aer-gpu-cu11",
    LEGACY,
    LEGACY + "-gpu",
    RUNTIME,
    COMPAT,
}
MODULE_PACKAGES = {PREFIX + key for key in PROJECTS}


def wheel_record(path, package, version):
    """Verify local identity and namespace. A checksum is not a publisher signature."""
    stem = package.replace("-", "_") + "-" + version
    native = package in (RUNTIME, LEGACY)
    tag = "cp312-cp312-win_amd64" if native else "py3-none-any"
    if not path.is_file() or path.name != f"{stem}-{tag}.whl":
        raise ValueError(f"Expected a local {stem}-{tag}.whl")
    namespace = "qiskit_aer" if package in (COMPAT, LEGACY) else package.replace("-", "_")
    if package == PREFIX + "core":
        namespace = "qiskit_aer_york"
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        metadata = [n for n in names if n.endswith(".dist-info/METADATA")]
        if metadata != [stem + ".dist-info/METADATA"]:
            raise ValueError(f"Wrong wheel metadata for {package}")
        info = BytesParser().parsebytes(wheel.read(metadata[0]))
        if info["Name"] != package or info["Version"] != version:
            raise ValueError(f"Unexpected distribution in {path.name}")
        if f"{namespace}/__init__.py" not in names or any(
            not n.startswith((namespace + "/", stem + ".dist-info/")) for n in names
        ):
            raise ValueError(f"Unexpected namespace in {path.name}")
        if native and not any(
            n.startswith(namespace + "/backends/controller_wrappers.") and n.endswith(".pyd")
            for n in names
        ):
            raise ValueError("Missing Windows native controller")
    return {
        "filename": path.name,
        "version": version,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def wheel_set(directory):
    """A complete, single-version set; never select the first of multiple candidates."""
    records = {}
    for key in (*PROJECTS, "runtime"):
        name = PREFIX + key
        candidates = list(directory.glob(name.replace("-", "_") + "-*.whl"))
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one {name} wheel in {directory}")
        records[name] = wheel_record(
            candidates[0], name, NATIVE_VERSION if key == "runtime" else YORK_VERSION
        )
    if len(list(directory.glob("*.whl"))) != len(records):
        raise ValueError("Unexpected wheel in York bundle")
    return {"schema": 1, "york": YORK_VERSION, "platform": "cp312-win_amd64", "wheels": records}


def manifest(directory):
    data = wheel_set(directory)
    with (directory / "york-manifest.json").open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, sort_keys=True)
        output.write("\n")


def plan(args):
    """Resolve every local component before creating a venv or running pip."""
    directory = args.wheel_dir
    if directory is None and (ROOT / "wheels/york-manifest.json").is_file():
        directory = ROOT / "wheels"
    if directory and args.york_wheel:
        raise ValueError("Do not mix --york-wheel and a wheel bundle")
    packages = ["qiskit==2.6.3"]
    components = ["core", "qiskit", "statevector"]
    backend = "light"
    if args.upstream:
        backend = "upstream"
        packages.append("qiskit-aer==0.18.4")
    elif args.native or args.compat or args.york_wheel:
        components.append("native")
        backend = "york" if args.compat else "native"
        if args.york_wheel:
            wheel = args.york_wheel.resolve()
            if wheel.name.startswith("qiskit_aer_york_rev-"):
                if args.compat or args.native:
                    raise ValueError("A standalone York wheel already owns qiskit_aer")
                backend = "york"
                version = wheel.name.split("-")[1]
                if version not in {"0.17.2.post2.dev0", "0.17.2.post2.dev2", NATIVE_VERSION}:
                    raise ValueError("Unsupported standalone York CPU version")
                wheel_record(wheel, LEGACY, version)
            else:
                wheel_record(wheel, RUNTIME, NATIVE_VERSION)
            packages.append(str(wheel))
        elif directory:
            components.append("runtime")
        else:
            raise ValueError("Native mode needs --york-wheel or a complete --wheel-dir")
        if args.compat:
            components.append("compat")
    if "runtime" in args.features and backend not in ("york", "upstream"):
        raise ValueError("IBM Runtime local mode needs --compat with a York wheel or --upstream")
    for feature in args.features:
        packages.extend(FEATURES[feature])
        components.extend(OPTIONAL.get(feature, ()))
    if directory:
        recorded = json.loads((directory / "york-manifest.json").read_text(encoding="utf-8"))
        if recorded != wheel_set(directory):
            raise ValueError("York wheel manifest or SHA-256 mismatch")
        for key in components:
            filename = recorded["wheels"][PREFIX + key]["filename"]
            packages.append(str((directory / filename).resolve()))
    else:
        packages.extend("./" + PROJECTS[key] for key in components)
    return backend, list(dict.fromkeys(packages))


def install(args):
    destination = args.venv.resolve()
    if destination.exists():
        raise SystemExit(f"Choose a new --venv path, already exists: {destination}")
    backend, packages = plan(args)
    flags = ["--only-binary=:all:"]
    if {"optimization", "finance"}.intersection(args.features):
        # These pure-Python dependencies have source distributions on PyPI.
        flags += ["--no-binary=docplex,fastdtw"]
    venv.EnvBuilder(with_pip=True).create(destination)
    python = destination / "Scripts/python.exe"
    subprocess.run(
        [python, "-I", "-m", "pip", "install", "--no-compile", *flags, *packages],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([python, "-I", "-m", "pip", "check"], cwd=ROOT, check=True)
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


def check_layout(mode, versions):
    """Fail closed on mixed owners, source shadowing and incompatible plugin trains."""
    installed = AER_PACKAGES.intersection(versions)
    allowed = {
        "light": [set()],
        "native": [{RUNTIME}],
        "york": [{RUNTIME, COMPAT}, {LEGACY}],
        "upstream": [{"qiskit-aer"}],
    }
    if installed not in allowed[mode]:
        raise RuntimeError(f"Unexpected Aer packages for {mode}: {sorted(installed)}")
    modules = md.packages_distributions()
    for namespace, candidates in (
        ("qiskit_aer", {LEGACY, COMPAT, "qiskit-aer"}),
        ("qiskit_aer_york_runtime", {RUNTIME}),
    ):
        expected = sorted(installed & candidates)
        owners = sorted(n.lower().replace("_", "-") for n in modules.get(namespace, []))
        spec = importlib.util.find_spec(namespace)
        if owners != expected or bool(spec) != bool(expected):
            raise RuntimeError(f"{namespace} owners {owners}, expected {expected}")
        if spec and (
            not spec.origin
            or Path(spec.origin).resolve()
            != Path(md.distribution(expected[0]).locate_file(f"{namespace}/__init__.py")).resolve()
        ):
            raise RuntimeError(f"Source or unrelated package shadows {namespace}")
    for name, version in versions.items():
        if name in MODULE_PACKAGES and version != YORK_VERSION:
            raise RuntimeError(f"Unexpected York version for {name}: {version}")
    if RUNTIME in installed and versions[RUNTIME] != NATIVE_VERSION:
        raise RuntimeError(f"Unexpected native runtime version: {versions[RUNTIME]}")
    return sorted(installed)


def check_research(simulator, expected):
    """Use only independent APIs, even when the optional facade is installed."""
    from qiskit import QuantumCircuit
    from qiskit_aer_york_qiskit import save_expectation_value
    from qiskit_aer_york_qiskit.noise import NoiseModel, amplitude_damping_error

    q = QuantumCircuit(2, 2)
    q.x(0)
    save_expectation_value(q, "Z", [0])
    q.measure(0, 0)
    with q.if_test((q.clbits[0], True)):
        q.x(1)
    q.reset(0)
    q.measure(1, 1)
    noise = NoiseModel()
    noise.add_quantum_error(amplitude_damping_error(0.25), "x", [0])
    result = simulator.run(q, shots=512, seed_simulator=91, noise_model=noise).result()
    details = result.results[0].metadata
    counts = result.get_counts()
    value = result.data()["expectation_value"]
    if (
        not result.success
        or set(counts) != {"00", "11"}
        or sum(counts.values()) != 512
        or abs(counts["11"] / 512 - 0.75) > 0.1
        or abs(value + 0.5) > 1e-5
        or details["method"] != "density_matrix"
        or details["branch_groups"] != 2
        or any(
            details[key] != expected for key in ("device", "sampling_device", "observable_device")
        )
        or (expected == "GPU" and details["host_state_transfers"] != 0)
    ):
        raise RuntimeError(
            f"York density/noise/feedback check failed: {counts}, {value}, {details}"
        )
    return {"counts": counts, "expectation": value, "metadata": details}


def check(args):
    import numpy as np
    from qiskit_aer_york import Simulator, Toolkit

    versions = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in md.distributions()}
    installed = check_layout(args.aer, versions)
    toolkit = Toolkit()
    inventory = [item for group in toolkit.inventory().values() for item in group]
    for item in inventory:
        if item.distribution and item.distribution.startswith(PREFIX) and not item.compatible:
            raise RuntimeError(f"Missing or incompatible York plugin declaration: {item}")
    report = {
        "aer_mode": args.aer,
        "aer_packages": installed,
        "plugins": [vars(item) for item in inventory],
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "features": args.features,
        "versions": {
            k: v
            for k, v in versions.items()
            if k.startswith("qiskit")
            or k in ("numpy", "scipy", "jax", "pyscf", "cupy-cuda12x", "pyopencl")
        },
        "source_commit": os.getenv("GITHUB_SHA"),
        "checks": {},
    }
    checks = report["checks"]
    checks["york_statevector"] = check_backend(Simulator().backend, args.features)
    checks["york_research"] = check_research(Simulator("density_matrix"), "CPU")
    for feature, engine in (("cuda12", "cuda"), ("opencl", "opencl")):
        if feature in args.features:
            from qiskit import QuantumCircuit

            circuit = QuantumCircuit(2)
            circuit.h(0)
            circuit.cx(0, 1)
            circuit.measure_all()
            result = (
                Simulator(engine, precision="single")
                .run(circuit, shots=128, seed_simulator=91)
                .result()
            )
            device = result.results[0].metadata
            counts = result.get_counts()
            if (
                device.get("sampling_device") != "GPU"
                or device.get("host_state_transfers") != 0
                or device.get("device") != "GPU"
                or device.get("gate_count") != 2
                or set(counts) != {"00", "11"}
                or sum(counts.values()) != 128
            ):
                raise RuntimeError(f"{engine} GPU check failed: {device}, {counts}")
            checks[engine] = {
                "bell": counts,
                "metadata": device,
                "research": check_research(Simulator(engine, precision="single"), "GPU"),
            }
    if args.aer in ("native", "york"):
        backend = Simulator("native-aer").backend
        if args.aer == "york":
            from qiskit_aer import AerSimulator

            if type(backend) is not AerSimulator:
                raise RuntimeError("Compatibility import is not the selected York backend")
        checks["york_aer"] = check_backend(backend, args.features, aer=True)
    elif args.aer == "upstream":
        from qiskit_aer import AerSimulator

        checks["upstream_aer"] = check_backend(AerSimulator(), args.features, aer=True)
    if "chemistry" in args.features:
        from qiskit_nature.second_q.drivers import PySCFDriver

        options = {"atom": "H 0 0 0; H 0 0 0.735", "basis": "sto3g"}
        native = PySCFDriver(**options).run()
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
    mode.add_argument("--light", action="store_true", help="York statevector only (default)")
    mode.add_argument("--upstream", action="store_true", help="Explicit official Aer comparison")
    mode.add_argument("--native", action="store_true", help="Isolated York C++ engine")
    mode.add_argument("--compat", action="store_true", help="Also provide old qiskit_aer imports")
    setup.add_argument("--york-wheel", type=Path, help="Local Windows York CPU wheel")
    setup.add_argument(
        "--wheel-dir", type=Path, help="Verified York wheel bundle instead of sources"
    )
    bundle = commands.add_parser("manifest", help="Record an already trusted wheel set")
    bundle.add_argument("--wheel-dir", type=Path, required=True)
    verify = commands.add_parser("check")
    verify.add_argument("--aer", choices=("upstream", "york", "native", "light"), default="light")
    for command in (setup, verify):
        command.add_argument("--features", nargs="+", choices=tuple(FEATURES), default=DEFAULT)
        command.add_argument("--output", type=Path, default=ROOT / "artifacts/windows-native.json")
    args = parser.parse_args()
    if args.command == "install" and args.york_wheel and (args.light or args.upstream):
        parser.error("--york-wheel cannot be combined with --light or --upstream")
    if args.command == "check" and "runtime" in args.features and args.aer in ("light", "native"):
        parser.error("IBM Runtime local mode requires the qiskit_aer compatibility import")
    if (
        sys.platform != "win32"
        or platform.machine().lower() not in ("amd64", "x86_64")
        or sys.maxsize <= 2**32
        or sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 12)
    ):
        parser.error("This verified preset requires Windows x64 CPython 3.12")
    if args.command == "manifest":
        manifest(args.wheel_dir)
    elif args.command == "install":
        try:
            install(args)
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            parser.error(str(exc))
    else:
        check(args)


if __name__ == "__main__":
    main()

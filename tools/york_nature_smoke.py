#!/usr/bin/env python3
# Licensed under the Apache License, Version 2.0.
"""Strict real PySCF calculation followed by local Nature mapping and York simulation."""

import argparse
import importlib.util
import json
from pathlib import Path
import platform
import tempfile

from qiskit.quantum_info import Statevector
from qiskit_nature.second_q.circuit.library import HartreeFock
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_aer_york import Toolkit
from qiskit_aer_york_qiskit import save_expectation_value, save_statevector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, choices=("native", "wsl"))
    parser.add_argument("--python", help="Explicit worker Python executable")
    parser.add_argument("--distribution", help="Explicit WSL distribution")
    parser.add_argument(
        "--engine",
        choices=("statevector", "cuda"),
        default="statevector",
        help="Local H2 simulator; selecting cuda requires physical GPU execution",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(importlib.util.find_spec(name) for name in ("qiskit_aer", "qiskit_aer_york_runtime")):
        raise RuntimeError("This check requires native Aer to be absent")
    if args.runtime == "wsl" and importlib.util.find_spec("pyscf") is not None:
        raise RuntimeError("WSL evidence requires PySCF to be absent from the Windows controller")
    toolkit = Toolkit()
    driver = toolkit.driver("pyscf")
    options = dict(
        atom="H 0 0 0; H 0 0 0.735",
        basis="sto3g",
        runtime=args.runtime,
        python=args.python,
        distribution=args.distribution,
    )
    result = driver.run_integrals(**options)
    nature = toolkit.integration("nature")
    problem = nature.from_integrals(result)
    legacy = driver.run(**options)
    worker_platform = result.metadata["provenance"]["worker_platform"]
    expected_system = platform.system() if args.runtime == "native" else "Linux"
    if worker_platform["system"] != expected_system or legacy["worker_platform"] != worker_platform:
        raise AssertionError(f"Unexpected PySCF worker platform: {worker_platform}")
    with tempfile.TemporaryDirectory(prefix="york-h2-") as temporary:
        path = Path(temporary) / "h2.fcidump"
        path.write_text(legacy["fcidump"], encoding="utf-8")
        legacy_problem = nature.from_fcidump(path)
    if problem.num_particles != (1, 1) or problem.num_spatial_orbitals != 2:
        raise AssertionError("Incorrect H2 electron/orbital data")
    mapper = JordanWignerMapper()
    operator = nature.qubit_operator(problem, mapper)
    if not operator.equiv(nature.qubit_operator(legacy_problem, mapper)):
        raise AssertionError("Binary and FCIDump molecular Hamiltonians differ")
    # An open-shell calculation catches spin metadata loss independently of RHF H2.
    open_options = dict(options, atom="H 0 0 0", spin=1)
    open_data = driver.run_integrals(**open_options)
    open_problem = nature.from_integrals(open_data)
    open_legacy = driver.run(**open_options)
    with tempfile.TemporaryDirectory(prefix="york-spin-") as temporary:
        path = Path(temporary) / "h.fcidump"
        path.write_text(open_legacy["fcidump"], encoding="utf-8")
        open_legacy_problem = nature.from_fcidump(path)
    if open_problem.num_particles != (1, 0) or open_legacy_problem.num_particles != (1, 0):
        raise AssertionError("ROHF spin/electron counts were lost")
    open_circuit = HartreeFock(
        open_problem.num_spatial_orbitals, open_problem.num_particles, mapper
    )
    open_vector = Statevector.from_instruction(open_circuit)
    open_energy = float(open_vector.expectation_value(nature.qubit_operator(open_problem)).real)
    open_energy += open_problem.hamiltonian.nuclear_repulsion_energy
    if abs(open_energy - open_data.metadata["reference_energy"]) > 1e-9:
        raise AssertionError("Open-shell energy differs from PySCF")
    circuit = HartreeFock(problem.num_spatial_orbitals, problem.num_particles, mapper)
    expected = Statevector.from_instruction(circuit)
    circuit = circuit.decompose()
    simulator = toolkit.simulator(args.engine, precision="double")
    energy_circuit = circuit.copy()
    save_expectation_value(energy_circuit, operator)
    execution = simulator.run(energy_circuit, shots=1).result()
    execution_metadata = execution.results[0].metadata
    expected_device = "GPU" if args.engine == "cuda" else "CPU"
    if (
        execution_metadata.get("engine") != args.engine
        or execution_metadata.get("device") != expected_device
        or execution_metadata.get("observable_device") != expected_device
        or (expected_device == "GPU" and execution_metadata.get("host_state_transfers") != 0)
        or execution_metadata.get("platform_system") != platform.system()
        or execution_metadata.get("gate_count", 0) <= 0
    ):
        raise AssertionError(
            f"Missing local {args.engine} execution evidence: {execution_metadata}"
        )
    nuclear = float(problem.hamiltonian.nuclear_repulsion_energy)
    energy = float(execution.data()["expectation_value"]) + nuclear
    # A separate reference run explicitly requests the vector. It must not
    # hide a host download on the energy-only path above.
    save_statevector(circuit)
    vector = simulator.run(circuit, shots=1).result().get_statevector()
    host_energy = float(vector.expectation_value(operator).real) + nuclear
    if abs(energy - host_energy) > 1e-9:
        raise AssertionError(f"Direct and exported-state energies differ: {energy}, {host_energy}")
    reference = float(result.metadata["reference_energy"])
    if abs(energy - reference) > 1e-9 or abs(reference - (-1.116998996754004)) > 1e-8:
        raise AssertionError(f"H2 energy mismatch: York={energy}, PySCF={reference}")
    if not vector.equiv(expected):
        raise AssertionError("Hartree-Fock circuit/reference state differs")
    evidence = {
        "passed": True,
        "controller_system": platform.system(),
        "worker_platform": worker_platform,
        "runtime": args.runtime,
        "pyscf_version": result.metadata["provenance"]["pyscf_version"],
        "array_transport": True,
        "binary_matches_fcidump": True,
        "rohf_spin_verified": True,
        "open_shell_energy": open_energy,
        "controller_has_pyscf": importlib.util.find_spec("pyscf") is not None,
        "native_aer_installed": False,
        "num_spatial_orbitals": problem.num_spatial_orbitals,
        "reference_energy": reference,
        "simulated_energy": energy,
        "exported_state_energy": host_energy,
        "pauli_terms": len(operator),
        "error": abs(energy - reference),
        "execution": execution_metadata,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()

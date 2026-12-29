# Licensed under the Apache License, Version 2.0.
"""Qiskit integration, imported only after the user selects a Qiskit plugin."""

from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

from qiskit.circuit import (
    BreakLoopOp,
    ContinueLoopOp,
    ForLoopOp,
    IfElseOp,
    Instruction,
    Measure,
    Parameter,
    Reset,
    SwitchCaseOp,
    WhileLoopOp,
)
from qiskit.circuit.library import CXGate, UGate
from qiskit.providers import BackendV2, JobV1, JobStatus, Options
from qiskit.transpiler import Target
from qiskit_aer_york import SimulationError

_EXECUTOR = ThreadPoolExecutor()


class SimulationJob(JobV1):
    def __init__(
        self, backend, job_id, fn, *, circuits, parameter_binds, run_options, executor=None
    ):
        super().__init__(backend, job_id)
        self._executor = executor or _EXECUTOR
        self._fn = fn
        self._args = (circuits, parameter_binds, run_options, job_id)
        self._future = None

    def submit(self):
        if self._future is not None:
            raise SimulationError("Job has already been submitted")
        self._future = self._executor.submit(self._fn, *self._args)

    def result(self, timeout=None):
        return self._future.result(timeout=timeout)

    def cancel(self):
        return self._future.cancel()

    def status(self):
        if self._future is None:
            return JobStatus.INITIALIZING
        if self._future.cancelled():
            return JobStatus.CANCELLED
        if self._future.done():
            return JobStatus.ERROR if self._future.exception() else JobStatus.DONE
        return JobStatus.RUNNING if self._future.running() else JobStatus.QUEUED


class StatevectorBackend(BackendV2):
    """York BackendV2. The selected provider owns all state evolution."""

    def __init__(self, provider, *, engine, device, **options):
        super().__init__(name=f"york_{engine}", backend_version=version("qiskit-aer-york-qiskit"))
        self.state_provider = provider
        self.engine = engine
        self.expected_device = device
        self._target = Target(num_qubits=32)
        self._target.add_instruction(
            UGate(*(Parameter(name) for name in ("theta", "phi", "lambda"))), name="u"
        )
        self._target.add_instruction(CXGate(), name="cx")
        self._target.add_instruction(Measure(), name="measure")
        self._target.add_instruction(Reset(), name="reset")
        for op, name in (
            (IfElseOp, "if_else"),
            (WhileLoopOp, "while_loop"),
            (ForLoopOp, "for_loop"),
            (SwitchCaseOp, "switch_case"),
            (BreakLoopOp, "break_loop"),
            (ContinueLoopOp, "continue_loop"),
        ):
            self._target.add_instruction(op, name=name)
        # These directives have variable arity. The planner validates their
        # width and parameters after transpilation, before allocating a state.
        for name in ("save_statevector", "save_density_matrix", "save_expval", "kraus", "superop"):
            self._target.add_instruction(Instruction, name=name)
        self.set_options(**options)

    @classmethod
    def _default_options(cls):
        return Options(
            method="automatic",
            precision="double",
            shots=1024,
            memory=False,
            seed_simulator=None,
            executor=None,
            noise_model=None,
            max_memory_mb=1024,
            max_control_flow_steps=10000,
            engine_options=None,
        )

    @property
    def target(self):
        return self._target

    @property
    def max_circuits(self):
        return None

    def run(self, circuits, parameter_binds=None, **options):
        from .statevector import submit_job

        merged = dict(self.options)
        merged.update(options)
        if self.engine == "density_matrix" and merged["method"] != "density_matrix":
            raise SimulationError("Do not override the density_matrix engine's method")
        return submit_job(self, circuits, parameter_binds, merged)


class QiskitIntegration:
    api_version = 1

    def as_backend(self, simulator):
        backend = simulator.backend
        if not isinstance(backend, BackendV2):
            raise SimulationError("The selected engine does not provide a Qiskit BackendV2")
        return backend

    def sampler(self, simulator, **options):
        from qiskit.primitives import BackendSamplerV2

        return BackendSamplerV2(backend=self.as_backend(simulator), options=options)

    def estimator(self, simulator, **options):
        from qiskit.primitives import BackendEstimatorV2

        return BackendEstimatorV2(backend=self.as_backend(simulator), options=options)


def save_statevector(circuit, label="statevector"):
    """Append a save directive without importing or monkey-patching Aer."""
    instruction = Instruction("save_statevector", circuit.num_qubits, 0, [], label=label)
    instruction._subtype = "single"
    instruction._directive = True
    circuit.append(instruction, circuit.qubits)
    return circuit


def save_density_matrix(circuit, label="density_matrix"):
    """Save the full density matrix, averaged over measured branches."""
    instruction = Instruction("save_density_matrix", circuit.num_qubits, 0, [], label=label)
    instruction._subtype = "average"
    instruction._directive = True
    circuit.append(instruction, circuit.qubits)
    return circuit


def save_expectation_value(circuit, operator, qubits=None, label="expectation_value"):
    """Save a Hermitian Pauli sum on ordered targets without importing Aer."""
    import numpy as np
    from qiskit.quantum_info import SparsePauliOp

    observable = SparsePauliOp(operator).simplify(atol=0, rtol=0)
    wires = circuit.qubits if qubits is None else list(qubits)
    if len(wires) != observable.num_qubits:
        raise ValueError("Pauli width must match the selected targets")
    terms = []
    for pauli, coefficient in observable.label_iter():
        if not np.isfinite(coefficient) or abs(coefficient.imag) > 1e-12:
            raise ValueError("The observable must be finite and Hermitian")
        terms.append((pauli, (float(coefficient.real), 0.0)))
    instruction = Instruction("save_expval", len(wires), 0, terms, label=label)
    instruction._subtype = "average"
    instruction._directive = True
    circuit.append(instruction, wires)
    return circuit

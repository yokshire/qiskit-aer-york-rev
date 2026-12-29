# Licensed under the Apache License, Version 2.0.
"""Shared Qiskit JobV1 orchestration for York and legacy accelerator adapters."""

from collections import OrderedDict
import copy
import numbers
import platform
import time
import uuid

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp, ForLoopOp, ParameterExpression
from qiskit.result import Result

from qiskit_aer_york import SimulationError
from . import SimulationJob
from .execution import Runner
from .noise import as_noise_model
from .planning import compile_plan

SUPPORTED_OPTIONS = {
    "engine_options",
    "method",
    "precision",
    "shots",
    "memory",
    "seed_simulator",
    "executor",
    "noise_model",
    "max_memory_mb",
    "max_control_flow_steps",
}


def _checked(options, provider):
    unsupported = set(options) - SUPPORTED_OPTIONS
    if unsupported:
        raise SimulationError(f"Unsupported York options: {sorted(unsupported)}")
    opts = dict(options)
    opts.setdefault("max_control_flow_steps", 10000)
    opts.setdefault("precision", "double")
    opts.setdefault("method", "automatic")
    opts.setdefault("shots", 1024)
    if opts["method"] not in ("automatic", "statevector", "density_matrix"):
        raise SimulationError("Choose method='automatic', 'statevector' or 'density_matrix'")
    if opts["precision"] not in ("double", "single"):
        raise SimulationError("precision must be 'double' or 'single'")
    for key in ("shots", "max_control_flow_steps"):
        value = opts[key]
        if not isinstance(value, numbers.Integral) or isinstance(value, bool) or value < 1:
            raise SimulationError(f"{key} must be a positive integer")
        opts[key] = int(value)
    limit = opts.get("max_memory_mb")
    if limit is not None and (
        not isinstance(limit, numbers.Real)
        or isinstance(limit, bool)
        or not np.isfinite(limit)
        or limit <= 0
    ):
        raise SimulationError("max_memory_mb must be a finite positive number or None")
    if not isinstance(opts.get("memory", False), bool):
        raise SimulationError("memory must be a boolean")
    if opts.get("engine_options") is not None and not isinstance(opts["engine_options"], dict):
        raise SimulationError("engine_options must be a dictionary")
    opts["noise_model"] = as_noise_model(opts.get("noise_model"))
    if not getattr(provider, "york_mixed_state", False):
        if not opts["noise_model"].is_ideal():
            raise SimulationError("This provider does not implement noise")
        if opts["method"] == "density_matrix":
            raise SimulationError("This provider does not implement density_matrix")
    if opts["method"] == "statevector" and opts["noise_model"].has_quantum_errors:
        raise SimulationError("Quantum noise needs method='density_matrix' or 'automatic'")
    return opts


def submit_job(
    backend,
    circuits,
    parameter_binds,
    options,
    *,
    provider=None,
    accelerator=None,
    job_type=SimulationJob,
    error_type=SimulationError,
):
    """Select the requested engine once; preserve the caller's job and error types."""
    legacy = accelerator is not None
    if not legacy:
        provider = backend.state_provider
    try:
        opts = _checked(options, provider)
        circuits = [circuits] if isinstance(circuits, QuantumCircuit) else list(circuits)
        if not circuits or not all(isinstance(c, QuantumCircuit) for c in circuits):
            raise SimulationError("Expected a QuantumCircuit or a nonempty list of circuits")
    except SimulationError as exc:
        if not legacy:
            raise
        raise error_type(str(exc)) from exc
    executor = opts.pop("executor", None)

    def execute(job_circuits, binds, settings, job_id):
        try:
            return _execute(backend, provider, job_circuits, binds, settings, job_id, accelerator)
        except SimulationError as exc:
            if not legacy:
                raise
            raise error_type(str(exc)) from exc

    job = job_type(
        backend,
        str(uuid.uuid4()),
        execute,
        circuits=[circuit.copy() for circuit in circuits],
        parameter_binds=copy.deepcopy(parameter_binds),
        run_options=copy.deepcopy(opts),
        executor=executor,
    )
    job.submit()
    return job


def _external_parameters(circuit):
    """Early Qiskit 2.x includes loop indices in QuantumCircuit.parameters."""
    parameters = set(circuit.parameters)
    if not parameters or not any(
        isinstance(instruction.operation, ControlFlowOp) for instruction in circuit.data
    ):
        return parameters
    required = set(getattr(circuit.global_phase, "parameters", ()))
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, ControlFlowOp):
            for body in operation.blocks:
                local = _external_parameters(body)
                if isinstance(operation, ForLoopOp):
                    local.discard(operation.params[1])
                required.update(local)
        else:
            for value in operation.params:
                if isinstance(value, ParameterExpression):
                    required.update(value.parameters)
    return required


def _bind_circuits(circuits, binds):
    if binds is None:
        binds = [{} for _ in circuits]
    if len(binds) != len(circuits):
        raise SimulationError("parameter_binds must contain one dictionary per circuit")
    for circuit, table in zip(circuits, binds):
        required = _external_parameters(circuit)
        if not table:
            if required:
                raise SimulationError("Circuit contains unbound parameters")
            yield circuit
            continue
        if set(table) != required:
            raise SimulationError("parameter_binds must bind every circuit parameter exactly once")
        lengths = {len(values) for values in table.values()}
        if len(lengths) != 1 or next(iter(lengths)) < 1:
            raise SimulationError("Parameter value lists must have the same positive length")
        for index in range(next(iter(lengths))):
            yield circuit.assign_parameters(
                {param: values[index] for param, values in table.items()}
            )


def _memory(circuit, plan, options, device):
    """Conservative peak for state buffers, exported states and bounded shot scratch."""
    width = circuit.num_qubits
    n = 1 << width
    size = n * n if plan.mixed else n
    item = 16 if options["precision"] == "double" else 8
    # GPU: current/spare. CPU tensor permutations and matrix products may need
    # additional contiguous temporaries. Returned arrays persist across batches.
    required = size * item * (2 if device == "GPU" else 4)
    if plan.saved_bytes:
        required += size * item + 2 * plan.saved_bytes
    if plan.measured and device == "CPU":
        required += n * 8
    if plan.branching:
        required += options["shots"] * 32
    if plan.measured and options.get("memory"):
        required += options["shots"] * (64 + (circuit.num_clbits + 3) // 4)
    return required


def _execute(backend, provider, circuits, binds, options, job_id, accelerator):
    started = time.perf_counter()
    legacy = accelerator is not None
    engine = accelerator if legacy else backend.engine
    device = "GPU" if legacy else backend.expected_device
    cache = OrderedDict()
    experiments = []
    retained = 0
    limit = options.get("max_memory_mb")
    budget = None if limit is None else limit * 1024**2
    for circuit in _bind_circuits(circuits, binds):
        plan = compile_plan(circuit, cache, options["noise_model"], options)
        if not getattr(provider, "york_mixed_state", False):
            if plan.branching:
                raise SimulationError(
                    "This provider requires terminal measurements; reset unsupported"
                )
            if plan.mixed:
                raise SimulationError("This provider does not implement density_matrix")
        required = retained + _memory(circuit, plan, options, device)
        chunk = min(options["shots"], 65536)
        if not plan.measured and not plan.branching:
            chunk = 0
        if budget is not None:
            chunk = min(chunk, int((budget - required) // 64))
            if required > budget or (chunk < 1 and (plan.measured or plan.branching)):
                raise SimulationError("Quantum state or saved results exceed max_memory_mb")
        retained += plan.saved_bytes
        if options.get("memory") and plan.measured:
            retained += options["shots"] * (64 + (circuit.num_clbits + 3) // 4)
        experiments.append((circuit, plan, required + chunk * 64, max(1, chunk)))
    del cache
    results = []
    rng = np.random.default_rng(options.get("seed_simulator"))
    for circuit, plan, required, chunk in experiments:
        state = provider.create_state(
            circuit.num_qubits * (2 if plan.mixed else 1),
            options["precision"],
            options.get("engine_options") or {},
        )
        if state.metadata.get("device") != device:
            raise SimulationError(f"Plugin did not report {device} execution")
        runner = Runner(state, circuit, plan, options, rng, chunk)
        try:
            data = runner.run()
        finally:
            finish = getattr(state, "finish", None)
            if callable(finish):
                finish()
            else:
                runner.snapshot()
        results.append(
            {
                "success": True,
                "status": "DONE",
                "shots": options["shots"],
                "data": data,
                "header": {
                    "name": circuit.name,
                    "metadata": circuit.metadata,
                    "memory_slots": circuit.num_clbits,
                    "creg_sizes": [[reg.name, reg.size] for reg in circuit.cregs],
                },
                "metadata": runner.metadata(engine, legacy, required),
            }
        )
        del finish, runner, state
    return Result.from_dict(
        {
            "backend_name": backend.name,
            "backend_version": backend.backend_version,
            "job_id": job_id,
            "qobj_id": None,
            "success": True,
            "results": results,
            "time_taken": time.perf_counter() - started,
            "metadata": {
                "accelerator" if legacy else "engine": engine,
                "device": device,
                "platform_system": platform.system(),
            },
        }
    )

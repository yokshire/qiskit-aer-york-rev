# Licensed under the Apache License, Version 2.0.
"""Lower bound Qiskit instructions into a validated, device-independent plan."""

from dataclasses import dataclass, field

import numpy as np
from qiskit.circuit import (
    Barrier,
    BreakLoopOp,
    CASE_DEFAULT,
    ContinueLoopOp,
    ForLoopOp,
    Gate,
    IfElseOp,
    Instruction,
    Measure,
    Reset,
    SwitchCaseOp,
    WhileLoopOp,
)
from qiskit.quantum_info import Kraus, Operator, Pauli, SuperOp
from qiskit_aer_york import SimulationError

from .classical import predicate
from .noise import _channel


@dataclass
class Plan:
    operations: list = field(default_factory=list)
    terminal: list = field(default_factory=list)
    labels: set = field(default_factory=set)
    measured: bool = False
    branching: bool = False
    mixed: bool = False
    saved_bytes: int = 0
    validations: int = 0
    cache_hits: int = 0


@dataclass
class Jump:
    condition: object = None
    target: int = -1


def _matrix(gate, width, cache, plan, tolerance):
    if not 1 <= width <= 4:
        raise SimulationError("Transpile gates wider than four targets to ['u', 'cx']")
    try:
        matrix = np.asarray(Operator(gate).data, dtype=np.complex128)
    except Exception as exc:
        raise SimulationError(f"Cannot convert gate {gate.name!r} to a unitary matrix") from exc
    size = 1 << width
    if matrix.shape != (size, size):
        raise SimulationError(f"Instruction {gate.name!r} has an invalid matrix shape")
    key = (size, matrix.tobytes())
    if key in cache:
        matrix = cache.pop(key)
        plan.cache_hits += 1
    else:
        if not np.all(np.isfinite(matrix)) or not np.allclose(
            matrix.conj().T @ matrix, np.eye(size), atol=tolerance, rtol=tolerance
        ):
            raise SimulationError(f"Instruction {gate.name!r} is not unitary")
        matrix = np.frombuffer(key[1], dtype=np.complex128).reshape(size, size)
        plan.validations += 1
    cache[key] = matrix
    if len(cache) > 256:
        cache.popitem(last=False)
    return matrix


def _save(plan, operation, qubits, n, depth):
    if depth:
        raise SimulationError("Place saves outside control-flow blocks")
    kind = operation.name
    label = operation.label
    if not label or label in plan.labels:
        raise SimulationError(f"Duplicate save label or missing label: {label}")
    plan.labels.add(label)
    if kind in ("save_statevector", "save_density_matrix"):
        if qubits != tuple(range(n)):
            raise SimulationError(f"{kind} must cover all qubits in circuit order")
        if kind == "save_statevector" and plan.branching:
            raise SimulationError("Use save_density_matrix after mid-circuit measurement or reset")
        plan.saved_bytes += 16 << (n if kind == "save_statevector" else 2 * n)
    subtype = "single" if kind == "save_statevector" else "average"
    if getattr(operation, "_subtype", None) != subtype:
        raise SimulationError("Conditional and per-shot saves are unsupported")
    if kind == "save_expval":
        terms = []
        for text, coeffs in operation.params:
            pauli = Pauli(text)
            if len(pauli) != len(qubits) or not np.isfinite(coeffs[0]):
                raise SimulationError("Invalid Pauli dimension or coefficient")
            terms.append((pauli, float(coeffs[0])))
        plan.operations.append((kind, qubits, (label, terms)))
    else:
        plan.operations.append((kind, qubits, label))


def compile_plan(circuit, cache, noise, options):
    """Flatten nested bit scopes and jumps before allocating the first state."""
    plan = Plan(mixed=options["method"] == "density_matrix" or noise.has_quantum_errors)
    ops = plan.operations
    tol = 4 * np.finfo(np.float32).eps if options["precision"] == "single" else 1e-10
    max_steps = options["max_control_flow_steps"]

    def jump(condition=None):
        edge = Jump(condition)
        ops.append(("jump", (), edge))
        return edge

    def block(current, wires, slots, depth=0, loop=None):
        if depth > 64:
            raise SimulationError("Control-flow nesting exceeds 64 levels")
        bits = dict(zip(current.clbits, slots))
        targets = dict(zip(current.qubits, wires))
        instructions = [i for i in current.data if not isinstance(i.operation, Barrier)]
        boundary = len(instructions)
        if depth == 0:
            while boundary and isinstance(instructions[boundary - 1].operation, Measure):
                boundary -= 1
            # Quantum errors on measurements must be applied in sequence,
            # particularly for repeated measurement of the same qubit.
            if noise.has_quantum_errors and any(
                noise.channel(i.operation, tuple(targets[q] for q in i.qubits)) is not None
                for i in instructions[boundary:]
            ):
                boundary = len(instructions)
        elif float(current.global_phase):
            ops.append(("phase", (), np.exp(1j * float(current.global_phase))))

        for pos, inst in enumerate(instructions):
            op = inst.operation
            qs = tuple(targets[q] for q in inst.qubits)
            cs = tuple(bits[c] for c in inst.clbits)
            if depth and len(ops) >= max_steps:
                raise SimulationError("Expanded circuit exceeds max_control_flow_steps")
            if isinstance(op, IfElseOp):
                skip = jump(predicate(op.condition, bits))
                block(op.blocks[0], qs, cs, depth + 1, loop)
                if len(op.blocks) == 2:
                    end = jump()
                    skip.target = len(ops)
                    block(op.blocks[1], qs, cs, depth + 1, loop)
                    end.target = len(ops)
                else:
                    skip.target = len(ops)
                continue
            if isinstance(op, SwitchCaseOp):
                target = predicate(op.target, bits)
                exits = []
                default = None
                for values, body in op.cases_specifier():
                    if CASE_DEFAULT in values:
                        default = body
                        continue
                    skip = jump(lambda memory, fn=target, cases=tuple(values): fn(memory) in cases)
                    block(body, qs, cs, depth + 1, loop)
                    exits.append(jump())
                    skip.target = len(ops)
                if default is not None:
                    block(default, qs, cs, depth + 1, loop)
                for edge in exits:
                    edge.target = len(ops)
                continue
            if isinstance(op, (WhileLoopOp, ForLoopOp)):
                exits = []
                if isinstance(op, WhileLoopOp):
                    start = len(ops)
                    exits.append(jump(predicate(op.condition, bits)))
                    next_iteration = []
                    block(op.blocks[0], qs, cs, depth + 1, (exits, next_iteration))
                    next_iteration.append(jump())
                    for edge in next_iteration:
                        edge.target = start
                else:
                    domain, param, body = op.params
                    if len(domain) > max_steps:
                        raise SimulationError("Loop exceeds max_control_flow_steps")
                    for value in domain:
                        iteration = body
                        if param is not None and param in body.parameters:
                            iteration = body.assign_parameters({param: value})
                        next_iteration = []
                        block(iteration, qs, cs, depth + 1, (exits, next_iteration))
                        for edge in next_iteration:
                            edge.target = len(ops)
                for edge in exits:
                    edge.target = len(ops)
                continue
            if isinstance(op, (BreakLoopOp, ContinueLoopOp)):
                if loop is None:
                    raise SimulationError("Loop control outside a loop")
                loop[0 if isinstance(op, BreakLoopOp) else 1].append(jump())
                continue
            if getattr(op, "condition", None) is not None:
                raise SimulationError("Use if_test for classically controlled operations")
            if isinstance(op, Measure):
                plan.measured = True
                readout = noise.readout(qs[0])
                channel = noise.channel(op, qs)
                if channel is not None:
                    ops.append(("channel", qs, channel))
                if pos >= boundary:
                    plan.terminal.append((qs[0], cs[0], readout))
                else:
                    plan.branching = True
                    ops.append(("measure", qs, (cs[0], readout)))
                continue
            if isinstance(op, Gate):
                matrix = _matrix(op, len(qs), cache, plan, tol)
                ops.append(("gate", qs, matrix))
            elif isinstance(op, Reset):
                plan.branching = True
                ops.append(("reset", qs, None))
            elif op.name in ("save_statevector", "save_density_matrix", "save_expval"):
                _save(plan, op, qs, circuit.num_qubits, depth)
                continue
            elif (
                type(op) is Instruction
                and op.name in ("kraus", "superop")
                and op.definition is None
            ):
                if len(qs) not in (1, 2):
                    raise SimulationError("Quantum channels support one or two qubits")
                channel = Kraus(op.params) if op.name == "kraus" else SuperOp(op.params[0])
                if channel.num_qubits != len(qs):
                    raise SimulationError("Quantum channel has incorrect target width")
                ops.append(("channel", qs, _channel(channel).data))
                plan.mixed = True
                continue
            else:
                raise SimulationError(
                    f"Unsupported instruction {op.name!r}; transpile to ['u', 'cx']"
                )
            channel = noise.channel(op, qs)
            if channel is not None:
                ops.append(("channel", qs, channel))

    block(circuit, range(circuit.num_qubits), range(circuit.num_clbits))
    if plan.mixed and options["method"] == "statevector":
        raise SimulationError("Quantum noise needs method='density_matrix' or 'automatic'")
    if plan.mixed and any(action == "save_statevector" for action, _, _ in ops):
        raise SimulationError("Use save_density_matrix for mixed states")
    if plan.measured:
        for key in ("counts", "memory") if options.get("memory") else ("counts",):
            if key in plan.labels:
                raise SimulationError(f"Save label {key!r} conflicts with measurement output")
    return plan

# Licensed under the Apache License, Version 2.0.
"""Device-independent evolution, snapshots and classical shot routing."""

from collections import Counter
import platform

import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector
from qiskit_aer_york import SimulationError


# In column-major order, vec(U rho U†) = (conj(U) ⊗ U) vec(rho).
_RESET = np.array([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex)


def _pauli_masks(pauli, wires):
    x = sum(1 << q for q, bit in zip(wires, pauli.x) if bit)
    z = sum(1 << q for q, bit in zip(wires, pauli.z) if bit)
    return x, z, ((x & z).bit_count() - int(pauli.phase)) % 4


def _write(value, bit, outcome):
    return (value & ~(1 << bit)) | (int(outcome) << bit)


def _measure(value, sample, measurements, rng):
    for qubit, clbit, readout in measurements:
        bit = (int(sample) >> qubit) & 1
        if readout is not None:
            bit = rng.random() < readout[bit, 1]
        value = _write(value, clbit, bit)
    return value


class Runner:
    def __init__(self, state, circuit, plan, options, rng, block_size):
        self.state = state
        self.plan = plan
        self.options = options
        self.rng = rng
        self.block_size = block_size
        self.shots = options["shots"]
        self.width = circuit.num_qubits
        self.size = 1 << self.width
        self.phase = np.exp(1j * float(circuit.global_phase))
        self.mixed = plan.mixed
        self.tolerance = 1e-5 if options["precision"] == "single" else 1e-10
        self.host = None
        self.transfers = 0
        self.data = {}
        self.counts = Counter()
        self.memory = [None] * self.shots if options.get("memory") and plan.measured else None
        self.gates = self.replays = self.branch_count = 0
        self.sampling_device = self.observable_device = None
        self.device_readout = callable(getattr(state, "sample_blocks", None))

    def snapshot(self):
        if self.host is None:
            self.host = self.state.to_host()
            self.transfers += 1
        return self.host

    def matrix(self):
        flat = self.snapshot()
        if self.mixed:
            return flat.reshape((self.size, self.size), order="F")
        return np.outer(flat, flat.conj())

    def expectation(self, terms, wires):
        if self.device_readout:
            self.observable_device = "GPU"
            return self.state.expectation(
                self.size,
                self.mixed,
                [(_pauli_masks(pauli, wires), coeff) for pauli, coeff in terms],
            )
        self.observable_device = "CPU"
        state = DensityMatrix(self.matrix()) if self.mixed else Statevector(self.snapshot())
        return sum(
            coeff * state.expectation_value(pauli, qargs=list(wires)).real for pauli, coeff in terms
        )

    def probabilities(self):
        if self.mixed:
            probs = np.diag(self.matrix()).real.astype(np.float64, copy=True)
            if probs.min() < -self.tolerance:
                raise SimulationError("Negative probability on density matrix diagonal")
            np.maximum(probs, 0, out=probs)
        else:
            # The ufunc's complex128 -> float64 loop retains imaginary amplitudes
            # and widens complex64 input without a full complex128 state copy.
            probs = np.abs(self.snapshot(), dtype=np.float64)
            np.square(probs, out=probs)
        return probs

    def samples(self, count):
        if self.device_readout:
            self.sampling_device = "GPU"
            yield from self.state.sample_blocks(
                self.size, self.mixed, self.rng, count, self.block_size, self.tolerance
            )
            return
        self.sampling_device = "CPU"
        probs = self.probabilities()
        norm = probs.sum()
        if not np.isfinite(norm) or abs(norm - 1) > self.tolerance:
            raise SimulationError(f"Quantum state lost normalization: {norm}")
        probs /= norm
        np.cumsum(probs, out=probs)
        probs /= probs[-1]
        for start in range(0, count, self.block_size):
            draws = self.rng.random(min(count - start, self.block_size))
            yield np.searchsorted(probs, draws, side="right")

    def terminal(self, indices, bits):
        """Keep seeded shot order, including across branch groups and repeated clbits."""
        if not self.plan.measured:
            return
        measurements = self.plan.terminal
        if not measurements:
            key = hex(bits)
            self.counts[key] += len(indices)
            if self.memory is not None:
                for i in indices:
                    self.memory[i] = key
            return
        offset = 0
        aggregate = self.memory is None and not any(m[2] is not None for m in measurements)
        for samples in self.samples(len(indices)):
            if aggregate:
                unique, first, freq = np.unique(samples, return_index=True, return_counts=True)
                for i in first.argsort():
                    value = _measure(bits, unique[i], measurements, self.rng)
                    self.counts[hex(value)] += int(freq[i])
            else:
                for sample in samples:
                    key = hex(_measure(bits, sample, measurements, self.rng))
                    self.counts[key] += 1
                    if self.memory is not None:
                        self.memory[indices[offset]] = key
                    offset += 1

    def _apply(self, matrix, wires, channel=False):
        self.host = None
        if self.mixed:
            columns = tuple(q + self.width for q in wires)
            if channel:
                self.state.apply(matrix, wires + columns)
            else:
                self.state.apply(matrix, wires)
                self.state.apply(matrix.conj(), columns)
        else:
            self.state.apply(matrix, wires)

    def _outcomes(self, indices, q, measurement):
        """Separate physical outcomes from classical readout flips before feedback."""
        outcomes = np.empty(len(indices), dtype=bool)
        offset = 0
        for draws in self.samples(len(indices)):
            outcomes[offset : offset + len(draws)] = (draws >> q) & 1
            offset += len(draws)
        bit = 1 << q
        readout = None if measurement is None else measurement[1]
        for value in (0, 1):
            group = np.asarray(indices)[outcomes == value]
            if not len(group):
                continue
            if self.device_readout:
                weight = self.state.probability(self.size, self.mixed, bit, value << q)
            else:
                probs = self.probabilities()
                weight = probs.reshape(-1, 2, bit)[:, value, :].sum()
            if not np.isfinite(weight) or weight <= 0:
                raise SimulationError("Measured an outcome of zero probability")
            project = np.zeros((2, 2), dtype=complex)
            project[0 if measurement is None else value, value] = 1 / np.sqrt(weight)
            if readout is None:
                yield group, value, project
            else:
                reported = self.rng.random(len(group)) < readout[value, 1]
                for observed in (0, 1):
                    selected = group[reported == observed]
                    if len(selected):
                        yield selected, observed, project

    def _restore(self, history):
        """Replay a shared matrix prefix rather than copying an entire state per branch."""
        self.host = None
        self.state.reset_zero()
        path = []
        while history is not None:
            instruction, history = history
            path.append(instruction)
        self.replays += len(path)
        for instruction in reversed(path):
            self._apply(*instruction)

    def run(self):
        # Follow one branch in place; keep only the indices and immutable
        # matrix history of siblings. A full device state never leaves the
        # device for a measurement, conditional jump or reset.
        pending = [(0, range(self.shots), 0, None, self.phase, 0)]
        while pending:
            pc, indices, bits, history, phase, steps = pending.pop()
            if history is not None:
                self._restore(history)
            while pc < len(self.plan.operations):
                action, wires, payload = self.plan.operations[pc]
                pc += 1
                if action == "jump":
                    steps += 1
                    if steps > self.options["max_control_flow_steps"]:
                        raise SimulationError("Exceeded max_control_flow_steps")
                    if payload.condition is None or not payload.condition(bits):
                        pc = payload.target
                    continue
                if action == "phase":
                    phase *= payload
                    continue
                if action == "save_statevector":
                    self.data[payload] = Statevector(
                        self.snapshot().astype(complex, copy=False) * phase
                    )
                    continue
                if action == "save_density_matrix":
                    if payload not in self.data:
                        self.data[payload] = np.zeros((self.size, self.size), dtype=complex)
                    self.data[payload] += (len(indices) / self.shots) * self.matrix()
                    continue
                if action == "save_expval":
                    label, terms = payload
                    value = float(self.expectation(terms, wires))
                    if not np.isfinite(value):
                        raise SimulationError("Nonfinite expectation value")
                    self.data[label] = (
                        self.data.get(label, 0.0) + (len(indices) / self.shots) * value
                    )
                    continue
                if action == "gate":
                    self.gates += 1
                    instruction = (payload, wires, False)
                elif action == "channel":
                    instruction = (payload, wires, True)
                elif action == "reset" and self.mixed:
                    instruction = (_RESET, wires, True)
                elif action in ("measure", "reset"):
                    groups = list(self._outcomes(indices, wires[0], payload))
                    for group, observed, project in groups[1:]:
                        value = bits if payload is None else _write(bits, payload[0], observed)
                        path = ((project, wires, False), history)
                        pending.append((pc, group, value, path, phase, steps))
                    indices, observed, project = groups[0]
                    if payload is not None:
                        bits = _write(bits, payload[0], observed)
                    instruction = (project, wires, False)
                    del groups
                else:
                    raise SimulationError(f"Unknown planned operation {action!r}")
                self._apply(*instruction)
                if self.plan.branching:
                    history = (instruction, history)
            self.terminal(indices, bits)
            self.branch_count += 1
        for key, value in self.data.items():
            if isinstance(value, np.ndarray):
                self.data[key] = DensityMatrix(value)
        if self.plan.measured:
            self.data["counts"] = dict(self.counts)
            if self.memory is not None:
                self.data["memory"] = self.memory
        return self.data

    def metadata(self, engine, legacy, required):
        result = dict(self.state.metadata)
        result.update(
            matrix_validations=self.plan.validations,
            matrix_validation_hits=self.plan.cache_hits,
            host_state_transfers=self.transfers,
            engine=engine,
            plugin_api=1,
            method="density_matrix" if self.mixed else "statevector",
            precision=self.options["precision"],
            gate_count=self.gates,
            branch_groups=self.branch_count,
            replayed_operations=self.replays,
            estimated_peak_bytes=required,
            sampling_device=self.sampling_device,
            observable_device=self.observable_device,
            platform_system=platform.system(),
        )
        if legacy:
            result.update(accelerator=engine, accelerator_api=1, gpu_gate_count=self.gates)
        return result

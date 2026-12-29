# Licensed under the Apache License, Version 2.0.
"""Small local CPTP channels. Nothing here imports an Aer distribution."""

import numbers

import numpy as np
from qiskit.quantum_info import Kraus, Pauli, SuperOp, pauli_basis
from qiskit_aer_york import SimulationError


def _probability(value, upper=1):
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not np.isfinite(value)
        or not 0 <= value <= upper
    ):
        raise ValueError(f"Expected a finite probability or rate in [0, {upper}]")
    return float(value)


def amplitude_damping_error(gamma):
    """One-qubit amplitude damping into the ground state."""
    gamma = _probability(gamma)
    return Kraus([np.diag([1, np.sqrt(1 - gamma)]), np.array([[0, np.sqrt(gamma)], [0, 0]])])


def phase_damping_error(gamma):
    """One-qubit dephasing with off-diagonals scaled by sqrt(1 - gamma)."""
    gamma = _probability(gamma)
    return Kraus([np.diag([1, np.sqrt(1 - gamma)]), np.diag([0, np.sqrt(gamma)])])


def pauli_error(terms):
    """Construct a one- or two-qubit Pauli mixture from (label, probability) pairs."""
    terms = [(Pauli(label), _probability(p)) for label, p in terms]
    if not terms or not np.isclose(sum(p for _, p in terms), 1, atol=1e-12, rtol=0):
        raise ValueError("Pauli probabilities must sum to one")
    widths = {pauli.num_qubits for pauli, _ in terms}
    if len(widths) != 1 or not widths <= {1, 2}:
        raise ValueError("Use Pauli labels of the same one- or two-qubit width")
    return Kraus([np.sqrt(p) * pauli.to_matrix() for pauli, p in terms if p])


def depolarizing_error(rate, num_qubits=1):
    """Channel (1-rate) rho + rate I / dim, using Aer's rate convention."""
    if type(num_qubits) is not int or num_qubits not in (1, 2):
        raise ValueError("Depolarizing channels require one or two qubits")
    count = 4**num_qubits
    p = _probability(rate, count / (count - 1)) / count
    return pauli_error(
        (op, max(0, 1 - (count - 1) * p) if i == 0 else p)
        for i, op in enumerate(pauli_basis(num_qubits))
    )


def _channel(error):
    if hasattr(error, "to_quantumchannel"):
        error = error.to_quantumchannel()
    if isinstance(error, (list, tuple)):
        error = Kraus(error)
    if getattr(error, "num_qubits", None) not in (1, 2):
        raise ValueError("Expected a one- or two-qubit quantum channel")
    channel = SuperOp(error)
    if not np.isfinite(channel.data).all() or not channel.is_cptp(atol=1e-10, rtol=1e-10):
        raise ValueError("Quantum error must be a finite CPTP channel")
    return channel


def _wires(qubits, width):
    qubits = tuple(qubits)
    if (
        len(qubits) != width
        or len(set(qubits)) != width
        or any(not isinstance(q, numbers.Integral) or isinstance(q, bool) or q < 0 for q in qubits)
    ):
        raise ValueError("Noise targets must be distinct non-negative qubits matching the channel")
    return qubits


class NoiseModel:
    """Gate-name channels and per-qubit readout errors. Local entries override defaults."""

    def __init__(self):
        self._channels = {}
        self._readout = {}

    def is_ideal(self):
        return not (self._channels or self._readout)

    @property
    def has_quantum_errors(self):
        return bool(self._channels)

    def add_all_qubit_quantum_error(self, error, instructions):
        self.add_quantum_error(error, instructions, None)

    def add_quantum_error(self, error, instructions, qubits):
        channel = _channel(error)
        if qubits is not None:
            qubits = _wires(qubits, channel.num_qubits)
        names = [instructions] if isinstance(instructions, str) else list(instructions)
        if not names or not all(isinstance(name, str) and name for name in names):
            raise ValueError("Provide one or more nonempty instruction names")
        for name in names:
            key = (name, qubits)
            old = self._channels.get(key)
            self._channels[key] = old.compose(channel) if old is not None else channel

    def add_all_qubit_readout_error(self, error):
        self.add_readout_error(error, None)

    def add_readout_error(self, error, qubits):
        probs = np.asarray(getattr(error, "probabilities", error), dtype=float)
        if (
            probs.shape != (2, 2)
            or not np.all((probs >= 0) & (probs <= 1))
            or not np.allclose(probs.sum(axis=1), 1, atol=1e-12, rtol=0)
        ):
            raise ValueError("Use a 2x2 row-stochastic readout matrix P(reported | measured)")
        key = None if qubits is None else _wires(qubits, 1)
        self._readout[key] = probs.copy()

    def channel(self, operation, wires):
        for name in (operation.label, operation.name):
            channel = self._channels.get((name, wires), self._channels.get((name, None)))
            if channel is not None:
                if len(wires) != channel.num_qubits:
                    raise SimulationError(f"Noise channel width does not match {operation.name}")
                return channel.data
        return None

    def readout(self, qubit):
        return self._readout.get((qubit,), self._readout.get(None))


def as_noise_model(model):
    """Normalize a York model or an explicitly supplied Aer model without importing Aer."""
    if model is None:
        return NoiseModel()
    if isinstance(model, NoiseModel):
        return model
    # Aer has no public iterator over QuantumError objects. Keep the optional
    # adapter here, and fail closed on unsupported extensions/changes.
    try:
        if model.is_ideal():
            return NoiseModel()
        if model._custom_noise_passes:
            raise SimulationError("Custom noise passes need the native engine")
        result = NoiseModel()
        for name, error in model._default_quantum_errors.items():
            result.add_all_qubit_quantum_error(error, name)
        for name, mapping in model._local_quantum_errors.items():
            for qubits, error in mapping.items():
                result.add_quantum_error(error, name, qubits)
        if model._default_readout_error is not None:
            result.add_all_qubit_readout_error(model._default_readout_error)
        for qubits, error in model._local_readout_errors.items():
            result.add_readout_error(error, qubits)
        if result.is_ideal():
            raise SimulationError("No supported errors in the supplied noise model")
        return result
    except (AttributeError, TypeError, ValueError) as exc:
        raise SimulationError(f"Unsupported noise model: {exc}") from exc

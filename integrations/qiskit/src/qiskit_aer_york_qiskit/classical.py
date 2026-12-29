# Licensed under the Apache License, Version 2.0.
"""Compile classical Qiskit predicates against the top-level memory map."""

import operator

from qiskit.circuit import ClassicalRegister, Clbit
from qiskit.circuit.classical import expr, types
from qiskit_aer_york import SimulationError

_BINARY = {
    "LOGIC_AND": operator.and_,
    "LOGIC_OR": operator.or_,
    "BIT_AND": operator.and_,
    "BIT_OR": operator.or_,
    "BIT_XOR": operator.xor,
    "EQUAL": operator.eq,
    "NOT_EQUAL": operator.ne,
    "LESS": operator.lt,
    "LESS_EQUAL": operator.le,
    "GREATER": operator.gt,
    "GREATER_EQUAL": operator.ge,
    "ADD": operator.add,
    "SUB": operator.sub,
    "MUL": operator.mul,
    "DIV": operator.floordiv,
}


def predicate(node, bits):
    """Validate first, then read only the classical bits used in each branch."""
    if isinstance(node, tuple):
        target, value = node
        read = predicate(target, bits)
        return lambda memory: read(memory) == value
    if isinstance(node, Clbit):
        index = bits[node]
        return lambda memory: bool(memory & (1 << index))
    if isinstance(node, ClassicalRegister):
        indices = tuple(bits[bit] for bit in node)
        return lambda memory: sum(
            ((memory >> index) & 1) << out for out, index in enumerate(indices)
        )
    if not isinstance(node, expr.Expr) or not isinstance(node.type, (types.Bool, types.Uint)):
        raise SimulationError(
            "Only classical bits, registers and Bool/Uint expressions are supported"
        )
    if isinstance(node.type, types.Bool):
        convert = bool
    else:
        width = node.type.width
        mask = (1 << width) - 1

        def convert(val):
            return val & mask

    if isinstance(node, expr.Var):
        source = predicate(node.var, bits)
        return lambda memory: convert(source(memory))
    if isinstance(node, expr.Value):
        return lambda memory: convert(node.value)
    if isinstance(node, expr.Cast):
        source = predicate(node.operand, bits)
        return lambda memory: convert(source(memory))
    if isinstance(node, expr.Index):
        value, index = predicate(node.target, bits), predicate(node.index, bits)
        return lambda memory: bool((value(memory) >> index(memory)) & 1)
    if isinstance(node, expr.Unary):
        val = predicate(node.operand, bits)
        if node.op.name == "LOGIC_NOT" or isinstance(node.type, types.Bool):
            return lambda memory: not val(memory)
        if node.op.name == "BIT_NOT":
            return lambda memory: convert(~val(memory))
        if node.op.name == "NEGATE":
            return lambda memory: convert(-val(memory))
    if isinstance(node, expr.Binary):
        left, right = predicate(node.left, bits), predicate(node.right, bits)
        op = node.op.name
        if op in ("SHIFT_LEFT", "SHIFT_RIGHT"):
            shift = operator.lshift if op == "SHIFT_LEFT" else operator.rshift

            def shifted(memory):
                amount = right(memory)
                return 0 if amount >= width else convert(shift(left(memory), amount))

            return shifted
        if op in _BINARY:
            fn = _BINARY[op]
            return lambda memory: convert(fn(left(memory), right(memory)))
    raise SimulationError(f"Unsupported classical expression {node!r}")

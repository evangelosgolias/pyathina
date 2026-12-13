"""Formulas typed by the user (image calculation, fit functions, profile
expressions), read as Python expressions with ``^`` for a power.

One thing Python and Igor read differently: a power of a power without
brackets. ``2^3^2`` is ``(2^3)^2 = 64`` in Igor and ``2^(3^2) = 512`` in
Python. :func:`refuse_power_chains` stops such a formula, so that neither
reading is taken without the user saying which.
:func:`refuse_wrong_arguments` stops a function with a value too many.
"""

from __future__ import annotations

import ast

POWER_CHAIN_MESSAGE = (
    "A power of a power needs brackets: write (a^b)^c or a^(b^c). "
    "Igor reads a^b^c as the first, Python as the second."
)


def _offset(lines: list[bytes], line: int, column: int) -> int:
    """The byte offset in the source of a (line, column) of an ast node."""
    return sum(len(text) for text in lines[: line - 1]) + column


def refuse_power_chains(tree: ast.AST, source: str) -> None:
    """ValueError when ``source`` (parsed as ``tree``, with ``**`` for the
    powers) holds a power whose exponent is itself a power without brackets
    around it: ``a**b**c`` and ``a**-b**c``, but not ``a**(b**c)``,
    ``(a**b)**c`` or ``a**-(b**c)``."""
    data = source.encode("utf-8")
    lines = data.splitlines(keepends=True)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow)):
            continue
        exponent = node.right
        while isinstance(exponent, ast.UnaryOp):
            exponent = exponent.operand
        if not (isinstance(exponent, ast.BinOp) and isinstance(exponent.op, ast.Pow)):
            continue
        # Brackets around the exponent's power lie between the base and the
        # power's first operand (a node's span leaves its own brackets out).
        start = _offset(lines, node.left.end_lineno, node.left.end_col_offset)
        stop = _offset(lines, exponent.lineno, exponent.col_offset)
        if b"(" not in data[start:stop]:
            raise ValueError(POWER_CHAIN_MESSAGE)


def refuse_wrong_arguments(tree: ast.AST) -> None:
    """ValueError when a function of a formula gets another number of values
    than it takes. NumPy writes the result into an argument too many:
    ``sqrt(w1, w2)`` into w2, which can be the dataset itself."""
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        name, count = node.func.id, len(node.args)
        if name.casefold() in ("maximum", "minimum"):
            if count < 2:
                raise ValueError(f"{name} compares two or more values.")
        elif name.casefold() == "where":
            if count != 3:
                raise ValueError("where takes three values: where(condition, a, b).")
        elif count != 1:
            raise ValueError(f"{name} takes one value.")

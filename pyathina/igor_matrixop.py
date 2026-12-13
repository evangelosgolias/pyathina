"""MatrixOp of the console's Igor Pro emulation: its expression syntax, its
functions and the shape of its result.

Values are numpy arrays in athina's order: a 2D wave of R rows and C columns
is numpy (C, R), so the last axis runs down a column (Igor's rows, p) and the
one before it along a row (Igor's columns, q); 3D and 4D waves add layers and
chunks in front. ``_matrix`` makes a number a 1×1 matrix and a 1D wave one
column, numpy (1, R), so every operand is a stack of matrices (..., C, R) and
MatrixOp works layer by layer through numpy's broadcasting. An Igor matrix A
is numpy A.T in its last two axes, so Igor's product A x B is B @ A in numpy.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from pyathina.igor_runtime import Ctx, Function, IgorError, check_wave_size, dims_of, format_number
from pyathina.igor_syntax import Binary, Index, Node, Parser, Ref, Span, Ternary, Unary, _callable

# The operators become calls of these functions, whose names cannot be typed.
_TIMES = "matrixop x"
_DOT = "matrixop ."
_TRANSPOSE = "matrixop ^t"
_HERMITIAN = "matrixop ^h"


def _call(name: str, args: list[Node], pos: int) -> Index:
    return Index(Ref(name, pos=pos), "(", [Span(start=arg) for arg in args], pos=pos)


class MatrixOpParser(Parser):
    """MatrixOp's expressions, with Igor's precedence: ^t and ^h, then x
    (matrix product) and . (dot product), then * and /, then + and -, then
    && and || (comparisons and ? : as elsewhere). Operators of the same
    precedence group from left to right, as in arithmetic: a - b - c is
    (a - b) - c and a / b / c is (a / b) / c."""

    def expression(self) -> Node:
        node = self.logical()
        token = self.tok
        if token.is_op("?"):
            self.advance()
            first = self.expression()
            if not self.tok.is_op(":"):
                raise self.error("expected ':' of the ? : operator")
            self.advance()
            return Ternary(node, first, self.expression(), pos=token.start)
        return node

    def logical(self) -> Node:
        left = self.comparison()
        while self.tok.is_op("&&", "||"):
            token = self.advance()
            left = Binary(token.text, left, self.comparison(), pos=token.start)
        return left

    def additive(self) -> Node:
        left = self.multiplicative()
        while self.tok.is_op("+", "-"):
            token = self.advance()
            left = Binary(token.text, left, self.multiplicative(), pos=token.start)
        return left

    def multiplicative(self) -> Node:
        left = self.product()
        while self.tok.is_op("*", "/"):
            token = self.advance()
            left = Binary(token.text, left, self.product(), pos=token.start)
        return left

    def product(self) -> Node:
        left = self.unary()
        while self.tok.is_op(".") or self._times_follows():
            token = self.advance()
            left = _call(_DOT if token.text == "." else _TIMES, [left, self.unary()], token.start)
        return left

    def _times_follows(self) -> bool:
        """``x`` with a space on both sides, as Igor requires."""
        token = self.tok
        return token.kind == "name" and token.text == "x" and token.space_before and self.peek().space_before

    def unary(self) -> Node:
        token = self.tok
        if token.is_op("-", "+", "!"):
            self.advance()
            return Unary(token.text, self.unary(), pos=token.start)
        return self.transposed()

    def transposed(self) -> Node:
        node = self.postfix()
        while self.tok.is_op("^", "**"):
            token = self.advance()
            after = self.tok
            if token.text == "^" and after.kind == "name" and after.text.casefold() in ("t", "h") and not after.space_before:
                self.advance()
                node = _call(_TRANSPOSE if after.text.casefold() == "t" else _HERMITIAN, [node], token.start)
            else:
                raise self.error("MatrixOp takes ^ only as ^t and ^h (transposes); powR(a, b) raises a to the power b", token)
        return node

    def postfix(self, node: Node | None = None) -> Node:
        """Indexes and calls; a ``.`` is the dot product."""
        node = self.primary() if node is None else node
        while True:
            token = self.tok
            if token.is_op("["):
                self.advance()
                node = Index(node, "[", self.spans("]"), pos=token.start)
            elif token.is_op("(") and _callable(node):
                self.advance()
                node = Index(node, "(", self.spans(")"), pos=token.start)
            else:
                return node


def parse(cursor) -> Node:
    """The expression after ``dest =`` of an OpCursor."""
    if cursor.at_end():
        raise IgorError("MatrixOp: expected an expression after '='")
    parser = MatrixOpParser(cursor.parser.tokens, cursor.parser.source)
    parser.index = cursor.parser.index
    node = parser.expression()
    cursor.parser.index = parser.index
    return node


# ----------------------------------------------------------------- values


def _values(value) -> np.ndarray:
    """An operand in numpy order, a wave in its own dimensions (a 2D wave is
    (columns, rows)); real values as float64, complex as complex128."""
    from pyathina.wave_console import Wave

    if isinstance(value, Wave):
        array = np.asarray(value.values).reshape(dims_of(value).sizes[::-1])
    elif isinstance(value, str):
        raise IgorError("MatrixOp works on numbers and waves, not text")
    else:
        array = np.asarray(value)
        # Arithmetic gives waves as stored: one layer is a 2D wave, one chunk 3D.
        while array.ndim > 2 and array.shape[0] == 1:
            array = array[0]
    if np.iscomplexobj(array):
        return array.astype(np.complex128, copy=False)
    if array.dtype.kind not in "biuf":
        raise IgorError("MatrixOp: expected a number or a wave")
    return array.astype(np.float64, copy=False)


def _matrix(value) -> np.ndarray:
    """Layers of matrices (..., columns, rows): a number is 1×1, a 1D wave a column."""
    array = _values(value)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        return array.reshape(1, -1)
    return array


def _number(value, name: str, what: str) -> float:
    array = _values(value)
    if array.size != 1:
        raise IgorError(f"MatrixOp {name}: {what} is a single number")
    number = array.reshape(-1)[0]
    if np.iscomplexobj(number):
        raise IgorError(f"MatrixOp {name}: {what} is a real number")
    return float(number)


def _integer(value, name: str, what: str) -> int:
    number = _number(value, name, what)
    if not math.isfinite(number) or number != math.floor(number):
        raise IgorError(f"MatrixOp {name}: {what} is a whole number (not {format_number(number)})")
    return int(number)


def _count(value, name: str, what: str, minimum: int = 1) -> int:
    number = _integer(value, name, what)
    if number < minimum:
        raise IgorError(f"MatrixOp {name}: {what} is {minimum} or more (not {number})")
    return number


def _index(value, size: int, name: str, what: str) -> int:
    number = _number(value, name, what)
    if not 0 <= number < size:
        raise IgorError(f"MatrixOp {name}: {what} {format_number(number)} is outside 0 to {size - 1}")
    return int(number)


def _real(array: np.ndarray, name: str) -> np.ndarray:
    if np.iscomplexobj(array):
        raise IgorError(f"MatrixOp {name}: needs real values")
    return array


def _square(array: np.ndarray, name: str) -> None:
    if array.shape[-1] != array.shape[-2]:
        raise IgorError(
            f"MatrixOp {name}: needs a square matrix (this one has {array.shape[-1]} rows "
            f"and {array.shape[-2]} columns)"
        )


def _only_2d(array: np.ndarray, name: str) -> np.ndarray:
    if array.ndim > 2:
        raise IgorError(f"MatrixOp {name}: needs a 1D or 2D wave")
    return array


def _magnitude(array: np.ndarray) -> np.ndarray:
    return np.abs(array) if np.iscomplexobj(array) else array


def _per_layer(values) -> np.ndarray:
    """One number per layer as a 1×1 matrix: (..., 1, 1)."""
    return np.asarray(values)[..., None, None]


def _matching(name: str, function, *arrays):
    try:
        return function(*arrays)
    except ValueError as error:
        shapes = ", ".join("×".join(str(n) for n in array.shape[::-1]) for array in arrays)
        raise IgorError(f"MatrixOp {name}: the dimensions do not match ({shapes})") from error


# -------------------------------------------------------------- functions

_FUNCTIONS: dict[str, Function] = {}


def _function(name: str, params: str = "a", *, key: str | None = None):
    """``params`` as in igor_functions; ``e`` where the result keeps the
    rows, columns and layers of the wave, and so its scaling."""

    def register(impl):
        _FUNCTIONS[(key or name).casefold()] = Function(name, impl, params, doc=impl.__doc__ or "")
        return impl

    return register


def functions() -> dict[str, Function]:
    """MatrixOp's functions, by case-folded name, over the console's own."""
    return dict(_FUNCTIONS)


# Operators.


@_function("x", "a,a", key=_TIMES)
def _times(call, left, right):
    """a x b: matrix product"""
    a, b = _values(left), _values(right)
    if a.ndim == 0 or b.ndim == 0:
        return a * b
    a, b = _matrix(a), _matrix(b)
    if a.shape[-2] != b.shape[-1]:
        raise IgorError(
            f"MatrixOp x: the left matrix has {a.shape[-2]} columns and the right one {b.shape[-1]} rows"
        )
    return _matching("x", np.matmul, b, a)


@_function(".", "a,a", key=_DOT)
def _dot(call, left, right):
    """a . b: the sum of the products of the points, sum(a*conj(b))"""
    a, b = _matrix(left), _matrix(right)
    n, m = a.shape[-1] * a.shape[-2], b.shape[-1] * b.shape[-2]
    if n != m:
        raise IgorError(f"MatrixOp .: the two sides have {n} and {m} points")
    a = a.reshape(a.shape[:-2] + (n,))
    b = b.reshape(b.shape[:-2] + (m,))
    return _per_layer(_matching(".", lambda u, v: np.sum(u * np.conj(v), axis=-1), a, b))


@_function("^t", key=_TRANSPOSE)
def _transpose(call, value):
    """w^t: transpose"""
    return np.swapaxes(_matrix(value), -1, -2)


@_function("^h", key=_HERMITIAN)
def _hermitian(call, value):
    """w^h: Hermitian (conjugate) transpose"""
    return np.conj(np.swapaxes(_matrix(value), -1, -2))


# Linear algebra.


@_function("inv")
def _inv(call, value):
    """inv(w): inverse of a square matrix (NaN where it has none)"""
    a = _matrix(value)
    _square(a, "inv")
    with np.errstate(all="ignore"):
        try:
            return np.linalg.inv(a)
        except np.linalg.LinAlgError:
            result = np.empty_like(a)
            for index in np.ndindex(a.shape[:-2]):
                try:
                    result[index] = np.linalg.inv(a[index])
                except np.linalg.LinAlgError:
                    result[index] = np.nan
            return result


@_function("det")
def _det(call, value):
    """det(w): determinant of a real square matrix"""
    a = _real(_matrix(value), "det")
    _square(a, "det")
    with np.errstate(all="ignore"):
        return _per_layer(np.linalg.det(a))


@_function("Trace")
def _trace(call, value):
    """Trace(w): sum of the diagonal"""
    return _per_layer(np.trace(_matrix(value), axis1=-2, axis2=-1))


@_function("chol")
def _chol(call, value):
    """chol(w): Cholesky factor U of a positive definite matrix, w = U^t x U (its upper triangle is used)"""
    a = _matrix(value)
    _square(a, "chol")
    try:
        # The lower triangle in numpy order is Igor's upper triangle.
        return np.linalg.cholesky(a)
    except np.linalg.LinAlgError as error:
        raise IgorError("MatrixOp chol: the matrix is not positive definite") from error


@_function("expm")
def _expm(call, value):
    """expm(w): matrix exponential"""
    from scipy.linalg import expm

    a = _matrix(value)
    _square(a, "expm")
    with np.errstate(all="ignore"):
        return expm(a)


@_function("identity", "n,n?")
def _identity(call, rows, columns=None):
    """identity(n [, m]): n×n (or n×m) identity matrix"""
    n = _count(rows, "identity", "the number of rows")
    m = n if columns is None else _count(columns, "identity", "the number of columns")
    check_wave_size(n * m)
    return np.eye(m, n)


@_function("const", "n,n,a")
def _const(call, rows, columns, value):
    """const(rows, cols, val): a matrix with every point val"""
    r = _count(rows, "const", "the number of rows")
    c = _count(columns, "const", "the number of columns")
    check_wave_size(r * c)
    fill = _values(value)
    if fill.size != 1:
        raise IgorError("MatrixOp const: val is a single number")
    return np.full((c, r), fill.reshape(-1)[0])


@_function("zeroMat", "n,n,n?")
def _zeromat(call, rows, columns, number_type=None):
    """zeroMat(rows, cols, type): a matrix of zeros"""
    r = _count(rows, "zeroMat", "the number of rows")
    c = _count(columns, "zeroMat", "the number of columns")
    check_wave_size(r * c)
    return np.zeros((c, r))


@_function("outerProduct", "a,a")
def _outer(call, first, second):
    """outerProduct(w1, w2): matrix of w1[i]*conj(w2[j])"""
    u, v = _values(first).ravel(), _values(second).ravel()
    check_wave_size(u.size * v.size)
    return np.outer(np.conj(v), u)


@_function("kronProd", "a,a")
def _kron(call, first, second):
    """kronProd(u, v): Kronecker product of two matrices"""
    a = _only_2d(_matrix(first), "kronProd")
    b = _only_2d(_matrix(second), "kronProd")
    check_wave_size(a.size * b.size)
    return np.kron(a, b)


@_function("getDiag", "a,n")
def _getdiag(call, value, offset):
    """getDiag(w, d): diagonal d (0 the main one, above it d > 0) as a column"""
    a = _matrix(value)
    d = _integer(offset, "getDiag", "the diagonal")
    if not -a.shape[-1] < d < a.shape[-2]:
        raise IgorError(f"MatrixOp getDiag: diagonal {d} is outside the matrix")
    return np.diagonal(a, offset=-d, axis1=-2, axis2=-1)[..., None, :]


@_function("diagonal")
def _diagonal(call, value):
    """diagonal(w): square matrix with the first column of w on its diagonal"""
    a = _matrix(value)
    first = a[..., 0, :]
    size = first.shape[-1]
    check_wave_size(size * size)
    result = np.zeros(first.shape[:-1] + (size, size), dtype=a.dtype)
    points = np.arange(size)
    result[..., points, points] = first
    return result


@_function("diagRC", "a,n,n")
def _diagrc(call, value, rows, columns):
    """diagRC(w, rows, cols): rows×cols matrix with the points of w on its diagonal"""
    values = _values(value).ravel()
    r = _count(rows, "diagRC", "the number of rows")
    c = _count(columns, "diagRC", "the number of columns")
    check_wave_size(r * c)
    result = np.zeros((c, r), dtype=values.dtype)
    points = np.arange(min(r, c, values.size))
    result[points, points] = values[: points.size]
    return result


@_function("triDiag", "a,a,a")
def _tridiag(call, upper, main, lower):
    """triDiag(w1, w2, w3): tridiagonal matrix, w1 above the diagonal w2 and w3 below"""
    diagonal = _values(main).ravel()
    above, below = _values(upper).ravel(), _values(lower).ravel()
    size = diagonal.size
    if size == 0 or above.size != size - 1 or below.size != size - 1:
        raise IgorError("MatrixOp triDiag: w1 and w3 need one point less than the diagonal w2")
    check_wave_size(size * size)
    igor = np.diag(diagonal) + np.diag(above, 1) + np.diag(below, -1)
    return igor.T


def _substitute(name: str, matrix, vector, *, lower: bool):
    from scipy.linalg import solve_triangular

    a = _only_2d(_matrix(matrix), name)
    _square(a, name)
    b = _only_2d(_matrix(vector), name)
    if b.shape[-1] != a.shape[-1]:
        raise IgorError(f"MatrixOp {name}: the vector needs {a.shape[-1]} rows")
    try:
        with np.errstate(all="ignore"):
            solution = solve_triangular(a.T, b[0], lower=lower)
    except np.linalg.LinAlgError as error:
        raise IgorError(f"MatrixOp {name}: the matrix has a zero on its diagonal") from error
    return solution[None, :]


@_function("backwardSub", "a,a")
def _backwardsub(call, matrix, vector):
    """backwardSub(U, c): the column v with U x v = c, for an upper triangular U"""
    return _substitute("backwardSub", matrix, vector, lower=False)


@_function("forwardSub", "a,a")
def _forwardsub(call, matrix, vector):
    """forwardSub(L, b): the column v with L x v = b, for a lower triangular L"""
    return _substitute("forwardSub", matrix, vector, lower=True)


@_function("productDiagonal", "a,n")
def _productdiagonal(call, value, offset):
    """productDiagonal(w, d): product of the points of diagonal d"""
    return _per_layer(np.prod(_getdiag(call, value, offset), axis=(-2, -1)))


@_function("Frobenius")
def _frobenius(call, value):
    """Frobenius(w): square root of the sum of the squared magnitudes"""
    a = _matrix(value)
    return _per_layer(np.sqrt(np.sum(np.abs(a) ** 2, axis=(-2, -1))))


@_function("oneNorm")
def _onenorm(call, value):
    """oneNorm(w): the largest sum of magnitudes of a column"""
    return _per_layer(np.max(np.sum(np.abs(_matrix(value)), axis=-1), axis=-1))


@_function("normP", "a,n")
def _normp(call, value, power):
    """normP(w, p): (sum of |w|^p)^(1/p)"""
    p = _number(power, "normP", "p")
    if not p > 0:
        raise IgorError("MatrixOp normP: p is positive")
    with np.errstate(all="ignore"):
        return _per_layer(np.sum(np.abs(_matrix(value)) ** p, axis=(-2, -1)) ** (1 / p))


@_function("covariance")
def _covariance(call, value):
    """covariance(w): sample covariance matrix of the columns"""
    a = _only_2d(_matrix(value), "covariance")
    if a.shape[-1] < 2:
        raise IgorError("MatrixOp covariance: needs two rows or more")
    return np.atleast_2d(np.cov(a))


# Numbers of a layer.


def _layer_function(name: str, doc: str, reduce):
    def impl(call, value):
        a = _matrix(value)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return _per_layer(reduce(a))

    impl.__doc__ = doc
    _function(name)(impl)


_layer_function("sum", "sum(w): sum of each layer", lambda a: np.sum(a, axis=(-2, -1)))
_layer_function("mean", "mean(w): mean of each layer", lambda a: np.mean(a, axis=(-2, -1)))
_layer_function("sumSqr", "sumSqr(w): sum of the squared magnitudes", lambda a: np.sum(np.abs(a) ** 2, axis=(-2, -1)))
_layer_function(
    "maxVal", "maxVal(w): largest value of each layer (magnitude if complex)",
    lambda a: np.nanmax(_magnitude(a), axis=(-2, -1)),
)
_layer_function(
    "minVal", "minVal(w): smallest value of each layer (magnitude if complex)",
    lambda a: np.nanmin(_magnitude(a), axis=(-2, -1)),
)


@_function("sumND")
def _sumnd(call, value):
    """sumND(w): sum of every point, all layers together"""
    return np.sum(_values(value)).reshape(1, 1)


@_function("numPoints")
def _numpoints(call, value):
    """numPoints(w): points in a layer"""
    a = _matrix(value)
    return float(a.shape[-1] * a.shape[-2])


@_function("numRows")
def _numrows(call, value):
    """numRows(w): number of rows"""
    return float(_matrix(value).shape[-1])


@_function("numCols")
def _numcols(call, value):
    """numCols(w): number of columns (1 for a 1D wave)"""
    return float(_matrix(value).shape[-2])


# Rows and columns.


def _quietly(function):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return function()


@_function("sumCols")
def _sumcols(call, value):
    """sumCols(w): 1×columns: the sum of each column"""
    return np.sum(_matrix(value), axis=-1, keepdims=True)


@_function("sumRows")
def _sumrows(call, value):
    """sumRows(w): rows×1: the sum of each row"""
    return np.sum(_matrix(value), axis=-2, keepdims=True)


@_function("averageCols")
def _averagecols(call, value):
    """averageCols(w): 1×columns: the mean of each column"""
    return _quietly(lambda: np.mean(_matrix(value), axis=-1, keepdims=True))


@_function("varCols")
def _varcols(call, value):
    """varCols(w): 1×columns: the variance of each column"""
    return _quietly(lambda: np.var(_matrix(value), axis=-1, ddof=1, keepdims=True))


@_function("productCols")
def _productcols(call, value):
    """productCols(w): 1×columns: the product of each column"""
    return _quietly(lambda: np.prod(_matrix(value), axis=-1, keepdims=True))


@_function("productRows")
def _productrows(call, value):
    """productRows(w): 1×rows: the product of each row"""
    return _quietly(lambda: np.prod(_matrix(value), axis=-2)[..., :, None])


@_function("maxCols")
def _maxcols(call, value):
    """maxCols(w): the largest value of each column"""
    return _quietly(lambda: np.nanmax(_magnitude(_matrix(value)), axis=-1)[..., None, :])


@_function("minCols")
def _mincols(call, value):
    """minCols(w): the smallest value of each column"""
    return _quietly(lambda: np.nanmin(_magnitude(_matrix(value)), axis=-1)[..., None, :])


@_function("maxRows")
def _maxrows(call, value):
    """maxRows(w): the largest value of each row"""
    return _quietly(lambda: np.nanmax(_magnitude(_matrix(value)), axis=-2)[..., None, :])


@_function("minRows")
def _minrows(call, value):
    """minRows(w): the smallest value of each row"""
    return _quietly(lambda: np.nanmin(_magnitude(_matrix(value)), axis=-2)[..., None, :])


def _divide_by_norm(a: np.ndarray, axis) -> np.ndarray:
    norm = np.sqrt(np.sum(np.abs(a) ** 2, axis=axis, keepdims=True))
    with np.errstate(all="ignore"):
        return np.where(norm > 0, a / np.where(norm > 0, norm, 1), a)


@_function("normalize", "e")
def _normalize(call, value):
    """normalize(w): each layer divided by its magnitude (unchanged if all zero)"""
    return _divide_by_norm(_matrix(value), (-2, -1))


@_function("normalizeCols", "e")
def _normalizecols(call, value):
    """normalizeCols(w): each column divided by its magnitude"""
    return _divide_by_norm(_matrix(value), -1)


@_function("normalizeRows", "e")
def _normalizerows(call, value):
    """normalizeRows(w): each row divided by its magnitude"""
    return _divide_by_norm(_matrix(value), -2)


@_function("subtractMean", "e,n")
def _subtractmean(call, value, option):
    """subtractMean(w, opt): w minus its mean (0), each column's (1) or each row's (2)"""
    a = _real(_matrix(value), "subtractMean")
    mode = _integer(option, "subtractMean", "opt")
    axes = {0: (-2, -1), 1: -1, 2: -2}
    if mode not in axes:
        raise IgorError("MatrixOp subtractMean: opt is 0, 1 or 2")
    with np.errstate(all="ignore"):
        return a - np.mean(a, axis=axes[mode], keepdims=True)


@_function("subtractMin", "e")
def _subtractmin(call, value):
    """subtractMin(w): w minus the smallest value of each layer"""
    a = _real(_matrix(value), "subtractMin")
    return _quietly(lambda: a - np.nanmin(a, axis=(-2, -1), keepdims=True))


@_function("scaleCols", "e,a")
def _scalecols(call, value, factors):
    """scaleCols(w1, w2): each column of w1 times the point of w2 with its number"""
    a, scale = _matrix(value), _values(factors).ravel()
    if scale.size != a.shape[-2]:
        raise IgorError(f"MatrixOp scaleCols: w2 needs {a.shape[-2]} points, one per column")
    return a * scale[:, None]


@_function("scaleRows", "e,a")
def _scalerows(call, value, factors):
    """scaleRows(w1, w2): each row of w1 times the point of w2 with its number"""
    a, scale = _matrix(value), _values(factors).ravel()
    if scale.size != a.shape[-1]:
        raise IgorError(f"MatrixOp scaleRows: w2 needs {a.shape[-1]} points, one per row")
    return a * scale[None, :]


@_function("catCols", "a,a")
def _catcols(call, first, second):
    """catCols(w1, w2): the columns of w2 after those of w1"""
    a, b = _matrix(first), _matrix(second)
    if a.shape[-1] != b.shape[-1] or a.shape[:-2] != b.shape[:-2]:
        raise IgorError("MatrixOp catCols: w1 and w2 need the same number of rows (and layers)")
    return np.concatenate([a, b], axis=-2)


@_function("catRows", "a,a")
def _catrows(call, first, second):
    """catRows(w1, w2): the rows of w2 after those of w1"""
    a, b = _matrix(first), _matrix(second)
    if a.shape[-2] != b.shape[-2] or a.shape[:-2] != b.shape[:-2]:
        raise IgorError("MatrixOp catRows: w1 and w2 need the same number of columns (and layers)")
    return np.concatenate([a, b], axis=-1)


def _sequence(value) -> np.ndarray:
    """The points of each layer in order, (..., n)."""
    a = _matrix(value)
    return a.reshape(a.shape[:-2] + (-1,))


@_function("rowRepeat", "a,n")
def _rowrepeat(call, value, count):
    """rowRepeat(w, n): n rows, each holding the points of w"""
    points = _sequence(value)
    n = _count(count, "rowRepeat", "n", 2)
    check_wave_size(points.size * n)
    return np.repeat(points[..., :, None], n, axis=-1)


@_function("colRepeat", "a,n")
def _colrepeat(call, value, count):
    """colRepeat(w, n): n columns, each holding the points of w"""
    points = _sequence(value)
    n = _count(count, "colRepeat", "n", 2)
    check_wave_size(points.size * n)
    return np.repeat(points[..., None, :], n, axis=-2)


@_function("redimension", "a,n,n")
def _redimension(call, value, rows, columns):
    """redimension(w, rows, cols): the points of each layer as rows×cols (zeros added, or cut)"""
    points = _sequence(value)
    r = _count(rows, "redimension", "the number of rows")
    c = _count(columns, "redimension", "the number of columns")
    check_wave_size(r * c * max(points.size // max(points.shape[-1], 1), 1))
    size = r * c
    if points.shape[-1] >= size:
        points = points[..., :size]
    else:
        padding = np.zeros(points.shape[:-1] + (size - points.shape[-1],), dtype=points.dtype)
        points = np.concatenate([points, padding], axis=-1)
    return points.reshape(points.shape[:-1] + (c, r))


@_function("subRange", "a,n,n,n,n")
def _subrange(call, value, row_start, row_end, column_start, column_end):
    """subRange(w, rs, re, cs, ce): rows rs to re of columns cs to ce"""
    a = _matrix(value)
    rows, columns = a.shape[-1], a.shape[-2]
    rs = _index(row_start, rows, "subRange", "row")
    re = _index(row_end, rows, "subRange", "row")
    cs = _index(column_start, columns, "subRange", "column")
    ce = _index(column_end, columns, "subRange", "column")
    if re < rs or ce < cs:
        raise IgorError("MatrixOp subRange: the end row or column comes before the start")
    return a[..., cs : ce + 1, rs : re + 1]


@_function("rotateRows", "a,n")
def _rotaterows(call, value, count):
    """rotateRows(w, n): the last n rows moved to the top"""
    return np.roll(_matrix(value), _integer(count, "rotateRows", "n"), axis=-1)


@_function("rotateCols", "a,n")
def _rotatecols(call, value, count):
    """rotateCols(w, n): the last n columns moved to the front"""
    return np.roll(_matrix(value), _integer(count, "rotateCols", "n"), axis=-2)


@_function("removeCol", "a,n")
def _removecol(call, value, column):
    """removeCol(w, c): w without column c"""
    a = _matrix(value)
    if a.shape[-2] < 2:
        raise IgorError("MatrixOp removeCol: the wave has only one column")
    return np.delete(a, _index(column, a.shape[-2], "removeCol", "column"), axis=-2)


@_function("row", "a,n")
def _row(call, value, number):
    """row(w, r): row r as a 1×columns matrix"""
    a = _matrix(value)
    r = _index(number, a.shape[-1], "row", "row")
    return a[..., r : r + 1]


@_function("col", "a,n")
def _col(call, value, number):
    """col(w, c): column c"""
    a = _matrix(value)
    c = _index(number, a.shape[-2], "col", "column")
    return a[..., c : c + 1, :]


@_function("intMatrix", "e")
def _intmatrix(call, value):
    """intMatrix(w): each point the sum of the points above and to the left of it, itself included"""
    return np.cumsum(np.cumsum(_matrix(value), axis=-1), axis=-2)


@_function("transposeVol", "a,n")
def _transposevol(call, value, mode):
    """transposeVol(w, mode): a 3D wave with its dimensions swapped (mode 1 to 5)"""
    a = _values(value)
    if a.ndim != 3:
        raise IgorError("MatrixOp transposeVol: needs a 3D wave")
    # Igor order out[p][q][r] = w[...]: 1 w[p][r][q], 2 w[r][p][q], 3 w[r][q][p], 4 w[q][r][p], 5 w[q][p][r].
    axes = {1: (0, 2, 1), 2: (1, 2, 0), 3: (2, 1, 0), 4: (2, 0, 1), 5: (1, 0, 2)}
    number = _integer(mode, "transposeVol", "mode")
    if number not in axes:
        raise IgorError("MatrixOp transposeVol: mode is 1 to 5")
    igor = a.transpose(2, 1, 0)
    return np.transpose(igor, axes[number]).transpose(2, 1, 0)


# Layers, chunks and beams of 3D and 4D waves.


@_function("layer", "a,n,n?")
def _layer(call, value, number, chunk=None):
    """layer(w, n [, chunk]): layer n (of chunk 0 of a 4D wave unless given)"""
    a = _values(value)
    if a.ndim == 4:
        a = a[0 if chunk is None else _index(chunk, a.shape[0], "layer", "chunk")]
    elif chunk is not None:
        raise IgorError("MatrixOp layer: a chunk needs a 4D wave")
    if a.ndim < 3:
        a = _matrix(a)[None]  # a matrix is one layer
    return a[_index(number, a.shape[0], "layer", "layer")]


@_function("chunk", "a,n")
def _chunk(call, value, number):
    """chunk(w, n): chunk n of a 4D wave"""
    a = _values(value)
    if a.ndim != 4:
        raise IgorError("MatrixOp chunk: needs a 4D wave")
    return a[_index(number, a.shape[0], "chunk", "chunk")]


@_function("layerStack", "a,n")
def _layerstack(call, value, number):
    """layerStack(w, n): layer n of every chunk of a 4D wave, as layers"""
    a = _values(value)
    if a.ndim != 4:
        raise IgorError("MatrixOp layerStack: needs a 4D wave")
    return a[:, _index(number, a.shape[1], "layerStack", "layer")]


@_function("beam", "a,n,n,n?")
def _beam(call, value, row, column, chunk=None):
    """beam(w, row, col [, chunk]): every layer at row, col (of every chunk of a 4D wave: layers×chunks)"""
    a = _values(value)
    if a.ndim < 3:
        raise IgorError("MatrixOp beam: needs a 3D or 4D wave")
    if chunk is not None:
        if a.ndim != 4:
            raise IgorError("MatrixOp beam: a chunk needs a 4D wave")
        a = a[_index(chunk, a.shape[0], "beam", "chunk")]
    r = _index(row, a.shape[-1], "beam", "row")
    c = _index(column, a.shape[-2], "beam", "column")
    return a[..., c, r]


@_function("sumBeams")
def _sumbeams(call, value):
    """sumBeams(w): the sum of the layers (of each chunk of a 4D wave)"""
    a = _values(value)
    if a.ndim < 3:
        raise IgorError("MatrixOp sumBeams: needs a 3D or 4D wave")
    return np.sum(a, axis=-3, keepdims=a.ndim == 4)


# Point by point.


def _pointwise(name: str, params: str, doc: str, function):
    def impl(call, *values):
        arrays = [_values(value) for value in values]
        with np.errstate(all="ignore"):
            return _matching(name, function, *arrays)

    impl.__doc__ = doc
    _function(name, params.replace("a", "e"))(impl)


_pointwise("sq", "a", "sq(w): w*w", lambda a: a * a)
_pointwise("rec", "a", "rec(w): 1/w", lambda a: 1 / a)
_pointwise("powR", "a,a", "powR(x, y): x to the power y (real)", lambda a, b: np.power(_real(a, "powR"), _real(b, "powR")))
_pointwise("powC", "a,a", "powC(w1, w2): w1 to the power w2 (complex)", lambda a, b: np.power(a.astype(np.complex128), b))
_pointwise("sgn", "a", "sgn(w): -1 for negative values, 1 otherwise", lambda a: np.where(_real(a, "sgn") < 0, -1.0, 1.0))
_pointwise("mag", "a", "mag(w): magnitude", np.abs)
_pointwise("magSqr", "a", "magSqr(w): squared magnitude", lambda a: np.abs(a) ** 2)
_pointwise("phase", "a", "phase(w): phase, atan2(imag, real)", np.angle)
_pointwise("cbrt", "a", "cbrt(w): cube root", lambda a: np.cbrt(_real(a, "cbrt")))
_pointwise("log2", "a", "log2(w): logarithm base 2", np.log2)
_pointwise("hypot", "a,a", "hypot(w1, w2): sqrt(w1^2 + w2^2)", lambda a, b: np.hypot(_real(a, "hypot"), _real(b, "hypot")))
_pointwise("maxAB", "a,a", "maxAB(a, b): the larger of a and b", lambda a, b: np.maximum(_real(a, "maxAB"), _real(b, "maxAB")))
_pointwise("minAB", "a,a", "minAB(a, b): the smaller of a and b", lambda a, b: np.minimum(_real(a, "minAB"), _real(b, "minAB")))


def _equal(a, b):
    """equal(w1, w2): 1 where w1 == w2, else 0; a real and a complex wave
    are never equal (Igor: "A comparison of a real with a complex parameter
    returns zero")"""
    same = a == b
    if np.iscomplexobj(a) != np.iscomplexobj(b):
        same = np.zeros_like(same)
    return same.astype(np.float64)


_pointwise("equal", "a,a", "equal(w1, w2): 1 where w1 == w2, else 0 (always 0 for a real and a complex one)", _equal)
_pointwise("greater", "a,a", "greater(a, b): 1 where a > b, else 0", lambda a, b: (_real(a, "greater") > _real(b, "greater")).astype(np.float64))
_pointwise(
    "greaterOrEqual", "a,a", "greaterOrEqual(a, b): 1 where a >= b, else 0",
    lambda a, b: (_real(a, "greaterOrEqual") >= _real(b, "greaterOrEqual")).astype(np.float64),
)
_pointwise("not", "a", "not(w): 1 where w is 0, else 0", lambda a: (_real(a, "not") == 0).astype(np.float64))
_pointwise(
    "replaceNaNs", "a,a", "replaceNaNs(w, val): w with val for NaN",
    lambda a, b: np.where(np.isnan(a), b, a),
)
_pointwise(
    "setNaNs", "a,a", "setNaNs(w, mask): w with NaN where mask is not 0",
    lambda a, mask: np.where(np.broadcast_to(_real(mask, "setNaNs"), a.shape) != 0, np.nan, a),
)


@_function("replace", "e,a,a")
def _replace(call, value, find, replacement):
    """replace(w, findVal, replacementVal): w with replacementVal for findVal"""
    a = _values(value)
    target = _number(find, "replace", "findVal")
    new = _values(replacement)
    if new.size != 1:
        raise IgorError("MatrixOp replace: replacementVal is a single number")
    found = np.isnan(a) if math.isnan(target) else a == target
    return np.where(found, new.reshape(-1)[0], a)


@_function("clip", "e,n,n")
def _clip(call, value, low, high):
    """clip(w, low, high): w limited to low…high (NaN and INF left alone)"""
    a = _real(_values(value), "clip")
    lo, hi = _number(low, "clip", "low"), _number(high, "clip", "high")
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(a), np.clip(a, lo, hi), a)


@_function("within", "e,n,n,n?")
def _within(call, value, low, high, other=None):
    """within(w, low, high [, opt]): 1 where low <= w <= high, else 0 (or opt)"""
    a = _real(_values(value), "within")
    lo, hi = _number(low, "within", "low"), _number(high, "within", "high")
    if not lo < hi:
        raise IgorError("MatrixOp within: low is smaller than high")
    outside = 0.0 if other is None else _number(other, "within", "opt")
    with np.errstate(all="ignore"):
        return np.where((a >= lo) & (a <= hi), 1.0, outside)


@_function("scale", "e,n,n")
def _scale(call, value, low, high):
    """scale(w, low, high): each layer stretched to low…high (NaN and INF left alone)"""
    a = _real(_matrix(value), "scale")
    lo, hi = _number(low, "scale", "low"), _number(high, "scale", "high")
    finite = np.isfinite(a)
    smallest = _quietly(lambda: np.nanmin(np.where(finite, a, np.nan), axis=(-2, -1), keepdims=True))
    largest = _quietly(lambda: np.nanmax(np.where(finite, a, np.nan), axis=(-2, -1), keepdims=True))
    span = largest - smallest
    with np.errstate(all="ignore"):
        stretched = np.where(span > 0, lo + (a - smallest) * (hi - lo) / np.where(span > 0, span, 1), lo)
    return np.where(finite, stretched, a)


def _kept(name: str, value, keep) -> np.ndarray:
    a = _values(value)
    if a.ndim > 2:
        raise IgorError(f"MatrixOp {name}: needs a 1D or 2D wave")
    points = a.ravel()
    points = points[keep(points)]
    if points.size == 0:
        raise IgorError(f"MatrixOp {name}: no points are left")
    return points


@_function("zapNaNs")
def _zapnans(call, value):
    """zapNaNs(w): the points of w that are not NaN, as a 1D wave"""
    return _kept("zapNaNs", value, lambda points: ~np.isnan(points))


@_function("zapZeros")
def _zapzeros(call, value):
    """zapZeros(w): the points of w that are not 0, as a 1D wave"""
    return _kept("zapZeros", value, lambda points: points != 0)


# ------------------------------------------------------------------ result


def evaluate(runtime, node: Node, ctx: Ctx):
    """The value of a MatrixOp expression, with MatrixOp's functions."""
    saved = runtime.functions
    runtime.functions = {**saved, **_FUNCTIONS}
    try:
        return runtime.eval(node, ctx)
    except ValueError as error:
        if "broadcast" not in str(error):
            raise
        raise IgorError("MatrixOp: the dimensions of the waves do not match") from error
    finally:
        runtime.functions = saved


def result(value, *, keep_dims: bool = False) -> np.ndarray:
    """The values to store, a new array: float64, or complex128 when the
    expression is complex (Igor: the destination "may be complex if
    expression evaluates to a complex quantity"). An (M×1) result is a 1D
    wave and a single-layer result 2D unless ``keep_dims`` (/KCLS)."""
    array = _values(value)
    is_complex = np.iscomplexobj(array)
    if array.size == 0:
        raise IgorError("MatrixOp: the result has no points")
    if array.ndim == 0:
        array = array.reshape(1)
    if keep_dims:
        if array.ndim == 1:
            array = array.reshape(1, -1)  # a 1D wave is one column
    else:
        while array.ndim > 1 and array.shape[0] == 1:
            array = array[0]
    if array.ndim > 4:
        raise IgorError("MatrixOp: the result has more than four dimensions")
    return np.array(array, dtype=np.complex128 if is_complex else np.float64)


def printed(name: str, array: np.ndarray) -> list[str]:
    """/P: the values of each layer, as Igor prints them (16 digits)."""
    layers = array.reshape((-1,) + array.shape[-2:]) if array.ndim > 2 else array[None]
    return [
        f"  {name}={{{','.join(format_number(v, 16) for v in layer.ravel())}}}"
        for layer in layers
    ]

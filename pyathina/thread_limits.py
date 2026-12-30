"""One thread for each matrix product while threads of athina's own work.

numpy and scipy calculate matrix products with OpenBLAS on Windows and Linux,
which starts a thread for every core. Called from several threads of ours at
once, all these wait for each other: a drift correction took six times as
long, and minutes instead of seconds with other programs beside it. (The Mac
has a library of its own, without this fault.)
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from functools import wraps

from threadpoolctl import register, threadpool_limits  # comes with scikit-learn
from threadpoolctl import OpenBLASController


class _OpenBLASOfNumpy(OpenBLASController):
    """numpy 2.6 calls its library for Windows ``scipy_openblas_64-….dll``,
    without the "lib" of before. threadpoolctl (3.8) goes by these names and
    passed over it, so that the limit had no effect there."""

    filename_prefixes = ("scipy_openblas",)


register(_OpenBLASOfNumpy)


def one_matrix_thread() -> AbstractContextManager:
    """``with one_matrix_thread(), ThreadPoolExecutor(...) as threads:``. The
    results are the same."""
    return threadpool_limits(limits=1, user_api="blas")


def with_one_matrix_thread(function):
    """The same for all the work of ``function``: many small products one after
    the other are slowed down by those threads as well (a drift correction
    step by step took ten times as long)."""

    @wraps(function)
    def limited(*args, **options):
        with one_matrix_thread():
            return function(*args, **options)

    return limited

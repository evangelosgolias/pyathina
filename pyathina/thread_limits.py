"""One thread for each matrix product while threads of athina's own work.

numpy and scipy calculate matrix products with OpenBLAS on Windows and Linux,
which starts a thread for every core. Called from several threads of ours at
once, all these wait for each other: a drift correction took six times as
long, and minutes instead of seconds with other programs beside it. (The Mac
has a library of its own, without this fault.)
"""

from __future__ import annotations

from contextlib import AbstractContextManager

from threadpoolctl import threadpool_limits  # comes with scikit-learn


def one_matrix_thread() -> AbstractContextManager:
    """``with one_matrix_thread(), ThreadPoolExecutor(...) as threads:``. The
    results are the same."""
    return threadpool_limits(limits=1, user_api="blas")

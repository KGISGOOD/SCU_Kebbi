"""Shared timing context used by Dense RAG and index maintenance."""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator


@contextmanager
def timer(name: str = "") -> Generator[None, None, None]:
    """Context manager to time a block of code.

    Args:
        name: Name of the operation for logging.

    Yields:
        None
    """
    start = time.time()
    yield
    end = time.time()
    elapsed = end - start
    if name:
        print(f"[{name}] Elapsed time: {elapsed:.3f} seconds")
    else:
        print(f"Elapsed time: {elapsed:.3f} seconds")

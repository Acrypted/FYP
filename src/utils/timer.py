"""
Context manager for timing blocks of code.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def timer(name: str) -> Iterator[None]:
    start = time.time()
    yield
    duration = time.time() - start
    print(f"[timer] {name}: {duration:.2f}s")

"""Execution-scoped run_id for correlating logs across modules without vendor coupling."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_run_id: ContextVar[str | None] = ContextVar("coffee_curator_run_id", default=None)


def current_run_id() -> str | None:
    return _run_id.get()


@contextmanager
def bind_run_id(run_id: str | None) -> Iterator[None]:
    if not run_id:
        yield
        return
    token = _run_id.set(run_id)
    try:
        yield
    finally:
        _run_id.reset(token)

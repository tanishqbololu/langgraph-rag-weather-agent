"""Utilities for optional LangSmith dependency."""
from typing import Any, Callable, TypeVar

try:
    from langsmith import Client, traceable  # type: ignore

    LANGSMITH_AVAILABLE = True
except ImportError:  # pragma: no cover
    Client = None  # type: ignore
    LANGSMITH_AVAILABLE = False

    F = TypeVar("F", bound=Callable[..., Any])

    def traceable(*args: Any, **kwargs: Any) -> Callable[[F], F]:
        """Fallback noop decorator when LangSmith is unavailable."""

        def decorator(func: F) -> F:
            return func

        return decorator

__all__ = ["Client", "traceable", "LANGSMITH_AVAILABLE"]


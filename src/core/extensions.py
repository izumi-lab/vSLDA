"""Optional extension hooks.

A sibling package can extend the CLI, the evaluation-task registry and the
dataset catalog without the core modules naming it: when the module
``src.extensions`` exists it is imported once and its hook functions are
called; when it does not exist every hook is a no-op.
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType
from typing import Any

EXTENSIONS_MODULE = "src.extensions"
_UNLOADED = object()
_loaded: Any = _UNLOADED


def load_extensions() -> ModuleType | None:
    """The ``src.extensions`` module, or None when it does not exist."""

    global _loaded
    if _loaded is _UNLOADED:
        spec = importlib.util.find_spec(EXTENSIONS_MODULE)
        _loaded = importlib.import_module(EXTENSIONS_MODULE) if spec else None
    return _loaded


def call_extension(hook: str, *args: Any, **kwargs: Any) -> Any:
    """Call ``hook`` of the extensions module; None when there is no such hook."""

    module = load_extensions()
    function = getattr(module, hook, None) if module is not None else None
    if function is None:
        return None
    return function(*args, **kwargs)


__all__ = ["EXTENSIONS_MODULE", "call_extension", "load_extensions"]

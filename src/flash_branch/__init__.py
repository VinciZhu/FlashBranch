"""Shared-prefix attention; native backends are loaded only when requested."""


def __getattr__(name):
    # Keep benchmark --plan usable without importing Torch or a CUDA extension.
    import importlib

    modules = {
        "FlashBranch": "attention",
        "FlashBranchLayout": "layout",
        "backend_info": "backends",
        "BackendUnavailableError": "backends",
    }
    if name in modules:
        value = getattr(importlib.import_module("." + modules[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(name)


__all__ = [
    "BackendUnavailableError",
    "FlashBranch",
    "FlashBranchLayout",
    "backend_info",
]
__version__ = "0.1.0"

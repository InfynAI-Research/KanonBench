"""Manifest-backed ATen Bench suite. See suite for the task and evaluator API."""
from importlib import import_module

__all__ = ('build_task', 'evaluate', 'get_operator_entry', 'list_operators', 'load_manifest',
           'public_baseline', 'check_public', 'qualify_public', 'sweep_public')


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module('.suite', __name__), name)

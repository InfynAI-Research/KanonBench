"""Standalone ATen evaluation entry points."""
from importlib import import_module

__all__ = ('build_task', 'build_optimization_task', 'evaluate', 'public_baseline', 'check_public',
           'qualify_public', 'sweep_public', 'verify_report', 'list_suites', 'register_suite')


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    value = getattr(import_module('.dispatcher', __name__), name)
    globals()[name] = value
    return value

"""Evaluation suites, imported only on selection."""
from importlib import import_module

__all__ = ('aten_bench', 'engine_gate', 'cannbench', 'custom')


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = import_module(f'{__name__}.{name}')
    globals()[name] = module
    return module

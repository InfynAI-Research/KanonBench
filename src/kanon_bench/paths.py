"""Resolve KanonBench manifests, kernel zoo, and cache paths across install modes."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def repo_root() -> Path | None:
    """Return the checkout root when running from a source tree or editable install."""
    env = os.getenv('KANON_BENCH_HOME')
    if env:
        p = Path(env).expanduser().resolve()
        if (p / 'manifests' / 'chips.json').is_file():
            return p
    # src/kanon_bench/paths.py -> parents[2] is repository root
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / 'manifests' / 'chips.json').is_file():
        return candidate
    return None


def manifests_dir() -> Path:
    """Locate the locked benchmark manifests directory."""
    env = os.getenv('KANON_BENCH_MANIFESTS')
    if env:
        p = Path(env).expanduser().resolve()
        if (p / 'chips.json').is_file():
            return p
    root = repo_root()
    if root is not None:
        return root / 'manifests'
    for prefix in (sys.prefix, sys.base_prefix):
        shared = Path(prefix) / 'share' / 'kanon_bench' / 'manifests'
        if (shared / 'chips.json').is_file():
            return shared
    bundled = Path(__file__).resolve().parent / 'manifests'
    if (bundled / 'chips.json').is_file():
        return bundled
    raise FileNotFoundError(
        'Could not locate KanonBench manifests/chips.json. '
        'Set KANON_BENCH_MANIFESTS or run from a KanonBench checkout.'
    )


def kernels_dir() -> Path | None:
    """Locate the optional open-source verified AscendC kernel zoo directory."""
    env = os.getenv('KANON_BENCH_KERNELS')
    if env:
        p = Path(env).expanduser().resolve()
        if p.is_dir():
            return p
    root = repo_root()
    if root is not None and (root / 'kernels').is_dir():
        return root / 'kernels'
    return None


def cache_dir() -> Path:
    """User-writable cache directory for compiled kernels and temporary task bundles."""
    env = os.getenv('KANON_BENCH_CACHE') or os.getenv('KANON_BUILD_CACHE')
    if env:
        return Path(env).expanduser().resolve()
    xdg = os.getenv('XDG_CACHE_HOME')
    base = Path(xdg).expanduser() if xdg else Path.home() / '.cache'
    return (base / 'kanon-bench').resolve()

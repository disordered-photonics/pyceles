"""Shared pytest policy for the test suite."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyceles._optional import import_cupy

REPO_ROOT = Path(__file__).resolve().parent.parent

SUITE_MARKS = {
    "unit": pytest.mark.unit,
    "physics": pytest.mark.physics,
    "regression": pytest.mark.regression,
    "io": pytest.mark.io,
}


def _relative_test_path(item: pytest.Item) -> str:
    return item.path.resolve().relative_to(REPO_ROOT).as_posix()


@lru_cache(maxsize=1)
def _require_cupy_runtime() -> tuple[Any, Any]:
    try:
        cupy, cupyx_sparse_linalg = import_cupy()
    except RuntimeError as exc:  # pragma: no cover - optional dependency
        pytest.skip(f"CuPy is unavailable: {exc}")
    try:
        _ = cupy.asarray([0.0], dtype=cupy.float32).sum().get()
        cupy.cuda.Stream.null.synchronize()
    except Exception as exc:  # pragma: no cover - optional runtime availability
        pytest.skip(f"CuPy/CUDA runtime is unavailable: {exc}")
    return cupy, cupyx_sparse_linalg


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    del config
    for item in items:
        rel_path = _relative_test_path(item)
        fixture_names = getattr(item, "fixturenames", ())
        suite = Path(rel_path).parts[1]
        suite_mark = SUITE_MARKS.get(suite)
        if suite_mark is not None:
            item.add_marker(suite_mark)

        if "tmp_path" in fixture_names:
            item.add_marker(pytest.mark.filesystem)
        if "gpu" in item.keywords:
            item.add_marker(pytest.mark.slow)


@pytest.fixture(scope="session", autouse=True)
def _gpu_compilation_cache_env(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    if not any("gpu" in item.keywords for item in request.session.items):
        yield
        return

    # CuPy keys compiled artifacts by source, compiler options and CUDA version.
    # Reuse them across runs; pytest --cache-clear exercises cold compilation.
    # -p no:cacheprovider leaves Config without a cache attribute.
    cache = getattr(request.config, "cache", None)
    root = (
        cache.mkdir("cupy-compilation")
        if cache is not None
        else tmp_path_factory.mktemp("cupy-compilation-cache")
    )
    cupy_cache_dir = root / "cupy-cache"
    cuda_cache_dir = root / "cuda-cache"
    cupy_cache_dir.mkdir(exist_ok=True)
    cuda_cache_dir.mkdir(exist_ok=True)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("CUPY_CACHE_DIR", str(cupy_cache_dir))
    monkeypatch.setenv("CUDA_CACHE_PATH", str(cuda_cache_dir))

    yield
    monkeypatch.undo()


@pytest.fixture(autouse=True)
def _require_gpu_runtime_for_marked_tests(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    _gpu_compilation_cache_env: None,
) -> None:
    if "gpu" not in request.node.keywords:
        return

    # Scratch state remains isolated per test; compiled kernels can be reused
    # across sessions.
    root = tmp_path_factory.mktemp("cupy-runtime")
    tmp_dir = root / "tmp"
    tmp_dir.mkdir()
    monkeypatch.setenv("TMP", str(tmp_dir))
    monkeypatch.setenv("TEMP", str(tmp_dir))
    monkeypatch.setenv("TMPDIR", str(tmp_dir))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_dir))
    _require_cupy_runtime()


@pytest.fixture(scope="session")
def cupy_runtime(_gpu_compilation_cache_env: None) -> tuple[Any, Any]:
    return _require_cupy_runtime()


@pytest.fixture(scope="module")
def sampled_mlfmm_positions() -> Callable[[int], np.ndarray]:
    """Nonuniform clusters with comparable sampled leaf sizes for k near 1.3."""

    def build(depth: int) -> np.ndarray:
        # Depth 1 exercises exact fallback. Scaling the deeper domains keeps
        # leaf boxes comparable; this is not a fixed-geometry convergence scan.
        scale = {1: 1.0, 2: 1.0, 3: 2.0, 4: 4.0}[depth]
        corners = np.array(
            [[x, y, z] for x in (-4.0, 4.0) for y in (-4.0, 4.0) for z in (-4.0, 4.0)]
        )
        offsets = ([0, 0, 0], [0.2, 0.15, 0.1], [0.5, 0.3, 0.25], [0.6, 0.5, 0.4])
        extra = [[1.1, 0.2, 0.1], [2.3, 0.45, 0.3], [0.6, 1.2, 0.3]]
        return scale * np.vstack([corners + offset for offset in offsets] + [corners[0] + extra])

    return build

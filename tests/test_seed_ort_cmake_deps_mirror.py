from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
_TOOL_PATH = _TOOLS_DIR / "seed_ort_cmake_deps_mirror.py"
_SPEC = importlib.util.spec_from_file_location("seed_ort_cmake_deps_mirror", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_seed_ort_cmake_deps_mirror = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _seed_ort_cmake_deps_mirror
_SPEC.loader.exec_module(_seed_ort_cmake_deps_mirror)

OrtDependency = _seed_ort_cmake_deps_mirror.OrtDependency
ensure_dependency_cached = _seed_ort_cmake_deps_mirror.ensure_dependency_cached
filter_dependencies = _seed_ort_cmake_deps_mirror.filter_dependencies
mirror_path_for_url = _seed_ort_cmake_deps_mirror.mirror_path_for_url
parse_deps_file = _seed_ort_cmake_deps_mirror.parse_deps_file


def test_parse_deps_file_skips_comments_and_blank_lines(tmp_path: Path) -> None:
    deps_file = tmp_path / "deps.txt"
    deps_file.write_text(
        """
# comment

eigen;https://github.com/eigen-mirror/eigen/archive/example.zip;abc123
re2;https://github.com/google/re2/archive/re2.zip;def456
""".strip()
        + "\n",
        encoding="utf-8",
    )

    deps = parse_deps_file(deps_file)

    assert deps == (
        OrtDependency("eigen", "https://github.com/eigen-mirror/eigen/archive/example.zip", "abc123"),
        OrtDependency("re2", "https://github.com/google/re2/archive/re2.zip", "def456"),
    )


def test_mirror_path_for_url_matches_ort_layout(tmp_path: Path) -> None:
    mirror_dir = tmp_path / "mirror"

    mirrored = mirror_path_for_url(
        "https://github.com/eigen-mirror/eigen/archive/example.zip",
        mirror_dir,
    )

    assert mirrored == mirror_dir / "github.com/eigen-mirror/eigen/archive/example.zip"


def test_filter_dependencies_returns_named_subset() -> None:
    deps = (
        OrtDependency("eigen", "https://example.invalid/eigen.zip", "a"),
        OrtDependency("re2", "https://example.invalid/re2.zip", "b"),
    )

    filtered = filter_dependencies(deps, {"re2"})

    assert filtered == (OrtDependency("re2", "https://example.invalid/re2.zip", "b"),)


def test_ensure_dependency_cached_reuses_valid_existing_file(tmp_path: Path) -> None:
    payload = b"hello mirror\n"
    sha1 = hashlib.sha1(payload).hexdigest()
    dep = OrtDependency("demo", "https://example.invalid/archive/demo.zip", sha1)
    target = mirror_path_for_url(dep.url, tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)

    cached = ensure_dependency_cached(dep, mirror_dir=tmp_path, retries=1, timeout_seconds=1)

    assert cached == target
    assert cached.read_bytes() == payload

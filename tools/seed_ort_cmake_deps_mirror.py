#!/usr/bin/env python3
"""Seed a persistent local mirror for ONNX Runtime CMake archive dependencies."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class OrtDependency:
    name: str
    url: str
    sha1: str


def default_mirror_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "onnxruntime-cmake-deps-mirror"


def parse_deps_file(path: Path) -> tuple[OrtDependency, ...]:
    deps: list[OrtDependency] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split(";")]
        if len(parts) != 3:
            raise ValueError(f"invalid deps.txt entry: {raw_line!r}")
        name, url, sha1 = parts
        deps.append(OrtDependency(name=name, url=url, sha1=sha1))
    return tuple(deps)


def mirror_path_for_url(url: str, mirror_dir: Path) -> Path:
    if "://" not in url:
        raise ValueError(f"unsupported URL without scheme: {url!r}")
    scheme, rest = url.split("://", 1)
    if scheme not in {"https", "http"}:
        raise ValueError(f"unsupported URL scheme for mirroring: {url!r}")
    return mirror_dir / rest


def file_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(url: str, destination: Path, *, timeout_seconds: int) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "parakeet-run/ort-mirror-seeder"})
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def ensure_dependency_cached(
    dep: OrtDependency,
    *,
    mirror_dir: Path,
    retries: int,
    timeout_seconds: int,
) -> Path:
    target = mirror_path_for_url(dep.url, mirror_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and file_sha1(target) == dep.sha1:
        return target
    if target.exists():
        target.unlink()

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        with tempfile.NamedTemporaryFile(prefix=f"{dep.name}-", suffix=".tmp", delete=False, dir=target.parent) as tmp:
            temp_path = Path(tmp.name)
        try:
            _download_file(dep.url, temp_path, timeout_seconds=timeout_seconds)
            actual_sha1 = file_sha1(temp_path)
            if actual_sha1 != dep.sha1:
                raise RuntimeError(
                    f"SHA1 mismatch for {dep.name}: expected {dep.sha1}, got {actual_sha1}; url={dep.url}"
                )
            temp_path.replace(target)
            return target
        except Exception as exc:  # pragma: no cover - network failures depend on environment
            last_error = exc
            temp_path.unlink(missing_ok=True)
            if attempt >= retries:
                break
            time.sleep(min(2**attempt, 10))
    assert last_error is not None
    raise RuntimeError(f"failed to cache {dep.name} from {dep.url}: {last_error}") from last_error


def filter_dependencies(deps: Iterable[OrtDependency], names: set[str] | None) -> tuple[OrtDependency, ...]:
    if not names:
        return tuple(deps)
    return tuple(dep for dep in deps if dep.name in names)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps-file", type=Path, required=True)
    parser.add_argument("--mirror-dir", type=Path, default=default_mirror_dir())
    parser.add_argument(
        "--deps",
        help="comma-separated dependency names to cache; default caches every deps.txt entry",
    )
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.retries < 1:
        raise SystemExit("--retries must be at least 1")
    if args.timeout_seconds < 1:
        raise SystemExit("--timeout-seconds must be at least 1")

    requested_names = {part.strip() for part in args.deps.split(",") if part.strip()} if args.deps else None
    deps = filter_dependencies(parse_deps_file(args.deps_file), requested_names)
    if requested_names and not deps:
        raise SystemExit(f"no deps matched --deps={sorted(requested_names)}")

    args.mirror_dir.mkdir(parents=True, exist_ok=True)
    for dep in deps:
        cached_path = ensure_dependency_cached(
            dep,
            mirror_dir=args.mirror_dir,
            retries=args.retries,
            timeout_seconds=args.timeout_seconds,
        )
        print(f"cached {dep.name}: {cached_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

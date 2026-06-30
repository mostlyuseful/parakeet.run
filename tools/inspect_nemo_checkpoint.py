#!/usr/bin/env python3
"""Inspect a NeMo checkpoint archive and print a runtime-relevant summary."""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

from parakeet_run.nemo_checkpoint import inspect_nemo_checkpoint


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="path to a .nemo checkpoint archive")
    parser.add_argument("--pretty", action="store_true", help="print indented JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    try:
        summary = inspect_nemo_checkpoint(args.checkpoint)
    except (FileNotFoundError, ValueError, tarfile.TarError) as exc:  # type: ignore[name-defined]
        print(str(exc), file=sys.stderr)
        return 2

    indent = 2 if args.pretty else None
    print(json.dumps(summary.to_dict(), indent=indent, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

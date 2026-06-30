#!/usr/bin/env python3
"""Convert a SPIR-V binary into a C++ uint32_t array initializer."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path


def spirv_words(path: Path) -> tuple[int, ...]:
    data = path.read_bytes()
    if len(data) % 4 != 0:
        raise SystemExit(f"SPIR-V binary size must be a multiple of 4 bytes: {path}")
    return struct.unpack(f"<{len(data) // 4}I", data)


def format_spirv_array(words: tuple[int, ...], *, name: str) -> str:
    lines = [f"static constexpr uint32_t {name}[] = {{"]
    for offset in range(0, len(words), 6):
        chunk = words[offset : offset + 6]
        lines.append("    " + ", ".join(f"0x{word:08x}u" for word in chunk) + ",")
    lines.append("};")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spirv", type=Path)
    parser.add_argument("--name", required=True, help="C++ array symbol name")
    parser.add_argument("--output", type=Path, help="output path; defaults to stdout")
    args = parser.parse_args()

    content = format_spirv_array(spirv_words(args.spirv), name=args.name)
    if args.output is None:
        print(content, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

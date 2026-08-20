from __future__ import annotations

import argparse
from pathlib import Path

from .candidate_store import atomic_json_write
from .contracts import jsonable
from .observer import inspect_step


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-faces", type=int, required=True)
    parser.add_argument("--max-edges", type=int, required=True)
    args = parser.parse_args()
    report = inspect_step(
        args.source.resolve(),
        max_faces=args.max_faces,
        max_edges=args.max_edges,
    )
    atomic_json_write(args.output.resolve(), jsonable(report))


if __name__ == "__main__":
    main()

"""Canonical repository-owned CAD export settings."""

from __future__ import annotations

from pathlib import Path

from cadquery import exporters

# These are CadQuery's original STL defaults, now explicit so preprocessing and
# autonomous finalization cannot drift when a library default changes.
STL_LINEAR_TOLERANCE = 0.1
STL_ANGULAR_TOLERANCE = 0.1
STL_ASCII = False


def export_stl(stl_path: str | Path, workplane_or_shape: object) -> None:
    """Export STL through the repository's original CadQuery path."""

    exporters.export(
        workplane_or_shape,
        str(stl_path),
        exporters.ExportTypes.STL,
        tolerance=STL_LINEAR_TOLERANCE,
        angularTolerance=STL_ANGULAR_TOLERANCE,
        opt={"ascii": STL_ASCII},
    )

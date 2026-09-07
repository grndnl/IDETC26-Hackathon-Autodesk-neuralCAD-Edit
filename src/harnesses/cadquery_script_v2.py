#!/usr/bin/env python3

"""Fail-closed CadQuery execution harness.

Each invocation must write into a fresh output directory.  A run is successful
only when the generated function returns non-empty, valid geometry, exports a
STEP file that can be imported again, and produces every requested view.
Machine-readable diagnostics are written to ``diagnostics.json`` and emitted on
stdout as a single JSON object.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any

import cadquery as cq
from cadquery import exporters
import numpy as np


VIEW_ANGLES = {
    "toprightiso": {"roll": -35.0, "elevation": -45.0, "azimuth": 0.0},
    "front": {"roll": 0.0, "elevation": 0.0, "azimuth": 0.0},
    "back": {"roll": 0.0, "elevation": 0.0, "azimuth": 180.0},
    "left": {"roll": 0.0, "elevation": 0.0, "azimuth": -90.0},
    "right": {"roll": 0.0, "elevation": 0.0, "azimuth": 90.0},
    "top": {"roll": 0.0, "elevation": 90.0, "azimuth": 0.0},
    "bottom": {"roll": 0.0, "elevation": -90.0, "azimuth": 0.0},
}

ALLOWED_IMPORT_ROOTS = {"cadquery", "math", "numpy"}
DENIED_NAMES = {
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "globals",
    "help",
    "input",
    "locals",
    "open",
    "subprocess",
    "socket",
}
DENIED_ATTRIBUTES = {
    "chmod",
    "connect",
    "eval",
    "exec",
    "open",
    "popen",
    "remove",
    "rename",
    "replace",
    "rmdir",
    "rmtree",
    "save",
    "system",
    "unlink",
}


class HarnessFailure(RuntimeError):
    """Raised when an iteration cannot produce a trustworthy candidate."""


class _GeneratedCodeGuard(ast.NodeVisitor):
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".", 1)[0] not in ALLOWED_IMPORT_ROOTS:
                raise HarnessFailure(f"Import is not allowed in generated code: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        root = (node.module or "").split(".", 1)[0]
        if root not in ALLOWED_IMPORT_ROOTS:
            raise HarnessFailure(f"Import is not allowed in generated code: {node.module}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in DENIED_NAMES or node.id.startswith("__"):
            raise HarnessFailure(f"Name is not allowed in generated code: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in DENIED_ATTRIBUTES or node.attr.startswith("__"):
            raise HarnessFailure(f"Attribute is not allowed in generated code: {node.attr}")
        self.generic_visit(node)


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
    if level != 0 or name.split(".", 1)[0] not in ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"Import is not allowed in generated code: {name}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _safe_builtins() -> dict[str, Any]:
    names = {
        "Exception",
        "RuntimeError",
        "ValueError",
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "print",
        "range",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "type",
        "zip",
    }
    result = {name: getattr(builtins, name) for name in names}
    result["__import__"] = _safe_import
    return result


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _vector_dict(vector: Any) -> dict[str, float]:
    return {"x": _round(vector.x), "y": _round(vector.y), "z": _round(vector.z)}


def _normalise_result(result: Any) -> cq.Shape:
    if result is None:
        raise HarnessFailure("my_cad_function returned None")

    if isinstance(result, cq.Assembly):
        shape = result.toCompound()
    elif isinstance(result, cq.Workplane):
        values = result.vals()
        if not values:
            raise HarnessFailure("my_cad_function returned an empty Workplane")
        shape = values[0] if len(values) == 1 else cq.Compound.makeCompound(values)
    elif isinstance(result, cq.Shape):
        shape = result
    elif hasattr(result, "wrapped"):
        shape = cq.Shape.cast(result.wrapped)
    else:
        try:
            shape = cq.Shape.cast(result)
        except Exception as exc:  # pragma: no cover - CadQuery type dependent
            raise HarnessFailure(f"Unsupported result type: {type(result).__name__}") from exc

    if shape is None or shape.wrapped.IsNull():
        raise HarnessFailure("my_cad_function returned null geometry")
    return shape


def _shape_diagnostics(
    shape: cq.Shape, *, require_valid: bool = True
) -> dict[str, Any]:
    bbox = shape.BoundingBox()
    solids = list(shape.Solids())

    solid_rows = []
    for index, solid in enumerate(solids):
        solid_bbox = solid.BoundingBox()
        solid_volume = float(solid.Volume())
        try:
            solid_center = solid.Center()
        except Exception:
            solid_center = cq.Vector(
                (solid_bbox.xmin + solid_bbox.xmax) / 2.0,
                (solid_bbox.ymin + solid_bbox.ymax) / 2.0,
                (solid_bbox.zmin + solid_bbox.zmax) / 2.0,
            )
        solid_rows.append(
            {
                "index": index,
                "valid": bool(solid.isValid()),
                "volume_mm3": _round(solid_volume),
                "center_mm": _vector_dict(solid_center),
                "bbox_mm": {
                    "min": {"x": _round(solid_bbox.xmin), "y": _round(solid_bbox.ymin), "z": _round(solid_bbox.zmin)},
                    "max": {"x": _round(solid_bbox.xmax), "y": _round(solid_bbox.ymax), "z": _round(solid_bbox.zmax)},
                    "size": {"x": _round(solid_bbox.xlen), "y": _round(solid_bbox.ylen), "z": _round(solid_bbox.zlen)},
                },
                "faces": len(solid.Faces()),
                "edges": len(solid.Edges()),
                "vertices": len(solid.Vertices()),
            }
        )

    total_volume = sum(row["volume_mm3"] for row in solid_rows)
    if total_volume:
        center_values = {
            axis: sum(
                row["volume_mm3"] * row["center_mm"][axis] for row in solid_rows
            )
            / total_volume
            for axis in ("x", "y", "z")
        }
        center = cq.Vector(center_values["x"], center_values["y"], center_values["z"])
    else:
        center = cq.Vector(
            (bbox.xmin + bbox.xmax) / 2.0,
            (bbox.ymin + bbox.ymax) / 2.0,
            (bbox.zmin + bbox.zmax) / 2.0,
        )
    try:
        area = float(shape.Area())
    except Exception:
        area = sum(float(solid.Area()) for solid in solids)

    edge_inventory = []
    for index, edge in enumerate(shape.Edges()[:96]):
        edge_center = edge.Center()
        edge_inventory.append(
            {
                "index": index,
                "geometry": edge.geomType(),
                "length_mm": _round(edge.Length()),
                "center_mm": _vector_dict(edge_center),
                "endpoints_mm": [_vector_dict(vertex.Center()) for vertex in edge.Vertices()],
            }
        )

    face_inventory = []
    for index, face in enumerate(shape.Faces()[:96]):
        face_center = face.Center()
        try:
            normal = face.normalAt(face_center)
            normal_mm = _vector_dict(normal)
        except Exception:
            normal_mm = None
        face_inventory.append(
            {
                "index": index,
                "geometry": face.geomType(),
                "area_mm2": _round(face.Area()),
                "center_mm": _vector_dict(face_center),
                "normal_at_center": normal_mm,
                "wires": len(face.Wires()),
                "edges": len(face.Edges()),
            }
        )

    diagnostics = {
        "valid": bool(shape.isValid()),
        "shape_type": type(shape).__name__,
        "center_mm": _vector_dict(center),
        "bbox_mm": {
            "min": {"x": _round(bbox.xmin), "y": _round(bbox.ymin), "z": _round(bbox.zmin)},
            "max": {"x": _round(bbox.xmax), "y": _round(bbox.ymax), "z": _round(bbox.zmax)},
            "size": {"x": _round(bbox.xlen), "y": _round(bbox.ylen), "z": _round(bbox.zlen)},
            "diagonal": _round((bbox.xlen**2 + bbox.ylen**2 + bbox.zlen**2) ** 0.5),
        },
        # Summing solids avoids CadQuery/OpenCascade's StopIteration bug for
        # some valid multi-solid compounds in the released benchmark.
        "volume_mm3": _round(total_volume),
        "area_mm2": _round(area),
        "counts": {
            "solids": len(solids),
            "shells": len(shape.Shells()),
            "faces": len(shape.Faces()),
            "wires": len(shape.Wires()),
            "edges": len(shape.Edges()),
            "vertices": len(shape.Vertices()),
        },
        "edge_inventory": edge_inventory,
        "face_inventory": face_inventory,
        "solids": solid_rows,
    }
    if require_valid and not diagnostics["valid"]:
        raise HarnessFailure("CadQuery reports invalid output geometry")
    if diagnostics["counts"]["solids"] == 0:
        raise HarnessFailure("output geometry contains no solids")
    return diagnostics


def _vtk_polydata(shape: cq.Shape, tolerance: float):
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData

    vertices, triangles = shape.tessellate(tolerance)
    points = vtkPoints()
    points.SetNumberOfPoints(len(vertices))
    for index, vertex in enumerate(vertices):
        points.SetPoint(index, float(vertex.x), float(vertex.y), float(vertex.z))
    cells = vtkCellArray()
    for triangle in triangles:
        cells.InsertNextCell(3)
        for vertex_index in triangle:
            cells.InsertCellPoint(int(vertex_index))
    polydata = vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetPolys(cells)
    return polydata


def _inside_mask(polydata, points_array: np.ndarray) -> np.ndarray:
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkFiltersModeling import vtkSelectEnclosedPoints

    points_data = vtkPolyData()
    vtk_points = numpy_to_vtk(points_array.astype(np.float64), deep=True)
    from vtkmodules.vtkCommonCore import vtkPoints

    points = vtkPoints()
    points.SetData(vtk_points)
    points_data.SetPoints(points)
    selector = vtkSelectEnclosedPoints()
    selector.SetInputData(points_data)
    selector.SetSurfaceData(polydata)
    selector.SetTolerance(1e-6)
    selector.Update()
    selected = selector.GetOutput().GetPointData().GetArray("SelectedPoints")
    if selected is None:
        raise HarnessFailure("VTK did not return enclosed-point classifications")
    return vtk_to_numpy(selected).astype(bool)


def _sampled_volume_comparison(
    input_shape: cq.Shape, output_shape: cq.Shape, resolution: int = 28
) -> dict[str, Any]:
    input_bbox = input_shape.BoundingBox()
    output_bbox = output_shape.BoundingBox()
    mins = np.array(
        [
            min(input_bbox.xmin, output_bbox.xmin),
            min(input_bbox.ymin, output_bbox.ymin),
            min(input_bbox.zmin, output_bbox.zmin),
        ],
        dtype=np.float64,
    )
    maxs = np.array(
        [
            max(input_bbox.xmax, output_bbox.xmax),
            max(input_bbox.ymax, output_bbox.ymax),
            max(input_bbox.zmax, output_bbox.zmax),
        ],
        dtype=np.float64,
    )
    sizes = maxs - mins
    if np.any(sizes <= 0):
        raise HarnessFailure("Cannot sample a degenerate combined bounding box")
    axes = [
        np.linspace(mins[index], maxs[index], resolution, endpoint=False)
        + sizes[index] / (2.0 * resolution)
        for index in range(3)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    tolerance = max(float(np.linalg.norm(sizes)) / 300.0, 1e-4)
    input_mask = _inside_mask(_vtk_polydata(input_shape, tolerance), grid)
    output_mask = _inside_mask(_vtk_polydata(output_shape, tolerance), grid)
    intersection = int(np.count_nonzero(input_mask & output_mask))
    union = int(np.count_nonzero(input_mask | output_mask))
    input_count = int(np.count_nonzero(input_mask))
    output_count = int(np.count_nonzero(output_mask))
    removed = int(np.count_nonzero(input_mask & ~output_mask))
    added = int(np.count_nonzero(output_mask & ~input_mask))
    return {
        "resolution_per_axis": resolution,
        "sample_points": int(grid.shape[0]),
        "input_occupied": input_count,
        "output_occupied": output_count,
        "intersection_occupied": intersection,
        "removed_occupied": removed,
        "added_occupied": added,
        "input_retained_fraction": _round(intersection / input_count) if input_count else None,
        "output_from_input_fraction": _round(intersection / output_count) if output_count else None,
        "symmetric_difference_fraction_of_input": _round((removed + added) / input_count)
        if input_count
        else None,
        "volumetric_iou_with_input": _round(intersection / union) if union else None,
    }


def _compare_shapes(input_shape: cq.Shape, output_shape: cq.Shape) -> dict[str, Any]:
    """Measure how much input material is retained, removed, and added.

    These values are invariant to rendering and expose no-op edits, accidental
    whole-model motion, and destructive rewrites that can look plausible from a
    single auto-fitted camera view.
    """

    return {
        "sampled": _sampled_volume_comparison(input_shape, output_shape),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _render_views(shape: cq.Shape, output_dir: Path, view_names: list[str]) -> list[dict[str, Any]]:
    from cadquery.vis import show

    rows = []
    for view_name in view_names:
        if view_name not in VIEW_ANGLES:
            raise HarnessFailure(f"Unknown view: {view_name}")
        output_path = output_dir / f"tmp_{view_name}.png"
        if output_path.exists():
            raise HarnessFailure(f"Refusing to overwrite stale render: {output_path}")
        show(
            shape,
            screenshot=str(output_path),
            interact=False,
            width=1024,
            height=1024,
            # VTK's edge mode exposes tessellation diagonals rather than only
            # true B-Rep edges, which is visually misleading for CAD review.
            edges=False,
            trihedron=True,
            gradient=False,
            orthographic=True,
            **VIEW_ANGLES[view_name],
        )
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise HarnessFailure(f"Renderer did not produce {view_name} view")
        rows.append(
            {
                "view": view_name,
                "path": str(output_path),
                "bytes": output_path.stat().st_size,
                "sha256": _sha256(output_path),
            }
        )
    return rows


def _load_function(function_file: Path):
    function_string = function_file.read_text(encoding="utf-8")
    try:
        syntax_tree = ast.parse(function_string, filename=str(function_file), mode="exec")
    except SyntaxError as exc:
        raise HarnessFailure(f"Generated code has invalid Python syntax: {exc}") from exc
    _GeneratedCodeGuard().visit(syntax_tree)
    namespace = {
        "cq": cq,
        "cadquery": cq,
        "Workplane": cq.Workplane,
        "Assembly": cq.Assembly,
        "__builtins__": _safe_builtins(),
    }
    exec(compile(function_string, str(function_file), "exec"), namespace)
    function = namespace.get("my_cad_function")
    if not callable(function):
        raise HarnessFailure("Function 'my_cad_function' was not defined")
    return function


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--function_file", required=True)
    parser.add_argument("--input_file")
    parser.add_argument(
        "--skip_input_comparison",
        action="store_true",
        help="Skip sampled input/output comparison for diagnostic-only preflight runs.",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        default=list(VIEW_ANGLES),
        choices=list(VIEW_ANGLES),
    )
    return parser.parse_args()


def run_iteration(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir).expanduser().resolve()
    function_file = Path(args.function_file).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    protected_names = ["tmp.step", "diagnostics.json"] + [f"tmp_{name}.png" for name in args.views]
    stale = [str(output_dir / name) for name in protected_names if (output_dir / name).exists()]
    if stale:
        raise HarnessFailure(f"Output directory is not fresh; stale artifacts found: {stale}")

    input_geometry = None
    input_shape = None
    if args.input_file:
        input_path = Path(args.input_file).expanduser().resolve()
        if not input_path.is_file():
            raise HarnessFailure(f"Input STEP file does not exist: {input_path}")
        input_shape = _normalise_result(cq.importers.importStep(str(input_path)))
        # A small number of released starting models are already invalid, and
        # their human ground-truth edits retain that pre-existing condition.
        # Record it without failing preflight; generated output is held to the
        # starting model's validity level below.
        input_geometry = _shape_diagnostics(input_shape, require_valid=False)

    function = _load_function(function_file)
    function_args = {
        "output_dir": str(output_dir),
        "function_file": str(function_file),
    }
    if args.input_file:
        function_args["input_file"] = str(Path(args.input_file).expanduser().resolve())

    result = function(function_args)
    shape = _normalise_result(result)
    require_output_valid = input_geometry is None or input_geometry["valid"]
    geometry = _shape_diagnostics(shape, require_valid=require_output_valid)

    step_path = output_dir / "tmp.step"
    exporters.export(shape, str(step_path), exportType="STEP")
    if not step_path.is_file() or step_path.stat().st_size == 0:
        raise HarnessFailure("STEP export did not create a non-empty file")

    reloaded = cq.importers.importStep(str(step_path))
    reloaded_shape = _normalise_result(reloaded)
    reloaded_diagnostics = _shape_diagnostics(
        reloaded_shape, require_valid=require_output_valid
    )
    renders = _render_views(shape, output_dir, list(args.views))

    diagnostics = {
        "status": "ok",
        "step": {
            "path": str(step_path),
            "bytes": step_path.stat().st_size,
            "sha256": _sha256(step_path),
        },
        "geometry": geometry,
        "reloaded_geometry": reloaded_diagnostics,
        "renders": renders,
        "validity_policy": (
            "strict"
            if require_output_valid
            else "allow_preexisting_invalidity_from_released_input"
        ),
    }
    if input_geometry is not None and not args.skip_input_comparison:
        diagnostics["input_geometry"] = input_geometry
        input_volume = input_geometry["volume_mm3"]
        output_volume = geometry["volume_mm3"]
        diagnostics["delta_from_input"] = {
            "volume_mm3": _round(output_volume - input_volume),
            "volume_fraction": _round((output_volume - input_volume) / input_volume)
            if input_volume
            else None,
            "area_mm2": _round(geometry["area_mm2"] - input_geometry["area_mm2"]),
            "area_fraction": _round(
                (geometry["area_mm2"] - input_geometry["area_mm2"])
                / input_geometry["area_mm2"]
            )
            if input_geometry["area_mm2"]
            else None,
            "counts": {
                key: geometry["counts"][key] - input_geometry["counts"][key]
                for key in geometry["counts"]
            },
            "bbox_size_mm": {
                axis: _round(geometry["bbox_mm"]["size"][axis] - input_geometry["bbox_mm"]["size"][axis])
                for axis in ("x", "y", "z")
            },
            "center_mm": {
                axis: _round(geometry["center_mm"][axis] - input_geometry["center_mm"][axis])
                for axis in ("x", "y", "z")
            },
            "bbox_min_mm": {
                axis: _round(geometry["bbox_mm"]["min"][axis] - input_geometry["bbox_mm"]["min"][axis])
                for axis in ("x", "y", "z")
            },
            "bbox_max_mm": {
                axis: _round(geometry["bbox_mm"]["max"][axis] - input_geometry["bbox_mm"]["max"][axis])
                for axis in ("x", "y", "z")
            },
            "material": _compare_shapes(input_shape, shape),
        }
    return diagnostics


def main() -> int:
    args = _parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_path = output_dir / "diagnostics.json"

    try:
        diagnostics = run_iteration(args)
        exit_code = 0
    except Exception as exc:
        diagnostics = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        exit_code = 1

    diagnostics_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(json.dumps(diagnostics, separators=(",", ":")))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

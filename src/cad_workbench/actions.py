"""Small deterministic typed-action registry for the initial workbench."""

from __future__ import annotations

import math
from collections.abc import Mapping

from .contracts import SelectionHandle, WorkbenchFailure


def action_catalog(*, physical_units: bool = False) -> list[dict[str, object]]:
    """Return the complete JSON-safe typed-action contract."""

    if physical_units:
        return [
            {
                "name": "noop_probe",
                "description": "Create an unchanged validation candidate.",
                "required_parameters": [],
                "parameters": {},
                "example": "workspace.try_action('noop_probe')",
            },
            {
                "name": "translate",
                "description": "Translate the complete imported model.",
                "required_parameters": ["vector_mm"],
                "parameters": {
                    "vector_mm": "three finite numbers in physical millimetres",
                },
                "example": "workspace.try_action('translate', vector_mm=(5, 0, 0))",
            },
            {
                "name": "chamfer",
                "description": "Chamfer explicitly selected B-rep edges.",
                "required_parameters": ["edges", "distance_mm"],
                "parameters": {
                    "edges": (
                        "non-empty sequence of edge SelectionHandle objects from the "
                        "current snapshot"
                    ),
                    "distance_mm": "positive finite distance in physical millimetres",
                },
                "example": (
                    "workspace.try_action('chamfer', edges=selected_edge_handles, "
                    "distance_mm=requested_distance_mm)"
                ),
            },
        ]

    return [
        {
            "name": "noop_probe",
            "description": "Create an unchanged validation candidate.",
            "required_parameters": [],
            "parameters": {},
            "example": "workspace.try_action('noop_probe')",
        },
        {
            "name": "translate",
            "description": "Translate the complete imported model.",
            "required_parameters": ["vector"],
            "parameters": {
                "vector": "three finite numbers in model units",
            },
            "example": "workspace.try_action('translate', vector=(5, 0, 0))",
        },
        {
            "name": "chamfer",
            "description": "Chamfer explicitly selected B-rep edges.",
            "required_parameters": ["edges", "distance"],
            "parameters": {
                "edges": (
                    "non-empty sequence of edge SelectionHandle objects from the "
                    "current snapshot"
                ),
                "distance": "positive finite number in model units",
            },
            "example": (
                "workspace.try_action('chamfer', edges=selected_edge_handles, "
                "distance=requested_distance)"
            ),
        },
    ]


def action_source(
    name: str,
    parameters: Mapping[str, object],
    *,
    snapshot_id: str | None = None,
) -> str:
    if name == "noop_probe":
        if parameters:
            raise WorkbenchFailure(
                "invalid_action", "noop_probe accepts no parameters"
            )
        return (
            "def my_cad_function(args):\n"
            "    return cq.importers.importStep(args['input_file'])\n"
        )
    if name == "translate":
        if set(parameters) != {"vector"}:
            raise WorkbenchFailure(
                "invalid_action", "translate requires exactly vector"
            )
        vector = parameters.get("vector")
        if (
            not isinstance(vector, (tuple, list))
            or len(vector) != 3
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in vector
            )
        ):
            raise WorkbenchFailure(
                "invalid_action",
                "translate requires a finite three-number vector",
            )
        normalized = tuple(float(value) for value in vector)
        return (
            "def my_cad_function(args):\n"
            "    start = cq.importers.importStep(args['input_file'])\n"
            f"    return start.translate({normalized!r})\n"
        )
    if name == "chamfer":
        if set(parameters) != {"edges", "distance"}:
            raise WorkbenchFailure(
                "invalid_action",
                "chamfer requires exactly edges and distance",
            )
        edges = parameters["edges"]
        distance = parameters["distance"]
        if (
            not isinstance(edges, (tuple, list))
            or not edges
            or not all(isinstance(edge, SelectionHandle) for edge in edges)
        ):
            raise WorkbenchFailure(
                "invalid_action",
                "chamfer edges must be a non-empty sequence of SelectionHandle objects",
            )
        for edge in edges:
            if edge.entity_kind != "edge":
                raise WorkbenchFailure(
                    "invalid_action", "chamfer accepts only edge selection handles"
                )
            if snapshot_id is not None and edge.snapshot_id != snapshot_id:
                raise WorkbenchFailure(
                    "invalid_action",
                    "chamfer edge selection belongs to another snapshot",
                    details={
                        "handle_snapshot_id": edge.snapshot_id,
                        "current_snapshot_id": snapshot_id,
                    },
                )
        if (
            isinstance(distance, bool)
            or not isinstance(distance, (int, float))
            or not math.isfinite(float(distance))
            or distance <= 0
        ):
            raise WorkbenchFailure(
                "invalid_action", "chamfer distance must be positive and finite"
            )
        indices = tuple(dict.fromkeys(edge.entity_index for edge in edges))
        normalized_distance = float(distance)
        return (
            "def my_cad_function(args):\n"
            "    model = cq.importers.importStep(args['input_file'])\n"
            f"    indices = {indices!r}\n"
            "    shape_edges = model.val().Edges()\n"
            "    targets = [shape_edges[index] for index in indices]\n"
            f"    return model.newObject(targets).chamfer({normalized_distance!r})\n"
        )
    raise WorkbenchFailure(
        "unknown_action",
        "typed action is not registered",
        details={"action": name},
    )

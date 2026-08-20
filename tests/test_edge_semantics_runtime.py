"""Runtime regression for the assembly-scale sharp-edge resolver.

Public-48 request ``B7A2N74ZJBF9MZHU_1770169445.8914912`` ("Heatbreak lower
chamfer") livelocked the harness: ``resolve_line_edge_semantics`` rebuilt an
OpenCascade solid classifier and an exact bounding box on every containment
probe, so the 1278-face, 9-solid heatbreak assembly needed roughly 62,000
kernel containment calls and over four CPU-hours for one resolve.  The
resolver now builds both once per shape and rejects probes that fall outside
the cached solid bounds, so the same call finishes in about a minute.

The budget is deliberately loose: it is a livelock guard, not a benchmark.  Any
regression that moves an invariant back inside a probe loop costs two orders of
magnitude and blows straight through it.

The second test pins the multi-solid answers the cached bounds must preserve,
because that shortcut is the only part of the fix that can decide a containment
probe without asking OpenCascade.
"""

from __future__ import annotations

import time
import unittest
from pathlib import Path

import cadquery as cq

from src.harnesses.neuralcad.edge_semantics import resolve_line_edge_semantics

HEATBREAK = (
    Path(__file__).resolve().parents[1]
    / "data/edit_192_external/breps/B7A2N74ZJBF9MZHU_1770169581.2959814.step"
)
RESOLVE_BUDGET_SECONDS = 180.0


class HeatbreakEdgeSemanticsRuntimeTest(unittest.TestCase):
    def test_assembly_scale_resolve_stays_inside_a_runtime_budget(self) -> None:
        if not HEATBREAK.is_file():
            self.skipTest(f"Heatbreak source is unavailable: {HEATBREAK}")
        shape = cq.importers.importStep(str(HEATBREAK)).val()
        if not isinstance(shape, cq.Shape):
            self.fail(f"Heatbreak source did not import as a shape: {HEATBREAK}")
        self.assertGreater(len(shape.Faces()), 1000)
        self.assertGreater(len(shape.Solids()), 1)

        started = time.perf_counter()
        descriptors = resolve_line_edge_semantics(shape, exterior_only=True)
        elapsed = time.perf_counter() - started

        self.assertLess(
            elapsed,
            RESOLVE_BUDGET_SECONDS,
            f"Heatbreak sharp-edge resolve took {elapsed:.1f}s, "
            f"budget is {RESOLVE_BUDGET_SECONDS:.0f}s",
        )
        self.assertGreater(len(descriptors), 0)
        self.assertTrue(all(item.exterior for item in descriptors))
        self.assertEqual(
            len({item.handle for item in descriptors}),
            len(descriptors),
        )
        self.assertEqual(
            descriptors, resolve_line_edge_semantics(shape, exterior_only=True)
        )

    def test_separated_solids_keep_their_pre_cache_edge_semantics(self) -> None:
        near = cq.Solid.makeBox(10.0, 10.0, 10.0)
        far = cq.Solid.makeBox(6.0, 6.0, 6.0, cq.Vector(40.0, 0.0, 0.0))
        assembly = cq.Compound.makeCompound([near, far])

        every = resolve_line_edge_semantics(assembly)
        exterior = resolve_line_edge_semantics(assembly, exterior_only=True)

        self.assertEqual(len(assembly.Solids()), 2)
        self.assertEqual(len(every), 24)
        self.assertTrue(all(item.corner_kind == "convex" for item in every))
        # Six edges face the neighbouring solid, so their support normals meet
        # material before the shared bounding box and are not exterior.
        self.assertEqual(len(exterior), 18)
        self.assertEqual(
            exterior,
            tuple(item for item in every if item.exterior),
        )


if __name__ == "__main__":
    unittest.main()

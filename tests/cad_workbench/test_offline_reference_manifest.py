from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.build_offline_reference_manifest import (
    _write_create_only,
    build_reference_manifest,
)
from src.cad_workbench.contracts import WorkbenchFailure


class OfflineReferenceManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "breps").mkdir()
        for name in ("start", "primary", "second"):
            (self.root / "breps" / f"{name}.stl").write_bytes(name.encode())
        self.requests = [
            {
                "_id": "request-1",
                "user": "primary-user",
                "brep_start": "start-brep",
                "text": "Add a chamfer.",
                "request_type": "edit",
            }
        ]
        self.users = [
            {"_id": "primary-user", "is_human": True},
            {"_id": "second-user", "is_human": True},
            {"_id": "model-user", "is_human": False},
        ]
        self.edits = [
            {
                "_id": "primary-edit",
                "request": "request-1",
                "user": "primary-user",
                "brep_end": "primary-brep",
            },
            {
                "_id": "second-edit",
                "request": "request-1",
                "user": "second-user",
                "brep_end": "second-brep",
            },
            {
                "_id": "model-edit",
                "request": "request-1",
                "user": "model-user",
                "brep_end": "model-brep",
            },
        ]
        self.breps = [
            {"_id": "start-brep", "stl": ["breps/start.stl"]},
            {"_id": "primary-brep", "stl": ["breps/primary.stl"]},
            {"_id": "second-brep", "stl": ["breps/second.stl"]},
        ]

    def build(self):
        return build_reference_manifest(
            request_ids=["request-1"],
            dataset_root=self.root,
            requests=self.requests,
            edits=self.edits,
            users=self.users,
            breps=self.breps,
            source_provenance={"db_name": "v2_db"},
        )

    def test_maps_original_benchmark_primary_and_other_human_conventions(self) -> None:
        manifest = self.build()
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["source"], "original_hackathon_mongita")
        self.assertEqual(len(manifest["cases"]), 1)
        case = manifest["cases"][0]
        self.assertEqual(case["start_stl"], "breps/start.stl")
        self.assertEqual(case["primary_human_stl"], "breps/primary.stl")
        self.assertEqual(case["second_human_stl"], "breps/second.stl")
        self.assertEqual(case["primary_human"]["user_id"], "primary-user")
        self.assertEqual(case["second_human"]["user_id"], "second-user")
        self.assertNotIn("model-edit", str(manifest))

    def test_requires_exactly_one_other_human_reference(self) -> None:
        self.edits = [edit for edit in self.edits if edit["_id"] != "second-edit"]
        with self.assertRaisesRegex(WorkbenchFailure, "reference_cardinality"):
            self.build()

    def test_rejects_reference_path_outside_dataset(self) -> None:
        self.breps[1]["stl"] = ["../primary.stl"]
        with self.assertRaisesRegex(WorkbenchFailure, "invalid_reference_path"):
            self.build()

    def test_manifest_writer_never_replaces_an_existing_file(self) -> None:
        output = self.root / "references.json"
        _write_create_only(output, {"version": 1})
        original = output.read_bytes()
        with self.assertRaisesRegex(WorkbenchFailure, "reference_manifest_exists"):
            _write_create_only(output, {"version": 2})
        self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()

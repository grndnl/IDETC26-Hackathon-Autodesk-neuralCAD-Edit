from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.export_hackathon_deliverables import export_deliverables
from src.cad_workbench.attempts import AttemptStore
from src.cad_workbench.finalizer import STANDARD_VIEWS


def write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class HackathonExportTests(unittest.TestCase):
    def _attempt(self, campaign: Path, request_id: str, state: str) -> Path:
        store = AttemptStore(campaign / "cases" / request_id, request_id=request_id)
        attempt = store.create(configuration_sha256="config")
        case = Path(attempt.case_root)
        write_json(
            case / "manifest.json",
            {"schema_version": 1, "task": {"task_id": request_id}},
        )
        write_json(
            case / "case_state.json",
            {"schema_version": 1, "task_id": request_id, "state": state},
        )
        store.finalize(
            attempt.attempt_id,
            state=state,
            stop_reason="finalized" if state == "SUCCEEDED" else "critic",
            estimated_cost_usd=1.0,
        )
        store.write_canonical()
        return case

    def test_exports_verified_success_and_records_failure_without_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            campaign = root / "campaign"
            success = self._attempt(campaign, "success", "SUCCEEDED")
            self._attempt(campaign, "failed", "FAILED")
            packet = success / "final/edit/brep_end/1.0"
            packet.mkdir(parents=True)
            sources = {"step": packet / "tmp.step", "stl": packet / "tmp.stl"}
            sources.update(
                {name: packet / f"tmp_{name}.png" for name in STANDARD_VIEWS}
            )
            for name, path in sources.items():
                path.write_bytes(f"{name}-bytes".encode())
            write_json(
                packet / "workbench.json",
                {
                    "task_id": "success",
                    "artifacts": {
                        "step": "tmp.step",
                        "stl": "tmp.stl",
                        "views": {
                            name: f"tmp_{name}.png" for name in STANDARD_VIEWS
                        },
                    },
                    "artifact_sha256": {
                        name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for name, path in sources.items()
                    },
                },
            )
            output = root / "deliverables"

            manifest = export_deliverables(
                campaign, output, ["success", "failed"]
            )

            self.assertTrue((output / "cad/success/result.step").is_file())
            self.assertTrue((output / "cad/success/result.stl").is_file())
            self.assertTrue(
                all(
                    (output / "qualitative/success" / f"{name}.png").is_file()
                    for name in STANDARD_VIEWS
                )
            )
            self.assertIsNone(manifest.cases[1]["artifacts"])
            self.assertFalse((output / "cad/failed").exists())
            self.assertEqual(
                export_deliverables(campaign, output, ["success", "failed"]),
                manifest,
            )
            (output / "cad/success/result.step").write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "different bytes"):
                export_deliverables(campaign, output, ["success", "failed"])


if __name__ == "__main__":
    unittest.main()

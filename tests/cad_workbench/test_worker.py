from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cadquery as cq

from src.cad_workbench.client import WorkbenchClient
from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec, WorkbenchFailure
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.inference_sandbox import build_inference_sandbox_policy
from src.cad_workbench.worker import PersistentWorker


VALID_EDIT = '''
def my_cad_function(args):
    start = cq.importers.importStep(args["input_file"])
    return start.translate((2, 0, 0))
'''


class PersistentWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        start = self.root / "box.step"
        cq.exporters.export(cq.Workplane("XY").box(10, 20, 30), str(start))
        task = TaskSpec("task-1", "Move the box.", "edit", "box", start)
        self.controller = WorkbenchController.start(
            task,
            self.root / "case",
            python_executable=Path(__import__("sys").executable),
        )
        self.service = WorkbenchService(self.controller, viewport_size=(128, 128))
        self.denied_root = self.root / "targets"
        self.denied_root.mkdir()
        self.denied_sentinel = self.denied_root / "human.step"
        self.denied_sentinel.write_text("target", encoding="utf-8")
        self.sandbox_policy = build_inference_sandbox_policy(
            self.controller.store.root,
            writable_roots=(self.controller.store.root / "intent",),
            denied_roots=(self.denied_root,),
        )
        self.worker = PersistentWorker(
            self.controller.store.root,
            self.service,
            sandbox_policy=self.sandbox_policy,
        ).start()
        self.client = self.worker.client()

    def tearDown(self) -> None:
        self.worker.shutdown()
        self.service.close()
        self.temp_dir.cleanup()

    def test_python_variables_persist_across_calls(self) -> None:
        created = self.client.exec("radius = 2.5")
        evaluated = self.client.eval("radius * 2")

        self.assertIsNone(created.exception)
        self.assertEqual(evaluated.value, 5.0)

    def test_worker_environment_does_not_expose_openai_api_key(self) -> None:
        self.worker.shutdown()
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-proj-worker-secret123"},
        ):
            self.worker = PersistentWorker(
                self.controller.store.root,
                self.service,
                sandbox_policy=self.sandbox_policy,
            ).start()

            result = self.worker.client().eval(
                "__import__('os').environ.get('OPENAI_API_KEY')"
            )

        self.assertIsNone(result.value)

    def test_worker_environment_does_not_expose_xauthority(self) -> None:
        self.worker.shutdown()
        with patch.dict(os.environ, {"XAUTHORITY": "/tmp/private-xauthority"}):
            self.worker = PersistentWorker(
                self.controller.store.root,
                self.service,
                sandbox_policy=self.sandbox_policy,
            ).start()

            result = self.worker.client().eval(
                "__import__('os').environ.get('XAUTHORITY')"
            )

        self.assertIsNone(result.value)

    def test_variables_assigned_before_exception_still_persist(self) -> None:
        failed = self.client.exec("kept = 7\nraise RuntimeError('boom')")

        self.assertIn("RuntimeError: boom", failed.exception)
        self.assertEqual(self.client.eval("kept").value, 7)

    def test_worker_cannot_read_target_sentinel(self) -> None:
        result = self.client.exec(
            f"open({str(self.denied_sentinel)!r}, encoding='utf-8').read()"
        )

        self.assertIn("PermissionError", result.exception)
        allowed = self.client.exec(
            "open(case.current.step_path, 'rb').read(16)"
        )
        self.assertIsNone(allowed.exception, allowed.exception)

    def test_worker_can_write_only_its_assigned_intent_workspace(self) -> None:
        allowed = self.client.exec("intent_path.write_text('{\"draft\": true}')")
        blocked_path = self.controller.store.root / "snapshots" / "blocked.txt"
        blocked = self.client.exec(
            f"open({str(blocked_path)!r}, 'w', encoding='utf-8').write('blocked')"
        )

        self.assertIsNone(allowed.exception, allowed.exception)
        self.assertIn("PermissionError", blocked.exception)
        self.assertFalse(blocked_path.exists())

    def test_workspace_trial_routes_to_parent_without_implicit_keep(self) -> None:
        self.client.exec(f"source = {VALID_EDIT!r}")

        result = self.client.exec(
            "trial = workspace.try_code(source, label='worker-candidate')"
        )

        self.assertIn("t-000000", result.created_references)
        self.assertEqual(self.client.eval("trial.status").value, "validated")
        self.assertEqual(self.controller.current.snapshot_id, "s-000000")

    def test_geometry_and_viewport_are_parent_owned_progressive_pulls(self) -> None:
        summary = self.client.eval("case.summary()")
        faces = self.client.eval("len(geom.entities('face'))")
        rendered = self.client.exec("render = view.standard('front')")

        self.assertIsNone(rendered.exception, rendered.exception)
        self.assertEqual(summary.value["face_count"], 6)
        self.assertEqual(faces.value, 6)
        self.assertIn("r-000000", rendered.created_references)
        self.assertTrue(self.client.eval("render.image_path.is_file()").value)

    def test_component_inventory_is_pull_based_registered_evidence(self) -> None:
        result = self.client.eval("geom.components()")

        self.assertIsNone(result.exception, result.exception)
        self.assertEqual(result.value["evidence_id"], "co-s-000000")
        self.assertEqual(result.value["candidate_snapshot_id"], "s-000000")
        self.assertEqual(result.value["components"][0]["kind"], "SOLID")
        self.assertIn("co-s-000000", result.created_references)

    def test_start_xcaf_inventory_is_pull_based_and_read_only(self) -> None:
        result = self.client.eval("geom.start_metadata()")

        self.assertIsNone(result.exception, result.exception)
        self.assertEqual(result.value["evidence_id"], "xcaf-start")
        self.assertEqual(result.value["source_role"], "STARTING_FILE_ONLY")
        self.assertIn("xcaf-start", result.created_references)

    def test_cell_value_serializes_dataclass_and_path_structurally(self) -> None:
        result = self.client.eval("view.standard('front')")

        self.assertIsNone(result.exception, result.exception)
        self.assertEqual(result.value["render_id"], "r-000000")
        self.assertTrue(result.value["image_path"].endswith("r-000000.png"))
        self.assertEqual(result.value["camera"]["width"], 128)

    def test_nonfinite_cell_value_is_json_safe(self) -> None:
        result = self.client.eval("float('nan')")

        self.assertEqual(result.value, "nan")

    def test_every_cell_is_logged_with_observable_result(self) -> None:
        self.client.exec("print('hello from worker')")

        events = [
            json.loads(line)
            for line in (self.controller.store.root / "events.jsonl")
            .read_text()
            .splitlines()
        ]
        cell = [event for event in events if event["kind"] == "workbench_cell"][-1]
        self.assertEqual(cell["command"], "exec")
        self.assertEqual(cell["stdout"], "hello from worker\n")
        self.assertIsNone(cell["exception"])

    def test_grounding_is_optional_and_problem_board_api_is_retired(self) -> None:
        grounding = self.client.exec(
            "clause = grounding.add("
            "instruction_span=(0, 8), operation_intent='translate', "
            "target_type='body', target_refs=('s-000000',), "
            "evidence_refs=('s-000000',), confidence=0.7)"
        )
        problem = self.client.eval("problem")

        self.assertIsNone(grounding.exception)
        self.assertIn("NameError", problem.exception)
        self.assertEqual(self.client.eval("clause.clause_id").value, "g-000000")
        self.assertEqual(self.controller.current.snapshot_id, "s-000000")

    def test_worker_can_propose_but_not_close_material_question(self) -> None:
        self.controller.questions.register_questions(
            "sc-test",
            [
                {
                    "dimension": "ORIENTATION",
                    "intent_strength": "STRONGLY_IMPLIED",
                    "statement": "Which axis is intended?",
                    "alternatives": [
                        {"description": "Y", "geometric_state": {"axis": [0, 1, 0]}},
                        {"description": "Z", "geometric_state": {"axis": [0, 0, 1]}},
                    ],
                }
            ],
        )

        result = self.client.exec(
            "proposal = questions.propose("
            "'q-000000', claim='Z has better visual support', "
            "selected_alternative_id='q-000000-b', "
            "rejected_alternative_ids=['q-000000-a'], "
            "evidence_ids=['s-000000'], source_id='request-text')"
        )

        self.assertIsNone(result.exception)
        self.assertEqual(self.client.eval("questions.open()[0]['status']").value, "OPEN")
        self.assertEqual(
            self.controller.questions.current_revision.revision_id, "qrev-000001"
        )

    def test_evidence_facade_registers_notes_and_candidate_comparisons(self) -> None:
        self.controller.questions.register_questions(
            "sc-test",
            [
                {
                    "dimension": "TARGET_ENTITY",
                    "intent_strength": "STRONGLY_IMPLIED",
                    "statement": "Which target is intended?",
                    "alternatives": [
                        {"description": "A", "geometric_state": "target A"},
                        {"description": "B", "geometric_state": "target B"},
                    ],
                }
            ],
        )

        invalid = self.client.exec(
            "evidence.note('unsupported', ['missing'], ['q-000000'])"
        )
        note = self.client.exec(
            "note = evidence.note('The atlas favors target B', "
            "['s-000000'], ['q-000000'], ['No source feature names'])"
        )
        comparison = self.client.exec(
            "comparison = evidence.compare('q-000000', "
            "['q-000000-a', 'q-000000-b'], ['s-000000'], "
            "'q-000000-b', 'Target B is more consistent with the request')"
        )

        self.assertIn("unknown_evidence", invalid.exception)
        self.assertIsNone(note.exception)
        self.assertIsNone(comparison.exception)
        self.assertEqual(self.client.eval("note['evidence_id']").value, "me-000000")
        self.assertEqual(
            self.client.eval("comparison['evidence_id']").value, "me-000001"
        )
        registered = self.service.read_evidence("me-000001")
        self.assertEqual(registered["candidate_snapshot_id"], "s-000000")
        self.assertEqual(registered["grade"], "MODEL_JUDGMENT")
        self.assertEqual(registered["preferred_candidate_id"], "q-000000-b")

    def test_evidence_facade_is_discoverable(self) -> None:
        result = self.client.eval(
            "(sorted(name for name in dir(evidence) if not name.startswith('_')), "
            "workspace.help()['signatures']['evidence'])"
        )

        self.assertEqual(result.value[0], ["compare", "note"])
        self.assertIn("evidence.note", result.value[1])

    def test_shutdown_stops_and_joins_worker(self) -> None:
        pid = self.worker.pid

        self.worker.shutdown()

        self.assertIsNotNone(pid)
        self.assertTrue(self.worker.stopped_and_joined)

    def test_orchestrated_worker_cannot_finish_from_python(self) -> None:
        self.worker.shutdown()
        self.service.close()
        self.service = WorkbenchService(
            self.controller,
            viewport_size=(128, 128),
            allow_worker_finish=False,
        )
        self.worker = PersistentWorker(
            self.controller.store.root,
            self.service,
            sandbox_policy=self.sandbox_policy,
        ).start()

        result = self.worker.client().exec("workspace.finish()")

        self.assertIn("finish_requires_api_tool", result.exception)
        self.assertFalse(any((self.controller.store.root / "final").iterdir()))

    def test_unresponsive_cell_times_out_and_worker_can_still_be_stopped(self) -> None:
        self.worker.shutdown()
        self.worker = PersistentWorker(
            self.controller.store.root,
            self.service,
            response_timeout_seconds=0.2,
            sandbox_policy=self.sandbox_policy,
        ).start()

        with self.assertRaises(WorkbenchFailure) as caught:
            self.worker.client().exec("while True:\n    pass")
        self.assertEqual(caught.exception.code, "worker_timeout")

        self.worker.shutdown()
        self.assertTrue(self.worker.stopped_and_joined)

    def test_component_inventory_gets_a_deadline_inside_the_worker_deadline(self) -> None:
        self.worker.shutdown()
        self.worker = PersistentWorker(
            self.controller.store.root,
            self.service,
            response_timeout_seconds=2.0,
            sandbox_policy=self.sandbox_policy,
        ).start()

        with patch.object(
            self.service,
            "component_evidence",
            side_effect=WorkbenchFailure(
                "component_inventory_timeout", "synthetic bounded operation"
            ),
        ) as component_evidence:
            result = self.worker.client().exec("geom.components()")

        self.assertIn("component_inventory_timeout", result.exception)
        timeout = component_evidence.call_args.kwargs["operation_timeout_seconds"]
        self.assertGreater(timeout, 0)
        self.assertLess(timeout, self.worker.response_timeout_seconds)
        self.assertEqual(self.worker.client().eval("40 + 2").value, 42)


if __name__ == "__main__":
    unittest.main()

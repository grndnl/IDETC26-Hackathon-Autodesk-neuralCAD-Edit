from __future__ import annotations

import importlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.inference_sandbox import build_inference_sandbox_policy


class PersistentAnalysisWorkerTests(unittest.TestCase):
    def _module(self):
        spec = importlib.util.find_spec("src.cad_workbench.analysis_worker")
        self.assertIsNotNone(spec, "persistent analysis-worker module must exist")
        return importlib.import_module("src.cad_workbench.analysis_worker")

    def _steps(self, root: Path) -> tuple[Path, Path]:
        case = root / "case"
        case.mkdir()
        start = case / "start.step"
        candidate = case / "candidate.step"
        cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(start))
        cq.exporters.export(cq.Workplane("XY").box(3, 3, 4), str(candidate))
        return start, candidate

    def test_role_bound_models_and_state_are_isolated_between_workers(self) -> None:
        module = self._module()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            start, candidate = self._steps(root)
            decision = module.PersistentAnalysisWorker(
                role="decision_critic",
                model_paths={"START": start},
                start_context={"request_text": "Inspect."},
            ).start()
            self.addCleanup(decision.shutdown)
            candidate_critic = module.PersistentAnalysisWorker(
                role="candidate_critic",
                model_paths={"START": start, "CANDIDATE": candidate},
                start_context={"request_text": "Inspect."},
            ).start()
            self.addCleanup(candidate_critic.shutdown)

            decision.client().exec("marker = 17")

            self.assertEqual(decision.client().eval("marker").value, 17)
            self.assertFalse(decision.client().eval("'candidate' in globals()").value)
            self.assertTrue(candidate_critic.client().eval("'candidate' in globals()").value)
            self.assertFalse(
                candidate_critic.client().eval("'marker' in globals()").value
            )
            self.assertEqual(
                candidate_critic.client().eval("start_context['request_text']").value,
                "Inspect.",
            )
            self.assertNotEqual(decision.kernel_id, candidate_critic.kernel_id)

    def test_worker_has_no_mutation_api_and_read_only_policy_denies_writes(self) -> None:
        module = self._module()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            start, _ = self._steps(root)
            policy = build_inference_sandbox_policy(
                root / "case",
                writable_roots=(),
                denied_roots=(),
            )
            worker = module.PersistentAnalysisWorker(
                role="decision_critic",
                model_paths={"START": start},
                start_context={"request_text": "Inspect."},
                sandbox_policy=policy,
            ).start()
            self.addCleanup(worker.shutdown)

            self.assertFalse(worker.client().eval("'workspace' in globals()").value)
            result = worker.client().exec(
                "from pathlib import Path\n"
                f"Path({str(root / 'case' / 'forbidden.txt')!r}).write_text('no')"
            )

            self.assertIn("PermissionError", result.exception)
            self.assertFalse((root / "case" / "forbidden.txt").exists())

    def test_read_only_sandbox_allows_occ_boolean_worker_threads(self) -> None:
        module = self._module()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            start, candidate = self._steps(root)
            policy = build_inference_sandbox_policy(
                root / "case",
                writable_roots=(),
                denied_roots=(),
            )
            worker = module.PersistentAnalysisWorker(
                role="candidate_critic",
                model_paths={"START": start, "CANDIDATE": candidate},
                start_context={"request_text": "Compare."},
                response_timeout_seconds=5.0,
                sandbox_policy=policy,
            ).start()
            self.addCleanup(worker.shutdown)

            result = worker.client().eval(
                "candidate.val().cut(start.val()).Volume()"
            )

            self.assertAlmostEqual(result.value, 12.0, places=6)


if __name__ == "__main__":
    unittest.main()

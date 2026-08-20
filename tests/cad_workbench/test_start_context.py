from __future__ import annotations

import importlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

import cadquery as cq

from src.cad_workbench.context import WorkbenchService
from src.cad_workbench.contracts import TaskSpec
from src.cad_workbench.controller import WorkbenchController
from src.cad_workbench.worker import PersistentWorker


_STEP = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('fixture'),'2;1');
FILE_NAME('fixture.step','2026-08-17T00:00:00Z',(''),(''),'writer','origin','');
FILE_SCHEMA (('AUTOMOTIVE_DESIGN { 1 0 10303 214 3 1 1 }'));
ENDSEC;
DATA;
#1=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));
#2=(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.));
#3=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#4=(MASS_UNIT() NAMED_UNIT(*) SI_UNIT(.KILO.,.GRAM.));
#5=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.01),#1,'DISTANCE_ACCURACY_VALUE','fixture');
#6=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#5)) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1,#2,#3)) REPRESENTATION_CONTEXT('','3D'));
#7=PRODUCT('part-1','Bracket',$,());
#8=DESCRIPTIVE_REPRESENTATION_ITEM('Steel','Steel');
#9=REPRESENTATION('material name',(#8),#6);
#10=COLOUR_RGB('Steel - Satin',0.25,0.5,0.75);
#11=PRESENTATION_LAYER_ASSIGNMENT('machined','Machined faces',());
#12=MEASURE_REPRESENTATION_ITEM('density measure',POSITIVE_RATIO_MEASURE(7850.),#13);
ENDSEC;
END-ISO-10303-21;
"""


class SharedStartContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module_spec = importlib.util.find_spec("src.cad_workbench.start_context")

    def _module(self):
        self.assertIsNotNone(
            self.module_spec,
            "shared start-context module must exist",
        )
        return importlib.import_module("src.cad_workbench.start_context")

    def test_loaded_kernel_units_and_source_metadata_are_separate(self) -> None:
        module = self._module()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step = root / "fixture.step"
            step.write_text(_STEP, encoding="utf-8")
            task = TaskSpec(
                "task-1",
                "Add 0.2 mm chamfer to the hole edges.",
                "edit",
                "fixture.step",
                step,
            )

            context = module.inspect_shared_start_context(task, step)
            agent = context.to_agent_data()

        self.assertEqual(agent["request_text"], task.request_text)
        self.assertEqual(agent["starting_file"]["format"], "STEP")
        self.assertEqual(
            agent["starting_file"]["schema"],
            ["AUTOMOTIVE_DESIGN { 1 0 10303 214 3 1 1 }"],
        )
        self.assertNotIn("units", agent)
        self.assertEqual(
            agent["runtime_conventions"],
            {
                "geometry_backend": "CadQuery/OCC",
                "kernel_length_unit": "millimetre",
            },
        )
        source = agent["source_metadata"]
        self.assertEqual(
            source["geometric_uncertainty"],
            {
                "value": 0.01,
                "unit": "millimetre",
                "meaning": "source export tolerance",
            },
        )
        self.assertEqual(source["materials"], [{"name": "Steel"}])
        self.assertEqual(
            source["dimensionless_properties"],
            [{"name": "density measure", "value": 7850.0}],
        )
        self.assertEqual(source["products"], [{"id": "part-1", "name": "Bracket"}])
        self.assertEqual(
            source["colors"],
            [{"name": "Steel - Satin", "rgb": [0.25, 0.5, 0.75]}],
        )
        self.assertEqual(
            source["layers"],
            [{"description": "Machined faces", "name": "machined"}],
        )

    def test_source_centimetres_do_not_rescale_loaded_kernel_actions(self) -> None:
        module = self._module()
        step_text = _STEP.replace(
            "SI_UNIT(.MILLI.,.METRE.)", "SI_UNIT(.CENTI.,.METRE.)"
        )
        with tempfile.TemporaryDirectory() as raw:
            step = Path(raw) / "centimetres.step"
            step.write_text(step_text, encoding="utf-8")
            task = TaskSpec("task-cm", "Translate 2 mm.", "edit", step.name, step)

            context = module.inspect_shared_start_context(task, step)

        self.assertEqual(context.units.length_name, "centimetre")
        self.assertEqual(context.units.millimeters_per_model_unit, 10.0)
        self.assertEqual(context.units.model_units_for_mm(2.0), 2.0)
        self.assertEqual(
            context.to_agent_data()["source_metadata"]["geometric_uncertainty"],
            {
                "value": 0.1,
                "unit": "millimetre",
                "meaning": "source export tolerance",
            },
        )

    def test_conversion_based_inches_are_normalized_for_source_metadata_only(self) -> None:
        module = self._module()
        step_text = _STEP.replace(
            "#1=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));",
            "#1=(CONVERSION_BASED_UNIT('inch',#14) LENGTH_UNIT() NAMED_UNIT(#13));\n"
            "#13=DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n"
            "#14=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#15);\n"
            "#15=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));",
        )
        with tempfile.TemporaryDirectory() as raw:
            step = Path(raw) / "inches.step"
            step.write_text(step_text, encoding="utf-8")
            task = TaskSpec("task-in", "Translate 2 mm.", "edit", step.name, step)

            context = module.inspect_shared_start_context(task, step)

        self.assertEqual(context.units.length_name, "inch")
        self.assertEqual(context.units.millimeters_per_model_unit, 25.4)
        self.assertEqual(context.units.model_units_for_mm(2.0), 2.0)
        self.assertEqual(
            context.to_agent_data()["source_metadata"]["geometric_uncertainty"][
                "value"
            ],
            0.254,
        )

    def test_hashes_and_sizes_remain_internal_provenance(self) -> None:
        module = self._module()
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            step = root / "fixture.step"
            step.write_text(_STEP, encoding="utf-8")
            task = TaskSpec("task-1", "Inspect.", "edit", "fixture.step", step)

            context = module.inspect_shared_start_context(task, step)
            agent = context.to_agent_data()

        self.assertGreater(context.size_bytes, 0)
        self.assertEqual(len(context.content_sha256), 64)
        serialized = repr(agent)
        self.assertNotIn("sha256", serialized)
        self.assertNotIn("size_bytes", serialized)

    def test_service_and_solver_kernel_share_the_immutable_start_context(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "box.step"
            cq.exporters.export(cq.Workplane("XY").box(2, 3, 4), str(source))
            task = TaskSpec(
                "task-1",
                "Add a 0.2 mm chamfer.",
                "edit",
                "box.step",
                source,
            )
            controller = WorkbenchController.start(
                task,
                root / "case",
                python_executable=Path(__import__("sys").executable),
            )
            service = WorkbenchService(controller, run_mode="strict")
            self.addCleanup(service.close)

            self.assertTrue(
                hasattr(service, "shared_start_context"),
                "workbench service must own the shared start context",
            )
            context = service.shared_start_context()
            worker = PersistentWorker(controller.store.root, service).start()
            self.addCleanup(worker.shutdown)

            kernel_context = worker.client().eval("start_context").value
            self.assertEqual(kernel_context, context.to_agent_data())
            self.assertEqual(
                context.start_step,
                controller.snapshots[0].step_path,
            )
            self.assertEqual(kernel_context["request_text"], task.request_text)


if __name__ == "__main__":
    unittest.main()

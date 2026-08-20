"""Demo: FeatureProbeAgent decides whether to smoke-test one reconstruct.

Builds two in-memory STEPs (fused boss vs detached boss vs bare box) and prints
the agent's plan. No live LLM.

  PYTHONPATH=src python scripts/demo_feature_probe.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _export(shape, path: Path) -> None:
    import cadquery as cq

    cq.exporters.export(shape, str(path))


def _fused_boss(path: Path) -> None:
    import cadquery as cq

    beam = cq.Workplane("XY").box(40, 8, 6)
    boss = cq.Workplane("XY").circle(3).extrude(10).translate((12, 0, 3))
    fused = beam.union(boss)
    _export(fused, path)


def _detached_boss(path: Path) -> None:
    import cadquery as cq

    beam = cq.Workplane("XY").box(40, 8, 6).val()
    boss = cq.Workplane("XY").circle(3).extrude(10).translate((12, 0, 8)).val()
    _export(cq.Compound.makeCompound([beam, boss]), path)


def _bare_box(path: Path) -> None:
    import cadquery as cq

    _export(cq.Workplane("XY").box(20, 10, 4), path)


def main() -> int:
    try:
        import cadquery as cq  # noqa: F401
    except ImportError:
        print("SKIP: cadquery not installed")
        return 0

    from harness.agents.feature_probe import FeatureProbeAgent

    agent = FeatureProbeAgent()
    tmp = Path(tempfile.mkdtemp(prefix="feature_probe_"))
    cases = [
        ("fused_boss", _fused_boss, "measure_and_instance", True),
        ("detached_boss", _detached_boss, "copy_solid", False),
        ("bare_box", _bare_box, "synthesize", False),
    ]
    failed = 0
    for name, builder, want_action, want_smoke in cases:
        step = tmp / f"{name}.step"
        builder(step)
        report = agent.run(step, smoke_out=tmp / f"{name}_smoke.step")
        plan = report["plan"]
        smoke = report.get("smoke")
        ran = smoke is not None and not smoke.get("skipped")
        ok_plan = plan.get("action") == want_action and bool(plan.get("run_smoke")) == want_smoke
        ok_smoke = True
        if want_smoke:
            ok_smoke = bool(smoke and smoke.get("ok"))
        else:
            ok_smoke = not ran
        status = "PASS" if ok_plan and ok_smoke and report.get("ok") else "FAIL"
        if status == "FAIL":
            failed += 1
        print(
            f"{status} {name}: action={plan.get('action')} "
            f"run_smoke={plan.get('run_smoke')} "
            f"inspect_solids={report['inspect'].get('n_solids')} "
            f"cyl={report['inspect'].get('n_cyl_faces')} "
            f"smoke_ok={None if smoke is None else smoke.get('ok')}"
        )
        print(f"       reason: {plan.get('reason')}")
        if status == "FAIL":
            print(f"       report: {report}")
    print(f"tmp={tmp}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

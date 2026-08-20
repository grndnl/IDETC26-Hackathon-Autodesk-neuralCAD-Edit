#!/usr/bin/env python3
"""Verify the Public-48 loader, reference fixtures, and score aggregation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from experiments.public48.cases import Case, load_cases
from experiments.public48.reference_baselines import reference_from_cache
from experiments.public48.score import score_run

EXPECTED = {
    "no_edit_source": {
        "chamfer": 0.9709,
        "vol_f1": 0.8994,
        "diff_f1": 0.0625,
        "n_produced": 48,
    },
    "gpt-5.2_cadquery-script": {
        "chamfer": 0.9677,
        "vol_f1": 0.8500,
        "diff_f1": 0.1836,
        "n_produced": 48,
    },
    "gemini-3-pro_cadquery-script": {
        "chamfer": 0.5104,
        "vol_f1": 0.4342,
        "diff_f1": 0.0906,
        "n_produced": 29,
    },
    "claude-sonnet-4.5_cadquery-script": {
        "chamfer": 0.3097,
        "vol_f1": 0.2030,
        "diff_f1": 0.0471,
        "n_produced": 16,
    },
}


def main() -> None:
    cases = load_cases()
    assert len(cases) == 48
    assert len({case.request_id for case in cases}) == 48

    reference = reference_from_cache()
    assert reference["ground_truth_opened"] is True
    assert reference["purpose"] == "post_hoc_scoring_only"
    for condition, expected in EXPECTED.items():
        actual = reference["means"][condition]
        assert int(actual["n_produced"]) == expected["n_produced"]
        for metric in ("chamfer", "vol_f1", "diff_f1"):
            assert round(float(actual[metric]), 4) == expected[metric], (
                condition,
                metric,
                actual[metric],
            )

    synthetic = _verify_synthetic_aggregation()
    print(
        json.dumps(
            {
                "case_count": len(cases),
                "reference_means_4dp": EXPECTED,
                "synthetic_two_case_means": synthetic,
            },
            indent=2,
            sort_keys=True,
        )
    )


def _verify_synthetic_aggregation() -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="public48-score-") as temporary:
        root = Path(temporary)
        run_dir = root / "run"
        out_dir = root / "scores"
        _write_json(run_dir / "summary.json", {"condition": "synthetic"})
        case_one, case_two = _synthetic_cases(root)
        case_root = run_dir / "cases" / "01-synthetic-one"
        candidate = case_root / "candidate.step"
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.touch()
        _write_json(
            case_root / "case_summary.json",
            {
                "condition": "synthetic",
                "request_id": case_one.request_id,
                "candidate_step": str(candidate),
            },
        )

        def fake_scorer(
            case: Case, summary: dict[str, Any], summary_path: Path
        ) -> dict[str, Any]:
            assert case == case_one
            assert summary["request_id"] == case_one.request_id
            assert summary_path.is_file()
            return {
                "produced": True,
                "candidate_step": str(candidate),
                "candidate_stl": None,
                "chamfer": 0.8,
                "vol_f1": 0.6,
                "diff_f1": 0.4,
                "errors": {},
            }

        payload = score_run(
            run_dir,
            out_dir,
            cases=(case_one, case_two),
            scorer=fake_scorer,
        )
        assert payload["n_produced"] == 1
        assert payload["case_count"] == 2
        assert payload["means"] == {
            "chamfer": 0.4,
            "vol_f1": 0.3,
            "diff_f1": 0.2,
        }
        written = json.loads((out_dir / "scores.json").read_text(encoding="utf-8"))
        assert written["means"] == payload["means"]
        assert written["rows"][1]["produced"] is False
        return payload["means"]


def _synthetic_cases(root: Path) -> tuple[Case, Case]:
    common = {
        "batch": "A",
        "difficulty": "easy",
        "instruction": "Synthetic instruction",
        "source_step": root / "source.step",
        "source_stl_rel": "source.stl",
        "gt_step": root / "gt.step",
        "gt_stl_rel": "gt.stl",
    }
    return (
        Case(request_id="synthetic-one", index=1, title="One", **common),
        Case(request_id="synthetic-two", index=2, title="Two", **common),
    )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Parent-owned physical-unit plans and immutable typed-operation receipts."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

from .actions import action_source
from .contracts import SelectionHandle, TrialRecord, WorkbenchFailure
from .start_context import UnitContext


@dataclass(frozen=True, slots=True)
class PhysicalActionPlan:
    action_name: str
    base_snapshot_id: str
    source: str
    requested_physical_parameters: Mapping[str, object]
    kernel_parameters: Mapping[str, object]
    target_handles: tuple[Mapping[str, object], ...]
    unit_context: Mapping[str, object]


def prepare_physical_action(
    name: str,
    parameters: Mapping[str, object],
    *,
    snapshot_id: str,
    unit_context: UnitContext,
) -> PhysicalActionPlan:
    if name == "noop_probe":
        if parameters:
            raise WorkbenchFailure("invalid_action", "noop_probe accepts no parameters")
        source = action_source(name, {}, snapshot_id=snapshot_id)
        return PhysicalActionPlan(
            name, snapshot_id, source, {}, {}, (), unit_context.to_agent_data()
        )
    if name == "translate":
        if set(parameters) != {"vector_mm"}:
            raise WorkbenchFailure(
                "invalid_action", "physical translate requires exactly vector_mm"
            )
        vector = parameters["vector_mm"]
        if (
            not isinstance(vector, (tuple, list))
            or len(vector) != 3
            or not all(_finite_number(value) for value in vector)
        ):
            raise WorkbenchFailure(
                "invalid_action", "vector_mm must contain three finite numbers"
            )
        requested = tuple(float(value) for value in vector)
        kernel = tuple(unit_context.model_units_for_mm(value) for value in requested)
        source = action_source(
            name, {"vector": kernel}, snapshot_id=snapshot_id
        )
        return PhysicalActionPlan(
            name,
            snapshot_id,
            source,
            {"vector_mm": list(requested)},
            {"vector": list(kernel)},
            (),
            unit_context.to_agent_data(),
        )
    if name == "chamfer":
        if set(parameters) != {"edges", "distance_mm"}:
            raise WorkbenchFailure(
                "invalid_action",
                "physical chamfer requires exactly edges and distance_mm",
            )
        edges = parameters["edges"]
        distance = parameters["distance_mm"]
        if (
            not isinstance(edges, (tuple, list))
            or not edges
            or not all(isinstance(edge, SelectionHandle) for edge in edges)
        ):
            raise WorkbenchFailure(
                "invalid_action", "chamfer edges must be SelectionHandle objects"
            )
        if not _finite_number(distance) or float(distance) <= 0:
            raise WorkbenchFailure(
                "invalid_action", "distance_mm must be positive and finite"
            )
        requested_distance = float(distance)
        kernel_distance = unit_context.model_units_for_mm(requested_distance)
        source = action_source(
            name,
            {"edges": edges, "distance": kernel_distance},
            snapshot_id=snapshot_id,
        )
        return PhysicalActionPlan(
            name,
            snapshot_id,
            source,
            {"distance_mm": requested_distance},
            {"distance": kernel_distance},
            tuple(asdict(edge) for edge in edges),
            unit_context.to_agent_data(),
        )
    raise WorkbenchFailure(
        "unknown_action", "typed physical action is not registered", details={"action": name}
    )


class OperationReceiptStore:
    def __init__(self, case_root: Path) -> None:
        self.root = Path(case_root).resolve()
        self._records: dict[str, tuple[dict[str, object], Path, str]] = {}
        self._trial_receipts: dict[str, str] = {}
        self._trial_bindings: dict[str, str] = {}
        self._candidate_receipts: dict[str, str] = {}
        self._load_existing()

    def record_trial(
        self, plan: PhysicalActionPlan, trial: TrialRecord
    ) -> dict[str, object]:
        receipt_id = f"or-{trial.trial_id}"
        artifact = {
            "receipt_id": receipt_id,
            "authority": "typed-operation-receipt-v1",
            "phase": "TRIAL",
            "task_id": trial.task_id,
            "base_snapshot_id": plan.base_snapshot_id,
            "trial_id": trial.trial_id,
            "trial_status": trial.status,
            "action_name": plan.action_name,
            "requested_physical_parameters": dict(
                plan.requested_physical_parameters
            ),
            "kernel_parameters": dict(plan.kernel_parameters),
            "target_handles": [dict(item) for item in plan.target_handles],
            "unit_context": dict(plan.unit_context),
        }
        path = self.root / "trials" / trial.trial_id / "operation_receipt.json"
        self._register(receipt_id, artifact, path)
        self._trial_receipts[trial.trial_id] = receipt_id
        return json.loads(json.dumps(artifact))

    def bind_trial_context(
        self,
        trial_id: str,
        request_facts_sha256: str,
        candidate_sha256: str,
    ) -> dict[str, object] | None:
        """Bind a typed-operation receipt to immutable semantic and STEP inputs."""
        trial_receipt_id = self._trial_receipts.get(trial_id)
        if trial_receipt_id is None:
            return None
        _require_sha256("request_facts_sha256", request_facts_sha256)
        _require_sha256("candidate_sha256", candidate_sha256)
        trial_receipt = self.read(trial_receipt_id)
        receipt_file_sha256 = self._records[trial_receipt_id][2]
        binding_id = f"orb-{trial_id}"
        artifact = {
            "binding_id": binding_id,
            "authority": "typed-operation-trial-binding-v1",
            "phase": "TRIAL",
            "trial_id": trial_id,
            "trial_receipt_id": trial_receipt_id,
            "trial_receipt_sha256": receipt_file_sha256,
            "request_facts_sha256": request_facts_sha256,
            "candidate_sha256": candidate_sha256,
            "unit_context": dict(trial_receipt["unit_context"]),
        }
        path = self.root / "trials" / trial_id / "operation_receipt_binding.json"
        self._register(binding_id, artifact, path)
        self._trial_bindings[trial_id] = binding_id
        return json.loads(json.dumps(artifact))

    def ensure_trial_context_binding(
        self,
        trial_id: str,
        request_facts_sha256: str,
        candidate_sha256: str,
    ) -> dict[str, object] | None:
        """Return the exact existing binding or create it once."""

        existing = self.binding_for_trial(trial_id)
        if existing is None:
            return self.bind_trial_context(
                trial_id, request_facts_sha256, candidate_sha256
            )
        self.verify_trial_binding(
            existing,
            trial_id=trial_id,
            request_facts_sha256=request_facts_sha256,
            candidate_sha256=candidate_sha256,
            unit_context=existing["unit_context"],
        )
        return existing

    def verify_trial_binding(
        self,
        binding: Mapping[str, object] | None,
        *,
        trial_id: str,
        request_facts_sha256: str,
        candidate_sha256: str,
        unit_context: Mapping[str, object],
    ) -> str:
        """Verify an exact trial binding and its underlying typed receipt."""
        if binding is None:
            return "NOT_APPLICABLE"
        expected = {
            "binding_id",
            "authority",
            "phase",
            "trial_id",
            "trial_receipt_id",
            "trial_receipt_sha256",
            "request_facts_sha256",
            "candidate_sha256",
            "unit_context",
        }
        if set(binding) != expected:
            self._binding_failure("binding fields are invalid")
        if (
            binding.get("authority") != "typed-operation-trial-binding-v1"
            or binding.get("phase") != "TRIAL"
            or binding.get("trial_id") != trial_id
            or binding.get("request_facts_sha256") != request_facts_sha256
            or binding.get("candidate_sha256") != candidate_sha256
            or binding.get("unit_context") != dict(unit_context)
        ):
            self._binding_failure("binding inputs do not match the exact trial")
        binding_id = binding.get("binding_id")
        trial_receipt_id = binding.get("trial_receipt_id")
        if not isinstance(binding_id, str) or not isinstance(trial_receipt_id, str):
            self._binding_failure("binding identifiers are invalid")
        registered_binding = self._records.get(binding_id)
        if registered_binding is None:
            self._binding_failure("binding is not registered")
        if registered_binding[0] != dict(binding):
            self._binding_failure("binding content differs from the durable artifact")
        try:
            self.read(binding_id)
            trial_receipt = self.read(trial_receipt_id)
        except WorkbenchFailure as error:
            self._binding_failure("bound receipt evidence failed integrity", error)
        if binding.get("trial_receipt_sha256") != self._records[trial_receipt_id][2]:
            self._binding_failure("bound receipt digest does not match")
        if physical_conversion_status(trial_receipt, unit_context) != "CONSISTENT":
            self._binding_failure("typed receipt conversion is not applicable")
        return "CONSISTENT"

    def binding_for_trial(self, trial_id: str) -> dict[str, object] | None:
        binding_id = self._trial_bindings.get(trial_id)
        return None if binding_id is None else self.read(binding_id)

    def bind_candidate(
        self,
        trial_id: str,
        candidate_snapshot_id: str,
        *,
        trial_binding_id: str | None = None,
    ) -> dict[str, object] | None:
        trial_receipt_id = self._trial_receipts.get(trial_id)
        if trial_receipt_id is None:
            return None
        trial_receipt = self.read(trial_receipt_id)
        trial_digest = self._records[trial_receipt_id][2]
        receipt_id = f"or-{candidate_snapshot_id}"
        artifact = {
            **{
                key: value
                for key, value in trial_receipt.items()
                if key not in {"receipt_id", "phase"}
            },
            "receipt_id": receipt_id,
            "phase": "CANDIDATE",
            "candidate_snapshot_id": candidate_snapshot_id,
            "trial_receipt_id": trial_receipt_id,
            "trial_receipt_sha256": trial_digest,
        }
        if trial_binding_id is not None:
            registered_binding = self._records.get(trial_binding_id)
            if (
                registered_binding is None
                or registered_binding[0].get("trial_id") != trial_id
            ):
                raise WorkbenchFailure(
                    "operation_receipt_integrity_error",
                    "candidate receipt cites an unknown trial binding",
                )
            self.read(trial_binding_id)
            artifact["trial_binding_id"] = trial_binding_id
            artifact["trial_binding_sha256"] = registered_binding[2]
        path = (
            self.root
            / "snapshots"
            / candidate_snapshot_id
            / "operation_receipt.json"
        )
        self._register(receipt_id, artifact, path)
        self._candidate_receipts[candidate_snapshot_id] = receipt_id
        return json.loads(json.dumps(artifact))

    @staticmethod
    def _binding_failure(
        detail: str, cause: BaseException | None = None
    ) -> None:
        failure = WorkbenchFailure(
            "operation_receipt_integrity_error",
            f"trial operation receipt binding is invalid: {detail}",
        )
        if cause is None:
            raise failure
        raise failure from cause

    def for_candidate(self, snapshot_id: str) -> dict[str, object] | None:
        receipt_id = self._candidate_receipts.get(snapshot_id)
        return None if receipt_id is None else self.read(receipt_id)

    def read(self, receipt_id: str) -> dict[str, object]:
        registered = self._records.get(receipt_id)
        if registered is None:
            raise WorkbenchFailure(
                "unknown_evidence",
                "operation receipt is not registered in this task",
                details={"evidence_id": receipt_id},
            )
        artifact, path, expected = registered
        try:
            payload = path.read_bytes()
        except OSError as error:
            raise WorkbenchFailure(
                "evidence_integrity_error", "operation receipt is missing"
            ) from error
        if hashlib.sha256(payload).hexdigest() != expected:
            raise WorkbenchFailure(
                "evidence_integrity_error", "operation receipt changed after creation"
            )
        return json.loads(json.dumps(artifact))

    def _register(
        self, receipt_id: str, artifact: dict[str, object], path: Path
    ) -> None:
        digest_path = path.with_suffix(path.suffix + ".sha256")
        if receipt_id in self._records or path.exists() or digest_path.exists():
            raise WorkbenchFailure(
                "artifact_exists", "operation receipt already exists"
            )
        payload = (
            json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            __import__("os").fsync(stream.fileno())
        digest = hashlib.sha256(payload).hexdigest()
        with digest_path.open("x", encoding="ascii") as stream:
            stream.write(digest + "\n")
            stream.flush()
            __import__("os").fsync(stream.fileno())
        self._records[receipt_id] = (
            json.loads(json.dumps(artifact)),
            path.resolve(),
            digest,
        )

    def _load_existing(self) -> None:
        paths = [
            *sorted(self.root.glob("trials/*/operation_receipt.json")),
            *sorted(self.root.glob("trials/*/operation_receipt_binding.json")),
            *sorted(self.root.glob("snapshots/*/operation_receipt.json")),
        ]
        for path in paths:
            digest_path = path.with_suffix(path.suffix + ".sha256")
            try:
                payload = path.read_bytes()
                expected = digest_path.read_text(encoding="ascii").strip()
            except OSError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "operation receipt changed after creation",
                ) from error
            actual = hashlib.sha256(payload).hexdigest()
            if expected != actual:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "operation receipt changed after creation",
                )
            try:
                artifact = json.loads(payload)
            except json.JSONDecodeError as error:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "operation receipt changed after creation",
                ) from error
            if not isinstance(artifact, dict):
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "operation receipt changed after creation",
                )
            receipt_id = artifact.get("binding_id") or artifact.get("receipt_id")
            if not isinstance(receipt_id, str) or receipt_id in self._records:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "operation receipt identity is invalid or duplicated",
                )
            self._records[receipt_id] = (artifact, path.resolve(), expected)
            phase = artifact.get("phase")
            trial_id = artifact.get("trial_id")
            if receipt_id.startswith("orb-") and isinstance(trial_id, str):
                self._trial_bindings[trial_id] = receipt_id
            elif phase == "TRIAL" and isinstance(trial_id, str):
                self._trial_receipts[trial_id] = receipt_id
            elif phase == "CANDIDATE":
                snapshot_id = artifact.get("candidate_snapshot_id")
                if isinstance(snapshot_id, str):
                    self._candidate_receipts[snapshot_id] = receipt_id


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def physical_conversion_status(
    receipt: Mapping[str, object] | None,
    unit_context: Mapping[str, object],
) -> str:
    """Return the deterministic unit-conversion status for a typed receipt."""
    if receipt is None or receipt.get("action_name") == "noop_probe":
        return "NOT_APPLICABLE"
    expected_runtime = {
        "geometry_backend": "CadQuery/OCC",
        "kernel_length_unit": "millimetre",
    }
    if dict(unit_context) != expected_runtime or receipt.get("unit_context") != expected_runtime:
        return "INCONSISTENT"
    requested = receipt.get("requested_physical_parameters")
    kernel = receipt.get("kernel_parameters")
    if not isinstance(requested, Mapping) or not isinstance(kernel, Mapping):
        return "INCONSISTENT"
    if set(requested) == {"distance_mm"} and set(kernel) == {"distance"}:
        return (
            "CONSISTENT"
            if _same_finite_number(kernel["distance"], requested["distance_mm"])
            else "INCONSISTENT"
        )
    if set(requested) == {"vector_mm"} and set(kernel) == {"vector"}:
        requested_vector = requested["vector_mm"]
        kernel_vector = kernel["vector"]
        if (
            not isinstance(requested_vector, list)
            or not isinstance(kernel_vector, list)
            or len(requested_vector) != 3
            or len(kernel_vector) != 3
        ):
            return "INCONSISTENT"
        return (
            "CONSISTENT"
            if all(
                _same_finite_number(converted, physical)
                for physical, converted in zip(
                    requested_vector, kernel_vector, strict=True
                )
            )
            else "INCONSISTENT"
        )
    return "INCONSISTENT"


def _same_finite_number(left: object, right: object) -> bool:
    return _finite_number(left) and _finite_number(right) and math.isclose(
        float(left), float(right), rel_tol=1e-12, abs_tol=1e-12
    )


def _require_sha256(name: str, value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise WorkbenchFailure(
            "operation_receipt_integrity_error",
            f"{name} must be a lowercase SHA-256 digest",
        )
    return value

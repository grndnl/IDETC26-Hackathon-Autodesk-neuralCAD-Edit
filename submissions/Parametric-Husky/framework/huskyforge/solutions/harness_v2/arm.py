"""One experiment arm as declarative data, not a combination of CLI flags.

E39 was launched ``--candidates 3 --max-attempts 2`` against a champion that ran
``--max-attempts 3``.  Twenty-one percent of the champion's successful edits were
produced only on attempt 3, so that entire class of win was structurally
unreachable for the challenger.  The confound was found by hand, after the
verdict had been written down (critical-issues register A1).

Nothing in the runner made that discoverable, because an arm was whatever
combination of flags a shell command happened to carry.  This module makes an
arm a *value*: a named file resolved against a canonical default set, hashed,
recorded in the run output, and mechanically diffable against another arm.  A
paired comparison can then refuse to report a delta when more than one parameter
moved, which is the proposal's one-factor-at-a-time rule (§5.5) enforced instead
of remembered.

The design is borrowed from DeepSeek Harness, whose running configuration is an
ordered set of patchable rows that ``dsh --dump-config`` prints in full before
anything executes: two deployments differ by a diff you can read, never by a
code path you have to reconstruct.

Vocabulary
----------
arm
    One named, fully-resolved parameter set for a pipeline run.
factor
    One key in that set.  A controlled comparison moves exactly one.

Known limitations
-----------------
- The single-factor rule is enforced where arms are *recorded*. Runs that
  predate arm recording report ``status: unrecorded`` and are not checked;
  their arms were reconstructed by hand from launch commands and could be wrong.
- ``DEFAULTS`` must be kept in step with the runner's flags by hand. A flag
  added without a matching entry is invisible to the diff, which reopens A1 for
  that factor.
- Hashing covers declared factors only. Provider-side changes -- a model
  silently revised behind the same name -- produce an identical hash for a
  different pipeline (proposal §14, "model changes invalidate comparisons").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hashing import canonical_json, sha256_text

ARM_SCHEMA_VERSION = "arm-1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
ARM_DIR = REPO_ROOT / "solutions/experiments/arms"
RESOLVED_DIR = ARM_DIR / "resolved"

#: The complete parameter set of one pipeline arm.
#:
#: Every deployment-varying choice the runner makes must appear here.  A knob
#: that is not in this dict cannot be recorded, cannot be diffed, and therefore
#: cannot be held fixed across a comparison -- so adding a runner flag without
#: adding it here reopens A1.  ``verify_arm_schema`` in the runner asserts the
#: two stay in step.
DEFAULTS: dict[str, Any] = {
    # provider
    "model": "gpt-5.6-luna",
    "base_url": "https://us.api.openai.com/v1",
    # Environment variable holding the provider credential. ``null`` declares a
    # local, keyless endpoint -- explicit rather than inferred from the URL, so
    # a run that should have used a paid provider fails loud instead of quietly
    # talking to whatever is listening on localhost.
    "api_key_env": "OPENAI_API_KEY",
    # USD per million tokens for THIS arm's provider. A locally served model
    # costs nothing, and reporting a hosted price for it would be D17 again --
    # a constant presented as a measurement. Zero here must mean "measured
    # zero", which it does: the token counts are still recorded and real.
    "price_input_per_1m": 0.20,
    "price_output_per_1m": 1.20,
    "max_output_tokens": 12000,
    # controller
    "max_attempts": 3,
    "candidates": 1,
    "use_typed": True,
    "locate": False,
    "envelope": False,
    # observation
    "views": [],
    # execution
    "sandbox_timeout": 120,
    # cohort
    "split": None,
}

#: Keys that describe *where output goes*, not *what the pipeline does*.
#: They are recorded for provenance but excluded from the single-factor check,
#: because two arms necessarily differ in their user id.
NON_BEHAVIOURAL = frozenset({"user_id", "output_dir"})

#: Keys an arm file may carry that describe the arm rather than configure it.
METADATA_KEYS = frozenset({"name", "description", "extends"})

#: Factors that express one decision through several keys.  Swapping provider
#: necessarily moves the model name, the endpoint and the credential together;
#: counting that as three changes would make the single-factor gate fire on
#: every provider comparison and teach people to pass --allow-multi-factor,
#: which is worse than not having the gate.  A group counts as ONE factor.
#:
#: Any non-empty subset of a group counts as one factor, because every subset
#: is still the same decision: swapping to a local model moves all three keys,
#: swapping between two local models moves two, and repointing one model at a
#: different endpoint moves one.  All three are "which provider served this".
FACTOR_GROUPS: dict[str, tuple[str, ...]] = {
    "provider": (
        "model",
        "base_url",
        "api_key_env",
        "price_input_per_1m",
        "price_output_per_1m",
    ),
}


class ArmError(ValueError):
    """An arm file is malformed, unknown, or carries an unknown factor."""


@dataclass(frozen=True)
class ResolvedArm:
    """A fully-resolved arm plus the identity that makes it citable."""

    name: str
    config: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        """Hash of the behavioural configuration only.

        Provenance and non-behavioural keys are excluded so that re-running the
        same arm under a new user id yields the same hash: the question the
        hash answers is "did the pipeline behave the same way", not "was this
        the same invocation".
        """

        behavioural = {
            key: value
            for key, value in sorted(self.config.items())
            if key not in NON_BEHAVIOURAL
        }
        return sha256_text(canonical_json(behavioural))

    def payload(self) -> dict[str, Any]:
        """The record written next to a run and into the experiment ledger."""

        return {
            "schema_version": ARM_SCHEMA_VERSION,
            "arm_name": self.name,
            "arm_sha256": self.sha256,
            "config": dict(sorted(self.config.items())),
            "provenance": self.provenance,
        }


def _load_arm_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ArmError(f"Arm file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yml", ".yaml"}:
        import yaml  # imported lazily so JSON-only callers need no dependency

        loaded = yaml.safe_load(text)
    else:
        loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ArmError(f"Arm file {path} must contain a mapping, got {type(loaded).__name__}")
    return loaded


def arm_path(name: str) -> Path:
    """Locate an arm by name, accepting a bare name or an explicit path."""

    candidate = Path(name)
    if candidate.suffix and candidate.exists():
        return candidate
    for suffix in (".yaml", ".yml", ".json"):
        probe = ARM_DIR / f"{name}{suffix}"
        if probe.exists():
            return probe
    available = sorted(p.stem for p in ARM_DIR.glob("*.y*ml")) if ARM_DIR.exists() else []
    raise ArmError(f"Unknown arm {name!r}; available: {available}")


def resolve_arm(name: str, overrides: dict[str, Any] | None = None) -> ResolvedArm:
    """Resolve one arm file against :data:`DEFAULTS`, applying explicit overrides.

    Resolution is deliberately shallow and total: every key ends up present, so
    the recorded config is the complete effective parameter set rather than the
    subset someone chose to write down.  An unknown key fails loud instead of
    being ignored, because a silently-dropped factor is exactly the failure this
    module exists to prevent.

    :param name: arm name under ``solutions/experiments/arms`` or a path.
    :param overrides: parameters supplied on the command line, applied last.
    :returns: the resolved arm.
    :raises ArmError: on an unknown arm, an unknown factor, or a bad file.
    """

    path = arm_path(name)
    raw = _load_arm_file(path)

    declared = {k: v for k, v in raw.items() if k not in METADATA_KEYS}
    parent = raw.get("extends")
    base = dict(DEFAULTS)
    lineage: list[str] = []
    if parent:
        inherited = resolve_arm(parent)
        base.update(
            {k: v for k, v in inherited.config.items() if k not in NON_BEHAVIOURAL}
        )
        lineage = [*inherited.provenance.get("lineage", []), parent]

    unknown = sorted(set(declared) - set(DEFAULTS) - NON_BEHAVIOURAL)
    if unknown:
        raise ArmError(
            f"Arm {path.name} declares unknown factor(s) {unknown}. "
            f"Add them to arm.DEFAULTS so they are recorded and diffable."
        )

    config = {**base, **declared}
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if key not in DEFAULTS and key not in NON_BEHAVIOURAL:
            raise ArmError(f"Override {key!r} is not a declared factor")
        config[key] = value

    # Normalise so that two spellings of one value cannot read as two arms.
    if isinstance(config.get("views"), str):
        config["views"] = [v.strip() for v in config["views"].split(",") if v.strip()]
    config["views"] = list(config.get("views") or [])

    return ResolvedArm(
        name=raw.get("name", path.stem),
        config=config,
        provenance={
            "arm_file": str(path.relative_to(REPO_ROOT)) if path.is_absolute() else str(path),
            "description": raw.get("description", ""),
            "lineage": lineage,
        },
    )


def code_identity() -> dict[str, Any]:
    """Identify the pipeline source that a run actually executed.

    The arm hash covers declared factors only.  On 19 August a champion re-run
    scored Diff F1 0.1291 against E33's 0.1654 on a byte-identical arm -- but
    the runner had gained 709 lines since E33 (the B8 sandbox bindings, the
    equivalence changes, blend bisection).  "Same arm" did not mean "same
    pipeline", and the -0.0363 could not be attributed.

    Recording the source identity beside the config makes that answerable: two
    runs are a genuine repetition only when both hashes match.
    """

    import subprocess

    def _git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30
            ).stdout.strip()
        except Exception:  # noqa: BLE001 - a missing git is not a run failure
            return ""

    tracked = sorted(
        (REPO_ROOT / "solutions/harness_v2").glob("*.py")
    ) + [REPO_ROOT / "src/scripts/huskyforge_benchmark.py"]
    digest = sha256_text(
        canonical_json(
            {
                str(path.relative_to(REPO_ROOT)): sha256_text(path.read_text(encoding="utf-8"))
                for path in tracked
                if path.exists()
            }
        )
    )
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "pipeline_sha256": digest,
        "files_hashed": len(tracked),
    }


def record_resolved(arm: ResolvedArm, user_id: str) -> Path:
    """Persist a resolved arm so a later comparison can read what actually ran.

    A comparison tool cannot re-derive the arm from a results file, and asking
    the operator to remember it is what produced A1.  The record is keyed by
    user id because that is the only identifier the official metrics carry.
    """

    RESOLVED_DIR.mkdir(parents=True, exist_ok=True)
    target = RESOLVED_DIR / f"{user_id}.json"
    payload = arm.payload()
    payload["user_id"] = user_id
    payload["code_identity"] = code_identity()

    # A run that reuses a user id must not silently rewrite the arm recorded
    # for the earlier one. The default --user-id is the champion's, so a stray
    # `--candidates 5` with no --user-id once relabelled the E33 baseline as a
    # five-candidate ad-hoc arm; the metrics were untouched but the record that
    # explains them was not. Same failure shape as a cache keyed by less than
    # what determines its value.
    if target.exists():
        try:
            previous = json.loads(target.read_text(encoding="utf-8"))
            if previous.get("arm_sha256") != payload["arm_sha256"]:
                archive = RESOLVED_DIR / "superseded"
                archive.mkdir(exist_ok=True)
                stamp = previous.get("arm_sha256", "unknown")[:12]
                (archive / f"{user_id}.{stamp}.json").write_text(
                    json.dumps(previous, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                print(
                    f"  arm record for {user_id!r} differs from the one on disk "
                    f"({previous.get('arm_name')} -> {arm.name}); previous archived."
                )
        except Exception:
            pass

    tmp_target = target.with_suffix(".tmp")
    tmp_target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_target.replace(target)
    return target


def load_resolved(user_id: str) -> dict[str, Any] | None:
    """Read back the arm recorded for one user id, or ``None`` if absent."""

    target = RESOLVED_DIR / f"{user_id}.json"
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def diff_arms(left: dict[str, Any], right: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Return the behavioural factors on which two resolved configs differ.

    :param left: a resolved ``config`` mapping.
    :param right: the other resolved ``config`` mapping.
    :returns: ``{factor: (left_value, right_value)}`` for every disagreement.
    """

    keys = (set(left) | set(right)) - NON_BEHAVIOURAL
    raw: dict[str, tuple[Any, Any]] = {}
    for key in sorted(keys):
        a, b = left.get(key), right.get(key)
        if isinstance(a, list):
            a = list(a)
        if isinstance(b, list):
            b = list(b)
        if a != b:
            raw[key] = (a, b)

    out: dict[str, tuple[Any, Any]] = {}
    grouped: set[str] = set()
    for group, members in FACTOR_GROUPS.items():
        changed = [m for m in members if m in raw]
        if changed:
            out[group] = (
                {m: left.get(m) for m in members},
                {m: right.get(m) for m in members},
            )
            grouped.update(members)
    for key, values in raw.items():
        if key not in grouped:
            out[key] = values
    return dict(sorted(out.items()))

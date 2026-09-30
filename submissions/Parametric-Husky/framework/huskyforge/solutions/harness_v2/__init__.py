"""Safety-gated VLM-to-CAD experimental harness.

The baseline under :mod:`src` is intentionally left intact.  This package is a
dependency-correct vertical slice of E01/E02/E13 from the proposal: immutable
candidates, isolated execution, exact source observations, labeled source
views, controller-owned terminal states, and non-mutating evaluation.
"""

from .contracts import CompletionStatus, EquivalenceStatus

__all__ = ["CompletionStatus", "EquivalenceStatus"]


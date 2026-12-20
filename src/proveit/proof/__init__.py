"""Differential Proof Engine: AST pre-checks, sandbox execution, JUnit classification."""

from __future__ import annotations

from proveit.proof.classifier import (
    BROKEN_TEST_FAILURE_TYPES,
    classify_differential_proof,
    failure_matches_claim,
    summarize_sandbox_run,
)
from proveit.proof.engine import (
    JSSandbox,
    ProofConfig,
    ProofEngine,
    PytestSandbox,
    discover_repo_packages,
)
from proveit.proof.models import (
    ASTPrecheckResult,
    DraftProofTest,
    ProofBatchResult,
    ProofClassification,
    ProofResult,
    RunOutcomeDetail,
)
from proveit.proof.precheck import (
    BLOCKED_JS_MODULES,
    BLOCKED_STDLIB_MODULES,
    run_ast_precheck,
    run_js_ast_precheck,
)

__all__ = [
    "BLOCKED_JS_MODULES",
    "BLOCKED_STDLIB_MODULES",
    "BROKEN_TEST_FAILURE_TYPES",
    "ASTPrecheckResult",
    "DraftProofTest",
    "JSSandbox",
    "ProofBatchResult",
    "ProofClassification",
    "ProofConfig",
    "ProofEngine",
    "ProofResult",
    "PytestSandbox",
    "RunOutcomeDetail",
    "classify_differential_proof",
    "discover_repo_packages",
    "failure_matches_claim",
    "run_ast_precheck",
    "run_js_ast_precheck",
    "summarize_sandbox_run",
]

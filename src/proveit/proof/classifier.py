"""Deterministic differential proof classification from JUnit XML (N4, spec 5.8)."""

from __future__ import annotations

from collections.abc import Sequence

from proveit.proof.models import ProofClassification, RunOutcomeDetail
from proveit.sandbox.models import JUnitCaseStatus, SandboxResult

# Exceptions indicating the generated test itself failed to import/compile/setup fixtures.
BROKEN_TEST_FAILURE_TYPES: frozenset[str] = frozenset(
    {
        "SyntaxError",
        "IndentationError",
        "TabError",
        "ImportError",
        "ModuleNotFoundError",
        "FixtureLookupError",
        "UsageError",
    }
)

_GENERIC_FAILURE_MARKERS: frozenset[str] = frozenset(
    {
        "crash",
        "exception",
        "error",
        "unexpected",
        "contract",
        "failure",
        "regression",
        "bug",
    }
)


_JS_BROKEN_MARKERS: tuple[str, ...] = (
    "err_module_not_found",
    "cannot find module",
    "cannot use import statement outside a module",
    "err_ts_transform",
)


def summarize_sandbox_run(result: SandboxResult) -> RunOutcomeDetail:
    """Distill a `SandboxResult` and its `JUnitReport` into deterministic outcome fields."""
    if result.timed_out:
        return RunOutcomeDetail(
            exit_code=result.exit_code,
            timed_out=True,
            oom_killed=result.oom_killed,
            junit_report=result.junit_report,
            is_broken_test=False,
            broken_reason="sandbox_timeout",
        )
    if result.oom_killed:
        return RunOutcomeDetail(
            exit_code=result.exit_code,
            timed_out=False,
            oom_killed=True,
            junit_report=result.junit_report,
            is_broken_test=False,
            broken_reason="sandbox_oom",
        )

    report = result.junit_report
    if report is None:
        return RunOutcomeDetail(
            exit_code=result.exit_code,
            junit_report=None,
            is_broken_test=result.exit_code != 0,
            broken_reason="missing_junit_xml" if result.exit_code != 0 else "",
        )

    if report.total == 0 and result.exit_code != 0:
        return RunOutcomeDetail(
            exit_code=result.exit_code,
            junit_report=report,
            is_broken_test=True,
            broken_reason="pytest_collection_failed_zero_tests",
        )

    failure_types: list[str] = []
    failure_messages: list[str] = []
    has_collection_or_fixture_error = report.errors > 0

    for case in report.cases:
        if case.status == JUnitCaseStatus.ERROR:
            has_collection_or_fixture_error = True
        if case.status in (JUnitCaseStatus.FAILED, JUnitCaseStatus.ERROR):
            if case.failure_type:
                failure_types.append(case.failure_type)
            if case.message:
                failure_messages.append(case.message)
            elif case.details:
                failure_messages.append(case.details[:200])

    is_broken = has_collection_or_fixture_error or any(
        ft in BROKEN_TEST_FAILURE_TYPES for ft in failure_types
    )
    if not is_broken:
        combined_msgs = "\n".join([*failure_messages, result.stderr[:1000]]).lower()
        if any(m in combined_msgs for m in _JS_BROKEN_MARKERS):
            is_broken = True

    broken_reason = ""
    if has_collection_or_fixture_error:
        broken_reason = "junit_error_case"
    elif is_broken:
        broken_ft = next((ft for ft in failure_types if ft in BROKEN_TEST_FAILURE_TYPES), "")
        broken_reason = f"broken_test_exception:{broken_ft or 'module_resolution'}"

    return RunOutcomeDetail(
        exit_code=result.exit_code,
        junit_report=report,
        failure_types=tuple(dict.fromkeys(failure_types)),
        failure_messages=tuple(failure_messages),
        is_broken_test=is_broken,
        broken_reason=broken_reason,
    )


def failure_matches_claim(detail: RunOutcomeDetail, expected_failure: str) -> bool:
    """Verify the JUnit failure matches `expected_failure` deterministically."""
    if detail.is_broken_test:
        return False
    report = detail.junit_report
    if report is None or (report.failed == 0 and detail.exit_code == 0):
        return False

    claim = expected_failure.strip()
    if not claim:
        return report.failed > 0

    claim_lower = claim.lower()
    # Direct match on exact exception class name inside JUnit `failure_type` or messages.
    for ft in detail.failure_types:
        ft_lower = ft.lower()
        if ft_lower in claim_lower or claim_lower in ft_lower:
            return True

    # Explicit semantic match on claimed assertion / contract failure.
    if ("assert" in claim_lower or "contract" in claim_lower or "return" in claim_lower) and any(
        "assertionerror" in ft.lower() for ft in detail.failure_types
    ):
        return True

    # Fallback: check if specific exception token in `expected_failure` matches messages ONLY when
    # claimed failure isn't naming a *different* concrete Python exception class.
    named_exc_tokens = [
        tok
        for tok in claim.replace("(", " ").replace(")", " ").replace(":", " ").split()
        if tok.endswith("Error") or tok.endswith("Exception")
    ]
    if named_exc_tokens:
        for exc_tok in named_exc_tokens:
            if any(exc_tok.lower() in ft.lower() for ft in detail.failure_types):
                return True
        return False

    # Generic descriptive claim (e.g., "crashes"): allow any non-broken FAILED test.
    if any(marker in claim_lower for marker in _GENERIC_FAILURE_MARKERS):
        return report.failed > 0

    combined_msgs = " ".join(detail.failure_messages).lower()
    return claim_lower in combined_msgs


def _did_pass_cleanly(detail: RunOutcomeDetail) -> bool:
    if detail.timed_out or detail.oom_killed or detail.is_broken_test:
        return False
    if detail.junit_report is None:
        return detail.exit_code == 0
    return (
        detail.exit_code == 0
        and detail.junit_report.passed > 0
        and detail.junit_report.failed == 0
        and detail.junit_report.errors == 0
    )


def classify_differential_proof(
    *,
    head_result: SandboxResult,
    base_result: SandboxResult | None,
    expected_failure: str,
    is_new_code: bool,
    flake_results: Sequence[SandboxResult] = (),
    expected_flake_runs: int = 3,
) -> tuple[ProofClassification, RunOutcomeDetail, RunOutcomeDetail | None, int, int]:
    """Deterministically classify a differential proof from JUnit XML outcomes (N4).

    Returns `(classification, head_detail, base_detail, flake_consistent_passes, flake_total)`.
    """
    head_detail = summarize_sandbox_run(head_result)
    base_detail = summarize_sandbox_run(base_result) if base_result is not None else None

    if head_detail.timed_out or head_detail.oom_killed:
        return ProofClassification.NOT_PROOF_SANDBOX_ERROR, head_detail, base_detail, 0, 0

    if head_detail.is_broken_test:
        return ProofClassification.NOT_PROOF_BROKEN_TEST, head_detail, base_detail, 0, 0

    if _did_pass_cleanly(head_detail) or (
        head_detail.junit_report is not None and head_detail.junit_report.failed == 0
    ):
        return ProofClassification.NOT_PROOF_NO_FAILURE, head_detail, base_detail, 0, 0

    if not failure_matches_claim(head_detail, expected_failure):
        return ProofClassification.NOT_PROOF_WRONG_FAILURE, head_detail, base_detail, 0, 0

    if not is_new_code:
        if base_detail is None:
            return ProofClassification.NOT_PROOF_SANDBOX_ERROR, head_detail, None, 0, 0
        if base_detail.timed_out or base_detail.oom_killed:
            return ProofClassification.NOT_PROOF_SANDBOX_ERROR, head_detail, base_detail, 0, 0
        if base_detail.is_broken_test:
            return ProofClassification.NOT_PROOF_BROKEN_TEST, head_detail, base_detail, 0, 0
        if not _did_pass_cleanly(base_detail):
            return (
                ProofClassification.NOT_PROOF_ALREADY_FAILING_ON_BASE,
                head_detail,
                base_detail,
                0,
                0,
            )

    # Flake check: count initial head run + additional `flake_results` toward `expected_flake_runs`.
    all_head_runs = [head_detail, *[summarize_sandbox_run(r) for r in flake_results]]
    checked_runs = all_head_runs[:expected_flake_runs]
    consistent_count = sum(
        1
        for run_det in checked_runs
        if (not run_det.timed_out)
        and (not run_det.oom_killed)
        and (not run_det.is_broken_test)
        and failure_matches_claim(run_det, expected_failure)
    )
    if len(checked_runs) < expected_flake_runs or consistent_count < expected_flake_runs:
        return (
            ProofClassification.NOT_PROOF_FLAKY,
            head_detail,
            base_detail,
            consistent_count,
            len(checked_runs),
        )

    final_cls = (
        ProofClassification.PROVEN_DEFECT if is_new_code else ProofClassification.PROVEN_REGRESSION
    )
    return final_cls, head_detail, base_detail, consistent_count, len(checked_runs)

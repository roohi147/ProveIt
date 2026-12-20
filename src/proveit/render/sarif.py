"""SARIF 2.1.0 renderer for GitHub Code Scanning / IDE / CI integrations (spec 5.13)."""

from __future__ import annotations

import json
from typing import Any

from proveit.core.models import EvidenceLevel
from proveit.render.models import ReviewArtifact
from proveit.review.models import ReviewCategory, ReviewFinding, Severity
from proveit.security.redaction import redact_text

SARIF_SCHEMA_URI = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"

_CATEGORY_RULE_DESC: dict[ReviewCategory, str] = {
    ReviewCategory.BUG: "Functional defect or behavioral regression",
    ReviewCategory.SECURITY: "Security vulnerability or unsafe data handling",
    ReviewCategory.CONCURRENCY: "Concurrency, race condition, or locking issue",
    ReviewCategory.RESOURCE_LEAK: "Unclosed file, connection, or resource handle",
    ReviewCategory.ERROR_HANDLING: "Missing or incorrect exception/error handling",
    ReviewCategory.API_MISUSE: "Incorrect usage of internal or library API",
    ReviewCategory.PERFORMANCE: "Performance bottleneck or algorithmic inefficiency",
    ReviewCategory.TEST_GAP: "Missing regression or contract test coverage",
}


def _sarif_level(finding: ReviewFinding) -> str:
    if finding.evidence_level == EvidenceLevel.PROVEN:
        return "error"
    if finding.severity in (Severity.CRITICAL, Severity.HIGH):
        return "error" if finding.evidence_level == EvidenceLevel.CONFIRMED else "warning"
    if finding.severity == Severity.MEDIUM:
        return "warning"
    return "note"


def _rule_id_for(finding: ReviewFinding) -> str:
    if finding.static_rule_id:
        return f"proveit/{finding.static_rule_id}"
    return f"proveit/{finding.category.value}"


def build_sarif_dict(
    artifact: ReviewArtifact,
    *,
    include_unverified: bool = False,
) -> dict[str, Any]:
    """Construct a schema-conformant SARIF 2.1.0 dictionary from `ReviewArtifact`."""
    proof_by_fp = {pr.finding_fingerprint: pr for pr in artifact.proof_batch.results}

    selected: list[ReviewFinding] = [
        *artifact.policy.inline_findings,
        *artifact.policy.summary_only_findings,
    ]
    if include_unverified:
        selected.extend(artifact.policy.collapsed_unverified)

    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for finding in selected:
        rule_id = _rule_id_for(finding)
        if rule_id not in rules_by_id:
            rules_by_id[rule_id] = {
                "id": rule_id,
                "name": finding.category.value,
                "shortDescription": {
                    "text": _CATEGORY_RULE_DESC.get(finding.category, finding.category.value)
                },
            }

        proof = proof_by_fp.get(finding.fingerprint)
        msg_text = f"[{finding.evidence_level.value}] {finding.title}: {finding.summary}"
        if proof is not None and proof.repro_command:
            msg_text += f" (Repro: {proof.repro_command})"

        props: dict[str, Any] = {
            "evidence_level": finding.evidence_level.value,
            "severity": finding.severity.value,
            "category": finding.category.value,
            "confirmation_reasons": list(finding.confirmation_reasons),
            "blast_radius_callers": finding.blast_radius_callers,
        }
        if proof is not None:
            props["proof_classification"] = proof.classification.value
            props["repro_command"] = proof.repro_command

        results.append(
            {
                "ruleId": rule_id,
                "level": _sarif_level(finding),
                "message": {"text": msg_text},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {
                                "uri": finding.file.replace("\\", "/"),
                                "uriBaseId": "%SRCROOT%",
                            },
                            "region": {
                                "startLine": finding.start_line,
                                "endLine": finding.end_line,
                            },
                        }
                    }
                ],
                "partialFingerprints": {
                    "proveit/v1": finding.fingerprint,
                },
                "properties": props,
            }
        )

    return {
        "$schema": SARIF_SCHEMA_URI,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "ProveIt",
                        "version": artifact.proveit_version,
                        "informationUri": "https://github.com/roohi147/ProveIt",
                        "rules": sorted(rules_by_id.values(), key=lambda r: str(r["id"])),
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": True,
                        "properties": {
                            "base_sha": artifact.base_sha,
                            "head_sha": artifact.head_sha,
                            "verdict": artifact.policy.verdict.value,
                        },
                    }
                ],
                "results": results,
            }
        ],
    }


def render_review_sarif(
    artifact: ReviewArtifact,
    *,
    include_unverified: bool = False,
    indent: int = 2,
) -> str:
    """Serialize `ReviewArtifact` to secret-redacted SARIF 2.1.0 JSON string."""
    return redact_text(
        json.dumps(
            build_sarif_dict(artifact, include_unverified=include_unverified),
            indent=indent,
        )
    )

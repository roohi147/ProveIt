"""Jinja2 Markdown renderers for PR summary and inline review comments (spec 5.13)."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from proveit.proof.models import ProofResult
from proveit.render.models import InlineRenderItem, ReviewArtifact
from proveit.review.models import ReviewFinding
from proveit.security.redaction import redact_text


def _jinja_env(prompts_dir: Path) -> Environment:
    return Environment(
        loader=FileSystemLoader(str(prompts_dir)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )


def render_inline_comment(
    finding: ReviewFinding,
    *,
    proof: ProofResult | None = None,
    prompts_dir: Path | None = None,
) -> str:
    """Render one inline review comment with evidence badge, repro, and optional suggestion."""
    env = _jinja_env(prompts_dir or Path("prompts"))
    tmpl = env.get_template("review_inline.v1.j2")
    return redact_text(tmpl.render(finding=finding, proof=proof).strip())


def render_inline_comments(
    artifact: ReviewArtifact,
    *,
    prompts_dir: Path | None = None,
) -> list[InlineRenderItem]:
    """Render all policy-approved inline review comments paired with proofs."""
    proof_by_fp = {pr.finding_fingerprint: pr for pr in artifact.proof_batch.results}
    items: list[InlineRenderItem] = []
    for finding in artifact.policy.inline_findings:
        proof = proof_by_fp.get(finding.fingerprint)
        body = render_inline_comment(finding, proof=proof, prompts_dir=prompts_dir)
        items.append(InlineRenderItem(finding=finding, proof=proof, body_markdown=body))
    return items


def render_review_markdown(
    artifact: ReviewArtifact,
    *,
    prompts_dir: Path | None = None,
    include_inline_section: bool = False,
) -> str:
    """Render the PR review summary comment (plus optional inline preview for CLI output)."""
    pdir = prompts_dir or Path("prompts")
    env = _jinja_env(pdir)
    tmpl = env.get_template("review_summary.v1.j2")
    inline_items = render_inline_comments(artifact, prompts_dir=pdir)
    summary = tmpl.render(
        policy=artifact.policy,
        base_sha=artifact.base_sha,
        head_sha=artifact.head_sha,
        pr_summary=artifact.pr_summary,
        inline_items=inline_items,
        reviewed_files_count=len(artifact.diffs),
        skipped_files_count=len(artifact.skipped_files),
        size_capped=artifact.size_capped,
        size_cap_message=artifact.size_cap_message,
        blast_radius=artifact.blast_radius,
        static_result=artifact.static_result,
        proof_stopped_reason=artifact.proof_batch.stopped_reason,
        total_cost_usd=artifact.total_cost_usd,
        total_tokens=artifact.total_tokens,
        total_latency_ms=artifact.total_latency_ms,
        prompt_version=artifact.prompt_version,
    ).strip()

    if not include_inline_section or not inline_items:
        return redact_text(summary)

    inline_blocks = [
        f"#### `{it.finding.file}:{it.finding.start_line}-{it.finding.end_line}`"
        f"\n{it.body_markdown}"
        for it in inline_items
    ]
    return redact_text(summary + "\n\n---\n\n### Inline Comments\n\n" + "\n\n".join(inline_blocks))

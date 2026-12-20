"""Sandboxed static analysis (`ruff`, `mypy`) and deterministic evidence confirmation (N5)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from proveit.core.models import EvidenceLevel
from proveit.git.models import ChangeKind, FileDiff
from proveit.review.fingerprint import compute_finding_fingerprint
from proveit.review.models import DiffSide, ReviewCategory, ReviewFinding, Severity
from proveit.sandbox.models import SandboxResult
from proveit.static.models import StaticDiagnostic, StaticRunResult, StaticTool


class StaticCommandSandbox(Protocol):
    """Minimal protocol implemented by `DockerSandboxRunner.run_command`."""

    def run_command(
        self,
        repo_dir: Path,
        command: Sequence[str],
        *,
        image: str | None = None,
        extra_files: Mapping[str, str] | None = None,
        emit_junit_path: str | None = None,
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Run a command inside a hardened read-only container."""
        ...


def _normalize_container_path(raw_path: str) -> str:
    norm = raw_path.replace("\\", "/")
    if norm.startswith("/repo/"):
        norm = norm[len("/repo/") :]
    return norm.lstrip("./")


def parse_ruff_json(raw_stdout: str) -> list[StaticDiagnostic]:
    """Parse `ruff check --output-format json` output into `StaticDiagnostic`s."""
    text = raw_stdout.strip()
    if not text:
        return []
    start = text.find("[")
    if start != -1:
        text = text[start:]
    try:
        payload: Any = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []

    diags: list[StaticDiagnostic] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "RUFF")
        msg = str(item.get("message") or "").strip()
        filename = _normalize_container_path(str(item.get("filename") or ""))
        loc = item.get("location") or {}
        end_loc = item.get("end_location") or loc
        try:
            row = max(1, int(loc.get("row", 1)))
            end_row = max(row, int(end_loc.get("row", row)))
            col = max(1, int(loc.get("column", 1)))
        except (TypeError, ValueError):
            continue
        if filename and msg:
            diags.append(
                StaticDiagnostic(
                    tool=StaticTool.RUFF,
                    code=code,
                    message=msg,
                    file=filename,
                    start_line=row,
                    end_line=end_row,
                    column=col,
                    severity="warning" if code.startswith(("W", "I")) else "error",
                )
            )
    return diags


def parse_mypy_json(raw_stdout: str) -> list[StaticDiagnostic]:
    """Parse newline-delimited `mypy --output json` diagnostics."""
    diags: list[StaticDiagnostic] = []
    for line in raw_stdout.splitlines():
        stripped = line.strip()
        if not stripped or not stripped.startswith("{"):
            continue
        try:
            item: Any = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        filename = _normalize_container_path(str(item.get("file") or ""))
        msg = str(item.get("message") or "").strip()
        if not filename or not msg:
            continue
        try:
            line_no = max(1, int(item.get("line", 1)))
            col = max(1, int(item.get("column", 1)))
        except (TypeError, ValueError):
            continue
        code = str(item.get("code") or "misc")
        sev = str(item.get("severity") or "error").lower()
        diags.append(
            StaticDiagnostic(
                tool=StaticTool.MYPY,
                code=code,
                message=msg,
                file=filename,
                start_line=line_no,
                end_line=line_no,
                column=col,
                severity=sev,
            )
        )
    return diags


def map_diagnostics_to_diffs(
    diagnostics: Sequence[StaticDiagnostic],
    diffs: Sequence[FileDiff],
    *,
    line_tolerance: int = 2,
) -> list[StaticDiagnostic]:
    """Keep only diagnostics overlapping changed diff hunks within `line_tolerance`."""
    hunk_ranges_by_file: dict[str, list[tuple[int, int]]] = {}
    for fd in diffs:
        if fd.change_kind == ChangeKind.DELETED or fd.new_path is None:
            continue
        norm = fd.new_path.replace("\\", "/")
        ranges: list[tuple[int, int]] = []
        for hunk in fd.hunks:
            added = hunk.added_new_lines()
            if added:
                ranges.append((min(added), max(added)))
            elif hunk.new_length > 0:
                ranges.append((hunk.new_start, hunk.new_start + hunk.new_length - 1))
        if ranges:
            hunk_ranges_by_file[norm] = ranges

    mapped: list[StaticDiagnostic] = []
    for diag in diagnostics:
        file_ranges = hunk_ranges_by_file.get(diag.file.replace("\\", "/"))
        if not file_ranges:
            continue
        overlaps = any(
            (diag.start_line - line_tolerance) <= hi and (diag.end_line + line_tolerance) >= lo
            for lo, hi in file_ranges
        )
        if overlaps:
            mapped.append(diag.model_copy(update={"in_changed_diff": True}))
    return mapped


def run_static_checks(
    *,
    repo_dir: Path,
    diffs: Sequence[FileDiff],
    sandbox: StaticCommandSandbox,
    run_ruff: bool = True,
    run_mypy: bool = True,
    image: str | None = None,
    timeout_seconds: float = 60.0,
) -> StaticRunResult:
    """Execute `ruff` and `mypy` inside `sandbox` against changed Python files in `repo_dir`."""
    py_files = sorted(
        {
            fd.new_path.replace("\\", "/")
            for fd in diffs
            if fd.new_path is not None
            and fd.change_kind != ChangeKind.DELETED
            and fd.new_path.endswith(".py")
        }
    )
    if not py_files:
        return StaticRunResult()

    all_diags: list[StaticDiagnostic] = []
    errors: list[str] = []
    ruff_ran = False
    mypy_ran = False

    if run_ruff:
        ruff_ran = True
        res = sandbox.run_command(
            repo_dir,
            ["ruff", "check", "--output-format", "json", *py_files],
            image=image,
            timeout_seconds=timeout_seconds,
        )
        if res.timed_out or res.oom_killed:
            errors.append("ruff timed out or OOM-killed in sandbox")
        elif res.exit_code in (0, 1):
            all_diags.extend(parse_ruff_json(res.stdout))
        else:
            errors.append(f"ruff failed (exit={res.exit_code}): {res.stderr.strip()[:200]}")

    if run_mypy:
        mypy_ran = True
        res = sandbox.run_command(
            repo_dir,
            ["mypy", "--output", "json", "--no-error-summary", *py_files],
            image=image,
            timeout_seconds=timeout_seconds,
        )
        if res.timed_out or res.oom_killed:
            errors.append("mypy timed out or OOM-killed in sandbox")
        elif res.exit_code in (0, 1):
            all_diags.extend(parse_mypy_json(res.stdout))
        else:
            # mypy can still emit partial NDJSON before exit 2; parse present errors first.
            parsed = parse_mypy_json(res.stdout)
            all_diags.extend(parsed)
            if not parsed:
                errors.append(f"mypy failed (exit={res.exit_code}): {res.stderr.strip()[:200]}")

    mapped = map_diagnostics_to_diffs(all_diags, diffs)
    return StaticRunResult(
        diagnostics=tuple(all_diags),
        mapped_diagnostics=tuple(mapped),
        ruff_executed=ruff_ran,
        mypy_executed=mypy_ran,
        errors=tuple(errors),
    )


def apply_confirmations(
    *,
    findings: Sequence[ReviewFinding],
    mapped_diagnostics: Sequence[StaticDiagnostic],
    head_texts: Mapping[str, str] | None = None,
    confirm_on_diff: bool = True,
    confirm_on_call_graph: bool = True,
    add_unmatched_static: bool = True,
) -> list[ReviewFinding]:
    """Upgrade candidate findings to `CONFIRMED` via static tools & call-graph reachability (N5)."""
    updated: list[ReviewFinding] = []
    matched_diag_keys: set[tuple[str, int, str, str]] = set()

    for finding in findings:
        reasons = list(finding.confirmation_reasons)
        rule_id = finding.static_rule_id
        level = finding.evidence_level

        if confirm_on_diff:
            for diag in mapped_diagnostics:
                if diag.file == finding.file and (
                    diag.start_line - 2 <= finding.end_line
                    and diag.end_line + 2 >= finding.start_line
                ):
                    matched_diag_keys.add((diag.file, diag.start_line, diag.tool.value, diag.code))
                    tag = f"{diag.tool.value}:{diag.code}"
                    if tag not in reasons:
                        reasons.append(tag)
                    if rule_id is None:
                        rule_id = tag
                    if level == EvidenceLevel.UNVERIFIED:
                        level = EvidenceLevel.CONFIRMED

        if (
            confirm_on_call_graph
            and finding.in_diff_hunk
            and (finding.blast_radius_callers > 0 or finding.blast_radius_tests > 0)
        ):
            cg_tag = (
                f"call_graph:{finding.blast_radius_callers} caller(s), "
                f"{finding.blast_radius_tests} test(s)"
            )
            if cg_tag not in reasons:
                reasons.append(cg_tag)
            if level == EvidenceLevel.UNVERIFIED:
                level = EvidenceLevel.CONFIRMED

        updated.append(
            finding.model_copy(
                update={
                    "evidence_level": level,
                    "confirmation_reasons": tuple(reasons),
                    "static_rule_id": rule_id,
                }
            )
        )

    if add_unmatched_static and confirm_on_diff:
        seen_fps = {f.fingerprint for f in updated}
        for diag in mapped_diagnostics:
            key = (diag.file, diag.start_line, diag.tool.value, diag.code)
            if key in matched_diag_keys:
                continue
            snippet = ""
            if head_texts and diag.file in head_texts:
                lines = head_texts[diag.file].splitlines()
                if 1 <= diag.start_line <= len(lines):
                    snippet = lines[diag.start_line - 1].strip()
            snippet = snippet or f"[{diag.tool.value}:{diag.code}] line {diag.start_line}"
            cat = ReviewCategory.BUG if diag.tool == StaticTool.MYPY else ReviewCategory.API_MISUSE
            sev = Severity.MEDIUM if diag.severity == "error" else Severity.LOW
            tag = f"{diag.tool.value}:{diag.code}"
            title = f"{diag.tool.value} {diag.code}: {diag.message[:80]}"
            fp = compute_finding_fingerprint(
                file=diag.file,
                category=cat,
                symbol=tag,
                quoted_snippet=snippet,
                title=title,
            )
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            updated.append(
                ReviewFinding(
                    fingerprint=fp,
                    title=title,
                    category=cat,
                    severity=sev,
                    file=diag.file,
                    start_line=diag.start_line,
                    end_line=diag.end_line,
                    side=DiffSide.HEAD,
                    symbol=None,
                    quoted_snippet=snippet,
                    summary=diag.message,
                    needs_proof=False,
                    confidence=1.0,
                    evidence_level=EvidenceLevel.CONFIRMED,
                    in_diff_hunk=True,
                    confirmation_reasons=(tag,),
                    static_rule_id=tag,
                )
            )

    return updated

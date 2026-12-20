"""Tests for Phase 20 evaluation traceability, Interview Prep Q&As, and Resume Bullets."""

from __future__ import annotations

import re
from pathlib import Path


def test_resume_bullets_count_word_limit_and_traceability() -> None:
    content = Path("RESUME_BULLETS.md").read_text(encoding="utf-8")
    bullets = [line[2:].strip() for line in content.splitlines() if line.startswith("- ")]
    assert len(bullets) == 3, f"Expected exactly 3 resume bullets, got {len(bullets)}"
    for bullet in bullets:
        words = bullet.split()
        assert len(words) <= 35, f"Bullet exceeds 35 words ({len(words)}): {bullet}"
        assert any(ch.isdigit() for ch in bullet), f"Bullet missing measured numbers: {bullet}"

    # Verify all markdown links to artifact files exist on disk.
    for target in re.findall(r"\]\(([^)#]+)", content):
        if target.startswith(("http://", "https://")):
            continue
        assert Path(target).exists(), f"Missing traceability target in RESUME_BULLETS.md: {target}"


def test_interview_prep_has_at_least_60_questions() -> None:
    content = Path("INTERVIEW_PREP.md").read_text(encoding="utf-8")
    questions = re.findall(r"^### Q\d+\.", content, flags=re.MULTILINE)
    assert len(questions) >= 60, f"Expected >= 60 interview Q&As, got {len(questions)}"


def test_evaluation_doc_cites_existing_run_artifacts() -> None:
    content = Path("docs/evaluation.md").read_text(encoding="utf-8")
    blob_prefix = "https://github.com/roohi147/ProveIt/blob/main/"
    for raw_target in re.findall(r"\]\(([^)#]+)", content):
        if raw_target.startswith(blob_prefix):
            rel_path = raw_target.removeprefix(blob_prefix)
            assert Path(rel_path).exists(), f"Broken GitHub artifact link: {raw_target}"
            continue
        if raw_target.startswith(("http://", "https://")):
            continue
        resolved = (Path("docs") / raw_target).resolve()
        assert resolved.exists(), (
            f"Broken artifact link in docs/evaluation.md: {raw_target} -> {resolved}"
        )

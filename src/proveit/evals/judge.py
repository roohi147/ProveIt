"""LLM-as-judge with written rubric and human calibration statistics."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from proveit.evals.models import EvalItem
from proveit.llm import ChatMessage, LLMClient, MessageRole, PromptRegistry, complete_structured


class _JudgeRaw(BaseModel):
    score: int = Field(ge=0, le=2)
    reason: str = ""


class JudgeVerdict(BaseModel):
    """Normalized answer-correctness verdict in `{0.0, 0.5, 1.0}`."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    score: float
    raw_score: int
    reason: str
    prompt_version: str


class JudgeCalibrationReport(BaseModel):
    """Agreement between human labels and LLM-judge scores on a calibration sample."""

    model_config = ConfigDict(frozen=True)

    n_samples: int
    exact_agreement: float
    cohens_kappa: float
    mae: float


class LLMJudge:
    """Evaluates answer correctness against a reference answer using `fast_model`."""

    def __init__(
        self,
        client: LLMClient,
        *,
        prompts_dir: Path | None = None,
        model: str | None = None,
    ) -> None:
        self.client = client
        self.model = model or client.fast_model
        self.registry = PromptRegistry(prompts_dir or Path("prompts"))

    def score_answer(self, item: EvalItem, candidate_answer: str) -> JudgeVerdict:
        """Score `candidate_answer` for `item` on `{0.0, 0.5, 1.0}`."""
        rendered = self.registry.render(
            "eval_judge",
            question=item.question,
            category=item.category.value,
            reference_answer=item.reference_answer,
            candidate_answer=candidate_answer,
        )
        res = complete_structured(
            self.client,
            [ChatMessage(role=MessageRole.USER, content=rendered.text)],
            _JudgeRaw,
            model=self.model,
            prompt_version=rendered.prompt_version,
            max_output_tokens=160,
        )
        if res.parsed is None:
            return JudgeVerdict(
                item_id=item.id,
                score=0.0,
                raw_score=0,
                reason=f"Judge parse error: {res.error or 'unknown'}",
                prompt_version=rendered.prompt_version,
            )
        normalized = res.parsed.score / 2.0
        return JudgeVerdict(
            item_id=item.id,
            score=normalized,
            raw_score=res.parsed.score,
            reason=res.parsed.reason,
            prompt_version=rendered.prompt_version,
        )


def compute_judge_calibration(
    human_scores: Sequence[float],
    judge_scores: Sequence[float],
) -> JudgeCalibrationReport:
    """Compute exact agreement, Cohen's kappa, and MAE between human and judge labels."""
    if len(human_scores) != len(judge_scores) or not human_scores:
        raise ValueError("human_scores and judge_scores must have equal non-zero length")

    n = len(human_scores)
    h_buckets = [round(s * 2) for s in human_scores]
    j_buckets = [round(s * 2) for s in judge_scores]
    exact = sum(1 for h, j in zip(h_buckets, j_buckets, strict=True) if h == j) / n
    mae = sum(abs(h - j) for h, j in zip(human_scores, judge_scores, strict=True)) / n

    labels = sorted(set(h_buckets) | set(j_buckets))
    p_expected = sum((h_buckets.count(lbl) / n) * (j_buckets.count(lbl) / n) for lbl in labels)
    if abs(1.0 - p_expected) < 1e-12:
        kappa = 1.0 if exact == 1.0 else 0.0
    else:
        kappa = (exact - p_expected) / (1.0 - p_expected)

    return JudgeCalibrationReport(
        n_samples=n,
        exact_agreement=round(exact, 4),
        cohens_kappa=round(kappa, 4),
        mae=round(mae, 4),
    )

"""Feedback aggregation (`👍`/`👎`/`resolved_no_change`) into `.proveit/learned.yml`."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from proveit.learn.models import (
    CategoryRuleStat,
    FeedbackAction,
    FeedbackEvent,
    FeedbackSignal,
    LearnedConfig,
    LearnedRuleEntry,
)

_META_MARKER_RE = re.compile(
    r"<!--\s*proveit:meta:([^>]+?)-->",
    re.IGNORECASE,
)
_FP_MARKER_RE = re.compile(r"<!--\s*proveit:fp:([a-zA-Z0-9_\-]+)\s*-->")


def parse_comment_feedback_metadata(body: str) -> tuple[str, str, str | None]:
    """Extract `(target_kind, category, rule_id)` from a ProveIt GitHub comment body."""
    target_kind = "review"
    category = "general"
    rule_id: str | None = None

    m = _META_MARKER_RE.search(body)
    if m:
        for pair in m.group(1).split(";"):
            if "=" not in pair:
                continue
            k, v = pair.split("=", 1)
            key = k.strip().lower()
            val = v.strip()
            if key == "kind" and val:
                target_kind = val
            elif key == "category" and val:
                category = val
            elif key == "rule" and val and val.lower() != "none":
                rule_id = val
        return target_kind, category, rule_id

    if "Answer Summary" in body or "claims verified" in body.lower():
        target_kind = "ask"
        category = "ask_answer"
    else:
        for cat in (
            "bug",
            "security",
            "concurrency",
            "resource_leak",
            "error_handling",
            "api_misuse",
            "performance",
            "test_gap",
        ):
            if f"`{cat}`" in body or f"[{cat}]" in body:
                category = cat
                break
    return target_kind, category, rule_id


def load_feedback_events(path: Path) -> list[FeedbackEvent]:
    """Load `FeedbackEvent` records from a JSONL log."""
    events: list[FeedbackEvent] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            events.append(FeedbackEvent.model_validate_json(line))
    return events


def save_feedback_events(path: Path, events: Sequence[FeedbackEvent]) -> None:
    """Persist `FeedbackEvent` records deterministically to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [ev.model_dump_json() for ev in events]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def aggregate_feedback(
    events: Sequence[FeedbackEvent],
    *,
    min_samples: int = 5,
    suppress_threshold: float = 0.70,
    collapse_threshold: float = 0.45,
) -> LearnedConfig:
    """Aggregate reactions + resolved-without-change signals into a `LearnedConfig`."""
    buckets: dict[tuple[str, str, str | None], dict[FeedbackSignal, int]] = defaultdict(
        lambda: {
            FeedbackSignal.THUMBS_UP: 0,
            FeedbackSignal.THUMBS_DOWN: 0,
            FeedbackSignal.RESOLVED_NO_CHANGE: 0,
        }
    )

    # Deduplicate by event_id so re-polling identical GitHub reactions stays idempotent.
    seen_ids: set[str] = set()
    unique_events: list[FeedbackEvent] = []
    for ev in events:
        if ev.event_id in seen_ids:
            continue
        seen_ids.add(ev.event_id)
        unique_events.append(ev)
        key = (ev.target_kind.strip().lower(), ev.category.strip().lower(), ev.rule_id)
        buckets[key][ev.signal] += 1

    stats: list[CategoryRuleStat] = []
    rules: list[LearnedRuleEntry] = []
    suppressed_cats: set[str] = set()
    collapsed_cats: set[str] = set()
    suppressed_rules: set[str] = set()

    for key in sorted(buckets, key=lambda x: (x[0], x[1], x[2] or "")):
        kind, cat, rule_id = key
        counts = buckets[key]
        up = counts[FeedbackSignal.THUMBS_UP]
        down = counts[FeedbackSignal.THUMBS_DOWN]
        res_nc = counts[FeedbackSignal.RESOLVED_NO_CHANGE]
        total = up + down + res_nc
        neg_rate = round(((down + res_nc) / total) if total > 0 else 0.0, 4)

        action = FeedbackAction.KEEP
        reason = f"Insufficient samples ({total} < {min_samples})"
        if total >= min_samples:
            if neg_rate >= suppress_threshold:
                if rule_id:
                    action = FeedbackAction.SUPPRESS_RULE
                    suppressed_rules.add(rule_id)
                    reason = (
                        f"Rule `{rule_id}` reached negative feedback {neg_rate:.0%} "
                        f"({down} down + {res_nc} resolved-no-change / {total})"
                    )
                else:
                    action = FeedbackAction.SUPPRESS_CATEGORY
                    suppressed_cats.add(cat)
                    reason = (
                        f"Category `{cat}` reached negative feedback {neg_rate:.0%} "
                        f"({down} down + {res_nc} resolved-no-change / {total})"
                    )
            elif neg_rate >= collapse_threshold:
                action = FeedbackAction.COLLAPSE
                if not rule_id:
                    collapsed_cats.add(cat)
                reason = (
                    f"Elevated negative feedback {neg_rate:.0%} "
                    f"({down} down + {res_nc} resolved-no-change / {total}); collapse to summary"
                )
            else:
                reason = f"Healthy acceptance ({up} up / {total} total)"

        stats.append(
            CategoryRuleStat(
                target_kind=kind,
                category=cat,
                rule_id=rule_id,
                thumbs_up=up,
                thumbs_down=down,
                resolved_no_change=res_nc,
                total=total,
                negative_rate=neg_rate,
                action=action,
                reason=reason,
            )
        )
        if action != FeedbackAction.KEEP:
            rules.append(
                LearnedRuleEntry(
                    target_kind=kind,
                    category=cat,
                    rule_id=rule_id,
                    action=action,
                    negative_rate=neg_rate,
                    samples=total,
                    reason=reason,
                )
            )

    # Suppressing overrides collapsing if both appear.
    collapsed_cats -= suppressed_cats

    return LearnedConfig(
        min_samples_threshold=min_samples,
        suppress_threshold=suppress_threshold,
        collapse_threshold=collapse_threshold,
        source_events_count=len(unique_events),
        suppressed_categories=tuple(sorted(suppressed_cats)),
        collapsed_categories=tuple(sorted(collapsed_cats)),
        suppressed_rules=tuple(sorted(suppressed_rules)),
        stats=tuple(stats),
        rules=tuple(rules),
    )


def dump_learned_yaml(cfg: LearnedConfig) -> str:
    """Serialize `LearnedConfig` to human-readable YAML with provenance header."""
    payload: dict[str, Any] = cfg.model_dump(mode="json")
    body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    header = (
        "# ProveIt Learned Feedback Rules (.proveit/learned.yml)\n"
        "# Generated from maintainer 👍/👎 reactions and resolved-without-code-change signals.\n"
        "# Changes are proposed via Pull Request and take effect only once merged.\n"
    )
    return header + body


def load_learned_config(path: Path) -> LearnedConfig:
    """Load `.proveit/learned.yml` safely, returning empty defaults if missing."""
    if not path.exists():
        return LearnedConfig()
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return LearnedConfig()
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return LearnedConfig.model_validate(loaded)


def save_learned_config(path: Path, cfg: LearnedConfig) -> None:
    """Write `.proveit/learned.yml` cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_learned_yaml(cfg), encoding="utf-8")

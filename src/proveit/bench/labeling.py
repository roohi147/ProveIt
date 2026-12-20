"""Interactive human proof-validity labeling CLI for ProveBench."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from proveit.bench.metrics import compute_split_metrics, render_bench_markdown
from proveit.bench.models import BenchRunSummary
from proveit.bench.runner import load_bench_run, save_bench_run


def label_bench_run_interactive(
    run_path: Path,
    *,
    out_dir: Path | None = None,
    max_samples: int = 20,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[int, int, int]:
    """Inspect generated proofs in a ProveBench run and label validity `[y]es/[n]o/[s]kip/[q]uit`.

    Returns `(valid_count, invalid_count, skipped_count)` and writes updated metrics/report.
    """
    summary = load_bench_run(run_path)
    valid_cnt = 0
    invalid_cnt = 0
    skipped_cnt = 0
    inspected = 0
    updated_outcomes = list(summary.outcomes)

    for idx, outcome in enumerate(updated_outcomes):
        if outcome.proven_hits <= 0 and not outcome.sample_proof_snippet:
            continue
        if outcome.proof_valid is not None or inspected >= max_samples:
            continue
        inspected += 1
        output_fn(f"\n--- [{inspected}] {outcome.case_id} ({outcome.repo}) ---")
        output_fn(f"Titles: {', '.join(outcome.sample_finding_titles) or '(none)'}")
        if outcome.sample_proof_snippet:
            output_fn("Proof test:\n" + outcome.sample_proof_snippet.strip())
        prompt = "Is this proof valid and non-trivial? [y/n/s(kip)/q(uit)]: "
        choice = input_fn(prompt).strip().lower()
        if choice == "q":
            break
        if choice in ("y", "yes"):
            updated_outcomes[idx] = outcome.model_copy(update={"proof_valid": True})
            valid_cnt += 1
        elif choice in ("n", "no"):
            updated_outcomes[idx] = outcome.model_copy(update={"proof_valid": False})
            invalid_cnt += 1
        else:
            skipped_cnt += 1

    new_overall = compute_split_metrics(updated_outcomes)
    updated = BenchRunSummary(
        schema_version=summary.schema_version,
        run_id=summary.run_id,
        manifest_name=summary.manifest_name,
        ablation_name=summary.ablation_name,
        provider_label=summary.provider_label,
        tolerance_lines=summary.tolerance_lines,
        cutoff_date=summary.cutoff_date,
        created_at=summary.created_at,
        overall=new_overall,
        after_cutoff=summary.after_cutoff,
        before_cutoff=summary.before_cutoff,
        synthetic_mutation=summary.synthetic_mutation,
        szz_split=summary.szz_split,
        total_requests=summary.total_requests,
        total_tokens=summary.total_tokens,
        total_cost_usd=summary.total_cost_usd,
        ablations=summary.ablations,
        limitations=summary.limitations,
        outcomes=tuple(updated_outcomes),
    )
    target_dir = out_dir or (run_path if run_path.is_dir() else run_path.parent)
    save_bench_run(updated, target_dir)
    _ = render_bench_markdown(updated)
    return valid_cnt, invalid_cnt, skipped_cnt

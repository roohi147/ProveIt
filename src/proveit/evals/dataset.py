"""Dataset JSONL I/O, approval gate, candidate drafting, and interactive label CLI."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from proveit.codegraph.graph import CodeGraph, is_test_file
from proveit.codegraph.models import SymbolKind
from proveit.evals.models import Difficulty, EvalCategory, EvalItem, EvalSplit, EvidenceSpan


def load_dataset(
    path: Path,
    *,
    include_unapproved: bool = False,
    split: EvalSplit | None = None,
    smoke_only: bool = False,
) -> list[EvalItem]:
    """Load JSONL dataset items, enforcing `approved=True` unless `include_unapproved=True`."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    items: list[EvalItem] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = EvalItem.model_validate_json(line)
        if not include_unapproved and not item.approved:
            continue
        if split is not None and item.split != split:
            continue
        if smoke_only and not item.is_smoke:
            continue
        items.append(item)
    return items


def save_dataset(path: Path, items: Sequence[EvalItem]) -> None:
    """Persist dataset items in deterministic JSONL format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [item.model_dump_json() for item in items]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def draft_candidates_from_codegraph(
    graph: CodeGraph,
    *,
    repo_name: str,
    license_name: str,
    max_per_category: int = 12,
) -> list[EvalItem]:
    """Draft structured unapproved eval candidates deterministically from AST symbols and calls."""
    drafts: list[EvalItem] = []
    idx = 0

    def _next_id(cat: EvalCategory) -> str:
        nonlocal idx
        idx += 1
        safe_repo = repo_name.replace("/", "_")
        return f"{safe_repo}-{cat.value}-{idx:03d}"

    candidates = [
        s
        for s in graph.symbols_by_id.values()
        if s.kind in (SymbolKind.FUNCTION, SymbolKind.METHOD)
        and not is_test_file(s.file)
        and not s.name.startswith("_")
        and (s.end_line - s.start_line) >= 2
    ]
    candidates.sort(key=lambda s: (len(s.docstring) == 0, s.file, s.start_line))

    # 1. Locate questions
    for sym in candidates[:max_per_category]:
        span = EvidenceSpan(file=sym.file, start_line=sym.start_line, end_line=sym.end_line)
        drafts.append(
            EvalItem(
                id=_next_id(EvalCategory.LOCATE),
                repo=repo_name,
                license=license_name,
                commit_sha=graph.commit_sha,
                question=f"Where is `{sym.name}` defined in `{repo_name}`?",
                reference_answer=(
                    f"`{sym.qualified_name}` is defined in `{sym.file}` "
                    f"(lines {sym.start_line}-{sym.end_line})."
                ),
                required_evidence=(span,),
                category=EvalCategory.LOCATE,
                difficulty=Difficulty.EASY,
                split=EvalSplit.DEV,
                approved=False,
            )
        )

    # 2. Explain questions (prefer symbols with docstrings)
    with_docs = [s for s in candidates if s.docstring]
    for sym in with_docs[:max_per_category]:
        span = EvidenceSpan(file=sym.file, start_line=sym.start_line, end_line=sym.end_line)
        doc_summary = sym.docstring.splitlines()[0].strip()
        drafts.append(
            EvalItem(
                id=_next_id(EvalCategory.EXPLAIN),
                repo=repo_name,
                license=license_name,
                commit_sha=graph.commit_sha,
                question=f"What does `{sym.name}` in `{sym.file}` do?",
                reference_answer=f"`{sym.name}` ({sym.signature}): {doc_summary}",
                required_evidence=(span,),
                category=EvalCategory.EXPLAIN,
                difficulty=Difficulty.MEDIUM,
                split=EvalSplit.DEV,
                approved=False,
            )
        )

    # 3. Cross-file questions (symbols with callers in a different file)
    cross_added = 0
    for sym in candidates:
        if cross_added >= max_per_category:
            break
        ext_callers = [
            e
            for e in graph.callers_of(sym.symbol_id)
            if e.caller_file != sym.file and not is_test_file(e.caller_file)
        ]
        if not ext_callers:
            continue
        caller_edge = ext_callers[0]
        caller_sym = graph.symbols_by_id.get(caller_edge.caller_id)
        if caller_sym is None:
            continue
        drafts.append(
            EvalItem(
                id=_next_id(EvalCategory.CROSS_FILE),
                repo=repo_name,
                license=license_name,
                commit_sha=graph.commit_sha,
                question=f"Which external functions call `{sym.name}` defined in `{sym.file}`?",
                reference_answer=(
                    f"`{sym.name}` in `{sym.file}` is called by `{caller_sym.name}` "
                    f"in `{caller_sym.file}:{caller_edge.line}`."
                ),
                required_evidence=(
                    EvidenceSpan(file=sym.file, start_line=sym.start_line, end_line=sym.end_line),
                    EvidenceSpan(
                        file=caller_sym.file,
                        start_line=caller_sym.start_line,
                        end_line=caller_sym.end_line,
                    ),
                ),
                category=EvalCategory.CROSS_FILE,
                difficulty=Difficulty.HARD,
                split=EvalSplit.DEV,
                approved=False,
            )
        )
        cross_added += 1

    return drafts


def label_candidates_interactive(
    candidates_path: Path,
    out_path: Path,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[int, int, int]:
    """Review unapproved candidates; only approved items are written to `out_path`."""
    candidates = load_dataset(candidates_path, include_unapproved=True)
    existing = load_dataset(out_path, include_unapproved=True) if out_path.exists() else []
    approved_by_id = {item.id: item for item in existing if item.approved}

    newly_approved = 0
    rejected = 0
    skipped = 0

    for item in candidates:
        if item.id in approved_by_id:
            continue
        output_fn(f"\n[{item.id}] ({item.repo} | {item.category.value} | {item.split.value})")
        output_fn(f"Q: {item.question}")
        output_fn(f"A: {item.reference_answer}")
        ev = ", ".join(f"{e.file}:{e.start_line}-{e.end_line}" for e in item.required_evidence)
        output_fn(f"Evidence: {ev or 'NONE (unanswerable)'}")
        choice = (
            input_fn("Approve [a] / Edit question [e] / Reject [r] / Skip [s] / Quit [q]: ")
            .strip()
            .lower()
        )
        if choice == "q":
            break
        if choice == "a":
            approved_by_id[item.id] = item.model_copy(update={"approved": True})
            newly_approved += 1
        elif choice == "e":
            new_q = input_fn("New question (blank to keep): ").strip()
            new_a = input_fn("New reference answer (blank to keep): ").strip()
            updated = item.model_copy(
                update={
                    "question": new_q or item.question,
                    "reference_answer": new_a or item.reference_answer,
                    "approved": True,
                }
            )
            approved_by_id[item.id] = updated
            newly_approved += 1
        elif choice == "r":
            rejected += 1
        else:
            skipped += 1

    save_dataset(out_path, sorted(approved_by_id.values(), key=lambda x: x.id))
    return newly_approved, rejected, skipped

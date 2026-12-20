"""AST mutation generator (>= 6 operators) on test-covered functions + clean diffs."""

from __future__ import annotations

import ast
import difflib
from collections.abc import Sequence
from dataclasses import dataclass

from proveit.bench.models import (
    BenchCase,
    BenchCaseSource,
    CutoffSplit,
    GroundTruthSpan,
    MutationOperator,
)
from proveit.codegraph.graph import CodeGraph, is_test_file
from proveit.codegraph.models import SymbolKind
from proveit.git.repo import GitError, GitRepo


@dataclass(frozen=True)
class MutatedCandidate:
    """One valid single-site Python AST mutation paired with exact ground truth."""

    operator: MutationOperator
    file: str
    symbol: str
    start_line: int
    end_line: int
    original_source: str
    mutated_source: str
    diff_raw: str


def _build_line_byte_starts(lines: Sequence[str]) -> list[int]:
    """Compute cumulative char start offsets for each 1-indexed line."""
    starts = [0]
    offset = 0
    for ln in lines:
        offset += len(ln)
        starts.append(offset)
    return starts


def _node_char_span(
    source: str,
    lines: Sequence[str],
    line_starts: Sequence[int],
    node: ast.AST,
) -> tuple[int, int] | None:
    lineno = getattr(node, "lineno", None)
    col_offset = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col_offset = getattr(node, "end_col_offset", None)
    if (
        lineno is None
        or col_offset is None
        or end_lineno is None
        or end_col_offset is None
        or lineno < 1
        or end_lineno > len(lines)
    ):
        return None
    start_line_bytes = lines[lineno - 1].encode("utf-8")
    end_line_bytes = lines[end_lineno - 1].encode("utf-8")
    if col_offset > len(start_line_bytes) or end_col_offset > len(end_line_bytes):
        return None
    c_start = line_starts[lineno - 1] + len(start_line_bytes[:col_offset].decode("utf-8"))
    c_end = line_starts[end_lineno - 1] + len(end_line_bytes[:end_col_offset].decode("utf-8"))
    if c_start >= c_end or c_end > len(source):
        return None
    return c_start, c_end


def _make_unified_diff(file_path: str, base_text: str, head_text: str) -> str:
    clean = file_path.replace("\\", "/")
    diff_lines = list(
        difflib.unified_diff(
            base_text.splitlines(keepends=True),
            head_text.splitlines(keepends=True),
            fromfile=f"a/{clean}",
            tofile=f"b/{clean}",
            n=3,
        )
    )
    if not diff_lines:
        return ""
    header = f"diff --git a/{clean} b/{clean}\n"
    return header + "".join(diff_lines)


def _enclosing_func_map(tree: ast.AST) -> dict[int, tuple[str, int, int]]:
    """Map node id() inside functions/methods to `(qualified_name, start_line, end_line)`."""
    mapping: dict[int, tuple[str, int, int]] = {}

    def _visit(node: ast.AST, stack: list[str]) -> None:
        if isinstance(node, ast.ClassDef):
            for child in ast.iter_child_nodes(node):
                _visit(child, [*stack, node.name])
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qname = ".".join([*stack, node.name])
            s_ln = getattr(node, "lineno", 1)
            e_ln = getattr(node, "end_lineno", s_ln)
            for desc in ast.walk(node):
                mapping[id(desc)] = (qname, s_ln, e_ln)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, stack)

    _visit(tree, [])
    return mapping


def _mutate_node(
    node: ast.AST,
    segment: str,
) -> tuple[MutationOperator, str] | None:
    # 1. Arithmetic swap
    if isinstance(node, ast.BinOp):
        op_map: dict[type[ast.operator], tuple[str, str]] = {
            ast.Add: ("+", "-"),
            ast.Sub: ("-", "+"),
            ast.Mult: ("*", "/"),
            ast.Div: ("/", "*"),
            ast.FloorDiv: ("//", "/"),
            ast.Mod: ("%", "//"),
        }
        pair = op_map.get(type(node.op))
        if pair is not None:
            src_sym, dst_sym = pair
            if src_sym in segment:
                return MutationOperator.ARITHMETIC_SWAP, segment.replace(src_sym, dst_sym, 1)

    # 2. Comparison negate
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        cmp_map: dict[type[ast.cmpop], tuple[str, str]] = {
            ast.Eq: ("==", "!="),
            ast.NotEq: ("!=", "=="),
            ast.Lt: ("<", ">="),
            ast.LtE: ("<=", ">"),
            ast.Gt: (">", "<="),
            ast.GtE: (">=", "<"),
            ast.IsNot: ("is not", "is"),
            ast.Is: ("is", "is not"),
            ast.NotIn: ("not in", "in"),
            ast.In: ("in", "not in"),
        }
        cmp_pair = cmp_map.get(type(node.ops[0]))
        if cmp_pair is not None:
            s_tok, d_tok = cmp_pair
            if s_tok in segment:
                # Replace token around comparator cleanly via whitespace padding for word ops.
                if s_tok in ("is", "in"):
                    replaced = segment.replace(f" {s_tok} ", f" {d_tok} ", 1)
                else:
                    replaced = segment.replace(s_tok, d_tok, 1)
                if replaced != segment:
                    return MutationOperator.COMPARISON_NEGATE, replaced

    # 3. Boolean flip (True <-> False or and <-> or)
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return (
            MutationOperator.BOOLEAN_FLIP,
            "False" if node.value else "True",
        )
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And) and " and " in segment:
            return MutationOperator.BOOLEAN_FLIP, segment.replace(" and ", " or ", 1)
        if isinstance(node.op, ast.Or) and " or " in segment:
            return MutationOperator.BOOLEAN_FLIP, segment.replace(" or ", " and ", 1)

    # 4. Boundary shift on non-bool integer constants
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
        and 0 <= node.value <= 100
    ):
        new_val = node.value + 1 if node.value == 0 else node.value - 1
        if str(node.value) == segment.strip():
            return MutationOperator.BOUNDARY_SHIFT, str(new_val)

    # 5. Condition invert on `if <cond>:`
    if isinstance(node, ast.If):
        colon_idx = segment.find(":")
        head = segment[:colon_idx] if colon_idx != -1 else ""
        if head.startswith("if "):
            cond = head[3:].strip()
            new_head = f"if {cond[4:].strip()}" if cond.startswith("not ") else f"if not ({cond})"
            return MutationOperator.CONDITION_INVERT, new_head + segment[len(head) :]

    # 6. Return None (non-trivial return value replaced with None)
    if (
        isinstance(node, ast.Return)
        and node.value is not None
        and not (isinstance(node.value, ast.Constant) and node.value.value is None)
    ):
        return MutationOperator.RETURN_NONE, "return None"

    # 7. Exception swallow (`raise ...` -> `pass`)
    if isinstance(node, ast.Raise) and node.exc is not None:
        return MutationOperator.EXCEPTION_SWALLOW, "pass"

    return None


def generate_mutations_for_source(
    source: str,
    *,
    file_path: str,
    operators: Sequence[MutationOperator] | None = None,
    target_line_ranges: Sequence[tuple[int, int]] | None = None,
    max_per_file: int = 8,
) -> list[MutatedCandidate]:
    """Generate valid AST mutations inside functions of `source`."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    allowed_ops = set(operators) if operators is not None else set(MutationOperator)
    lines = source.splitlines(keepends=True)
    line_starts = _build_line_byte_starts(lines)
    func_map = _enclosing_func_map(tree)

    candidates: list[MutatedCandidate] = []
    seen_op_per_func: set[tuple[str, MutationOperator]] = set()
    op_counts: dict[MutationOperator, int] = {}
    seen_diffs: set[str] = set()

    for node in ast.walk(tree):
        if len(candidates) >= max_per_file and len(op_counts) >= len(allowed_ops):
            break
        func_info = func_map.get(id(node))
        if func_info is None:
            continue
        qname, f_start, f_end = func_info
        if qname.startswith("_") or "._" in qname:
            continue
        if target_line_ranges is not None and not any(
            f_start <= e and s <= f_end for s, e in target_line_ranges
        ):
            continue

        span = _node_char_span(source, lines, line_starts, node)
        if span is None:
            continue
        c_start, c_end = span
        segment = source[c_start:c_end]
        mutated_info = _mutate_node(node, segment)
        if mutated_info is None:
            continue
        op, replacement = mutated_info
        if op not in allowed_ops:
            continue
        if (qname, op) in seen_op_per_func:
            continue

        mutated_src = source[:c_start] + replacement + source[c_end:]
        if mutated_src == source:
            continue
        try:
            ast.parse(mutated_src)
        except SyntaxError:
            continue

        diff_raw = _make_unified_diff(file_path, source, mutated_src)
        if not diff_raw or diff_raw in seen_diffs:
            continue

        s_line = int(getattr(node, "lineno", f_start))
        e_line = int(getattr(node, "end_lineno", s_line))
        if len(candidates) >= max_per_file and op in op_counts:
            continue
        seen_op_per_func.add((qname, op))
        op_counts[op] = op_counts.get(op, 0) + 1
        seen_diffs.add(diff_raw)
        candidates.append(
            MutatedCandidate(
                operator=op,
                file=file_path.replace("\\", "/"),
                symbol=qname,
                start_line=s_line,
                end_line=max(s_line, e_line),
                original_source=source,
                mutated_source=mutated_src,
                diff_raw=diff_raw,
            )
        )

    return candidates


def build_mutation_cases(
    repo: GitRepo,
    code_graph: CodeGraph,
    *,
    repo_name: str,
    license_name: str,
    max_cases: int = 12,
    require_test_mapping: bool = True,
    preferred_operators: Sequence[MutationOperator] | None = None,
) -> list[BenchCase]:
    """Generate diverse AST-mutation `BenchCase` items on test-covered functions."""
    sha = code_graph.commit_sha
    commit_date = ""
    commits = repo.git_log(rev=sha, limit=1)
    if commits:
        commit_date = commits[0].authored_at

    # Index target symbols grouped by file, caching `tests_for(file)` once per file (fast O(files)).
    tests_by_file: dict[str, tuple[str, ...]] = {}
    ranges_by_file: dict[str, list[tuple[int, int, tuple[str, ...]]]] = {}
    for sym in code_graph.symbols_by_id.values():
        if sym.kind not in (SymbolKind.FUNCTION, SymbolKind.METHOD):
            continue
        if is_test_file(sym.file) or not sym.file.endswith(".py") or sym.name.startswith("_"):
            continue
        if sym.file not in tests_by_file:
            tests_by_file[sym.file] = tuple(sorted(set(code_graph.tests_for(sym.file))))
        mapped_tests = tests_by_file[sym.file]
        if require_test_mapping and not mapped_tests:
            continue
        ranges_by_file.setdefault(sym.file, []).append((sym.start_line, sym.end_line, mapped_tests))

    if not ranges_by_file and require_test_mapping:
        return build_mutation_cases(
            repo,
            code_graph,
            repo_name=repo_name,
            license_name=license_name,
            max_cases=max_cases,
            require_test_mapping=False,
        )

    file_sources = repo.read_files_at_sha(sha, sorted(ranges_by_file))
    pool: list[tuple[MutatedCandidate, tuple[str, ...]]] = []
    seen_ops: set[MutationOperator] = set()
    for file_path in sorted(ranges_by_file):
        src = file_sources.get(file_path)
        if not src:
            continue
        file_ranges = [(s, e) for s, e, _ in ranges_by_file[file_path]]
        muts = generate_mutations_for_source(
            src,
            file_path=file_path,
            target_line_ranges=file_ranges,
            max_per_file=6,
        )
        for m in muts:
            tests: tuple[str, ...] = ()
            for s, e, t_files in ranges_by_file[file_path]:
                if s <= m.start_line <= e:
                    tests = t_files
                    break
            pool.append((m, tests))
            seen_ops.add(m.operator)
        if len(seen_ops) == len(MutationOperator) and len(pool) >= max_cases * 4:
            break

    # Select balanced spread across mutation operators first.
    selected: list[tuple[MutatedCandidate, tuple[str, ...]]] = []
    used_diffs: set[str] = set()
    op_order = (
        list(preferred_operators) if preferred_operators is not None else list(MutationOperator)
    )
    for op in op_order:
        for cand, tests in pool:
            if len(selected) >= max_cases:
                break
            if cand.operator == op and cand.diff_raw not in used_diffs:
                selected.append((cand, tests))
                used_diffs.add(cand.diff_raw)
                break
    for cand, tests in pool:
        if len(selected) >= max_cases:
            break
        if cand.diff_raw not in used_diffs:
            selected.append((cand, tests))
            used_diffs.add(cand.diff_raw)

    needed_tests = sorted({t for _, tests in selected for t in tests[:1]})
    loaded_tests = repo.read_files_at_sha(sha, needed_tests) if needed_tests else {}

    cases: list[BenchCase] = []
    safe_repo = repo_name.replace("/", "_")
    for idx, (cand, tests) in enumerate(selected, start=1):
        test_texts = {
            t: loaded_tests[t]
            for t in tests[:1]
            if t in loaded_tests and len(loaded_tests[t]) <= 12_288
        }
        cases.append(
            BenchCase(
                case_id=f"{safe_repo}-mut-{cand.operator.value}-{idx:03d}",
                repo=repo_name,
                license=license_name,
                source=BenchCaseSource.MUTATION,
                cutoff_split=CutoffSplit.SYNTHETIC_MUTATION,
                base_sha=sha,
                head_sha=f"{sha[:12]}-mut-{idx:03d}",
                commit_date=commit_date,
                pr_title=f"Mutate {cand.symbol} ({cand.operator.value})",
                diff_raw=cand.diff_raw,
                ground_truth=(
                    GroundTruthSpan(
                        file=cand.file,
                        start_line=cand.start_line,
                        end_line=cand.end_line,
                        symbol=cand.symbol,
                    ),
                ),
                mutation_operator=cand.operator,
                mapped_test_files=tests,
                base_texts={cand.file: cand.original_source},
                head_texts={cand.file: cand.mutated_source},
                test_texts=test_texts,
            )
        )
    return cases


def build_clean_comment_cases(
    repo: GitRepo,
    code_graph: CodeGraph,
    *,
    repo_name: str,
    license_name: str,
    max_cases: int = 3,
) -> list[BenchCase]:
    """Create non-buggy documentation/comment PR diffs for shallow repos lacking commit history."""
    sha = code_graph.commit_sha
    commits = repo.git_log(rev=sha, limit=1)
    commit_date = commits[0].authored_at if commits else ""
    safe_repo = repo_name.replace("/", "_")

    cases: list[BenchCase] = []
    seen_files: set[str] = set()
    for sym in sorted(code_graph.symbols_by_id.values(), key=lambda s: (s.file, s.start_line)):
        if len(cases) >= max_cases:
            break
        if (
            sym.file in seen_files
            or is_test_file(sym.file)
            or not sym.file.endswith(".py")
            or sym.kind != SymbolKind.FUNCTION
        ):
            continue
        try:
            src = repo.read_text_at_sha(sha, sym.file)
        except GitError:
            continue
        lines = src.splitlines(keepends=True)
        if not (1 <= sym.start_line <= len(lines)):
            continue
        indent = " " * (len(lines[sym.start_line - 1]) - len(lines[sym.start_line - 1].lstrip()))
        comment_line = f"{indent}# Note: clean clarifying comment for {sym.name}.\n"
        mut_lines = [
            *lines[: sym.start_line - 1],
            comment_line,
            *lines[sym.start_line - 1 :],
        ]
        head_src = "".join(mut_lines)
        diff_raw = _make_unified_diff(sym.file, src, head_src)
        if not diff_raw:
            continue
        seen_files.add(sym.file)
        idx = len(cases) + 1
        cases.append(
            BenchCase(
                case_id=f"{safe_repo}-clean-doc-{idx:03d}",
                repo=repo_name,
                license=license_name,
                source=BenchCaseSource.CLEAN,
                cutoff_split=CutoffSplit.SYNTHETIC_MUTATION,
                base_sha=sha,
                head_sha=f"{sha[:12]}-clean-{idx:03d}",
                commit_date=commit_date,
                pr_title=f"docs: clarify comment near {sym.name}",
                diff_raw=diff_raw,
                ground_truth=(),
                base_texts={sym.file: src},
                head_texts={sym.file: head_src},
            )
        )
    return cases
